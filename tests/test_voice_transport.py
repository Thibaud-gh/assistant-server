"""The voice's backend and its worker process (tts/breeze): who owns the GPU, cancellation, and a
worker that dies or answers nonsense, with a real toy process on the other end."""

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from assistant_server.config import Config
from assistant_server.gpu_handoff import GpuHandoff
from assistant_server.tts.breeze import BreezeVoice
from assistant_server.tts.breeze.worker import PREFIX

WORKER = r"""
import base64,json,os,queue,struct,sys,threading,time
trace=sys.argv[1];requests=queue.Queue();active={};lock=threading.Lock()
def record(event,identity):
 with open(trace,'a') as out:out.write(json.dumps({'event':event,'id':identity})+'\n')
def emit(value):
 print(PREFIX+json.dumps(value,separators=(',',':')),flush=True)
def read():
 for line in sys.stdin:
  request=json.loads(line);identity=request['id']
  if request['op']=='cancel':
   record('cancel',identity)
   with lock:
    if identity in active:active[identity].set()
  else:
   event=threading.Event()
   with lock:active[identity]=event
   requests.put((request,event))
 requests.put((None,None))
threading.Thread(target=read,daemon=True).start();emit({'event':'boot'});last_text=None
while True:
 request,cancel=requests.get()
 if request is None:break
 identity=request['id'];op=request['op'];record(op,identity)
 if op=='park' and last_text=='die_at_park':os._exit(7)
 if op=='speak':
  text=request['text'];last_text=text;value=2222 if text=='second' else 1111
  if text=='malformed':
   print(PREFIX+'this-is-not-json',flush=True)
   cancel.wait(5)
  pcm=base64.b64encode(struct.pack('<160h',*([value]*160))).decode()
  for i in range(500 if text=='many' else 3):
   if cancel.is_set():break
   emit({'id':identity,'event':'audio','pcm':pcm,'compute_ms':.1})
   if i==64:record('prefetch_pressure',identity)
   if text=='die':os._exit(7)
  record('speak_done',identity)
  emit({'id':identity,'event':'done','cancelled':cancel.is_set(),'stats':{}})
 else:
  emit({'id':identity,'event':'done','stats':{}})
  if op=='close':break
 with lock:active.pop(identity,None)
"""


class ToyVoice(BreezeVoice):
    def __init__(self, command, **options):
        super().__init__(**options)
        self.command = command

    def worker(self):
        return self.command, self.environment()


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="breeze-stdio-test-")
        root = Path(self.folder.name)
        self.trace = root / "trace.jsonl"
        self.worker = root / "worker.py"
        self.worker.write_text("PREFIX=%r\n" % PREFIX + WORKER)
        self.models = {name: object() for name in ("qwen", "other", "nemotron")}
        self.gpu = GpuHandoff(self.models)
        self.data = root / "data"
        self.speech = ToyVoice(
            [sys.executable, str(self.worker), str(self.trace)], config=Config(self.data), resident=False
        )
        self.speech.gpu = self.gpu
        self.gpu.set_backend(self.speech)

    def tearDown(self):
        self.gpu.close()
        # A failing lifecycle assertion must never strand a subprocess or hang
        # the suite waiting for the very RPC lock under investigation.
        self.speech._terminate()
        thread = threading.Thread(target=self.speech.close, daemon=True)
        thread.start()
        thread.join(1)
        self.folder.cleanup()

    def records(self):
        if not self.trace.exists():
            return []
        return [json.loads(line) for line in self.trace.read_text().splitlines()]

    def wait_for_pressure(self):
        until = time.monotonic() + 2
        while time.monotonic() < until:
            if any(row["event"] == "prefetch_pressure" for row in self.records()):
                # Let the producer fill its bounded PCM queue while the caller
                # deliberately does not consume its next chunk.
                time.sleep(0.05)
                return
            time.sleep(0.01)
        self.fail("Toy producer did not reach prefetch pressure")

    def test_full_prefetch_cancellation_drains_before_park_and_next_turn_has_no_old_audio(self):
        self.gpu.new_turn("one")
        cancel = threading.Event()
        first = self.speech.chunks("many", cancel, owner="one")
        self.assertTrue((next(first) == 1111).all())
        self.wait_for_pressure()
        started = time.monotonic()
        cancel.set()
        first.close()
        self.assertLess(time.monotonic() - started, 2)
        records = self.records()
        speak_id = next(row["id"] for row in records if row["event"] == "speak")
        done = next(i for i, row in enumerate(records) if row == {"event": "speak_done", "id": speak_id})
        parked = next(i for i, row in enumerate(records) if row["event"] == "park")
        self.assertLess(done, parked)
        self.assertIsNone(self.gpu.phase)
        self.gpu.new_turn("two")
        second = list(self.speech.chunks("second", threading.Event(), owner="two"))
        self.assertEqual(len(second), 3)
        self.assertTrue(all((chunk == 2222).all() for chunk in second))

    def test_worker_death_unwinds_lease_and_restores_auxiliary_asrs(self):
        self.gpu.new_turn("one")
        with self.assertRaises(RuntimeError):
            list(self.speech.chunks("die", threading.Event(), owner="one"))
        self.assertIsNone(self.gpu.phase)
        self.assertIsNone(self.gpu.fault)
        self.assertIsNone(self.speech.process)

    def test_backend_close_cancels_full_prefetch_without_waiting_for_consumer(self):
        self.gpu.new_turn("one")
        cancel = threading.Event()
        audio = self.speech.chunks("many", cancel, owner="one")
        next(audio)
        self.wait_for_pressure()
        closed = threading.Event()
        thread = threading.Thread(target=lambda: (self.speech.close(), closed.set()), daemon=True)
        thread.start()
        try:
            self.assertTrue(closed.wait(2), "close blocked behind an abandoned full prefetch queue")
        finally:
            cancel.set()
            audio.close()
            thread.join(2)
        self.assertIsNone(self.speech.process)
        self.assertIsNone(self.gpu.phase)

    def test_reaped_worker_during_park_does_not_strand_asrs_after_complete_audio(self):
        self.gpu.new_turn("one")
        audio = list(self.speech.chunks("die_at_park", threading.Event(), owner="one"))
        self.assertEqual(len(audio), 3)
        self.assertIsNone(self.speech.process)
        self.assertIsNone(self.gpu.phase)
        self.assertIsNone(self.gpu.fault)

    def test_malformed_protocol_fails_promptly_without_waiting_for_a_live_worker(self):
        self.gpu.new_turn("one")
        finished = threading.Event()
        errors = []

        def consume():
            try:
                list(self.speech.chunks("malformed", threading.Event(), owner="one"))
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()

        thread = threading.Thread(target=consume, daemon=True)
        thread.start()
        try:
            self.assertTrue(finished.wait(2), "reader failure was hidden by a still-running worker")
        finally:
            self.speech._terminate()
            thread.join(2)
        self.assertTrue(errors)
        self.assertIsNone(self.gpu.phase)


if __name__ == "__main__":
    unittest.main()
