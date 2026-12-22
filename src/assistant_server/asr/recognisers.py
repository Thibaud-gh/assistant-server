"""The recognisers one session feeds a capture to (`Recognisers`); optional recording belongs to the host."""

from __future__ import annotations
import threading
import time
import json

import numpy as np
from .limits import MAX_SAMPLES
from ..gpu_handoff import GpuHandoff, HandoffCancelled

RATE = 16000
MODELS = ("qwen", "nemotron")
MAX_TEXT = 3000
NEMOTRON_EOF_PADDING_MS = 320
NEMOTRON_EOF_PADDING_SAMPLES = RATE * NEMOTRON_EOF_PADDING_MS // 1000


def display_text(text):
    value = str(text)[:MAX_TEXT]
    while len(json.dumps(value).encode("utf-8")) > 12000:
        value = value[: len(value) * 9 // 10]
    return value


class AudioTurn:
    def __init__(self, owner):
        self.owner = owner
        self.condition = threading.Condition()
        self.audio = np.zeros(MAX_SAMPLES, dtype=np.float32)
        self.count = 0
        self.ended = False
        self.end_at = None
        self.cancelled = threading.Event()
        self.snapshot_revision = 0
        self.snapshot_target = 0
        self.snapshot_delivered = 0
        self.snapshot_forced = False
        self.snapshot_limit = None
        self.final_limit = None
        # A forced (pre-commit) refresh also wants ASR confidence/alternatives,
        # so an unsure hearing is caught before the plan is accepted.
        self.hypotheses_target = None
        self.hypotheses_cache = None
        # The wake word's audio, heard in front of the request by the main recogniser
        # (lead_in), None until it has come.
        self.lead = None

    def lead_in(self, pcm):
        """The wake word's audio (16 kHz int16 mono, ending where this audio begins): the
        main recogniser's hearings computed from now on have it in front. Positions stay
        those of this audio; the second recogniser never hears it."""
        values = np.asarray(pcm, dtype=np.int16).reshape(-1).astype(np.float32) / 32768
        with self.condition:
            if self.cancelled.is_set() or not len(values):
                return False
            self.lead = values
            return True

    def feed(self, pcm):
        values = np.asarray(pcm, dtype=np.int16).reshape(-1).astype(np.float32) / 32768
        with self.condition:
            if self.ended or self.cancelled.is_set():
                return
            if self.count + len(values) > MAX_SAMPLES:
                raise ValueError("ASR utterance bound exceeded")
            self.audio[self.count : self.count + len(values)] = values
            self.count += len(values)
            self.condition.notify_all()

    def finish(self, limit=None):
        with self.condition:
            if limit is not None:
                self.final_limit = max(0, min(self.count, int(limit)))
            self.ended = True
            self.end_at = time.perf_counter()
            self.condition.notify_all()

    def cancel(self):
        with self.condition:
            self.cancelled.set()
            self.condition.notify_all()

    def snapshot(self, minimum):
        with self.condition:
            self.condition.wait_for(lambda: self.count >= minimum or self.ended or self.cancelled.is_set())
            if self.cancelled.is_set():
                return None, False
            count = (
                min(self.count, self.final_limit)
                if self.ended and self.final_limit is not None
                else self.count
            )
            return self.audio[:count].copy(), self.ended

    def request_snapshot(self, revision, target=0, force=False, limit=None):
        with self.condition:
            if self.ended or self.cancelled.is_set():
                return
            if revision > self.snapshot_revision or (force and revision == self.snapshot_revision):
                self.snapshot_revision = revision
                self.snapshot_target = target
                self.condition.notify_all()
                self.snapshot_limit = limit
                if force:
                    self.snapshot_forced = True
                    self.hypotheses_target = target or 0

    def wants_hypotheses(self, count):
        with self.condition:
            if self.hypotheses_target is not None and count >= self.hypotheses_target:
                self.hypotheses_target = None
                return True
            return False

    def qwen_snapshot(self, minimum):
        with self.condition:
            self.condition.wait_for(
                lambda: self.ended
                or self.cancelled.is_set()
                or self.count >= minimum
                or (
                    (self.snapshot_forced or self.snapshot_revision > self.snapshot_delivered)
                    and self.count >= self.snapshot_target
                )
            )
            if self.cancelled.is_set():
                return None, False, 0, 0
            revision = self.snapshot_revision if self.count >= self.snapshot_target else 0
            requested = self.snapshot_forced or revision > self.snapshot_delivered
            self.snapshot_delivered = max(self.snapshot_delivered, revision)
            self.snapshot_forced = False
            count = self.count
            if self.ended and self.final_limit is not None:
                count = min(count, self.final_limit)
            elif requested and self.snapshot_limit is not None:
                count = min(count, self.snapshot_limit)
            return self.audio[:count].copy(), self.ended, revision, count

    def feature_chunk(self, start, count, tail_samples=0):
        """Wait for real input; virtual trailing silence is available only at EOF."""
        end = start + count
        with self.condition:
            self.condition.wait_for(lambda: self.count >= end or self.ended or self.cancelled.is_set())
            if self.cancelled.is_set() or (self.ended and start >= self.count + tail_samples):
                return None
            audio = np.zeros(count, dtype=np.float32)
            source_start = max(0, start)
            source_end = min(end, self.count)
            if source_end > source_start:
                audio[source_start - start : source_end - start] = self.audio[source_start:source_end]
            return audio


class Recognisers:
    """One bounded live turn, three workers. Superseded work never publishes."""

    def __init__(self, models, log=lambda *a, **kw: None, primary="qwen"):
        if primary not in models or not set(models) <= set(MODELS):
            raise ValueError("Invalid ASR selection")
        self.primary = primary
        self.models = models
        self.log = log
        self.lock = threading.RLock()
        self.current = None
        self.workers = []
        self.preparations = []
        self.gpu = GpuHandoff(models, log)

    def expect(self, words, active=()):
        """Names the next request may contain, and those in use now
        (Assistant.expect_words): the main recogniser favours them (LocalASR.expect).
        The second recogniser is never told, so its hearing stays an independent one."""
        for model in self.models.values():
            if callable(getattr(model, "expect", None)):
                model.expect(words, active=active)

    def set_speech_backend(self, speech, offload_aux=True, overlap=False):
        """Configure before serving captures; backend exposes park()/activate(cancel)."""
        self.gpu.set_backend(speech, offload_aux=offload_aux, overlap=overlap)

    def keep_speech(self, owner):
        """The reply of turn `owner` is paused: the next capture (begin) lets its speech go on
        being made. False when the GPU cannot hold both (GpuHandoff.keep_speech): the session
        then cuts the reply instead of pausing it."""
        return self.gpu.keep_speech(owner)

    def speech_lease(self, owner, cancel):
        """Use from the TTS producer, never a final-result/completion callback."""
        return self.gpu.speech_lease(owner, cancel)

    @classmethod
    def load(
        cls,
        log=lambda *a, **kw: None,
        names=MODELS,
        primary="qwen",
        compact_cache=False,
        model_root=None,
    ):
        """Load the recognisers `names` from `model_root` (default: the data folder's
        Config.asr_models) and warm them up."""
        from .local import LocalASR

        models = {}
        for name in names:
            log("asr.loading", model=name)
            extra = {}
            if compact_cache:
                extra["compact_cache"] = True
            if model_root is not None:
                extra["model_root"] = model_root
            models[name] = LocalASR(name, **extra)
            # No mic/recording: warm shape/kernel paths with in-memory silence.
            models[name].transcribe(np.zeros(RATE, dtype=np.float32))
            if compact_cache:
                models[name].torch.cuda.empty_cache()
            log("asr.loaded", model=name)
        log("asr.ready", models=list(models), primary=primary, precision="bf16")
        return cls(models, log, primary=primary)

    def begin(self, owner, publish, complete):
        with self.lock:
            if self.current:
                self.current.cancel()
            turn = AudioTurn(owner)
            self.current = turn
            generation = self.gpu.new_turn(owner)
            previous = list(self.workers)
            done = set()
            sequences = {name: 0 for name in self.models}
            done_lock = threading.Lock()
            ready = threading.Event()
            preparation_error = []

            def result(name, text, final=False, error=False, **extra):
                with self.lock:
                    if turn is not self.current or turn.cancelled.is_set():
                        return
                    sequence = sequences[name]
                    sequences[name] += 1
                    shown = display_text(text)
                    publish(
                        {
                            "session": owner,
                            "model": name,
                            "sequence": sequence,
                            "text": shown,
                            "full_text": str(text),
                            "truncated": shown != str(text),
                            "final": final,
                            "error": error,
                            **extra,
                        }
                    )

            # Publication wrappers mark a final only after native EOF. Worker
            # exceptions provide a final error instead of blocking other rows.
            def periodic(name):
                try:
                    ready.wait()
                    if turn.cancelled.is_set():
                        return
                    if preparation_error:
                        raise preparation_error[0]
                    if name == "nemotron":
                        # The streaming path reports where the stream was (audio_samples).
                        text = self._native(
                            turn, self.models[name], lambda text, **kw: result(name, text, **kw)
                        )
                    else:
                        text = self._periodic(
                            turn,
                            self.models[name],
                            lambda text, **kw: result(name, text, **kw),
                            name,
                            self.primary,
                        )
                    if text is not None:
                        extra = getattr(turn, "final_extra", None) or {} if name == self.primary else {}
                        result(name, text, True, **extra)
                except Exception as error:
                    self.log(
                        "asr.error",
                        session=owner,
                        model=name,
                        error=type(error).__name__,
                        detail=str(error)[:200],
                    )
                    result(name, "Transcription unavailable", True, True)
                finally:
                    with done_lock:
                        done.add(name)
                        finished = len(done) == len(self.models)
                    if finished:
                        with self.lock:
                            if turn is self.current and not turn.cancelled.is_set():
                                complete(owner)
                                self.current = None

            self.workers = [
                threading.Thread(target=periodic, args=(name,), daemon=True, name="asr-" + name)
                for name in self.models
            ]
            workers = list(self.workers)

            def prepare():
                try:
                    # Joining and GPU transfers happen off the socket reader
                    # and outside Recognisers.lock. Audio can already be fed.
                    for thread in previous:
                        thread.join()
                    with self.gpu.asr_lease(generation, turn.cancelled):
                        ready.set()
                        for thread in workers:
                            thread.join()
                except HandoffCancelled:
                    turn.cancel()
                    ready.set()
                except Exception as error:
                    self.log(
                        "asr.prepare.failed",
                        session=owner,
                        error=type(error).__name__,
                        detail=str(error)[:200],
                    )
                    preparation_error.append(error)
                    ready.set()

            preparation = threading.Thread(target=prepare, name="asr-gpu-ready", daemon=True)
            self.preparations = [p for p in self.preparations if p.is_alive()] + [preparation]
            for thread in self.workers:
                thread.start()
            preparation.start()
            return turn

    @staticmethod
    def _hypotheses(turn, model, audio, text):
        """Confidence (+ alternatives when unsure) for text; reused for an unchanged final."""
        import os
        from .local import hypothesis_key

        if (
            not text.strip()
            or not callable(getattr(model, "hypotheses", None))
            or os.environ.get("ASSISTANT_SERVER_ASR_ALTERNATIVES", "1") == "0"
        ):
            return {}
        key = hypothesis_key(text)
        cached = turn.hypotheses_cache
        if cached and cached[0] == key:
            return dict(cached[1])
        try:
            extra = model.hypotheses(audio, text) or {}
        except Exception:
            return {"asr_hypotheses_error": True}
        turn.hypotheses_cache = (key, dict(extra))
        return extra

    @staticmethod
    def _periodic(turn, model, publish, name, primary="qwen"):
        """The main recogniser (`primary`) hears the wake word's audio in front of the
        request once it has come (AudioTurn.lead_in): the wake word it writes as the
        hearing's first word is removed (text_norm.strip_lead_in) before anyone reads the
        text, and the positions
        it reports (audio_samples) are the request's own. Its confidence and alternatives
        are still those of the request's own audio. Each hearing says how likely each of its
        words is (word_confidence) when the recogniser can tell, at no extra pass."""
        from ..text_norm import strip_lead_in

        previous = ""
        # What each update heard (with the wake word's audio in front or not), in how much
        # of the request's audio, and how likely each of its words was.
        heard = []
        index = 0
        minimum = RATE
        while not turn.cancelled.is_set():
            if name == primary:
                audio, final, revision, count = turn.qwen_snapshot(minimum)
            else:
                audio, final = turn.snapshot(minimum)
            if audio is None:
                return None
            if not len(audio):
                return ""
            lead = turn.lead if name == primary else None
            if lead is not None and len(lead) + len(audio) > MAX_SAMPLES:
                lead = None
            hearing = audio if lead is None else np.concatenate((lead, audio))
            if name == "qwen":
                # The text an update starts from must have been heard in audio this
                # update has too. A snapshot cut at the end-of-speech proposal used to
                # start from the text of the longer audio heard since, so words said
                # after the end of a request came back as part of it and the plan was
                # made again each time (a two-word request once grew by 20 s of other
                # talk, 13 plans, never answered). With the wake word's audio in front,
                # only a text heard that way too.
                previous, known = next(
                    (
                        (text, each)
                        for extent, text, led, each in reversed(heard)
                        if extent <= len(audio) and led == (lead is not None)
                    ),
                    ("", None),
                )
                # `known` only from a recogniser that tells its words' probabilities.
                extra = {} if known is None else {"known": known}
                result = model.transcribe_prefix(hearing, previous, index, turn.cancelled, **extra)
            else:
                result = model.transcribe(hearing)
            if turn.cancelled.is_set():
                return None
            each = result.get("word_confidence")
            heard.append((len(audio), result["text"], lead is not None, each))
            previous = result["text"] if lead is None else strip_lead_in(result["text"])
            if each is not None:
                # Without the wake word's words when strip_lead_in took them off.
                kept = len(previous.split())
                each = each[len(each) - kept :] if kept <= len(each) else None
            index += 1
            if final:
                if name == primary:
                    turn.final_extra = Recognisers._hypotheses(turn, model, audio, previous)
                    if each is not None and "word_confidence" not in turn.final_extra:
                        turn.final_extra["word_confidence"] = each
                    if lead is not None:
                        turn.final_extra.update(lead_in_samples=len(lead), lead_in_text=result["text"])
                return previous
            metrics = {"compute_ms": result["total_ms"]} if "total_ms" in result else {}
            if each is not None:
                metrics["word_confidence"] = each
            if lead is not None:
                # What was heard with the wake word in front, for a review.
                metrics.update(lead_in_samples=len(lead), lead_in_text=result["text"])
            if name == primary:
                if turn.wants_hypotheses(count):
                    metrics.update(Recognisers._hypotheses(turn, model, audio, previous))
                publish(previous, endpoint_revision=revision, audio_samples=count, **metrics)
            else:
                publish(previous, **metrics)
            minimum = len(audio) + RATE
        return None

    @staticmethod
    def _native(turn, asr, publish):
        torch = asr.torch
        p = asr.processor
        p.set_num_lookahead_tokens(1)

        class Capture:
            def __init__(self):
                self.ids = []
                self.last = ""

            def put(self, value):
                if turn.cancelled.is_set():
                    return
                ids = value.detach().cpu().reshape(-1).tolist()
                self.ids.extend(v for v in ids if v not in {p.blank_token_id, p.tokenizer.pad_token_id})
                text = p.decode(self.ids, skip_special_tokens=True).strip()
                if text and text != self.last:
                    self.last = text
                    # Where the stream was when these words arrived: the resume
                    # rule counts words added after the end-of-speech proposal.
                    publish(text, audio_samples=turn.count)

            def end(self):
                pass

        def prepare(start, count, first):
            audio = turn.feature_chunk(start, count, NEMOTRON_EOF_PADDING_SAMPLES)
            if audio is None:
                return None
            inputs = p(
                audio, sampling_rate=RATE, is_streaming=True, is_first_audio_chunk=first, return_tensors="pt"
            )
            frames = p.num_mel_frames_first_audio_chunk if first else p.num_mel_frames_per_audio_chunk
            return inputs.input_features[:, :frames, :].to(asr.model.device, asr.model.dtype)

        def features():
            first = prepare(0, p.num_samples_first_audio_chunk, True)
            if first is None:
                return
            yield first
            frame = p.num_mel_frames_first_audio_chunk
            while not turn.cancelled.is_set():
                with turn.condition:
                    if (
                        turn.ended
                        and frame
                        >= (turn.count + NEMOTRON_EOF_PADDING_SAMPLES) // p.feature_extractor.hop_length
                    ):
                        return
                start = frame * p.feature_extractor.hop_length - p.feature_extractor.n_fft // 2
                chunk = prepare(start, p.num_samples_per_audio_chunk, False)
                if chunk is None:
                    return
                yield chunk
                frame += p.num_mel_frames_per_audio_chunk

        with torch.inference_mode():
            output = asr.model.generate(
                input_features=features(),
                num_lookahead_tokens=1,
                streamer=Capture(),
                return_dict_in_generate=True,
                max_new_tokens=4096,
            )
        if turn.cancelled.is_set():
            return None
        return p.decode(output.sequences[0], skip_special_tokens=True).strip()

    def cancel(self, turn):
        with self.lock:
            if self.current and self.current.owner == turn:
                self.current.cancel()

    def close(self):
        with self.lock:
            if self.current:
                self.current.cancel()
        self.gpu.close()
        for thread in self.workers:
            thread.join(timeout=3)
        for thread in self.preparations:
            thread.join(timeout=3)
