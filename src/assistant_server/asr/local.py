"""Local-only, single-utterance ASR adapters. Device native EOS remains authoritative."""

from __future__ import annotations
from pathlib import Path
import time

import numpy as np
from .limits import MAX_SAMPLES, MAX_AUDIO_SECONDS

RATE = 16000


# Below this least-likely-word probability the final transcript gets beam
# alternatives for the planner (tuned on recorded requests).
ASR_ALT_THRESHOLD = 0.6


FILLERS = {"ah", "um", "uh", "oh", "er", "erm", "hmm", "so", "well"}


CONTEXT_WORDS = 6
# Added to the score of an expected name's tokens (LocalASR.name_boost), as measured
# on recorded requests.
NAME_BOOST = 3.0
# The same for a name in use: the skill on screen, or a name said or answered in the
# last minutes (Assistant.active_names).
NAME_BOOST_ACTIVE = 6.0


# A phrase said this many times in a row is the recogniser looping, not speech: Qwen's
# streaming update feeds its last text back as a prefix, so on near-silence one word
# grows for the whole capture (a name heard over and over for 60 s of near-silence).
# "No, no, no" (three) stays as said.
LOOP_REPEATS = 4


# The most Qwen may write for a hearing: a floor plus so many tokens a second of audio.
# On near-silence it can loop to its old 1024-token limit, 12 to 13 s of GPU time during
# which no other hearing of the request comes (16 such passes in the household's
# recordings, on 1 to 53 s of audio). Measured on 10,963 other hearings: at most 25 tokens a
# second on short audio, about 3 to 6 for ordinary speech; the bound left at least 43 tokens
# to spare on every one of them, and cuts a loop on 2 s of audio after about 1.2 s.
TOKENS_FLOOR = 64
TOKENS_PER_SECOND = 16
TOKENS_MOST = 1024


def token_limit(samples):
    """How many tokens Qwen may write for `samples` of 16 kHz audio."""
    return min(TOKENS_MOST, TOKENS_FLOOR + int(TOKENS_PER_SECOND * samples / RATE))


def collapse_loops(text, repeats=LOOP_REPEATS):
    """The text with any run of one to four words repeated `repeats` or more times in a
    row kept once (case and punctuation ignored when comparing)."""
    words = str(text).split()
    return " ".join(words[i] for i in loop_kept(words, repeats))


def loop_kept(words, repeats=LOOP_REPEATS):
    """Positions of the words collapse_loops keeps (so that what is known per word follows)."""
    import re

    key = [re.sub(r"[^\w']", "", w.lower()) for w in words]
    out, i = [], 0
    while i < len(words):
        for size in (1, 2, 3, 4):
            unit = key[i : i + size]
            if len(unit) < size or not all(unit):
                continue
            count = 1
            while key[i + count * size : i + (count + 1) * size] == unit:
                count += 1
            if count >= repeats:
                out.extend(range(i, i + size))
                i += count * size
                break
        else:
            out.append(i)
            i += 1
    return out


def word_confidence(text, pieces, offset=0, known=None):
    """How likely the recogniser found each word of `text` (text.split()): the least likely
    of the tokens written for it. `pieces`: [(token text, probability)] spelling
    text[offset:]; a word wholly before `offset` (a hearing's part carried over from the
    last one) takes `known`'s value at its position, else None. None when the pieces do not
    spell the text (a character split over two tokens)."""
    import re

    if "".join(piece for piece, _ in pieces) != text[offset:]:
        return None
    marks, at = [], offset
    for piece, probability in pieces:
        if piece.strip():
            marks.append((at, at + len(piece), probability))
        at += len(piece)
    out = []
    for i, word in enumerate(re.finditer(r"\S+", text)):
        if word.end() <= offset:
            out.append(known[i] if known is not None and i < len(known) else None)
            continue
        found = [p for start, end, p in marks if start < word.end() and end > word.start()]
        out.append(round(min(found), 3) if found else None)
    return out


class TokenProbabilities:
    """A logits processor that keeps the probability of each token generate() writes, as the
    model gave it (put it first: later processors, like the names' boost, change the scores).
    One row is kept at a time: the token chosen from it is known at the next step."""

    def __init__(self, torch):
        self.torch, self.last, self.found = torch, None, []

    def __call__(self, input_ids, scores):
        if self.last is not None:
            self.found.append(self.last[input_ids[0, -1]])
        self.last = self.torch.softmax(scores[0].float(), -1)
        return scores

    def of(self, generated):
        """The probabilities of the `generated` token ids (the last one's row is the last kept)."""
        found = list(self.found)
        if self.last is not None and len(generated) > len(found):
            found.append(self.last[generated[len(found)]])
        return self.torch.stack(found).tolist() if found else []


def name_words(text):
    return "".join(c.lower() if c.isalnum() or c == "'" else " " for c in str(text)).split()


def clean_names(words):
    """The names to expect: a few, without repeats."""
    seen = []
    for word in words or ():
        word = " ".join(str(word).split())[:40]
        if name_words(word) and word.casefold() not in {w.casefold() for w in seen}:
            seen.append(word)
    return seen[:CONTEXT_WORDS]


def name_sequences(tokenizer, names, lowercase=True):
    """Each name as the token sequences the recogniser would write it with:
    [(tokens, initial, name)], `initial` for the spelling used only at the very start
    of a transcript (no space before it)."""
    found = {}
    for name in names:
        spellings = [(" " + name, False), (name, True)]
        if lowercase and name.lower() != name:
            spellings.append((" " + name.lower(), False))
        for text, initial in spellings:
            ids = tuple(tokenizer.encode(text, add_special_tokens=False))
            if ids:
                found.setdefault((ids, initial), name)
    return [(ids, initial, name) for (ids, initial), name in found.items()]


def boosted_tokens(sequences, tail, written, strength=lambda name: 1):
    """{token: how much to favour it} for the next step: the first token of each
    expected name, and the next one of a name whose beginning has just been written.
    `tail`: the last tokens so far; `written`: how many the transcript has so far;
    `strength(name)`: that name's boost (the larger wins for a shared token)."""
    wanted = {}
    for sequence, initial, name in sequences:
        for done in range(len(sequence)):
            if initial and written != done:
                continue  # this spelling only starts the transcript
            if done and (done > written or tuple(tail[-done:]) != sequence[:done]):
                continue
            wanted[sequence[done]] = max(wanted.get(sequence[done], 0), strength(name))
    return wanted


def hypothesis_key(value):
    """Compare hearings ignoring case, punctuation and filler words."""
    words = "".join(c.lower() if c.isalnum() else " " for c in value).split()
    return " ".join(w for w in words if w not in FILLERS)


class LocalASR:
    def __init__(
        self,
        name: str,
        model_root=None,
        reserve_vram_mib=0,
        compact_cache=False,
    ):
        import torch
        from transformers import AutoProcessor, AutoModelForMultimodalLM, AutoModelForRNNT

        if name not in {"qwen", "nemotron"}:
            raise ValueError("Unknown ASR model")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU access is required for this ASR configuration")
        torch.set_num_threads(4)
        self.torch = torch
        self.name = name
        # Names the next request may contain that a recogniser would not guess (a
        # skill called Ivy), set with expect(): favoured while the transcript is
        # written (name_boost).
        self.names = []
        self.active = set()
        self.sequences = []
        import os

        # How much an expected name is favoured while the transcript is written
        # (name_boost); 0 switches it off.
        self.boost = float(os.environ.get("ASSISTANT_SERVER_ASR_NAME_BOOST", NAME_BOOST))
        self.boost_active = float(os.environ.get("ASSISTANT_SERVER_ASR_NAME_BOOST_ACTIVE", NAME_BOOST_ACTIVE))
        if model_root is None:
            from ..config import current

            model_root = current().asr_models
        self.directory = Path(model_root) / name
        self.cache_reclaims = 0
        self.compact_cache = compact_cache
        from ..models import require

        require(name, folder=self.directory, hash_files=False)
        torch.cuda.synchronize()
        started = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            self.directory, local_files_only=True, trust_remote_code=False
        )
        kind = {"qwen": AutoModelForMultimodalLM, "nemotron": AutoModelForRNNT}[name]
        self.model = kind.from_pretrained(
            self.directory,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        ).eval()
        torch.cuda.synchronize()
        self.load_ms = round((time.perf_counter() - started) * 1000, 2)
        self.model_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        self.reserve_bytes = reserve_vram_mib * 1024 * 1024
        self.capacity_reservation = (
            torch.empty(self.reserve_bytes, dtype=torch.uint8, device="cuda") if reserve_vram_mib else None
        )

    def move_to(self, device):
        """Move an idle adapter only; the Recognisers' GPU lease excludes inference.

        Streaming attention/conv caches belong to generate()'s local model_kwargs,
        not the adapter. Worker joins discard those before a model can move.
        Module.to() also moves registered positional/rotary buffers. Processor
        state stays on CPU and the next turn initializes fresh streaming caches.
        """
        torch = self.torch
        target = torch.device(device)
        if self.model.device == target:
            return
        torch.cuda.synchronize()
        self.model.to(target)
        if self.capacity_reservation is not None:
            self.capacity_reservation = self.capacity_reservation.to(target)
        torch.cuda.synchronize()
        if target.type == "cpu":
            torch.cuda.empty_cache()

    @staticmethod
    def validate(audio):
        value = np.asarray(audio, dtype=np.float32)
        if value.ndim != 1 or not 0 < len(value) <= MAX_SAMPLES:
            raise ValueError(f"Expected mono audio, at most {MAX_AUDIO_SECONDS} seconds")
        if not np.isfinite(value).all() or np.max(np.abs(value)) > 1.0001:
            raise ValueError("Expected finite audio in[-1,1]")
        return value

    def release_unused_cache(self):
        """Return unused ASR buffers under pressure; resident weights stay put.

        The separate TTS process cannot reuse PyTorch's cached free blocks.
        Variable-length Qwen prefixes otherwise retain >1GiB of inactive blocks.
        """
        if not getattr(self, "compact_cache", False):
            return False
        torch = self.torch
        free, _ = torch.cuda.mem_get_info()
        unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if free < 1024 * 1024**2 and unused >= 256 * 1024**2:
            torch.cuda.empty_cache()
            self.cache_reclaims += 1
            return True
        return False

    def transcribe(self, audio):
        audio = self.validate(audio)
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            if self.name == "qwen":
                inputs = self.processor.apply_transcription_request(
                    audio=audio, language="English", processor_kwargs={"sampling_rate": RATE}
                )
            else:
                inputs = self.processor(audio, sampling_rate=RATE, return_tensors="pt")
            inputs = inputs.to(self.model.device, self.model.dtype)
            torch.cuda.synchronize()
            prepared = time.perf_counter()
            if self.name == "qwen":
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=token_limit(len(audio)),
                    do_sample=False,
                    **self.name_boost(inputs["input_ids"].shape[1]),
                )
                generated = output[:, inputs["input_ids"].shape[1] :]
                text = self.processor.decode(generated, return_format="transcription_only")[0]
                tokens = int(generated.shape[-1])
            else:
                output = self.model.generate(**inputs, return_dict_in_generate=True)
                text = self.processor.decode(output.sequences[0], skip_special_tokens=True)
                tokens = int(output.sequences.shape[-1])
            torch.cuda.synchronize()
            finished = time.perf_counter()
        peak = torch.cuda.max_memory_allocated()
        return {
            "text": collapse_loops(text.strip()) if self.name == "qwen" else text.strip(),
            "model": self.name,
            "audio_seconds": round(len(audio) / RATE, 3),
            "preprocess_ms": round((prepared - started) * 1000, 2),
            "decode_ms": round((finished - prepared) * 1000, 2),
            "total_ms": round((finished - started) * 1000, 2),
            "generated_tokens": tokens,
            "peak_allocated_mib": round(peak / 1024**2, 1),
            "peak_asr_allocated_mib": round((peak - self.reserve_bytes) / 1024**2, 1),
            "capacity_reservation_mib": self.reserve_bytes // 1024**2,
        }

    def _qwen_inputs(self, audio, extra_ids=()):
        """Transcription prompt for `audio`, optionally followed by forced text ids."""
        torch = self.torch
        inputs = self.processor.apply_transcription_request(
            audio=audio, language="English", processor_kwargs={"sampling_rate": RATE}
        )
        prompt = inputs.input_ids.shape[1]
        if extra_ids:
            extra = torch.tensor([list(extra_ids)], dtype=inputs.input_ids.dtype)
            inputs["input_ids"] = torch.cat((inputs.input_ids, extra), dim=1)
            inputs["attention_mask"] = torch.cat((inputs.attention_mask, torch.ones_like(extra)), dim=1)
            for key in ("token_type_ids", "mm_token_type_ids"):
                if key in inputs:
                    inputs[key] = torch.cat((inputs[key], torch.zeros_like(extra)), dim=1)
        return inputs.to(self.model.device, self.model.dtype), prompt

    def token_confidence(self, audio, text):
        """Teacher-forced probability of each word of `text` given the audio (Qwen).

        One forward pass, no generation. A word's confidence is its least likely
        token. Returns None when unavailable."""
        if self.name != "qwen" or not text.strip():
            return None
        torch = self.torch
        audio = self.validate(audio)
        ids = self.processor.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            return None
        with torch.inference_mode():
            inputs, prompt = self._qwen_inputs(audio, ids)
            logits = self.model(**inputs).logits[0, prompt - 1 : prompt - 1 + len(ids)].float()
            target = torch.tensor(ids, device=logits.device)[:, None]
            probs = torch.softmax(logits, -1).gather(1, target)[:, 0].tolist()
        words, pieces = [], []
        for token, prob in zip(ids, probs):
            piece = self.processor.tokenizer.decode([token])
            pieces.append((piece, prob))
            if not words or piece.startswith(" "):
                words.append([piece.strip(), prob])
            else:
                words[-1][0] += piece
                words[-1][1] = min(words[-1][1], prob)
        words = [(w, p) for w, p in words if any(c.isalnum() for c in w)]
        if not words:
            return None
        return {"min": min(p for _, p in words), "words": words, "each": word_confidence(text, pieces)}

    def alternatives(self, audio, count=3, beams=4):
        """Distinct beam-search hypotheses of the whole audio, best first (Qwen)."""
        torch = self.torch
        audio = self.validate(audio)
        with torch.inference_mode():
            inputs, prompt = self._qwen_inputs(audio)
            output = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                num_beams=beams,
                num_return_sequences=count,
                return_dict_in_generate=True,
                output_scores=True,
            )
            texts = self.processor.decode(output.sequences[:, prompt:], return_format="transcription_only")
            scores = output.sequences_scores.float().tolist()
        self.release_unused_cache()
        return [{"text": t.strip(), "score": round(s, 4)} for t, s in zip(texts, scores) if t.strip()]

    def expect(self, words, active=()):
        """`words`: names to favour while the transcript is written (name_boost).
        `active`: those in use now (the skill on screen, a name said a moment ago),
        favoured more."""
        self.names = clean_names(words)
        self.active = {name.casefold() for name in clean_names(active)}
        tokenizer = getattr(getattr(self, "processor", None), "tokenizer", None)
        self.sequences = name_sequences(tokenizer, self.names) if tokenizer and self.name == "qwen" else []

    def name_boost(self, start):
        """Favour the expected names while the transcript is written (one pass, no
        context sentence, no second hearing). Each step, the tokens that would begin or
        continue a name get that name's boost added to their score: enough to win a
        close call ("eye" or "Ivy"), nothing where the sound is far
        from a name. `start`: where the transcript begins in the input. {} when
        there is nothing to favour."""
        sequences = getattr(self, "sequences", None)
        boost = getattr(self, "boost", 0)
        if not sequences or not boost or self.name != "qwen":
            return {}
        from transformers import LogitsProcessor, LogitsProcessorList

        active = getattr(self, "active", set())
        strong = max(boost, getattr(self, "boost_active", boost))
        strength = lambda name: strong if name.casefold() in active else boost
        longest = max(len(sequence) for sequence, _, _ in sequences)

        class Names(LogitsProcessor):
            def __call__(self, input_ids, scores):
                written = input_ids.shape[1] - start
                for row in range(input_ids.shape[0]):
                    wanted = boosted_tokens(sequences, input_ids[row, -longest:].tolist(), written, strength)
                    for token, bonus in wanted.items():
                        scores[row, token] += bonus
                return scores

        return {"logits_processor": LogitsProcessorList([Names()])}

    def hypotheses(self, audio, text, threshold=None, max_alternatives=2):
        """Confidence of the final transcript, plus alternatives only when unsure."""
        import os

        threshold = (
            float(os.environ.get("ASSISTANT_SERVER_ASR_ALT_THRESHOLD", ASR_ALT_THRESHOLD))
            if threshold is None
            else threshold
        )
        started = time.perf_counter()
        scored = self.token_confidence(audio, text)
        if scored is None:
            return {}
        result = {"asr_confidence": round(scored["min"], 4)}
        if scored.get("each") is not None:
            result["word_confidence"] = scored["each"]
        if scored["min"] < threshold:
            key = hypothesis_key
            seen = {key(text)}
            options = []
            for candidate in self.alternatives(audio):
                if key(candidate["text"]) not in seen:
                    seen.add(key(candidate["text"]))
                    options.append(candidate["text"])
            if options:
                result["alternatives"] = options[:max_alternatives]
                result["asr_uncertain_words"] = [w for w, p in scored["words"] if p < threshold][:4]
        result["asr_hypotheses_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    def transcribe_prefix(self, audio, previous="", update_index=0, cancel=None, known=None):
        """Qwen text-prefill/rollback update; all prior audio is re-encoded.

        Also how likely each word is ("word_confidence", see word_confidence): the words
        written now as generate() scored them, at no extra pass; the words kept from
        `previous` take `known` (that hearing's word_confidence)."""
        if self.name != "qwen":
            return self.transcribe(audio)
        audio = self.validate(audio)
        torch = self.torch
        torch.cuda.synchronize()
        started = time.perf_counter()
        ids = []
        if update_index >= 2:
            ids = self.processor.tokenizer.encode(previous, add_special_tokens=False)[:-5]
            while ids and "\ufffd" in self.processor.tokenizer.decode(ids):
                ids.pop()
        prefix = self.processor.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        with torch.inference_mode():
            inputs = self.processor.apply_transcription_request(
                audio=audio, language="English", processor_kwargs={"sampling_rate": RATE}
            )
            start = inputs.input_ids.shape[1]
            if ids:
                extra = torch.tensor([ids], dtype=inputs.input_ids.dtype)
                inputs["input_ids"] = torch.cat((inputs.input_ids, extra), dim=1)
                inputs["attention_mask"] = torch.cat((inputs.attention_mask, torch.ones_like(extra)), dim=1)
                for key in ("token_type_ids", "mm_token_type_ids"):
                    if key in inputs:
                        inputs[key] = torch.cat((inputs[key], torch.zeros_like(extra)), dim=1)
            inputs = inputs.to(self.model.device, self.model.dtype)
            kwargs = self.name_boost(start)
            from transformers import LogitsProcessorList

            probabilities = TokenProbabilities(torch)
            kwargs["logits_processor"] = LogitsProcessorList(
                [probabilities, *kwargs.get("logits_processor", [])]
            )
            if cancel is not None:
                from transformers import StoppingCriteria, StoppingCriteriaList

                class Cancelled(StoppingCriteria):
                    def __call__(self, input_ids, scores, **kw):
                        return cancel.is_set()

                kwargs["stopping_criteria"] = StoppingCriteriaList([Cancelled()])
            output = self.model.generate(
                **inputs, max_new_tokens=token_limit(len(audio)), do_sample=False, **kwargs
            )
            generated = output[0, inputs.input_ids.shape[1] :].tolist()
            decode = lambda tokens: self.processor.tokenizer.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            suffix = decode(generated)
            pieces = [(decode([t]), p) for t, p in zip(generated, probabilities.of(generated))]
            torch.cuda.synchronize()
        self.release_unused_cache()
        heard = prefix + suffix
        each = word_confidence(heard, pieces, len(prefix), known if previous.startswith(prefix) else None)
        return {
            # Collapsed here, so the next update's prefix (`previous`) has no loop to grow.
            "text": collapse_loops(heard.strip()),
            "word_confidence": None if each is None else [each[i] for i in loop_kept(heard.split())],
            "total_ms": round((time.perf_counter() - started) * 1000, 2),
        }
