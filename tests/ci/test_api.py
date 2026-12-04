"""The Python layer, without a model.

Everything here runs in seconds against the built extension and no GGUF, which is what makes it CI:
the questions are about argument coercion and error messages, and those are exactly the things that
are wrong in a way nobody notices until a wrong number reaches a model.

The half that needs a real model is `tests/gate/`.
"""
import builtins
import os
import sys
import tempfile
import types
import warnings
from unittest import mock

import pytest

import loom


class TestPackage:
    def test_it_imports_and_exports_what_it_says(self):
        assert loom.__all__ == [
            "Model",
            # A voice file loaded for one model (loom.cpp ADR-045): what `model.voice()` returns and
            # `text2speech.infer(voice=...)` accepts.
            "Voice",
            "Tokenizer",
            "Transcription",
            # The live doors (loom.cpp ADR-098/-099/-100): what `text2text.stream()`,
            # `text2speech.stream()` and `speech2text.stream()` return, and what each push hands back.
            "TextStream",
            "SpeechStream",
            "CodesStream",
            "CodecStream",
            "FrameStream",
            "TranscriptStream",
            "TranscriptUpdate",
            # VAD lines (loom.cpp ADR-127): what `speech2text.stream(vad=...)` returns, and its lines.
            "LineStream",
            "Line",
            "Segment",
            # The end-to-end layer. The result types and the eight implemented interfaces are exported
            # because a caller annotates against them; the not-yet-implemented ones are reached as
            # `model.<name>` and are deliberately not names to import.
            "Audio",
            "Classification",
            "TokenClass",
            "AudioClasses",
            "FrameEmbeddings",
            # A masked language model's answers (loom.cpp ADR-151).
            "MaskFill",
            "MaskFills",
            "TokenEmbeddings",
            "Interface",
            "UnsupportedTask",
            "Text2Text",
            "Speech2Text",
            "Text2Speech",
            "Text2Class",
            "Text2Codes",
            "Codes2Speech",
            "Speech2Class",
            "Speech2Embeddings",
            "Text2Embeddings",
            # The G2P frontend: a module rather than a class, because a caller registers into it.
            "phonemizers",
            "LoomError",
            "devices",
            # Reading a file's declared contract WITHOUT loading its weights -- a module function
            # rather than a Model method, necessarily: the whole point is to answer "is this the file
            # I want" before there is a Model.
            "contract_of",
            "download",
            "__version__",
            # Which publishers' keys this machine trusts (loom.cpp ADR-149): loom/_trust.py.
            "trust_key",
            "trusted_keys",
            "untrust_key",
        ]
        assert isinstance(loom.__version__, str)

    def test_loom_error_is_a_runtime_error(self):
        """The engine's own exception type reaches Python as itself, not flattened to RuntimeError --
        a caller distinguishing "this GGUF is wrong" from "this binding is wrong" needs the type."""
        assert issubclass(loom.LoomError, RuntimeError)

    def test_a_missing_file_says_so_before_the_engine_sees_it(self):
        with pytest.raises(FileNotFoundError, match="no such model file"):
            loom.Model.from_file("/definitely/not/here.gguf")


class TestInputCoercion:
    """`_as_value` decides what a driver receives. Every rejection here is a value that WOULD have
    converted silently to a number and produced a plausible, wrong answer."""

    def test_numbers_pass_through(self):
        assert loom._as_value("n_steps", 4) == 4.0
        assert loom._as_value("scale", 0.5) == 0.5

    def test_sequences_become_lists_of_floats(self):
        assert loom._as_value("tokens", [1, 2, 3]) == [1.0, 2.0, 3.0]
        assert loom._as_value("tokens", (1, 2)) == [1.0, 2.0]
        assert loom._as_value("waveform", range(3)) == [0.0, 1.0, 2.0]

    def test_anything_with_a_float_works_without_numpy_being_required(self):
        """The point of coercing elementwise: array.array, numpy arrays and torch tensors all satisfy
        this, and none of them is a dependency of a package whose job is handing arrays to C++."""
        import array
        assert loom._as_value("waveform", array.array("f", [0.5, -0.5])) == [0.5, -0.5]

    def test_a_bool_is_rejected_rather_than_becoming_one_point_zero(self):
        with pytest.raises(TypeError, match="bool"):
            loom._as_value("enable", True)

    def test_a_string_is_rejected_and_says_where_tokenisation_happens(self):
        with pytest.raises(TypeError, match="Tokenisation happens inside the model"):
            loom._as_value("text", "hello")

    def test_a_sequence_of_non_numbers_names_the_input(self):
        with pytest.raises(TypeError, match="tokens"):
            loom._as_value("tokens", [1, "two"])

    def test_a_mapping_or_set_is_rejected_for_having_no_order(self):
        """Both are iterable, so without an explicit check a dict marshals as its KEYS and a set as
        its elements in whatever order it held them -- a bug that shows up as bad output."""
        with pytest.raises(TypeError, match="no order to marshal"):
            loom._as_value("thing", {"a": 1})
        with pytest.raises(TypeError, match="no order to marshal"):
            loom._as_value("thing", {1, 2, 3})

    def test_an_unconvertible_object_names_its_type(self):
        with pytest.raises(TypeError, match="object"):
            loom._as_value("thing", object())


class _EntryNotFound(Exception):
    pass


class _LocalEntryNotFound(_EntryNotFound):
    pass


class _FakeHub(types.ModuleType):
    """Enough `huggingface_hub` to exercise the file-picking rule without a network. A file the repo
    does not have -- the `.sig` `download` also asks for (loom.cpp ADR-148) -- is a not-found error, as
    on the Hub."""

    def __init__(self, files, name="huggingface_hub"):
        super().__init__(name)
        self._files = files
        self.downloaded = None
        self.utils = types.ModuleType(f"{name}.utils")
        self.utils.EntryNotFoundError, self.utils.LocalEntryNotFoundError = _EntryNotFound, _LocalEntryNotFound

    def list_repo_files(self, repo_id, revision=None, token=None):
        return self._files

    def hf_hub_download(self, repo_id, filename, revision=None, cache_dir=None, token=None):
        if filename not in self._files:
            raise _EntryNotFound(f"404 {filename}")
        self.downloaded = filename
        return f"/cache/{repo_id}/{filename}"


class TestHubFileSelection:
    def _with_hub(self, monkeypatch, files):
        fake = _FakeHub(files)
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
        monkeypatch.setitem(sys.modules, "huggingface_hub.utils", fake.utils)
        return fake

    def test_a_single_gguf_needs_no_filename(self, monkeypatch):
        fake = self._with_hub(monkeypatch, ["README.md", "model.gguf"])
        assert str(loom.download("some/repo")).endswith("model.gguf")
        assert fake.downloaded == "model.gguf"

    def test_several_ggufs_raise_and_list_them_rather_than_guessing(self, monkeypatch):
        """Picking one is how somebody ends up reporting numbers for a quantisation they did not
        choose and cannot tell they got."""
        self._with_hub(monkeypatch, ["q8_0.gguf", "f32.gguf"])
        with pytest.raises(ValueError) as raised:
            loom.download("some/repo")
        assert "f32.gguf" in str(raised.value) and "q8_0.gguf" in str(raised.value)

    def test_voice_files_in_a_subdirectory_are_not_models(self, monkeypatch):
        """A repo that ships `voices/*.gguf` (loom.cpp ADR-045) still has ONE model, at its root."""
        fake = self._with_hub(monkeypatch, ["model.gguf", "voices/alba.gguf", "voices/marius.gguf"])
        assert str(loom.download("some/repo")).endswith("model.gguf")
        assert fake.downloaded == "model.gguf"

    def test_no_gguf_at_all_says_so(self, monkeypatch):
        self._with_hub(monkeypatch, ["README.md"])
        with pytest.raises(FileNotFoundError, match="contains no .gguf"):
            loom.download("some/repo")

    def test_an_explicit_filename_skips_the_listing(self, monkeypatch):
        fake = self._with_hub(monkeypatch, ["q8_0.gguf", "f32.gguf"])
        loom.download("some/repo", filename="q8_0.gguf")
        assert fake.downloaded == "q8_0.gguf"

    def test_a_missing_hub_says_how_to_get_it_and_that_local_files_do_not_need_it(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "huggingface_hub", raising=False)
        real_import = builtins.__import__

        def refuse(name, *args, **kwargs):
            if name == "huggingface_hub":
                raise ImportError("no module named huggingface_hub")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", refuse)
        with pytest.raises(ImportError) as raised:
            loom.download("some/repo")
        assert "pip install" in str(raised.value)
        assert "from_file" in str(raised.value)


class _FakeHandle:
    """A stand-in for the pybind11 `Model`, so the Python layer's decisions can be tested without a
    GGUF. Only the methods `loom.Model` actually calls are here."""

    def __init__(self, returns, vocab="gpt2", eos=-1, contract=None, transcribe_warnings=(),
                 chat_roles=(), hparams=None, selection_note=""):
        self._returns = list(returns)      # what successive infer() calls hand back
        # What the engine says when "auto" passed a device over because the weights would not fit.
        self._selection_note = selection_note
        # What the ENGINE reports as ignored -- an argument this file has nothing to select with. The
        # engine returns these instead of printing them (a library has no logger); the Python layer is
        # what turns them into warnings, and that hand-off is what the test below pins.
        self._transcribe_warnings = tuple(transcribe_warnings)
        self._vocab = vocab
        # Empty by default: most GGUFs on disk carry no chat template, and the layer has to handle that
        # rather than assume every text model can hold a conversation.
        self._chat_roles = tuple(chat_roles)
        self.encode_calls = []
        self._eos = eos
        self.calls = []                    # every inputs dict infer() was given
        self.langs = []                    # every `lang` encode() was given
        self.generate_calls = []           # every argument set generate() was given
        self.classify_calls = []           # every argument set classify() was given
        self._contract = dict(contract or {})
        self._hparams = dict(hparams or {})

    # The binding exposes one reader PER GGUF TYPE (`hparam_u32`/`hparam_f32`/`hparam_str`), because
    # GGUF's own types are explicit and a key written as u32 and read as f32 is an error the engine
    # raises. `Model.hparam` picks the reader from its `kind` argument, so a double defining a single
    # `hparam` is never called at all -- which is how this fake first "passed" by raising the absent-key
    # error for a key it had been given.
    def _hparam(self, key):
        if key not in self._hparams:
            raise RuntimeError(f"no such hparam: {key}")
        return self._hparams[key]

    def hparam_u32(self, key): return self._hparam(key)
    def hparam_f32(self, key): return self._hparam(key)
    def hparam_str(self, key): return self._hparam(key)

    def contract(self):
        """What the file declares. Empty-but-present by default, which is a pre-contract GGUF -- the
        shape most models on disk still have, and the one the interface layer has to handle."""
        return dict(self._contract)

    def generate(self, tokens, max_new_tokens, eos_token, extra_inputs,
                 temperature, top_k, top_p, seed):
        """The engine's LM loop, which this double CANNOT stand in for -- and does not try to. It
        records what it was handed and replays a canned answer, so the tests below are about the
        marshalling either side of the call. The loop itself is pinned in loom.cpp
        (tests/ci/test_text_generate.cpp), where it now lives; a Python double asserting on loop
        behaviour would be asserting about a reimplementation of the thing under test.

        The four sampling arguments are positional and unconditional, matching the binding: `None` is
        the value that means "use what the file declared" (P4.24), so there is nothing to omit."""
        self.generate_calls.append(
            {"tokens": list(tokens), "max_new_tokens": max_new_tokens, "eos_token": eos_token,
             "extra_inputs": dict(extra_inputs), "temperature": temperature, "top_k": top_k,
             "top_p": top_p, "seed": seed})
        return self._returns.pop(0) if self._returns else []

    # -- the chat door (P4.23) --------------------------------------------------------------------
    def has_chat_template(self): return bool(self._chat_roles)
    def chat_roles(self): return list(self._chat_roles)

    def apply_chat_template(self, messages, add_generation_prompt):
        """A ChatML-shaped stand-in. Same caveat as `generate`: the real assembly is
        `loom::ChatTemplate` and is pinned in loom.cpp (tests/ci/test_chat_template.cpp); what these
        tests are about is that this package hands it the right conversation and does not render one
        itself."""
        if not self._chat_roles:
            raise RuntimeError("this GGUF carries no chat template")
        for role, _ in messages:
            if role not in self._chat_roles:
                raise RuntimeError(f"no '{role}' role")
        body = "".join(f"<|im_start|>{role}\n{content}<|im_end|>\n" for role, content in messages)
        return body + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def eos_token_ids(self): return [7]

    def has_tokenizer(self): return self._vocab is not None
    def tokenizer_kind(self): return self._vocab or ""
    def tokenizer_size(self): return 100
    def tokenizer_default_lang(self): return "en" if self._vocab == "supertonic" else ""

    def encode(self, text, lang=""):
        self.langs.append(lang)
        self.encode_calls.append(text)
        return [10, 11, 12]

    # The phonemizer a voice carries (loom.cpp ADR-145): none unless a test gives one, as a callable
    # `phonemizer(text, lang) -> (ipa, dropped)`; `lexicon_calls` records what `set_lexicon` was handed.
    phonemizer = None
    lexicon_calls = None
    def has_phonemizer(self): return self.phonemizer is not None
    def phonemize(self, text, lang=""):
        if self.phonemizer is None:
            raise RuntimeError("this file carries no phonemizer")
        return self.phonemizer(text, lang)
    def set_lexicon(self, lang, entries):
        if self.lexicon_calls is None:
            raise RuntimeError("phonemizer: the script defines no 'set_lexicon'")
        self.lexicon_calls.append((lang, list(entries)))
    def decode(self, ids): return "|".join(str(i) for i in ids)
    def kv_i32(self, key, fallback): return self._eos
    def device_name(self): return "CPU"
    def device_description(self): return "a fake device"
    def device_selection_note(self): return self._selection_note
    def call(self, fn_name, inputs):
        self.calls.append(inputs)
        return self._returns.pop(0) if self._returns else 0.0
    # `Model.transcribe` runs the engine's whole long-form loop, which a fake cannot stand in for --
    # it needs a real vocabulary and a real driver. What a double CAN pin is the marshalling either
    # side of it, so this returns the shape the binding returns and nothing more.
    def transcribe(self, waveform, options):
        self.calls.append({"waveform": waveform, **options})
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "hello", "closed": True}],
                "text": "hello", "windows": 1, "timestamped": True,
                "warnings": list(self._transcribe_warnings)}

    # The live door (loom.cpp ADR-098). The engine's TranscriptionStream decodes; the double is a stream
    # handle that records the pieces and answers in the binding's dict shape, so what is pinned is the
    # marshalling and the rate `TranscriptUpdate.seconds` is computed at.
    def can_stream(self):
        return bool(self._contract.get("can_stream"))

    def open_stream(self, inputs=None, language=""):
        if not self.can_stream():
            raise RuntimeError("this model's driver has no live path")
        self.stream_inputs = dict(inputs or {})
        self.stream_language = language
        self.stream_handle = _FakeStream()
        return self.stream_handle

    def open_line_stream(self, vad, options=None, language="", task=""):
        self.line_args = (vad, dict(options or {}), language, task)
        self.line_handle = _FakeLineStream()
        return self.line_handle

    # -- the tokens-out door (loom.cpp ADR-099) ---------------------------------------------------
    # A byte table rather than `decode`'s "|"-joined ids, so a token can end inside a character.
    _TOKEN_BYTES = {1: b"h", 2: b"\xc3", 3: b"\xa9", 4: b"!"}

    def decode_bytes(self, ids): return b"".join(self._TOKEN_BYTES[i] for i in ids)
    def can_stream_tokens(self): return True

    def set_stream_caches(self, mode):
        if mode not in ("auto", "park", "per-stream"):
            raise ValueError(f"stream_caches is 'auto', 'park' or 'per-stream', not '{mode}'")
        self.stream_caches = mode

    # -- the compute-buffer controls (loom.cpp ADR-072) -------------------------------------------
    held = False
    buffer_bytes = 4096

    def hold_compute_buffers(self, hold): self.held = hold
    def release_compute_buffers(self): self.buffer_bytes = 0
    def compute_buffer_bytes(self): return self.buffer_bytes

    def open_token_stream(self, tokens, max_new_tokens, eos_token, extra_inputs, temperature, top_k,
                          top_p, seed):
        self.generate_calls.append(
            {"tokens": list(tokens), "max_new_tokens": max_new_tokens, "eos_token": eos_token,
             "extra_inputs": dict(extra_inputs), "temperature": temperature, "top_k": top_k,
             "top_p": top_p, "seed": seed})
        self.token_stream = _FakeTokenStream(self._returns.pop(0) if self._returns else [])
        return self.token_stream

    # -- the audio-in rows-out door (loom.cpp ADR-106) ----------------------------------------------
    def open_frame_stream(self, inputs=None):
        self.frame_stream_inputs = dict(inputs or {})
        if not self.can_stream():
            raise RuntimeError("this model's driver has no live path")
        c = self._contract
        width = len(c["labels"]) if c["output_kind"] == "class" else c["embedding_dim"]
        self.frame_stream = _FakeFrameStream(c["output_kind"], c["labels"], width, c["frame_rate"],
                                             c["frame_offset"])
        return self.frame_stream

    # -- the audio-out door (loom.cpp ADR-100) -------------------------------------------------------
    def can_stream_speech(self): return bool(self._contract.get("can_stream_speech"))

    def open_codec_stream(self, inputs):
        self.codec_stream = _FakeCodecStream()
        return self.codec_stream

    def open_speech_stream(self, inputs):
        self.calls.append(dict(inputs))
        self.speech_stream = _FakeSpeechStream(self._returns.pop(0) if self._returns else [])
        return self.speech_stream

    # Same reasoning as `transcribe`: the framing-token strip and the label lookup are the ENGINE's
    # (loom/core/text_classify.h), so what a double can pin is the marshalling either side. It records
    # what it was handed and returns one entry per token it was given.
    def classify(self, tokens, strip_special, extra_inputs):
        self.classify_calls.append({"tokens": list(tokens), "strip_special": strip_special,
                                    "extra_inputs": dict(extra_inputs)})
        return [{"token": int(t), "label_id": i % 2, "label": ["O", "B-PER"][i % 2]}
                for i, t in enumerate(tokens)]

    # A masked language model's doors (loom/core/text_fill_mask.h). The engine finds the masks and cuts the
    # answer; the double answers for its declared mask id, 11, with ids counting up from 20.
    def fill_mask(self, tokens, top_k):
        self.fill_calls = getattr(self, "fill_calls", []) + [(list(tokens), top_k)]
        return [(i, [(20 + c, 0.5 / (c + 1)) for c in range(top_k)])
                for i, t in enumerate(tokens) if t == 11]

    def embed_text(self, tokens):
        self.embed_calls = getattr(self, "embed_calls", []) + [list(tokens)]
        return {"n_rows": len(tokens), "dim": 2,
                "values": [x for t in tokens for x in (float(t), -float(t))]}

    # Family 13's doors (loom/core/audio_classify.h). The engine cuts the flat answer into rows; the
    # double hands back what that cut produces -- two frame rows of two labels -- and records the audio.
    def classify_audio(self, waveform):
        self.audio_calls = getattr(self, "audio_calls", []) + [list(waveform)]
        contract = self._contract
        if contract.get("output_granularity") == "clip":
            return {"granularity": "clip", "labels": contract["labels"], "n_rows": 1,
                    "frame_rate": 0.0, "frame_offset": 0.0, "probabilities": [0.1, 0.7, 0.2]}
        return {"granularity": "frame", "labels": contract["labels"], "n_rows": 2,
                "frame_rate": contract["frame_rate"], "frame_offset": contract["frame_offset"],
                "probabilities": [0.9, 0.1, 0.2, 0.8]}

    # The engine cuts by the declared width; the double hands back that cut -- one row of three for a
    # clip embedder, two rows of three for a frame one -- in the dict the binding builds.
    def embed(self, waveform):
        self.audio_calls = getattr(self, "audio_calls", []) + [list(waveform)]
        contract = self._contract
        if contract.get("output_granularity") == "frame":
            return {"granularity": "frame", "n_rows": 2, "dim": 3,
                    "frame_rate": contract["frame_rate"], "frame_offset": contract["frame_offset"],
                    "values": [0.0, 0.25, 0.5, 1.0, 1.25, 1.5]}
        return {"granularity": "clip", "n_rows": 1, "dim": 3, "frame_rate": 0.0, "frame_offset": 0.0,
                "values": [0.5, -0.25, 0.125]}


class _FakeStream:
    """The binding's `Stream`: one id per push, its text the ids so far."""

    def __init__(self):
        self.pieces, self._ids, self._samples, self._finished = [], [], 0, False

    def _update(self, ids):
        self._ids += ids
        text = " ".join(str(i) for i in self._ids)
        return {"tokens": ids, "text": text, "delta": text[len(text) - len(" ".join(map(str, ids))):],
                "revised": False, "samples": self._samples}

    def push(self, samples):
        self.pieces.append(list(samples))
        self._samples += len(samples)
        return self._update([len(self.pieces)])

    def finish(self):
        self._finished = True
        return self._update([])

    def reset(self): self.__init__()
    def text(self): return " ".join(str(i) for i in self._ids)
    def tokens(self): return list(self._ids)
    def finished(self): return self._finished
    def state_bytes(self): return 1024


class _FakeLineStream:
    """The binding's `LineStream`: each push opens a line of its own length or grows the last one; a push
    of an even count closes it. 16 kHz."""

    def __init__(self):
        self._lines, self._finished = [], False

    def push(self, samples):
        n = len(samples)
        if not self._lines or self._lines[-1]["complete"]:
            self._lines.append({"start": 0, "samples": 0, "text": "", "complete": False})
        line = self._lines[-1]
        line["samples"] += n
        line["text"] = f"{line['samples']} samples"
        line["complete"] = n % 2 == 0
        return {"touched": [dict(line, index=len(self._lines) - 1)], "ran": True, "samples": n}

    def finish(self):
        self._finished = True
        return {"touched": [], "ran": False, "samples": 0}

    def reset(self): self.__init__()
    def finished(self): return self._finished
    def text(self): return " ".join(l["text"] for l in self._lines)
    def lines(self): return [dict(l) for l in self._lines]
    def sample_rate(self): return 16000


class _FakeFrameStream:
    """The binding's `FrameStream`: one row per two samples, its values the row's index then 0.5s, so
    the rows' order and first_row are visible; the engine's checks are its own (test_frame_stream)."""

    def __init__(self, kind, labels, width, frame_rate, frame_offset):
        self._layout = {"kind": kind, "labels": list(labels), "width": width, "frame_rate": frame_rate,
                        "frame_offset": frame_offset}
        self.pushes, self._pending, self._rows, self._samples, self._finished = [], 0, 0, 0, False

    def _update(self, n):
        w = self._layout["width"]
        values = [v for r in range(self._rows, self._rows + n) for v in [float(r)] + [0.5] * (w - 1)]
        out = {"values": values, "first_row": self._rows, "n_rows": n, "samples": self._samples}
        self._rows += n
        return out

    def push(self, samples):
        self.pushes.append(list(samples))
        self._samples += len(samples)
        have = self._pending + len(samples)
        self._pending = have % 2
        return self._update(have // 2)

    def finish(self):
        self._finished = True
        return self._update(self._pending)

    def reset(self): self.__init__(**{k: self._layout[k] for k in self._layout})
    def finished(self): return self._finished
    def rows(self): return self._rows
    def layout(self): return dict(self._layout)
    def state_bytes(self): return 128


class _FakeSpeechStream:
    """The binding's `SpeechStream`: hands back canned pieces of samples, one per `next`."""

    def __init__(self, pieces):
        self._pieces, self._done, self._samples = [list(p) for p in pieces], 0, 0

    def next(self):
        if self.finished():
            return []
        piece = self._pieces[self._done]
        self._done += 1
        self._samples += len(piece)
        return piece

    def reset(self): self._done, self._samples = 0, 0
    def finished(self): return self._done == len(self._pieces)
    def pieces_done(self): return self._done
    def pieces_total(self): return len(self._pieces)
    def samples(self): return self._samples
    def state_bytes(self): return 512


class _FakeCodecStream:
    """The binding's `CodecStream`: records each push, and decodes an id to one sample of its value."""

    def __init__(self):
        self.pushes, self._finished, self._samples = [], False, 0

    def push(self, codes):
        self.pushes.append(list(codes))
        self._samples += len(codes)
        return [float(c) for c in codes]

    def finish(self):
        self._finished = True
        return []

    def reset(self): self.__init__()
    def finished(self): return self._finished
    def samples(self): return self._samples
    def state_bytes(self): return 256


class _FakeTokenStream:
    """The binding's `TokenStream`: hands back a canned id list, `max_tokens` at a time."""

    def __init__(self, ids):
        self._all, self._ids, self.pulls = list(ids), [], []

    def next(self, max_tokens):
        self.pulls.append(max_tokens)
        out = self._all[len(self._ids):len(self._ids) + max_tokens]
        self._ids += out
        return out

    def reset(self): self._ids, self.pulls = [], []
    def tokens(self): return list(self._ids)
    def finished(self): return len(self._ids) == len(self._all)
    def stopped_on_eos(self): return True
    def state_bytes(self): return 2048


class TestTextStream:
    """`model.text2text.stream()`: the Python side of the engine's tokens-out door."""

    def _model(self, ids):
        return _model(_FakeHandle([ids], contract=dict(task="text-generation", input_kind="text",
                                                        output_kind="token_ids", interface="text2text",
                                                        declared=True)))

    def test_pieces_never_end_inside_a_character(self):
        model = self._model([1, 2, 3, 4])
        stream = model.text2text.stream("hi", max_new_tokens=9, seed=3)
        # Token 2 is the first byte of "é": nothing is yielded for it, and the next piece completes it.
        assert list(stream) == ["h", "é", "!"]
        assert stream.text == "hé!" and stream.tokens == [1, 2, 3, 4] and stream.finished
        call = model._handle.generate_calls[-1]
        assert call["tokens"] == [10, 11, 12] and call["max_new_tokens"] == 9
        assert call["eos_token"] == -2 and call["seed"] == 3 and call["temperature"] is None

    def test_per_pull_and_ids(self):
        model = self._model([1, 4, 1])
        stream = model.generate_stream([5, 6], per_pull=2)
        assert list(stream) == ["h!", "h"]
        assert model._handle.token_stream.pulls == [2, 2]
        assert model._handle.generate_calls[-1]["tokens"] == [5, 6]
        with pytest.raises(ValueError):
            model.generate_stream("x", per_pull=0)

    def test_reset_starts_the_text_again(self):
        stream = self._model([1, 4]).generate_stream("x")
        assert "".join(stream) == "h!"
        stream.reset()
        assert stream.text == "" and stream.tokens == []

    def test_stream_caches_is_checked_and_kept(self):
        model = self._model([])
        assert model.stream_caches == "auto"
        model.stream_caches = "per-stream"
        assert model.stream_caches == "per-stream" and model._handle.stream_caches == "per-stream"
        with pytest.raises(ValueError):
            model.stream_caches = "both"

    def test_compute_buffer_controls_reach_the_engine(self):
        model = self._model([])
        assert model.hold_compute_buffers is False and model.compute_buffer_bytes == 4096
        model.hold_compute_buffers = True
        assert model.hold_compute_buffers is True and model._handle.held is True
        with pytest.raises(TypeError):
            model.hold_compute_buffers = 1   # a truthy int would read as a decision nobody made
        model.release_compute_buffers()
        assert model.compute_buffer_bytes == 0

    def test_an_lm_with_stream_functions_is_not_a_transcript_stream(self):
        handle = _FakeHandle([], contract=dict(task="text-generation", input_kind="text",
                                               output_kind="token_ids", interface="text2text",
                                               declared=True, can_stream=True))
        model = _model(handle)
        assert not model.can_stream and model.can_stream_tokens
        with pytest.raises(loom.UnsupportedTask):
            model.stream()

    def test_a_speech_model_is_refused_by_the_text_door(self):
        handle = _FakeHandle([], contract=_ASR_CONTRACT)
        with pytest.raises(loom.UnsupportedTask):
            _model(handle).text2text.stream("x")


class TestTranscriptStream:
    """`model.speech2text.stream()`: the Python side of the engine's live door."""

    def test_pieces_go_through_as_floats_and_updates_come_back_typed(self):
        handle = _FakeHandle([], contract=dict(_ASR_CONTRACT, can_stream=True, sample_rate=24000))
        stream = _model(handle).speech2text.stream()
        first = stream.push([0, 1, 2])
        assert handle.stream_handle.pieces == [[0.0, 1.0, 2.0]]
        assert all(isinstance(x, float) for x in handle.stream_handle.pieces[0])
        assert isinstance(first, loom.TranscriptUpdate)
        assert first.tokens == [1] and first.text == "1" and first.delta == "1" and not first.revised
        second = stream.push([0.0] * 24000)
        # Seconds at the MODEL's declared rate, not an assumed 16 kHz.
        assert second.seconds == pytest.approx(24003 / 24000)
        assert second.text == "1 2" and second.delta == "2"
        assert stream.finish().delta == ""
        assert stream.finished and stream.text == "1 2" and stream.tokens == [1, 2]
        assert stream.state_bytes == 1024

    def test_stream_options_reach_the_driver(self):
        """A re-decoding file's cadence (loom.cpp ADR-106) is a `stream_open` input, passed as given."""
        handle = _FakeHandle([], contract=dict(_ASR_CONTRACT, can_stream=True))
        _model(handle).speech2text.stream(update_seconds=1.0)
        assert handle.stream_inputs == {"update_seconds": 1.0}
        _model(handle).speech2text.stream()
        assert handle.stream_inputs == {} and handle.stream_language == ""

    def test_a_stream_language_is_a_name_the_engine_resolves(self):
        """`language` goes to the binding as the NAME (the engine's `language_input`, loom.cpp ADR-109
        turns it into the driver's id), never through `_as_value`, which refuses strings."""
        handle = _FakeHandle([], contract=dict(_ASR_CONTRACT, can_stream=True))
        _model(handle).speech2text.stream(language="de-DE")
        assert handle.stream_language == "de-DE" and handle.stream_inputs == {}

    def test_a_file_without_a_live_path_says_so(self):
        model = _model(_FakeHandle([], contract=_ASR_CONTRACT))
        assert not model.can_stream
        with pytest.raises(RuntimeError, match="no live path"):
            model.speech2text.stream()

    def test_a_model_that_is_not_speech2text_is_refused_by_the_door(self):
        handle = _FakeHandle([], contract=dict(task="text-generation", input_kind="text",
                                               output_kind="token_ids", interface="text2text",
                                               declared=True))
        with pytest.raises(loom.UnsupportedTask, match="text2text"):
            _model(handle).speech2text.stream()


class TestLineStream:
    """`model.speech2text.stream(vad=...)`: any recogniser in VAD lines (loom.cpp ADR-127)."""

    def test_a_vad_turns_the_stream_into_lines(self):
        handle = _FakeHandle([], contract=_ASR_CONTRACT)  # no live path of its own: lines need none
        vad = _model(_FakeHandle([]))
        stream = _model(handle).speech2text.stream(vad=vad, language="en", update_seconds=1, threshold=0.4)
        assert isinstance(stream, loom.LineStream)
        assert handle.line_args == (vad._handle, {"update_seconds": 1.0, "threshold": 0.4}, "en", "")
        first = stream.push([0.0] * 8001)
        assert [type(l) for l in first] == [loom.Line]
        assert first[0].index == 0 and first[0].seconds == pytest.approx(8001 / 16000) and not first[0].complete
        second = stream.push([0.0] * 7998)
        assert second[0].index == 0 and second[0].complete and second[0].seconds == pytest.approx(15999 / 16000)
        assert stream.finish() == [] and stream.finished
        assert [l.text for l in stream.lines] == ["15999 samples"] and stream.text == "15999 samples"


class TestTranscribeWarnings:
    """An argument the engine ignored becomes a Python warning, not an exception and not silence.

    `language="en"` on a monolingual checkpoint used to RAISE, which sent callers looking for a defect
    in a pipeline that had none -- the argument named exactly what the model was always going to do.
    It is ignored now, and the engine says so. Refusing was wrong; staying quiet would be worse, since
    the caller clearly believed the argument did something.

    A request the model cannot SERVE -- a language a multilingual file lacks, `translate` on a file
    with no task tokens -- still raises, from the engine, and there is nothing for this layer to do.
    """

    def test_an_ignored_argument_is_raised_as_a_runtime_warning(self):
        handle = _FakeHandle([], transcribe_warnings=["language=\"en\" selects nothing here"])
        with pytest.warns(RuntimeWarning, match="selects nothing"):
            result = _model(handle).transcribe([0.0, 1.0], language="en")
        assert result.text == "hello", "the call still returns its transcript"

    def test_no_warning_when_the_engine_reports_none(self):
        handle = _FakeHandle([])
        with warnings.catch_warnings():
            warnings.simplefilter("error")      # any warning at all fails here
            _model(handle).transcribe([0.0, 1.0], language="en")


class TestTargetLanguage:
    """`target_language` (ADR-061) is a NAME passed through to the engine, and only when given -- the
    engine resolves it against the file's own target table, and omission is how the driver is told to
    apply its default (English, for Canary)."""

    def test_it_reaches_the_engine_by_name(self):
        handle = _FakeHandle([])
        _model(handle).transcribe([0.0], language="de", target_language="en")
        assert handle.calls[-1]["target_language"] == "en"
        assert handle.calls[-1]["language"] == "de"

    def test_omitted_means_absent_not_defaulted(self):
        handle = _FakeHandle([])
        _model(handle).transcribe([0.0])
        assert "target_language" not in handle.calls[-1]

    def test_the_speech2text_door_carries_it(self):
        handle = _FakeHandle([], contract={"task": "automatic-speech-recognition",
                                           "input_kind": "audio", "output_kind": "token_ids",
                                           "interface": "speech2text", "declared": True})
        _model(handle).speech2text.infer([0.0], target_language="fr")
        assert handle.calls[-1]["target_language"] == "fr"


def tmp_lexicon(text="time\ttˈaɪm\nfriend\tfɹˈɛnd\n"):
    """A `word<TAB>ipa` TSV on disk. A real file, because `set_lexicon` reads it: it is loaded at
    registration so that a source yielding no entries is reported at the line that named it."""
    fd, path = tempfile.mkstemp(suffix=".tsv")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def _model(handle):
    from pathlib import Path
    return loom.Model(handle, Path("fake.gguf"))


class TestTokenizer:
    def test_a_model_without_a_vocabulary_reports_none_rather_than_a_broken_object(self):
        """The phoneme-input TTS families embed no vocabulary -- they take ids from outside the
        engine -- so None is the honest answer, not an object whose every method raises."""
        assert _model(_FakeHandle([], vocab=None)).tokenizer is None

    def test_a_model_with_one_exposes_its_kind_and_size(self):
        tok = _model(_FakeHandle([])).tokenizer
        assert tok.kind == "gpt2" and tok.size == 100
        assert "gpt2" in repr(tok)

    def test_tokenize_and_detokenize_round_trip_through_the_model(self):
        model = _model(_FakeHandle([]))
        assert model.tokenize("hello") == [10, 11, 12]
        # floats, because floats are what infer() returns
        assert model.detokenize([1.0, 2.0]) == "1|2"

    def test_an_omitted_lang_reaches_the_engine_as_empty_not_as_a_guess(self):
        """The engine substitutes the file's own declared default for an empty lang. This layer must
        not invent one on its way there -- a hardcoded "en" here would silently override an export
        that declared something else."""
        handle = _FakeHandle([])
        _model(handle).tokenize("hello")
        assert handle.langs == [""]

    def test_a_named_lang_is_passed_through(self):
        handle = _FakeHandle([], vocab="supertonic")
        _model(handle).tokenize("hello", lang="ko")
        assert handle.langs == ["ko"]

    def test_a_language_tagged_vocabulary_says_which_language_it_defaults_to(self):
        tok = _model(_FakeHandle([], vocab="supertonic")).tokenizer
        assert tok.default_lang == "en"
        assert "lang='en'" in repr(tok)

    def test_a_vocabulary_with_no_language_concept_says_so_rather_than_inventing_one(self):
        tok = _model(_FakeHandle([])).tokenizer
        assert tok.default_lang == ""
        assert "lang=" not in repr(tok), "an empty default must not print as lang=''"


class TestGenerateMarshalsAroundTheEngineLoop:
    """The loop that tells a sequence-returning driver from a single-token one is the ENGINE's now
    (`loom::text::generate`), and its behaviour is pinned in loom.cpp rather than here. It was a Python
    loop, correct, and still a second copy: loom_cli's differed in three ways at once -- no eos stop,
    the first element of a list return rather than the last, and a silent id clamp -- with nothing but
    coincidence keeping them in step.

    What stays this layer's job, and is what these check: encode/decode either side, and handing the
    engine a request that says what the caller meant."""

    def test_generate_encodes_and_decodes_around_the_call(self):
        handle = _FakeHandle([[7, 8]])
        assert _model(handle).generate("anything") == "7|8"
        assert handle.generate_calls[0]["tokens"] == [10, 11, 12], "the encoded prompt, not the string"

    def test_no_eos_named_asks_the_file_rather_than_disabling_the_stop(self):
        """-2 is 'ask the file', -1 is 'do not stop early'. One sentinel could not carry both, and
        collapsing them would turn 'I did not specify' into 'run to the ceiling' -- which is how the
        CLI's copy of this loop behaved, for exactly that reason."""
        handle = _FakeHandle([[1]])
        _model(handle).generate_ids([1], max_new_tokens=5)
        assert handle.generate_calls[0]["eos_token"] == -2

    def test_an_explicit_eos_is_passed_as_given_including_the_disabling_one(self):
        handle = _FakeHandle([[1], [1]])
        model = _model(handle)
        model.generate_ids([1], eos_token=99)
        model.generate_ids([1], eos_token=-1)
        assert [c["eos_token"] for c in handle.generate_calls] == [99, -1]

    def test_extra_driver_inputs_are_forwarded(self):
        """A model whose `infer` takes more than tokens -- a style vector, a speaker id -- is driven
        through the same loop, so the extras have to survive the trip."""
        handle = _FakeHandle([[1]])
        _model(handle).generate_ids([1], style=[0.5, 0.25], speaker=3)
        extras = handle.generate_calls[0]["extra_inputs"]
        assert extras == {"style": [0.5, 0.25], "speaker": 3.0}




class TestSamplingKnobsAreUnsetUntilNamed:
    """P4.24. The knobs reach the DRIVER, and the value that means "use what the checkpoint declared"
    is `None` -- not a number this layer picked.

    That distinction is the whole design: a Python-side default of, say, `temperature=1.0` would
    silently overrule every file for every caller who named nothing, and every byte-identity baseline
    with it. What the engine does with the knobs is pinned in loom.cpp (tests/ci/test_sample_row.cpp)."""

    def test_naming_nothing_passes_nothing(self):
        handle = _FakeHandle([[1]])
        _model(handle).generate_ids([1])
        call = handle.generate_calls[0]
        assert (call["temperature"], call["top_k"], call["top_p"], call["seed"]) == (None,) * 4

    def test_named_knobs_arrive_typed(self):
        handle = _FakeHandle([[1]])
        _model(handle).generate_ids([1], temperature=0.7, top_k=40, top_p=0.9, seed=11)
        call = handle.generate_calls[0]
        assert call["temperature"] == 0.7 and isinstance(call["temperature"], float)
        assert call["top_k"] == 40 and isinstance(call["top_k"], int)
        assert call["top_p"] == 0.9
        assert call["seed"] == 11

    def test_a_knob_is_not_a_driver_input(self):
        """`temperature` is a named argument, so it must not also land in the driver's extras -- the
        driver reads it from its own `inputs.temperature`, which the engine fills in."""
        handle = _FakeHandle([[1]])
        _model(handle).generate_ids([1], temperature=0.7, style=[0.5])
        assert handle.generate_calls[0]["extra_inputs"] == {"style": [0.5]}


class TestChatIsGenerateWithTheTemplateApplied:
    """P4.23. This layer's job is to hand the ENGINE a conversation and the engine's own assembly back
    to `generate`; the template itself is data in the GGUF and the assembly is `loom::ChatTemplate`
    (pinned in loom.cpp, tests/ci/test_chat_template.cpp). Nothing here renders Jinja or carries a
    per-model string, which is the point of the split."""

    def test_a_bare_string_is_the_user_turn(self):
        handle = _FakeHandle([[7, 8]], chat_roles=("user", "assistant"))
        assert _model(handle).chat("hi") == "7|8"
        # The prompt reached `generate` templated, not raw: the fake encodes to a fixed id list, so
        # what is asserted is that the model asked the handle to template it at all.
        assert handle.encode_calls[-1].startswith("<|im_start|>user\n")
        assert handle.encode_calls[-1].endswith("<|im_start|>assistant\n")

    def test_a_conversation_may_be_pairs_or_dicts(self):
        """Both, because a caller moving code across from `transformers` should not have to rewrite
        the data."""
        pairs = _FakeHandle([[1]], chat_roles=("user", "assistant"))
        dicts = _FakeHandle([[1]], chat_roles=("user", "assistant"))
        _model(pairs).chat([("user", "a"), ("assistant", "b"), ("user", "c")])
        _model(dicts).chat([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                            {"role": "user", "content": "c"}])
        assert pairs.encode_calls[-1] == dicts.encode_calls[-1]

    def test_a_model_with_no_template_says_so(self):
        handle = _FakeHandle([[1]])
        assert _model(handle).chat_roles == []
        with pytest.raises(RuntimeError, match="no chat template"):
            _model(handle).chat("hi")

    def test_a_role_the_checkpoint_does_not_declare_is_an_error(self):
        """Gemma 3 is the live case: its template folds a system message into the first user turn
        rather than emitting a block for it, so it declares two roles and a system message must be
        refused rather than dropped."""
        handle = _FakeHandle([[1]], chat_roles=("user", "assistant"))
        assert _model(handle).chat_roles == ["user", "assistant"]
        with pytest.raises(RuntimeError, match="'system'"):
            _model(handle).chat([("system", "be terse"), ("user", "hi")])

    def test_text2text_chat_is_the_same_call(self):
        via_model = _FakeHandle([[7, 8]], chat_roles=("user", "assistant"),
                                contract=dict(task="text-generation", input_kind="text",
                                              output_kind="text", interface="text2text"))
        via_interface = _FakeHandle([[7, 8]], chat_roles=("user", "assistant"),
                                    contract=dict(task="text-generation", input_kind="text",
                                                  output_kind="text", interface="text2text"))
        assert _model(via_model).chat("hi") == _model(via_interface).text2text.chat("hi") == "7|8"

class TestDeviceIsPassedThroughAndReadBack:
    """Where a model runs, at the Python layer. What device spec resolves to WHICH device is the
    engine's decision and is pinned there (loom.cpp tests/ci/test_device_selection.cpp); what is
    decided here is only that a caller's choice reaches it and that the answer comes back -- which is
    the half that would break silently, since a dropped `device=` argument still loads the model.
    """

    def test_the_spec_reaches_the_extension_and_defaults_to_deciding_for_itself(self, monkeypatch, tmp_path):
        gguf = tmp_path / "m.gguf"
        gguf.write_bytes(b"")
        seen = []
        monkeypatch.setattr(loom._loom, "Model",
                            lambda path, device, *_: seen.append((path, device)) or _FakeHandle([]))
        loom.Model.from_file(gguf)
        loom.Model.from_file(gguf, device="cpu")
        # An empty default rather than "cpu": a wheel built with a GPU backend should use it without
        # every caller having to ask, and one built without has only a CPU for "" to resolve to.
        assert [d for _, d in seen] == ["", "cpu"]

    def test_from_pretrained_forwards_it_too(self, monkeypatch, tmp_path):
        gguf = tmp_path / "m.gguf"
        gguf.write_bytes(b"")
        monkeypatch.setattr(loom, "download", lambda *a, **k: gguf)
        monkeypatch.setattr(loom, "_require_hub", lambda: None)
        monkeypatch.setattr(loom, "resolve_filename", lambda hub, repo, filename, *a: filename or "m.gguf")
        seen = []
        monkeypatch.setattr(loom._loom, "Model",
                            lambda path, device, *_: seen.append(device) or _FakeHandle([]))
        loom.Model.from_pretrained("org/repo", device="Vulkan0")
        assert seen == ["Vulkan0"]

    def test_a_device_passed_over_for_memory_is_a_warning(self, monkeypatch, tmp_path):
        # The engine decides and explains (Device::selection_note); the layer's half is that the
        # explanation reaches the caller, who asked for the best device and got a slower one.
        gguf = tmp_path / "m.gguf"
        gguf.write_bytes(b"")
        note = "'auto' chose CPU: Vulkan0 (a GPU) has 2.95 GB free and the weights need 4.31 GB"
        monkeypatch.setattr(loom._loom, "Model", lambda path, device, *_: _FakeHandle([], selection_note=note))
        with pytest.warns(RuntimeWarning, match="Vulkan0 .* has 2.95 GB free"):
            loom.Model.from_file(gguf)
        monkeypatch.setattr(loom._loom, "Model", lambda path, device, *_: _FakeHandle([]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loom.Model.from_file(gguf)

    def test_the_resolved_device_is_readable(self):
        handle = _FakeHandle([])
        model = _model(handle)
        assert model.device == "CPU"
        assert model.device_description == "a fake device"


# The declared contract a Whisper-like export writes, as the interface layer sees it.
_ASR_CONTRACT = {
    "declared": True, "task": "automatic-speech-recognition", "input_kind": "audio",
    "output_kind": "token_ids", "interface": "speech2text", "sample_rate": 16000,
    "clip_samples": 480000, "max_input_tokens": 0, "text_frontend": "vocab",
    "phoneme_alphabet": "", "phonemizer_ruleset": "", "languages": ["en"], "entry_points": ["infer"],
    "default_steps": 0, "voices": [], "labels": [],
}
_TTS_PHONEME_CONTRACT = dict(_ASR_CONTRACT, task="text-to-speech", input_kind="phoneme_ids",
                             output_kind="audio", interface="text2speech", text_frontend="",
                             phoneme_alphabet="ipa", sample_rate=22050, clip_samples=0,
                             default_steps=10)
_TTS_TEXT_CONTRACT = dict(_TTS_PHONEME_CONTRACT, input_kind="text", text_frontend="vocab")
_TOKEN_CLASS_CONTRACT = dict(_ASR_CONTRACT, task="token-classification", input_kind="text",
                             output_kind="class", interface="text2class", sample_rate=0,
                             clip_samples=0, labels=["O", "B-PER"])
_MASKED_LM_CONTRACT = dict(_TOKEN_CLASS_CONTRACT, task="fill-mask", labels=[], output_granularity="mask",
                           embedding_dim=2, entry_points=["infer", "embed"],
                           interfaces=["text2class", "text2embeddings"])
_CODEC_CONTRACT = dict(_ASR_CONTRACT, task="audio-codec", input_kind="audio_codes",
                       output_kind="audio", interface="codes2speech", sample_rate=44100,
                       clip_samples=0, text_frontend="")
_VAD_CONTRACT = dict(_ASR_CONTRACT, task="audio-classification", input_kind="audio",
                     output_kind="class", interface="speech2class", text_frontend="", languages=[],
                     clip_samples=0, labels=["non_speech", "speech"], output_granularity="frame",
                     frame_rate=50.0, frame_offset=0.01)
_LID_CONTRACT = dict(_VAD_CONTRACT, labels=["en", "de", "fr"], output_granularity="clip",
                     frame_rate=0.0, frame_offset=0.0)
_EMBEDDER_CONTRACT = dict(_VAD_CONTRACT, task="audio-embedding", output_kind="embeddings",
                          interface="speech2embeddings", labels=[], output_granularity="clip",
                          frame_rate=0.0, frame_offset=0.0)
_FRAME_EMBEDDER_CONTRACT = dict(_EMBEDDER_CONTRACT, output_granularity="frame", frame_rate=50.0,
                                frame_offset=0.0, embedding_dim=3)
_CODES_LM_CONTRACT = dict(_ASR_CONTRACT, task="text-to-codes", input_kind="text",
                          output_kind="audio_codes", interface="text2codes", sample_rate=0,
                          clip_samples=0, text_frontend="vocab")


class TestInterfacesAreTheModalityPair:
    """Which door a model answers to is read off its declared contract, never off its architecture.

    That is the whole reason this layer can exist inside a package whose standing rule is that it holds
    no per-architecture code: `Text2Speech` is not a category invented here, it is the I/O contract, and
    the file states it."""

    def test_the_declared_pair_selects_the_interface(self):
        model = _model(_FakeHandle([], contract=_ASR_CONTRACT))
        assert model.task == "automatic-speech-recognition"
        assert model.capabilities == ("speech2text",)
        assert model.speech2text.supported
        assert not model.text2speech.supported

    def test_every_interface_is_present_even_when_it_raises(self):
        """A missing method answers 'no such thing'; a present one that raises answers 'not this
        model, and here is what it is'. The second is what a caller probing capabilities needs."""
        model = _model(_FakeHandle([], contract=_ASR_CONTRACT))
        assert hasattr(model, "text2image") and hasattr(model, "image2segmentationmask")
        with pytest.raises(loom.UnsupportedTask) as excinfo:
            model.text2speech.infer("hello")
        assert "speech2text" in str(excinfo.value), "the error must name what the model actually is"

    def test_an_undeclared_file_offers_no_door_and_says_why(self):
        """Every GGUF exported before the contract existed lands here. Guessing from its architecture
        is exactly the per-architecture code this layer refuses to contain, so it offers nothing --
        and `infer` is untouched, which is what such a file does support."""
        model = _model(_FakeHandle([], contract={}))
        assert model.task == "" and model.capabilities == ()
        with pytest.raises(loom.UnsupportedTask) as excinfo:
            model.text2text.infer("hello")
        assert "declares no task" in str(excinfo.value)
        assert "model.infer" in str(excinfo.value), "it must point at the door that does work"

    def test_a_declared_classifier_answers_text2class(self):
        """The first non-audio pair any family declares, and the reason `Text2Class` stopped being a
        planned interface: nothing here learned an architecture, the file simply said `class`."""
        model = _model(_FakeHandle([], contract=_TOKEN_CLASS_CONTRACT))
        assert model.task == "token-classification"
        assert model.capabilities == ("text2class",)
        assert not model.text2text.supported

    def test_text2class_encodes_and_labels(self):
        handle = _FakeHandle([], contract=_TOKEN_CLASS_CONTRACT)
        result = _model(handle).text2class.infer("hello there")
        # Encoded through the model's own vocabulary -- the fake returns [10, 11, 12] for any text.
        assert handle.encode_calls == ["hello there"]
        assert handle.classify_calls[0]["tokens"] == [10, 11, 12]
        assert [t.label for t in result] == ["O", "B-PER", "O"]
        # The label SET travels with the labels, because a caller checking which classes existed
        # cannot recover it from the ones that happened to be chosen.
        assert result.labels == ["O", "B-PER"]
        # And the pieces, which are not recoverable afterwards: a WordPiece encode splits words, so
        # joining them back into words is a rule this layer has no basis to make for the caller.
        assert [t.piece for t in result] == ["10", "11", "12"]

    def test_ids_may_be_passed_instead_of_text(self):
        handle = _FakeHandle([], contract=_TOKEN_CLASS_CONTRACT)
        _model(handle).text2class.infer(tokens=[5, 6])
        assert handle.encode_calls == [], "ids must not be re-encoded"
        assert handle.classify_calls[0]["tokens"] == [5, 6]

    def test_text_and_tokens_are_two_depths_of_one_input_not_two_arguments(self):
        model = _model(_FakeHandle([], contract=_TOKEN_CLASS_CONTRACT))
        with pytest.raises(TypeError):
            model.text2class.infer("hello", tokens=[1])
        with pytest.raises(TypeError):
            model.text2class.infer()

    def test_strip_special_reaches_the_engine_as_the_engines_decision(self):
        """The knob is a switch on a decision the ENGINE makes, so what this layer owes is to pass it
        through -- and to default it the same way the engine's own default reads."""
        handle = _FakeHandle([], contract=_TOKEN_CLASS_CONTRACT)
        model = _model(handle)
        model.text2class.infer(tokens=[1])
        model.text2class.infer(tokens=[1], strip_special=False)
        assert [c["strip_special"] for c in handle.classify_calls] == [True, False]

    def test_a_classifier_with_no_vocabulary_says_so_rather_than_guessing(self):
        handle = _FakeHandle([], vocab=None, contract=_TOKEN_CLASS_CONTRACT)
        with pytest.raises(loom.UnsupportedTask, match="embeds no vocabulary"):
            _model(handle).text2class.infer("hello")

    def test_a_masked_lm_answers_two_interfaces(self):
        """One file, two doors (loom.cpp ADR-151): the pair it declares and its `embed` entry point."""
        model = _model(_FakeHandle([], contract=_MASKED_LM_CONTRACT))
        assert model.capabilities == ("text2class", "text2embeddings")
        # A file from before the key has the one its pair names, and no other.
        assert _model(_FakeHandle([], contract=_TOKEN_CLASS_CONTRACT)).capabilities == ("text2class",)
        with pytest.raises(loom.UnsupportedTask):
            _model(_FakeHandle([], contract=_TOKEN_CLASS_CONTRACT)).text2embeddings.infer("hello")

    def test_a_masked_lm_fills_each_mask(self):
        handle = _FakeHandle([], contract=_MASKED_LM_CONTRACT)
        result = _model(handle).text2class.infer("hello there", top_k=2)
        assert handle.encode_calls == ["hello there"]
        assert handle.fill_calls == [([10, 11, 12], 2)]
        assert handle.classify_calls == [], "a masked LM is not a token classifier"
        assert isinstance(result, loom.MaskFills) and len(result) == 1
        assert result[0].position == 1
        assert result[0].candidates == [("20", 0.5, 20), ("21", 0.25, 21)]
        assert result[0].best == "20"

    def test_a_filled_sentence_has_its_masks_replaced_and_no_framing(self):
        # The double answers every `kv_i32` with its eos, so 2 frames both ends here as [CLS]/[SEP] do.
        handle = _FakeHandle([], eos=2, contract=_MASKED_LM_CONTRACT)
        model = _model(handle)
        seen = []
        model.detokenize = lambda ids: seen.append(list(ids)) or "x"
        model.text2class.infer(tokens=[2, 10, 11, 2, 11, 2], top_k=1)
        # The candidates' pieces, then the sentence: the framing 2s are gone from the ends only.
        assert seen[-1] == [10, 20, 2, 20]

    def test_top_k_belongs_to_a_masked_lm_and_is_a_count(self):
        masked = _model(_FakeHandle([], contract=_MASKED_LM_CONTRACT))
        for bad in (0, -1, 1.5, True):
            with pytest.raises(ValueError):
                masked.text2class.infer("hello", top_k=bad)
        masked.text2class.infer("hello")
        assert masked._handle.fill_calls[-1][1] == 5
        with pytest.raises(TypeError, match="labels every token"):
            _model(_FakeHandle([], contract=_TOKEN_CLASS_CONTRACT)).text2class.infer("hello", top_k=3)

    def test_text_embeddings_are_one_row_per_token_and_pool_to_their_mean(self):
        handle = _FakeHandle([], contract=_MASKED_LM_CONTRACT)
        model = _model(handle)
        result = model.text2embeddings.infer("hello there")
        assert handle.embed_calls == [[10, 11, 12]]
        assert isinstance(result, loom.TokenEmbeddings)
        assert result.rows == [[10.0, -10.0], [11.0, -11.0], [12.0, -12.0]]
        assert (len(result), result.dim, result.tokens) == (3, 2, [10, 11, 12])
        assert result.mean() == [11.0, -11.0]
        model.text2embeddings.infer(tokens=[4])
        assert handle.embed_calls[-1] == [4]
        with pytest.raises(TypeError):
            model.text2embeddings.infer("hello", tokens=[1])

    def test_a_frame_classifier_answers_speech2class_with_rows_and_times(self):
        """Family 13 (ADR-062): the answer is the model's distribution per frame, with the time each
        frame starts at -- the engine's cut, turned into lists here and nothing more."""
        handle = _FakeHandle([], contract=_VAD_CONTRACT)
        model = _model(handle)
        assert model.capabilities == ("speech2class",)
        result = model.speech2class.infer([0.0, 0.5, -0.5])
        assert handle.audio_calls == [[0.0, 0.5, -0.5]]
        assert result.granularity == "frame" and len(result) == 2
        assert result.probabilities == [[0.9, 0.1], [0.2, 0.8]]
        assert result.best == ["non_speech", "speech"]
        assert result.times == [0.01, 0.01 + 1 / 50.0]
        assert result.probability("speech") == [0.1, 0.8]

    def test_a_clip_classifier_answers_one_row_read_top_k(self):
        result = _model(_FakeHandle([], contract=_LID_CONTRACT)).speech2class.infer([0.0])
        assert result.granularity == "clip" and len(result) == 1
        assert result.top(2) == [("de", 0.7), ("fr", 0.2)]
        assert result.times == [0.0]

    def test_an_embedder_answers_speech2embeddings_and_nothing_else(self):
        handle = _FakeHandle([], contract=_EMBEDDER_CONTRACT)
        model = _model(handle)
        assert model.capabilities == ("speech2embeddings",)
        # A clip embedder's answer stays the bare vector: TitaNet's published card depends on it.
        result = model.speech2embeddings.infer([0.25])
        assert result == [0.5, -0.25, 0.125] and type(result) is list
        with pytest.raises(loom.UnsupportedTask) as excinfo:
            model.speech2class.infer([0.25])
        assert "speech2embeddings" in str(excinfo.value)

    def test_a_frame_embedder_answers_rows_with_their_times(self):
        """ADR-062's 2026-10-08 amendment: the same door, a frame file, and the answer is rows of the
        declared width with the time each one starts at -- the engine's cut, turned into lists here."""
        handle = _FakeHandle([], contract=_FRAME_EMBEDDER_CONTRACT)
        model = _model(handle)
        assert model.capabilities == ("speech2embeddings",)
        result = model.speech2embeddings.infer([0.0, 0.5])
        assert handle.audio_calls == [[0.0, 0.5]]
        assert isinstance(result, loom.FrameEmbeddings)
        assert len(result) == 2 and result.dim == 3
        assert result.rows == [[0.0, 0.25, 0.5], [1.0, 1.25, 1.5]]
        assert result.times == [0.0, 1 / 50.0]
        assert result.frame_rate == 50.0 and result.frame_offset == 0.0

    def test_frame_embedding_times_start_at_the_declared_offset(self):
        result = loom.FrameEmbeddings(rows=[[0.0], [1.0], [2.0]], dim=1, frame_rate=4.0, frame_offset=0.5)
        assert result.times == [0.5, 0.75, 1.0]

    def test_an_ar_codec_lm_answers_text2codes_and_returns_frames(self):
        """The first half of the family-10 pair. `audio_codes` as an OUTPUT kind is what makes this a
        door of its own rather than `text2speech` -- the model produces something a codec turns into
        audio, and ADR-022 keeps that a second file."""
        handle = _FakeHandle([[1, 2, 3, 4, 5, 6]], contract=_CODES_LM_CONTRACT,
                             hparams={"codec.n_codebooks": 3})
        model = _model(handle)
        assert model.capabilities == ("text2codes",)
        assert not model.text2speech.supported
        # Frame-major rows, which is the layout `Codes2Speech` takes and the one the width can be
        # checked against on the way in.
        assert model.text2codes.infer("hello") == [[1, 2, 3], [4, 5, 6]]

    def test_text2codes_output_feeds_codes2speech_unchanged(self):
        """The composition, spelled as a host writes it: two files, two calls, the array between them.

        This is the assertion ADR-022 costs -- with the codec in a second GGUF, nothing inside either
        one says the pair fits, so the layouts have to be pinned where they meet. The engine-side
        version of this against the real checkpoints is loom.cpp's
        `test_e2e_dia_dac_composition.cpp`."""
        lm = _FakeHandle([[1, 2, 3, 4, 5, 6]], contract=_CODES_LM_CONTRACT,
                         hparams={"codec.n_codebooks": 3})
        codec = _FakeHandle([[0.1, 0.2]], contract=_CODEC_CONTRACT,
                            hparams={"codec.n_codebooks": 3})
        codes = _model(lm).text2codes.infer("hello")
        audio = _model(codec).codes2speech.infer(codes)
        assert codec.calls[0]["codes"] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        assert audio.sample_rate == 44100

    def test_a_narrower_lm_feeds_a_codec_that_declares_an_absent_id(self):
        """MOSS-TTS emits 12 codebooks into MOSS-Audio-Tokenizer's 32: the pair fits because the
        codec declares an absent id, and the host fills the rest of each row with it (ADR-050)."""
        lm = _FakeHandle([[1, 2, 3, 4]], contract=_CODES_LM_CONTRACT, hparams={"codec.n_codebooks": 2})
        codec = _FakeHandle([[0.1]], contract=_CODEC_CONTRACT,
                            hparams={"codec.n_codebooks": 3, "codec.absent_code": 9})
        _model(codec).codes2speech.infer(_model(lm).text2codes.infer("hello"))
        assert codec.calls[0]["codes"] == [1.0, 2.0, 9.0, 3.0, 4.0, 9.0]

    def test_a_declared_language_becomes_its_position_in_the_contract(self):
        """1-based, with 0 meaning none: the driver indexes the prompt pieces the export pre-encoded
        once per declared language (MOSS-TTS)."""
        handle = _FakeHandle([[1, 2, 3], [1, 2, 3]],
                             contract=dict(_CODES_LM_CONTRACT, languages=["zh", "en"]),
                             hparams={"codec.n_codebooks": 3})
        _model(handle).text2codes.infer("hello", language="en")
        assert handle.calls[0]["language"] == 2.0
        _model(handle).text2codes.infer("hello")
        assert "language" not in handle.calls[1]

    def test_an_undeclared_language_is_refused_with_the_ones_there_are(self):
        handle = _FakeHandle([[1, 2, 3]], contract=dict(_CODES_LM_CONTRACT, languages=["zh", "en"]),
                             hparams={"codec.n_codebooks": 3})
        with pytest.raises(ValueError, match=r"declares \['zh', 'en'\]"):
            _model(handle).text2codes.infer("hello", language="fr")

    def test_max_new_tokens_reaches_the_driver_only_when_named(self):
        """It counts AUDIO FRAMES, and the default belongs to the file. A host that always passed one
        would override a ceiling the export derived from the model's own position budget."""
        named = _FakeHandle([[1, 2, 3]], contract=_CODES_LM_CONTRACT,
                            hparams={"codec.n_codebooks": 3})
        unnamed = _FakeHandle([[1, 2, 3]], contract=_CODES_LM_CONTRACT,
                              hparams={"codec.n_codebooks": 3})
        _model(named).text2codes.infer("hello", max_new_tokens=16)
        _model(unnamed).text2codes.infer("hello")
        assert named.calls[0]["max_new_tokens"] == 16.0
        assert "max_new_tokens" not in unnamed.calls[0]

    def test_a_partial_final_frame_is_the_export_disagreeing_with_the_file(self):
        """Seven codes at three codebooks is not a caller error and must not be silently truncated --
        it is the driver and the declared width disagreeing, which downstream is audio of the wrong
        duration and nothing raised."""
        handle = _FakeHandle([[1, 2, 3, 4, 5, 6, 7]], contract=_CODES_LM_CONTRACT,
                             hparams={"codec.n_codebooks": 3})
        with pytest.raises(ValueError, match="whole number of frames"):
            _model(handle).text2codes.infer("hello")

    def test_a_codes_lm_that_declares_no_width_says_so(self):
        """Absent is an export too old to state it, which is a different thing from a model with no
        codebooks -- so it is caught rather than defaulted to a guess about the frame width."""
        handle = _FakeHandle([[1, 2, 3]], contract=_CODES_LM_CONTRACT)
        with pytest.raises(loom.UnsupportedTask, match="codec.n_codebooks"):
            _model(handle).text2codes.infer("hello")

    def test_text2codes_takes_text_or_ids_but_not_both(self):
        handle = _FakeHandle([[1, 2, 3]], contract=_CODES_LM_CONTRACT,
                             hparams={"codec.n_codebooks": 3})
        model = _model(handle)
        with pytest.raises(TypeError):
            model.text2codes.infer("hello", tokens=[1])
        with pytest.raises(TypeError):
            model.text2codes.infer()

    def test_a_declared_codec_answers_codes2speech(self):
        """`audio_codes` does NOT fold onto "text" -- ADR-020. A codec declaring `token_ids` would
        land on `text2speech` and be offered a text door it has no vocabulary for, which is the
        failure this interface exists to make impossible."""
        model = _model(_FakeHandle([[0.1, 0.2]], contract=_CODEC_CONTRACT,
                                    hparams={"codec.n_codebooks": 2}))
        assert model.task == "audio-codec"
        assert model.capabilities == ("codes2speech",)
        assert not model.text2speech.supported

    def test_codes_are_accepted_as_rows_or_flat(self):
        """Two spellings of one input, because both are what a caller actually holds: a driver that
        emitted them hands over a flat run, and a person writing them out writes rows."""
        rows = _FakeHandle([[0.1]], contract=_CODEC_CONTRACT, hparams={"codec.n_codebooks": 2})
        flat = _FakeHandle([[0.1]], contract=_CODEC_CONTRACT, hparams={"codec.n_codebooks": 2})
        _model(rows).codes2speech.infer([[1, 2], [3, 4]])
        _model(flat).codes2speech.infer([1, 2, 3, 4])
        assert rows.calls[0]["codes"] == flat.calls[0]["codes"] == [1.0, 2.0, 3.0, 4.0]

    def test_a_flat_run_that_is_not_whole_frames_is_refused(self):
        """Silently reinterpreting it as a different frame count produces audio of the wrong duration
        and no error anywhere, which is the one failure mode a codec caller cannot see."""
        handle = _FakeHandle([[0.1]], contract=_CODEC_CONTRACT, hparams={"codec.n_codebooks": 2})
        with pytest.raises(ValueError, match="whole number of frames"):
            _model(handle).codes2speech.infer([1, 2, 3])

    def test_a_row_of_the_wrong_width_names_the_rows(self):
        handle = _FakeHandle([[0.1]], contract=_CODEC_CONTRACT, hparams={"codec.n_codebooks": 2})
        with pytest.raises(ValueError, match="2 codebooks per frame"):
            _model(handle).codes2speech.infer([[1, 2], [3, 4, 5]])

    def test_the_declared_rate_travels_with_the_samples(self):
        handle = _FakeHandle([[0.1, 0.2]], contract=_CODEC_CONTRACT,
                             hparams={"codec.n_codebooks": 2})
        audio = _model(handle).codes2speech.infer([[1, 2]])
        assert audio.sample_rate == 44100, "the file's own rate, not the fallback"

    def test_dropping_a_model_frees_it_without_the_cycle_collector(self):
        """A Model must not be in a reference cycle: its engine weights (16.8 GB for MOSS-TTS) are
        released only when it is, and a cycle defers that to whenever the collector next runs -- which
        OOM-killed the model-card gate loading one 21 GB pair on top of the last."""
        import gc
        import weakref

        gc.disable()
        try:
            model = _model(_FakeHandle([[0.1]], contract=_CODEC_CONTRACT,
                                       hparams={"codec.n_codebooks": 2}))
            door = model.codes2speech
            ref = weakref.ref(model)
            del model
            assert ref() is not None, "a door held on its own keeps its model alive"
            del door
            assert ref() is None, "model -> interface -> model is a cycle again"
        finally:
            gc.enable()

    def test_a_stereo_codec_returns_interleaved_audio_that_says_so(self):
        """MOSS-Audio-Tokenizer emits `L R L R ...` and declares `channels = 2`. The count travels
        with the samples for the rate's reason: read as mono, stereo plays at half speed and nothing
        raises."""
        handle = _FakeHandle([[0.1, -0.1, 0.2, -0.2]],
                             contract=dict(_CODEC_CONTRACT, sample_rate=48000, channels=2),
                             hparams={"codec.n_codebooks": 2})
        audio = _model(handle).codes2speech.infer([[1, 2]])
        assert audio.channels == 2 and len(audio) == 4
        assert audio.duration == pytest.approx(2 / 48000)
        import numpy as np
        assert np.asarray(audio).shape == (2, 2)

    def test_a_stereo_file_is_written_with_two_channels(self, tmp_path):
        import wave
        from loom._interfaces import Audio

        path = tmp_path / "stereo.wav"
        Audio(samples=[0.5, -0.5, 0.25, -0.25], sample_rate=48000, channels=2).save(str(path))
        with wave.open(str(path)) as f:
            assert f.getnchannels() == 2 and f.getnframes() == 2

    def test_a_codec_with_an_absent_id_takes_a_prefix_of_its_codebooks(self):
        """A residual quantizer's first k codebooks decode on their own, which is how MOSS-TTS's 12
        reach MOSS-Audio-Tokenizer's 32: the rest of each row is filled with the id the file declares
        as absent."""
        handle = _FakeHandle([[0.1]], contract=_CODEC_CONTRACT,
                             hparams={"codec.n_codebooks": 4, "codec.absent_code": 1024})
        _model(handle).codes2speech.infer([[1, 2], [3, 4]])
        assert handle.calls[0]["codes"] == [1.0, 2.0, 1024.0, 1024.0, 3.0, 4.0, 1024.0, 1024.0]

    def test_a_narrow_row_is_still_refused_by_a_codec_without_an_absent_id(self):
        handle = _FakeHandle([[0.1]], contract=_CODEC_CONTRACT, hparams={"codec.n_codebooks": 4})
        with pytest.raises(ValueError, match="4 codebooks per frame"):
            _model(handle).codes2speech.infer([[1, 2]])

    def test_text2text_is_the_same_call_as_generate(self):
        handle = _FakeHandle([[7, 8], [7, 8]],
                             contract=dict(_ASR_CONTRACT, task="text-generation", input_kind="text",
                                           output_kind="text", interface="text2text"))
        model = _model(handle)
        assert model.text2text.infer("anything") == model.generate("anything") == "7|8"


class TestSpeechStream:
    """`text2speech.stream`: the driver's own pieces when the file streams, sentences cut here when not."""

    def test_a_streaming_driver_gets_what_infer_would_and_its_pieces_come_back_as_audio(self):
        handle = _FakeHandle([[0.0], [[0.1, 0.2], [], [0.3]]],
                             contract=dict(_TTS_TEXT_CONTRACT, can_stream_speech=True))
        model = _model(handle)
        assert model.can_stream_speech
        model.text2speech.infer("Hello there. How are you?", seed=3)
        stream = model.text2speech.stream("Hello there. How are you?", seed=3)
        # One open with infer's own inputs: the stream is the driver's, not a host loop.
        assert handle.calls[1] == handle.calls[0]
        assert stream.exact and stream.pieces_total == 3
        pieces = list(stream)
        assert [p.samples for p in pieces] == [[0.1, 0.2], [0.3]], "an empty piece is skipped"
        assert all(p.sample_rate == 22050 for p in pieces)
        assert stream.finished and stream.pieces_done == 3
        assert stream.seconds == pytest.approx(3 / 22050)
        stream.reset()
        assert [p.samples for p in stream] == [[0.1, 0.2], [0.3]]

    def test_any_other_tts_is_cut_into_sentences_one_infer_each(self):
        handle = _FakeHandle([[0.1], [0.2, 0.2], [0.3]], contract=_TTS_TEXT_CONTRACT)
        model = _model(handle)
        assert not model.can_stream_speech
        stream = model.text2speech.stream("One fish.  Two fish! Red fish", seed=5)
        assert not stream.exact and stream.pieces_total == 3 and handle.calls == []
        assert [p.samples for p in stream] == [[0.1], [0.2, 0.2], [0.3]]
        assert handle.encode_calls == ["One fish.", "Two fish!", "Red fish"]
        assert [c["seed"] for c in handle.calls] == [5.0, 5.0, 5.0]
        assert stream.pieces_done == 3 and stream.state_bytes == 0

    def test_ids_have_no_sentences_to_cut_so_they_are_one_piece(self):
        handle = _FakeHandle([[0.5, 0.5]], contract=_TTS_PHONEME_CONTRACT)
        stream = _model(handle).text2speech.stream(phonemes=[1, 2, 3])
        assert stream.pieces_total == 1
        assert [p.samples for p in stream] == [[0.5, 0.5]]
        assert handle.calls[0]["tokens"] == [1.0, 2.0, 3.0]

    def test_a_model_that_is_not_a_tts_has_no_speech_stream(self):
        with pytest.raises(loom.UnsupportedTask):
            _model(_FakeHandle([], contract=_ASR_CONTRACT)).text2speech.stream("hello")

    @pytest.mark.parametrize("text, want", [
        ("One. Two? Three!", ["One.", "Two?", "Three!"]),
        ('He said "Stop." Then left.', ['He said "Stop."', "Then left."]),
        ("Wait... what?! Fine", ["Wait...", "what?!", "Fine"]),
        ("Line one\nLine two", ["Line one", "Line two"]),
        ("\u7b2c\u4e00\u53e5\u3002\u7b2c\u4e8c\u53e5\uff01", ["\u7b2c\u4e00\u53e5\u3002", "\u7b2c\u4e8c\u53e5\uff01"]),
        ("3.14 is pi", ["3.14 is pi"]),
        ("no ending at all", ["no ending at all"]),
    ])
    def test_split_sentences(self, text, want):
        from loom._interfaces import split_sentences
        assert split_sentences(text) == want


class TestFrameStream:
    """`speech2class.stream()` and `speech2embeddings.stream()`: a frame model's rows as the audio
    arrives (loom.cpp ADR-106), each push answered with what `infer` answers, at stream times."""

    def test_a_vad_answers_each_push_with_its_frames_at_stream_times(self):
        handle = _FakeHandle([], contract=dict(_VAD_CONTRACT, can_stream=True))
        model = _model(handle)
        assert model.can_stream_frames
        stream = model.speech2class.stream()
        first = stream.push([0.0, 0.25, 0.5])
        assert isinstance(first, loom.AudioClasses) and first.granularity == "frame"
        assert first.labels == ["non_speech", "speech"] and first.probabilities == [[0.0, 0.5]]
        assert first.times == [0.01]
        second = stream.push([1.0, 2.0, 3.0, 4.0])
        assert second.probabilities == [[1.0, 0.5], [2.0, 0.5]]
        assert second.times == [0.01 + 1 / 50.0, 0.01 + 2 / 50.0]
        assert second.probability("speech") == [0.5, 0.5]
        assert handle.frame_stream.pushes[1] == [1.0, 2.0, 3.0, 4.0]
        last = stream.finish()
        assert last.probabilities == [[3.0, 0.5]] and last.times == [0.01 + 3 / 50.0]
        assert stream.rows == 4 and stream.finished and stream.state_bytes == 128
        stream.reset()
        assert stream.rows == 0 and stream.push([0.0, 0.0]).times == [0.01]

    def test_a_frame_embedder_answers_frame_embeddings(self):
        handle = _FakeHandle([], contract=dict(_FRAME_EMBEDDER_CONTRACT, can_stream=True))
        model = _model(handle)
        assert model.can_stream_frames
        stream = model.speech2embeddings.stream()
        stream.push([0.0, 0.0])
        got = stream.push([0.0, 0.0])
        assert isinstance(got, loom.FrameEmbeddings) and got.dim == 3
        assert got.rows == [[1.0, 0.5, 0.5]] and got.times == [1 / 50.0]

    def test_options_reach_stream_open(self):
        """MarbleNet's `lookahead_frames` (loom.cpp ADR-120), and any other option, go to the driver's
        `stream_open` as numbers; none at all is an empty table, as before."""
        handle = _FakeHandle([], contract=dict(_VAD_CONTRACT, can_stream=True))
        model = _model(handle)
        model.speech2class.stream(lookahead_frames=20)
        assert handle.frame_stream_inputs == {"lookahead_frames": 20.0}
        model.speech2class.stream()
        assert handle.frame_stream_inputs == {}
        with pytest.raises(TypeError):
            model.speech2class.stream(lookahead_frames=True)

    def test_what_cannot_stream_says_so(self):
        # A clip model is never a frame stream, whatever its driver exports.
        assert not _model(_FakeHandle([], contract=dict(_LID_CONTRACT, can_stream=True))).can_stream_frames
        # A frame model exported before the live path.
        model = _model(_FakeHandle([], contract=_VAD_CONTRACT))
        assert not model.can_stream_frames
        with pytest.raises(RuntimeError, match="no live path"):
            model.speech2class.stream()
        # The wrong door.
        with pytest.raises(loom.UnsupportedTask):
            _model(_FakeHandle([], contract=dict(_VAD_CONTRACT, can_stream=True))).speech2embeddings.stream()


class TestPairStream:
    """`text2codes.stream` and `codes2speech.stream`: ADR-022's two calls, each streaming (ADR-102)."""

    def _lm(self, pieces, width=3):
        return _FakeHandle([pieces], contract=dict(_CODES_LM_CONTRACT, can_stream_speech=True),
                           hparams={"codec.n_codebooks": width})

    def _codec(self, **hparams):
        return _FakeHandle([], contract=dict(_CODEC_CONTRACT, can_stream_speech=True),
                           hparams={"codec.n_codebooks": 3, **hparams})

    def test_an_lm_hands_back_rows_as_it_draws_them(self):
        lm = self._lm([[1, 2, 3], [], [4, 5, 6]])
        stream = _model(lm).text2codes.stream("hello", max_new_tokens=5, seed=2)
        assert list(stream) == [[[1, 2, 3]], [[4, 5, 6]]]
        assert lm.calls[0]["tokens"] == [10.0, 11.0, 12.0] and lm.calls[0]["max_new_tokens"] == 5.0
        assert stream.finished

    def test_a_file_without_stream_functions_is_refused(self):
        lm = _FakeHandle([], contract=_CODES_LM_CONTRACT, hparams={"codec.n_codebooks": 3})
        with pytest.raises(RuntimeError, match="no live path"):
            _model(lm).text2codes.stream("hello")
        with pytest.raises(RuntimeError, match="no live path"):
            _model(_FakeHandle([], contract=_CODEC_CONTRACT)).codes2speech.stream()

    def test_pushes_grow_from_one_frame_and_a_count_fixes_them(self):
        frames = [[[f, f, f]] for f in range(1, 8)]
        codec = self._codec()
        audio = list(_model(codec).codes2speech.stream(iter(frames)))
        assert [len(p) // 3 for p in codec.codec_stream.pushes] == [1, 2, 4]
        assert [a.samples for a in audio][0] == [1.0, 1.0, 1.0]
        assert all(a.sample_rate == 44100 for a in audio)
        codec = self._codec()
        list(_model(codec).codes2speech.stream(iter(frames), frames_per_push=3))
        assert [len(p) // 3 for p in codec.codec_stream.pushes] == [3, 3, 1]

    def test_a_push_is_widened_with_the_codecs_absent_id(self):
        codec = self._codec(**{"codec.absent_code": 9})
        stream = _model(codec).codes2speech.stream()
        assert stream.push([[1, 2], [3, 4]]).samples == [1.0, 2.0, 9.0, 3.0, 4.0, 9.0]
        assert stream.finish().samples == [] and stream.finished
        with pytest.raises(TypeError, match="without frames"):
            list(stream)

    def test_the_pair_composes(self):
        lm, codec = self._lm([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), self._codec()
        audio = list(_model(codec).codes2speech.stream(_model(lm).text2codes.stream("hello")))
        assert [s for a in audio for s in a.samples] == [float(i) for i in range(1, 10)]


class TestText2Speech:
    def test_a_waveform_comes_back_with_its_rate_attached(self):
        """A bare list whose rate the caller has to remember is the same defect `Transcription` avoids
        one modality over: 24 kHz played at 22.05 kHz is not an error, it is a slightly deep voice."""
        handle = _FakeHandle([[0.0, 0.5, -0.5]], contract=_TTS_PHONEME_CONTRACT)
        audio = _model(handle).text2speech.infer(phonemes=[1, 2, 3])
        assert isinstance(audio, loom.Audio)
        assert audio.sample_rate == 22050 and len(audio) == 3
        assert audio.duration == pytest.approx(3 / 22050)

    def test_the_declared_step_default_is_applied_and_the_caller_still_wins(self):
        """A sampler step count is a property of the export. A host inventing one is how two front ends
        produce different audio from the same file."""
        handle = _FakeHandle([[0.0], [0.0]], contract=_TTS_PHONEME_CONTRACT)
        model = _model(handle)
        model.text2speech.infer(phonemes=[1])
        model.text2speech.infer(phonemes=[1], steps=4)
        assert [c["n_steps"] for c in handle.calls] == [10.0, 4.0]

    def test_a_model_with_no_text_front_end_refuses_text(self):
        """Declaring nothing is different from declaring `phonemes`: the first cannot encode text at
        all, and says so pointing at the doors that do work."""
        handle = _FakeHandle([], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend=""))
        with pytest.raises(loom.UnsupportedTask) as excinfo:
            _model(handle).text2speech.infer("hello")
        assert "phonemes=" in str(excinfo.value) and "tokens=" in str(excinfo.value)

    def test_a_phoneme_model_phonemizes_then_encodes_with_its_own_table(self):
        """Two steps, and only the second is in the file. G2P is a property of the LANGUAGE so it lives
        outside every GGUF; the symbol table that turns its output into this checkpoint's ids is the
        checkpoint's own and now travels with it."""
        handle = _FakeHandle([[0.0]], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes"))
        seen = []
        loom.phonemizers.register("ipa", lambda text, language: seen.append((text, language)) or "hɛ")
        try:
            _model(handle).text2speech.infer("hello", language="en")
        finally:
            loom.phonemizers._PROVIDERS.pop("ipa", None)
        assert seen == [("hello", "en")], "the raw text reaches the phonemizer, not ids"
        assert handle.calls[0]["tokens"] == [10.0, 11.0, 12.0], "its output is encoded by the model"

    def test_a_declared_phoneme_style_folds_the_g2p_before_encoding(self):
        """A model trained on espeak's IPA declares `tts.phoneme_style`, and the text door rewrites the
        G2P's conventions to it before the table encodes them: sanoTTS amy went from 66.8% WER to 11.1%
        through the door when its ipa-dict-style input was folded (loom.cpp ADR-071)."""
        handle = _FakeHandle([[0.0]], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes"),
                             hparams={"tts.phoneme_style": "espeak"})
        loom.phonemizers.register("ipa", lambda text, language: "ˈðə ˈkwɪk ˈɫeɪzi ˈdɔɡ")
        try:
            _model(handle).text2speech.infer("the quick lazy dog", language="en-US")
        finally:
            loom.phonemizers._PROVIDERS.pop("ipa", None)
        assert handle.encode_calls[-1] == "ðˈʌ kwˈɪk lˈeɪzi dˈɔːɡ"

    def test_an_arpabet_model_is_handed_tokens_its_table_spells(self):
        """AuroraTTS-100K's table is ARPAbet: the door's IPA becomes space-separated phonemes with `|`
        between words, which the engine encodes symbol by symbol (it skips the spaces)."""
        handle = _FakeHandle([[0.0]], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes"),
                             hparams={"tts.phoneme_style": "arpabet"})
        loom.phonemizers.register("ipa", lambda text, language: "ðə ˈkwɪk")
        try:
            _model(handle).text2speech.infer("the quick", language="en-US")
        finally:
            loom.phonemizers._PROVIDERS.pop("ipa", None)
        assert handle.encode_calls[-1] == "DH AH0 | K W IH1 K"

    def test_phonemes_from_the_caller_are_not_folded(self):
        """A caller who brings their own G2P has chosen its conventions; only what the door phonemized
        is folded."""
        handle = _FakeHandle([[0.0]], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes"),
                             hparams={"tts.phoneme_style": "espeak"})
        _model(handle).text2speech.infer(phonemes="ˈkwɪk")
        assert handle.encode_calls[-1] == "ˈkwɪk"

    def test_a_model_declaring_no_style_is_encoded_as_phonemized(self):
        handle = _FakeHandle([[0.0]], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes"))
        loom.phonemizers.register("ipa", lambda text, language: "ˈkwɪk")
        try:
            _model(handle).text2speech.infer("quick", language="en")
        finally:
            loom.phonemizers._PROVIDERS.pop("ipa", None)
        assert handle.encode_calls[-1] == "ˈkwɪk"

    # -- a voice that carries its phonemizer (loom.cpp ADR-145) -------------------------------------

    @staticmethod
    def _voice_with_phonemizer(dropped="", hparams=None):
        handle = _FakeHandle([[0.0]] * 4, contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes",
                                                      languages=["kab-DZ", "fr-FR"]),
                             hparams=hparams)
        handle.seen = []
        handle.phonemizer = lambda text, lang: handle.seen.append((text, lang)) or ("ˈkwɪk", dropped)
        return handle

    def test_a_file_that_carries_its_phonemizer_is_phonemized_by_it(self):
        """The rules the voice was trained with travel in its file, so the door asks them and not an
        installed provider -- which here would fail the test if it were asked."""
        handle = self._voice_with_phonemizer()
        loom.phonemizers.register("ipa", lambda text, language: pytest.fail("the provider was asked"))
        try:
            _model(handle).text2speech.infer("azul")
            _model(handle).text2speech.infer("bonjour", language="fr-FR")
        finally:
            loom.phonemizers._PROVIDERS.pop("ipa", None)
        assert handle.seen == [("azul", "kab-DZ"), ("bonjour", "fr-FR")], "the file's first language by default"
        assert handle.encode_calls == ["ˈkwɪk", "ˈkwɪk"], "its IPA is encoded by the voice's own table"

    def test_a_language_the_file_does_not_read_is_refused_before_the_engine(self):
        handle = self._voice_with_phonemizer()
        with pytest.raises(ValueError, match=r"'en' is not one this voice's phonemizer reads; it reads "
                                             r"\['kab-DZ', 'fr-FR'\]"):
            _model(handle).text2speech.infer("hello", language="en")
        assert handle.seen == []

    def test_text_the_phonemizer_dropped_is_reported_at_the_callers_line(self):
        """The audio skips what the script could not read -- a number, here -- so nothing else would say
        so. The warning points at this file, whichever of the door's paths reached it."""
        handle = self._voice_with_phonemizer(dropped="2024")
        model = _model(handle)
        with pytest.warns(loom.phonemizers.UnmappedTextWarning, match="'2024' in 'kab-DZ'") as caught:
            model.text2speech.infer("azul 2024")
        assert caught[0].filename == __file__
        with pytest.warns(loom.phonemizers.UnmappedTextWarning) as caught:
            list(model.text2speech.stream("azul 2024."))
        assert caught[0].filename == __file__

    def test_a_declared_style_still_folds_the_files_phonemes(self):
        handle = self._voice_with_phonemizer(hparams={"tts.phoneme_style": "espeak"})
        _model(handle).text2speech.infer("quick")
        assert handle.encode_calls[-1] == "kwˈɪk"

    def test_a_lexicon_set_for_the_language_reaches_the_files_phonemizer_once(self):
        """`loom.phonemizers.set_lexicon` routes to the file's phonemizer (ADR-145), the next time the
        door phonemizes that language, and once per lexicon. Its script MERGES entries and nothing takes
        them out, so a lexicon replaced after a model was given one says so instead of pretending."""
        o2i = pytest.importorskip("orthography2ipa")
        code = o2i.resolve("en")
        handle = _FakeHandle([[0.0]] * 4, contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes",
                                                      languages=[code]))
        handle.phonemizer = lambda text, lang: ("ˈkwɪk", "")
        handle.lexicon_calls = []
        model = _model(handle)
        first, second = tmp_lexicon("zebra\tzˈiːbɹɑː\n"), tmp_lexicon("quick\tkwˈɪk\n")
        try:
            loom.phonemizers.set_lexicon(first, language="en")
            model.text2speech.infer("zebra")
            model.text2speech.infer("zebra")
            assert handle.lexicon_calls == [(code, [("zebra", "zˈiːbɹɑː")])], "given once, by its code"
            loom.phonemizers.set_lexicon(second, language="en")
            with pytest.warns(RuntimeWarning, match="merges entries rather than replacing them"):
                model.text2speech.infer("quick")
            assert handle.lexicon_calls[-1] == (code, [("quick", "kwˈɪk")])
        finally:
            loom.phonemizers._LEXICONS.clear()
            loom.phonemizers._ENGINES.clear()
            loom.phonemizers._FILE_LEXICONS.clear()
            os.unlink(first)
            os.unlink(second)

    def test_a_lexicon_for_a_script_that_takes_none_warns_once(self):
        o2i = pytest.importorskip("orthography2ipa")
        handle = _FakeHandle([[0.0]] * 4, contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes",
                                                      languages=[o2i.resolve("en")]))
        handle.phonemizer = lambda text, lang: ("ˈkwɪk", "")     # lexicon_calls None: no set_lexicon
        model = _model(handle)
        tsv = tmp_lexicon("zebra\tzˈiːbɹɑː\n")
        try:
            loom.phonemizers.set_lexicon(tsv, language="en")
            with pytest.warns(RuntimeWarning, match="takes no lexicon"):
                model.text2speech.infer("zebra")
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model.text2speech.infer("zebra")
        finally:
            loom.phonemizers._LEXICONS.clear()
            loom.phonemizers._ENGINES.clear()
            loom.phonemizers._FILE_LEXICONS.clear()
            os.unlink(tsv)

    @pytest.mark.parametrize("style, ipa, folded", [
        # stress to the vowel; length; a word-final unstressed i stays short; ɝ by stress
        ("espeak", "ˈmɪstɝ ˈɹɛdəɫi ˈwɝk", "mˈɪstɚ ɹˈɛdəli wˈɜːk"),
        # misaki's compressed symbols back to espeak's
        ("espeak", "lˈAzi ʤˈʌmps ˈOvəɹ", "lˈeɪzi dʒˈʌmps ˈoʊvɚ"),
        # outside English only the language-independent rules apply
        ("espeak", "ˈhʊnt ˈɫaʊfən", "hˈʊnt lˈaʊfən"),
        # to misaki: one symbol per diphthong and affricate, no length, the flap is T
        ("misaki", "ˈɫeɪzi ˈdʒʌmps ˈoʊvɚ ˈwɔːtɚ", "lˈAzi ʤˈʌmps ˈOvəɹ wˈɔtəɹ"),
        ("misaki", "lˈAzi ʤˈʌmps", "lˈAzi ʤˈʌmps"),     # already misaki: unchanged
        # to ARPAbet (g2p_en's, AuroraTTS-100K's): stress digits on the vowels, `|` between words, a
        # schwa is AH0 whatever marks it, and the onset `ɹ` of "arabia" is not an r-coloured vowel
        ("arpabet", "ˈðə ˈkwɪk ˈbɹaʊn", "DH AH0 | K W IH1 K | B R AW1 N"),
        ("arpabet", "həˈɫoʊ ˈwɝɫd ədˈhɪɹ", "HH AH0 L OW1 | W ER1 L D | AH0 D HH IH1 R"),
        ("arpabet", "əɹˈeɪbiə ˈpɑtˌhoʊɫ bˈʌtn̩", "AH0 R EY1 B IY0 AH0 | P AA1 T HH OW2 L | B AH1 T AH0 N"),
        # misaki's compressed symbols, and the CMUdict lexicon's syllable breaks
        ("arpabet", "lˈAzi wˈɜɹld", "L EY1 Z IY0 | W ER1 L D"),
        ("arpabet", "klˈɔ.ɪŋ nˈʌt.ʃˌɛl", "K L AO1 IH0 NG | N AH1 T SH EH2 L"),
    ])
    def test_the_folds(self, style, ipa, folded):
        language = "de" if "ˈhʊnt" in ipa else "en-US"
        assert loom.phonemizers.fold(ipa, style, language=language) == folded

    def test_an_unknown_style_is_refused_not_passed_through(self):
        with pytest.raises(LookupError, match="unknown phoneme style"):
            loom.phonemizers.fold("ˈkwɪk", "arpabet-ish")

    def test_a_lexicon_is_named_once_and_stored_under_the_resolved_language(self):
        """`set_lexicon` exists because orthography2ipa cannot reach English by rule -- "time" is `tɪm`
        without one -- and because no PARAMETER fixes that: `search="beam"` returns the greedy string
        unchanged at every width. It is stored rather than passed per call because registration in that
        library is process-global and lazily resolved.

        The resolution is the part worth pinning. A lexicon registered under an unresolved tag is
        SILENT when it is wrong -- nothing raises, the overlay simply never loads -- so `"en"` and the
        `"en-GB"` it resolves to must land in the same slot.
        """
        o2i = pytest.importorskip("orthography2ipa")
        tsv = tmp_lexicon()
        try:
            loom.phonemizers.set_lexicon(tsv, language="en")
            assert loom.phonemizers.lexicons() == {o2i.resolve("en"): str(tsv)}
            loom.phonemizers.set_lexicon(tsv, language="en-GB")
            assert len(loom.phonemizers.lexicons()) == 1, "one slot, not one per spelling"
            loom.phonemizers.set_lexicon(None)
            assert loom.phonemizers.lexicons() == {}, "None clears rather than registering 'None'"
        finally:
            loom.phonemizers._LEXICONS.clear()
            loom.phonemizers._ENGINES.clear()
            loom.phonemizers._FILE_LEXICONS.clear()
            os.unlink(tsv)

    def test_a_lexicon_reaches_loom_and_only_loom(self):
        """The lexicon lives in an engine of loom's (`G2P(..., pipeline=Pipeline(lexicon=...))`), not
        in orthography2ipa's process-wide registry, which 7.123 deprecates and 8.0 removes -- and which
        this suite's own warnings-as-errors block turned into a failure on a fresh install.

        Three things pin it: the entry changes loom's transcription, under the caller's spelling of the
        language as well as the resolved one; the library's own `transcribe` is untouched, because
        another user of orthography2ipa in the process did not ask for it; and `None` restores the
        rules. Nothing on the way may warn: a deprecation is how this broke.
        """
        o2i = pytest.importorskip("orthography2ipa")
        loom.phonemizers.available("ipa")                 # the default provider, before the lexicon
        rules = o2i.transcribe("zebra", "en")
        tsv = tmp_lexicon("zebra\tzˈiːbɹɑː\n")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                loom.phonemizers.set_lexicon(tsv, language="en")
                assert rules != "zˈiːbɹɑː", "the entry must differ from the rules or this proves nothing"
                assert loom.phonemizers.phonemize("zebra", language="en") == "zˈiːbɹɑː"
                assert loom.phonemizers.phonemize("zebra", language="en-GB") == "zˈiːbɹɑː"
                assert o2i.transcribe("zebra", "en") == rules, "the lexicon leaked out of loom"
                loom.phonemizers.set_lexicon(None, language="en-GB")
                assert loom.phonemizers.phonemize("zebra", language="en") == rules
        finally:
            loom.phonemizers._LEXICONS.clear()
            loom.phonemizers._ENGINES.clear()
            loom.phonemizers._FILE_LEXICONS.clear()
            os.unlink(tsv)

    def test_a_lexicon_on_an_orthography2ipa_without_pipelines_is_refused(self):
        """7.30 to 7.93 have no `Pipeline`: an AttributeError deep in `set_lexicon` would name neither
        the version nor the fix. A LookupError also lets the card gate read it as an unmet extra."""
        old = types.SimpleNamespace(__version__="7.93.16", resolve=lambda language: language)
        with mock.patch.dict(sys.modules, {"orthography2ipa": old}):
            with pytest.raises(LookupError, match="7.123 or newer, and 7.93.16 is installed"):
                loom.phonemizers.set_lexicon("/does/not/matter.tsv")
        assert loom.phonemizers.lexicons() == {}

    def test_a_lexicon_that_parses_to_nothing_warns_instead_of_registering_silently(self):
        """Every line that is not exactly `word<TAB>ipa` is skipped without complaint, so a file of the
        wrong SHAPE loads as an empty overlay -- and an empty overlay is byte-identical to no overlay:
        registration succeeds, the rules answer, and the audio is unstressed with nothing to explain it.

        The file that produced this was the GitHub *blob* page for ipa-dict rather than the raw one.
        The documented `sed` ran over 700 lines of HTML happily, wrote a plausible-looking `.tsv`, and
        the only symptom was that `set_lexicon` appeared not to be taken into account at all.
        """
        o2i = pytest.importorskip("orthography2ipa")
        junk = tmp_lexicon('<!DOCTYPE html>\n<html lang="en">\n  <body>hello</body>\n')
        good = tmp_lexicon()
        try:
            with pytest.warns(RuntimeWarning, match="no entries"):
                loom.phonemizers.set_lexicon(junk, language="en")
            assert loom.phonemizers.lexicons() == {o2i.resolve("en"): junk}, (
                "the warning reports, it does not refuse -- the source is still registered")
            with warnings.catch_warnings():
                warnings.simplefilter("error")      # a lexicon with entries says nothing at all
                loom.phonemizers.set_lexicon(good, language="en")
        finally:
            loom.phonemizers._LEXICONS.clear()
            loom.phonemizers._ENGINES.clear()
            loom.phonemizers._FILE_LEXICONS.clear()
            os.unlink(junk)
            os.unlink(good)

    def test_a_lexicon_without_the_default_provider_installed_is_refused(self):
        """Accepting it would be worse than refusing: a lexicon set on a provider that does not exist
        is stored, never applied, and the caller hears unchanged audio with nothing to explain it."""
        with mock.patch.dict(sys.modules, {"orthography2ipa": None}):
            with pytest.raises(LookupError) as excinfo:
                loom.phonemizers.set_lexicon("/does/not/matter.tsv")
        assert "phonemes" in str(excinfo.value)

    def test_a_phoneme_string_is_encoded_by_the_model_and_ids_are_not(self):
        """`phonemes=` takes both spellings a caller actually holds: the STRING every G2P returns, and
        ids already encoded. It used to take only the second -- `[int(p) for p in phonemes]`, byte for
        byte the `tokens=` branch -- so the string form died on `invalid literal for int(): 'h'` and the
        two parameters were one parameter under two names.

        Which one is passed decides more than convenience: encoding here is what applies the model's own
        BOS/EOS assembly, and that assembly is precisely what a bring-your-own-G2P caller cannot know
        about (Kokoro's driver needs its ids wrapped with 0 at both ends). `tokens=` deliberately keeps
        going through untouched, for the caller who has already done it.
        """
        handle = _FakeHandle([[0.0]], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes"))
        _model(handle).text2speech.infer(phonemes="hɛ")
        assert handle.calls[0]["tokens"] == [10.0, 11.0, 12.0], "the table encoded it"

        handle = _FakeHandle([[0.0]], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes"))
        _model(handle).text2speech.infer(phonemes=[7, 8])
        assert handle.calls[0]["tokens"] == [7.0, 8.0], "ids pass through, assembly included"

    def test_a_phoneme_string_with_no_table_says_the_table_is_missing(self):
        """The str form needs the embedded table; the id form does not. A model exported before the
        table was written must say so rather than failing on an int() of a letter."""
        handle = _FakeHandle([], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes"),
                             vocab=None)
        with pytest.raises(loom.UnsupportedTask) as excinfo:
            _model(handle).text2speech.infer(phonemes="hɛ")
        assert "re-export" in str(excinfo.value)

    def test_a_phoneme_model_with_no_table_says_the_table_is_missing(self):
        """A model exported before the symbol table was written. The fix is a re-export, not a
        different call, and the message says which."""
        handle = _FakeHandle([], contract=dict(_TTS_PHONEME_CONTRACT, text_frontend="phonemes"),
                             vocab=None)
        with pytest.raises(loom.UnsupportedTask) as excinfo:
            _model(handle).text2speech.infer("hello")
        assert "re-export" in str(excinfo.value)

    def test_a_grapheme_model_takes_text_directly(self):
        """Supertonic is not in the phoneme group -- it encodes graphemes itself. The distinction is
        per-model and declared, which is why no code here names either model."""
        handle = _FakeHandle([[0.0]], contract=_TTS_TEXT_CONTRACT)
        _model(handle).text2speech.infer("hello")
        assert handle.calls[0]["tokens"] == [10.0, 11.0, 12.0]

    def test_the_three_inputs_are_depths_not_alternatives(self):
        handle = _FakeHandle([], contract=_TTS_TEXT_CONTRACT)
        with pytest.raises(TypeError):
            _model(handle).text2speech.infer("hello", phonemes=[1])
        with pytest.raises(TypeError):
            _model(handle).text2speech.infer()


class _CharHandle(_FakeHandle):
    """A character-level vocabulary, one id per codepoint -- F5-TTS's shape, and the one that makes the
    join visible in the ids: the canonical fake answers `[10, 11, 12]` to everything."""

    def encode(self, text, lang=""):
        self.encode_calls.append(text)
        return [ord(c) for c in text]


_TTS_INFILL_CONTRACT = dict(_TTS_TEXT_CONTRACT, sample_rate=24000, default_steps=32)


def _infill(returns=([0.1, -0.1],), **kw):
    return _CharHandle(list(returns), vocab="f5", contract=_TTS_INFILL_CONTRACT,
                       hparams={"tts.reference": "infill"}, **kw)


class TestText2SpeechReference:
    """`reference=` + `reference_text=`: cloning by in-filling, the door F5-TTS's card could not use.

    The join is pinned against `loom_cli --ref-text` (tools/loom_cli/main.cpp, the f5 branch), which
    in turn is the reference's own `infer_batch_process`: transcript, a space when it does not end in
    one, then the text -- and `n_ref_text` counts the transcript's ids including that space."""

    def test_the_join_and_its_length_are_loom_clis(self):
        handle = _infill()
        _model(handle).text2speech.infer("hi you", reference=[0.5, -0.5], reference_text="Ok.")
        call, = handle.calls
        assert call["text_ids"] == [float(ord(c)) for c in "Ok. hi you"]
        assert call["n_ref_text"] == 4.0, "the transcript plus the space the join added"
        assert call["waveform"] == [0.5, -0.5]
        assert "tokens" not in call, "the driver's ids are text_ids; tokens would be a second spelling"
        assert call["n_steps"] == 32.0 and call["seed"] == 0.0

    def test_a_transcript_ending_in_a_space_gets_no_second_one(self):
        handle = _infill()
        _model(handle).text2speech.infer("hi", reference=[0.5], reference_text="Ok. ")
        assert handle.calls[0]["text_ids"] == [float(ord(c)) for c in "Ok. hi"]
        assert handle.calls[0]["n_ref_text"] == 4.0

    def test_the_audio_comes_back_at_the_declared_rate(self):
        audio = _model(_infill()).text2speech.infer("hi", reference=[0.5], reference_text="Ok.")
        assert audio.sample_rate == 24000 and audio.samples == [0.1, -0.1]

    def test_an_audio_reference_at_the_wrong_rate_is_refused_not_resampled(self):
        wrong = loom.Audio([0.5] * 4, sample_rate=16000)
        with pytest.raises(ValueError, match="24000 Hz"):
            _model(_infill()).text2speech.infer("hi", reference=wrong, reference_text="Ok.")
        right = loom.Audio([0.5] * 4, sample_rate=24000)
        handle = _infill()
        _model(handle).text2speech.infer("hi", reference=right, reference_text="Ok.")
        assert handle.calls[0]["waveform"] == [0.5] * 4

    def test_the_two_halves_go_together(self):
        model = _model(_infill())
        with pytest.raises(TypeError, match="go together"):
            model.text2speech.infer("hi", reference=[0.5])
        with pytest.raises(TypeError, match="go together"):
            model.text2speech.infer("hi", reference_text="Ok.")
        with pytest.raises(ValueError, match="empty"):
            model.text2speech.infer("hi", reference=[0.5], reference_text="  ")

    def test_ids_cannot_be_joined_to_a_transcript(self):
        with pytest.raises(TypeError, match="text="):
            _model(_infill()).text2speech.infer(tokens=[1, 2], reference=[0.5], reference_text="Ok.")

    def test_a_model_that_does_not_declare_infill_refuses_rather_than_ignoring_the_clip(self):
        """A model that does not in-fill would take `waveform` and speak in its own voice anyway, which
        is a wrong answer, not an error. The file says which it is; nothing here guesses."""
        handle = _CharHandle([], contract=dict(_TTS_INFILL_CONTRACT, voices=["alba"]))
        with pytest.raises(loom.UnsupportedTask) as excinfo:
            _model(handle).text2speech.infer("hi", reference=[0.5], reference_text="Ok.")
        assert "voice=" in str(excinfo.value) and "alba" in str(excinfo.value)
        assert handle.calls == []

    def test_a_model_that_only_clones_says_so_when_given_text_alone(self):
        """F5-TTS has no voice of its own. Its driver refuses a missing `waveform` by name, but only
        the door can say what to pass instead."""
        handle = _infill()
        with pytest.raises(TypeError, match="reference="):
            _model(handle).text2speech.infer("hi")
        assert handle.calls == []

    def test_the_raw_driver_inputs_still_reach_it_through_the_door(self):
        """The spelling the published card uses (`waveform=`/`text_ids=`/`n_ref_text=`) is not broken
        by the check above."""
        handle = _infill()
        _model(handle).text2speech.infer(tokens=[1], waveform=[0.5], text_ids=[1.0], n_ref_text=1)
        assert handle.calls[0]["waveform"] == [0.5]

    def test_the_driver_inputs_it_builds_cannot_also_be_passed(self):
        with pytest.raises(TypeError, match="n_ref_text"):
            _model(_infill()).text2speech.infer("hi", reference=[0.5], reference_text="Ok.",
                                                n_ref_text=3)


class TestAudio:
    def test_it_writes_a_wav_a_reader_can_open(self):
        import wave

        audio = loom.Audio(samples=[0.0, 1.0, -1.0, 0.5], sample_rate=16000)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.wav")
            audio.save(path)
            with wave.open(path, "rb") as f:
                assert f.getframerate() == 16000 and f.getnchannels() == 1
                assert f.getnframes() == 4

    def test_a_model_that_declared_no_rate_refuses_rather_than_guessing(self):
        """Writing 22.05 kHz audio at an assumed 16 kHz produces a file that plays, which is worse
        than one that does not."""
        with tempfile.TemporaryDirectory() as d:
            with pytest.raises(ValueError):
                loom.Audio(samples=[0.0], sample_rate=0).save(os.path.join(d, "x.wav"))


class TestSampleRateFallback:
    """A declared rate wins; a caller-supplied one fills the gap; both beat guessing silently.

    Only Supertonic declares its rate today, and the other four TTS families run at 22.05, 24 and
    44.1 kHz -- so the fallback is usually wrong, and audio at the wrong rate does not fail, it plays at
    the wrong speed. The warning is the only signal a caller gets that the number was invented.
    """

    def test_a_declared_rate_wins_and_says_nothing(self):
        """The export read it off the checkpoint; the caller is guessing. So an argument does NOT
        override a declaration -- it fills in for its absence."""
        handle = _FakeHandle([[0.0]], contract=_TTS_PHONEME_CONTRACT)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            audio = _model(handle).text2speech.infer(phonemes=[1], sample_rate=8000)
        assert audio.sample_rate == 22050
        assert not caught

    def test_the_argument_is_used_when_nothing_is_declared(self):
        handle = _FakeHandle([[0.0]], contract=dict(_TTS_PHONEME_CONTRACT, sample_rate=0))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            audio = _model(handle).text2speech.infer(phonemes=[1], sample_rate=24000)
        assert audio.sample_rate == 24000
        assert len(caught) == 1, "still a guess, so still worth saying"
        assert "24000 Hz is used" in str(caught[0].message)

    def test_the_default_is_16000_and_comes_from_the_signature(self):
        handle = _FakeHandle([[0.0]], contract=dict(_TTS_PHONEME_CONTRACT, sample_rate=0))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            audio = _model(handle).text2speech.infer(phonemes=[1])
        assert audio.sample_rate == 16000
        assert issubclass(caught[0].category, RuntimeWarning)
        # The message has to say what goes wrong if the guess is wrong, not merely that it guessed.
        assert "wrong speed" in str(caught[0].message)

    def test_the_default_is_visible_where_a_caller_looks_for_it(self):
        """In the signature rather than a module constant, so `help(...)` shows it and a caller can
        replace it per call."""
        import inspect

        sig = inspect.signature(loom.Text2Speech._infer)
        assert sig.parameters["sample_rate"].default == 16000


_TTS_TRANSCRIPT_CONTRACT = dict(_TTS_TEXT_CONTRACT, sample_rate=24000, languages=["de", "en", "zh"])


def _transcript(**kw):
    kw.setdefault("hparams", {"tts.reference": "transcript", "tts.instruct": "text"})
    return _CharHandle([[0.1]], vocab="omnivoice", contract=_TTS_TRANSCRIPT_CONTRACT, **kw)


class TestText2SpeechTranscriptInstructLanguage:
    """OmniVoice's door (loom.cpp ADR-131): the clip's transcript BESIDE the text, a voice described in
    words, and a language as an index into the file's own codes."""

    def test_a_transcript_reference_is_three_inputs_and_no_join(self):
        handle = _transcript()
        _model(handle).text2speech.infer("hi", reference=[0.5, -0.5], reference_text="Ok.")
        call, = handle.calls
        assert call["waveform"] == [0.5, -0.5]
        assert call["ref_text"] == [float(ord(c)) for c in "Ok."]
        assert call["tokens"] == [float(ord(c)) for c in "hi"]
        assert "text_ids" not in call and "n_ref_text" not in call

    def test_a_transcript_model_speaks_without_a_reference(self):
        """Unlike an in-filling model, a voice is optional: no clip is the model's own voice."""
        handle = _transcript()
        _model(handle).text2speech.infer("hi")
        assert handle.calls[0]["tokens"] == [float(ord(c)) for c in "hi"]
        assert "waveform" not in handle.calls[0]

    def test_instruct_is_encoded_for_a_model_that_declares_it(self):
        handle = _transcript()
        _model(handle).text2speech.infer("hi", instruct="female, low pitch")
        assert handle.calls[0]["instruct"] == [float(ord(c)) for c in "female, low pitch"]

    def test_instruct_is_refused_by_a_model_that_does_not_design_voices(self):
        handle = _CharHandle([], contract=_TTS_TEXT_CONTRACT)
        with pytest.raises(loom.UnsupportedTask, match="voice="):
            _model(handle).text2speech.infer("hi", instruct="female")
        assert handle.calls == []

    def test_the_language_is_the_index_of_a_declared_code(self):
        handle = _transcript()
        _model(handle).text2speech.infer("hi", language="en")
        assert handle.calls[0]["language"] == 2.0
        # Consumed by the driver, not handed to the vocabulary as a tag.
        assert all(lang == "" for lang in getattr(handle, "encode_langs", [""]))

    def test_an_undeclared_language_is_refused_with_the_list(self):
        with pytest.raises(ValueError, match="model.contract"):
            _model(_transcript()).text2speech.infer("hi", language="xx")

    def test_a_call_naming_no_language_speaks_the_files_default(self):
        """Upstream's own default is no language, and in it a short prompt came out as music (2026-11-21);
        the file names the one a call without `language=` speaks (`loom.tts.default_language`)."""
        handle = _transcript(hparams={"tts.reference": "transcript", "tts.instruct": "text",
                                      "tts.default_language": "en"})
        _model(handle).text2speech.infer("hi")
        assert handle.calls[0]["language"] == 2.0

    def test_a_named_language_still_wins_over_the_default(self):
        handle = _transcript(hparams={"tts.reference": "transcript", "tts.instruct": "text",
                                      "tts.default_language": "en"})
        _model(handle).text2speech.infer("hi", language="zh")
        assert handle.calls[0]["language"] == 3.0

    def test_a_file_without_a_default_keeps_the_no_language_mode(self):
        handle = _transcript()
        _model(handle).text2speech.infer("hi")
        assert "language" not in handle.calls[0]

    _DEFAULT_VOICE = {"tts.reference": "transcript", "tts.instruct": "text", "tts.default_instruct": "female"}

    def test_a_call_naming_no_voice_describes_the_files_default(self):
        """OmniVoice's undescribed voice turned "hello world" into music on nearly every seed; "female"
        said it on every one (2026-11-21). The file names that description; a call that names no voice
        at all gets it."""
        handle = _transcript(hparams=self._DEFAULT_VOICE)
        _model(handle).text2speech.infer("hi")
        assert handle.calls[0]["instruct"] == [float(ord(c)) for c in "female"]

    def test_a_named_description_still_wins_over_the_default(self):
        handle = _transcript(hparams=self._DEFAULT_VOICE)
        _model(handle).text2speech.infer("hi", instruct="male, low pitch")
        assert handle.calls[0]["instruct"] == [float(ord(c)) for c in "male, low pitch"]

    def test_a_reference_clip_is_a_voice_so_no_default_description_is_added(self):
        handle = _transcript(hparams=self._DEFAULT_VOICE)
        _model(handle).text2speech.infer("hi", reference=[0.5, -0.5], reference_text="Ok.")
        assert "instruct" not in handle.calls[0]

    def test_a_file_without_a_default_description_keeps_its_own_voice(self):
        handle = _transcript()
        _model(handle).text2speech.infer("hi")
        assert "instruct" not in handle.calls[0]

    def test_a_default_the_file_does_not_declare_is_refused_naming_the_file(self):
        handle = _transcript(hparams={"tts.reference": "transcript", "tts.default_language": "xx"})
        with pytest.raises(ValueError, match="default language"):
            _model(handle).text2speech.infer("hi")


class _TranslateHandle(_FakeHandle):
    """A file whose driver builds a translation prompt (PLaMo 3, loom.cpp ADR-132)."""

    def has_driver(self): return True
    def driver_source(self): return "function translation_prompt(inputs)\n  return {}\nend\n"
    def call(self, fn_name, inputs):
        self.calls.append((fn_name, dict(inputs)))
        return [1.0, 16.0, 5.0]


class TestText2TextTranslate:
    """`text2text.translate`: the host encodes the strings, the FILE assembles the prompt, and the
    ordinary loop generates from it -- no prompt format lives in this package."""

    def _model(self):
        handle = _TranslateHandle([[42, 43]], contract={"task": "text-generation", "input_kind": "text",
                                                         "output_kind": "text", "interface": "text2text"})
        return _model(handle), handle

    def test_the_pieces_go_to_the_driver_and_its_prompt_to_the_loop(self):
        model, handle = self._model()
        out = model.text2text.translate("hi", target_lang="ja", source_lang="en", form="polite",
                                        glossary={"a": "b", "c": "d"}, history=[("x", "y")])
        (fn, inputs), = handle.calls
        assert fn == "translation_prompt"
        assert inputs["text"] == [10.0, 11.0, 12.0] and inputs["target_lang"] == [10.0, 11.0, 12.0]
        # Two strings per glossary entry and per history turn, each three ids in this fake vocabulary.
        assert inputs["glossary_offsets"] == [0.0, 3.0, 6.0, 9.0, 12.0]
        assert inputs["history_offsets"] == [0.0, 3.0, 6.0]
        assert handle.generate_calls[0]["tokens"] == [1, 16, 5]
        assert out == "42|43"

    def test_optional_pieces_left_out_are_not_sent(self):
        model, handle = self._model()
        model.text2text.translate("hi", target_lang="en")
        (_, inputs), = handle.calls
        assert set(inputs) == {"text", "target_lang"}

    def test_a_file_without_the_prompt_refuses(self):
        handle = _FakeHandle([], contract={"task": "text-generation", "input_kind": "text",
                                           "output_kind": "text", "interface": "text2text"})
        with pytest.raises(loom.UnsupportedTask, match="translation_prompt"):
            _model(handle).text2text.translate("hi", target_lang="en")
