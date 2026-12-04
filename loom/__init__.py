"""Python bindings for `loom.cpp <https://github.com/loom-ai-org/loom.cpp>`_.

A loom model is a single GGUF that carries its own graph topologies and its own driver script
alongside its weights, so this package needs no per-architecture code: loading a model registers
whatever topologies the file declares, and running one calls the driver the file shipped with. A
model this library has never heard of works the day the exporter can produce it.

    import loom

    model = loom.Model.from_pretrained("loom-ai-org/lfm2-350m-loom")
    print(model.generate("The capital of France is", max_new_tokens=14))

`generate` is text in and text out: it tokenizes with the vocabulary the GGUF embeds, runs the driver,
and detokenizes the result. `infer` is the layer under it -- the driver's own entry point, whose
arguments are the driver's own, because which inputs a model takes is a property of the model rather
than of this package. `model.driver_source` prints the Lua, whose header comment documents them; that
is the authority, since it is what will actually run.

A model that embeds no vocabulary -- the phoneme-input TTS families take ids a phonemiser produces
outside the engine -- has `model.tokenizer is None` and is driven through `infer` with ids directly.
That is a property of those models, not of TTS: a model that encodes graphemes itself carries its own
table and tokenizes here like any other.
"""
from __future__ import annotations

import codecs
import os
import sys
import warnings
from pathlib import Path, PurePosixPath
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


def _load_msvcp140() -> None:
    """Have `msvcp140.dll` in the process before anything that imports it, on Windows.

    The C++ runtime of every DLL in this package and the backend packages. It comes with the Visual C++
    Redistributable, not with Windows or Python, so the wheel carries a copy for a PC without one. The
    PC's own comes first: a process has one `msvcp140.dll`, shared with every other package in it, and the
    installed one is the one kept up to date. Once loaded, it is found by name, by a backend DLL too.
    """
    import ctypes

    try:
        ctypes.WinDLL("msvcp140.dll")
    except OSError:
        bundled = Path(__file__).resolve().parent / "_msvc" / "msvcp140.dll"
        if bundled.is_file():  # absent from a source build; the import below then says what is missing
            ctypes.WinDLL(str(bundled))


if sys.platform == "win32":
    _load_msvcp140()

from . import _loom
from . import phonemizers
from . import _trust
from ._hub import _require_hub, download, list_files, resolve_filename
from ._trust import trust_key, trusted_keys, untrust_key
from ._interfaces import (ALL_INTERFACES, Audio, AudioClasses, Classification, Codes2Speech,
                          CodecStream, CodesStream, FrameEmbeddings, FrameStream, Interface,
                          MaskFill, MaskFills, SpeechStream,
                          Speech2Class, Speech2Embeddings,
                          Speech2Text, Text2Class, Text2Codes, Text2Embeddings, Text2Speech, Text2Text,
                          TokenClass, TokenEmbeddings, UnsupportedTask)

__all__ = ["Model", "Voice", "Tokenizer", "Transcription", "TextStream", "SpeechStream", "CodesStream", "CodecStream", "FrameStream", "TranscriptStream", "TranscriptUpdate", "LineStream", "Line", "Segment", "Audio", "Classification", "TokenClass",
           "AudioClasses", "FrameEmbeddings", "MaskFill", "MaskFills", "TokenEmbeddings",
           "Interface", "UnsupportedTask", "Text2Text", "Speech2Text", "Text2Speech", "Text2Class",
           "Text2Codes", "Codes2Speech", "Speech2Class", "Speech2Embeddings", "Text2Embeddings",
           "phonemizers", "LoomError", "devices", "contract_of", "download", "__version__",
           "trust_key", "trusted_keys", "untrust_key"]


def _register_backend_paths() -> None:
    """Tell the engine where the ggml backend libraries are.

    This wheel is built with `GGML_BACKEND_DL`: every backend is a shared library loaded at run time,
    including the CPU. That is what lets one arch-tagged wheel serve every accelerator -- an
    accelerator is a separate, small `loom-py-rt-<backend>` package rather than a second copy of
    everything -- but it means nothing at all is available until somebody says where to look.

    ggml's own default is the executable's directory and the current directory. Inside an interpreter
    the executable is `python`, so that default finds nothing and the failure is total rather than
    partial: with no backend loaded there is no CPU either, and every device spec fails. Hence this
    runs at import, before any `Model` can call into device selection.

    Three sources, in the order this project uses everywhere -- the explicit override, then what the
    installation can work out for itself:

    * `$LOOM_BACKEND_DIR`, os.pathsep-separated. For a build tree, a vendored layout, or a backend
      built by hand that no package installed.
    * this package's own directory, which is where the base wheel puts libggml-base.so and the
      per-microarchitecture libggml-cpu-*.so.
    * every `loom_rt_*` package on sys.path -- `loom-py-rt-vulkan` installs `loom_rt_vulkan/` holding
      one libggml-vulkan.so, and `pip install loom-py-rt[vulkan]` is the whole of what a user does.

    Directories are only offered, never required to exist: an accelerator package that is not
    installed is the normal case, not an error.
    """
    for entry in os.environ.get("LOOM_BACKEND_DIR", "").split(os.pathsep):
        if entry:
            _loom.add_backend_search_path(entry)

    _loom.add_backend_search_path(str(Path(__file__).resolve().parent))

    # A directory scan rather than an import or an entry-point lookup, deliberately: it costs no
    # module import, it works the same in an editable install, and a backend package that fails to
    # import for an unrelated reason cannot take the base package down with it.
    seen: set[str] = set()
    for root in sys.path:
        if not root:
            root = os.getcwd()
        try:
            candidates = sorted(Path(root).glob("loom_rt_*"))
        except OSError:  # a sys.path entry that is a zip, a missing directory, or unreadable
            continue
        for candidate in candidates:
            resolved = str(candidate.resolve())
            if candidate.is_dir() and resolved not in seen:
                seen.add(resolved)
                _loom.add_backend_search_path(resolved)


_register_backend_paths()


_POLICIES = ("off", "warn", "require")


def _verify_policy(verify: "bool | str | None") -> str:
    """`verify=` as the engine's policy word (loom.cpp ADR-148): `""` leaves it to `LOOM_VERIFY`."""
    if verify is None:
        return ""
    if verify is True:
        return "require"
    if verify is False:
        return "off"
    if isinstance(verify, str) and verify in _POLICIES:
        return verify
    # A misspelt policy must not quietly become a weaker one, as the engine says of LOOM_VERIFY.
    raise ValueError(f"verify={verify!r}: it is None (LOOM_VERIFY decides), True, False, or one of {_POLICIES}")


def _keys(trusted_keys) -> list[str]:
    """`trusted_keys=` as key lines: None is none, else a line, a `.pub` file, or several."""
    return [] if trusted_keys is None else _trust.key_lines(trusted_keys)


def contract_of(path: str | Path, verify: "bool | str | None" = None, trusted_keys=None) -> dict:
    """What a loom GGUF declares itself to be, read from the file's metadata alone.

    The same dict as :attr:`Model.contract`, and the same code builds it -- but without loading the
    weights. `Model(path).contract` allocates every tensor on a backend and streams the file into it
    first, which for a large model is gigabytes and seconds spent to read a handful of strings that
    sit in the GGUF header, ahead of the tensor data.

    Use it for the question "is this the file I want" -- which task, which modality pair, which door --
    before committing to loading it::

        if loom.contract_of(path)["interface"] == "text2speech":
            model = loom.Model.from_file(path)

    Everything metadata-shaped is there; nothing that needs a weight is, because no weight was read.
    The file's signature is checked first, as for a load; `verify` and `trusted_keys` are
    :meth:`Model.from_file`'s.
    """
    policy = _verify_policy(verify)
    keys = _keys(trusted_keys)
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"no such model file: {resolved}")
    return _loom.contract_of(str(resolved), policy, keys)



def devices() -> list[dict]:
    """Every ggml device this process can see, in registration order.

    One entry per device with `name` (what `Model(device=...)` accepts -- "CPU", "Vulkan0", "CUDA0"),
    `description`, `is_cpu`, and `memory_free`/`memory_total` for devices that report them.

    Worth calling after installing an accelerator package, because "did it work" is now an
    install-time question rather than a build-time one: a `loom-py-rt-vulkan` that resolved to the
    wrong architecture, or a driver too old for the .so, shows up here as a device that simply is not
    listed -- which is otherwise indistinguishable from a slow CPU run.
    """
    return _loom.devices()

try:
    # Read from the installed distribution's metadata rather than restating the number here, which
    # drifted from pyproject.toml's `version` before (this hardcoded "0.1.0" while the package shipped
    # 1.0.0rc0) with nothing to catch it.
    from importlib.metadata import version as _pkg_version
    __version__ = _pkg_version("loom-py-rt")
except Exception:  # editable/source-tree checkout with no installed distribution to read
    __version__ = "0+unknown"

LoomError = _loom.LoomError


@dataclass(frozen=True)
class Voice:
    """A voice file, loaded for one model: its `inputs` are driver inputs by name (for Pocket-TTS,
    `voice_kv`), and its `license` is the recording's, which is not always the model's."""
    name: str
    license: str
    origin: str
    inputs: Mapping[str, Sequence[float]]
    path: Path

    def __repr__(self) -> str:
        return f"<loom.Voice {self.name!r} license={self.license!r}>"


class Model:
    """A loaded loom GGUF: its topologies, its hyperparameters and its driver.

    Construct with :meth:`from_file` for a local path or :meth:`from_pretrained` for a HuggingFace
    repo. The constructor takes an already-opened low-level handle and is not the interesting door.
    """

    def __init__(self, handle: "_loom.Model", path: Path):
        self._handle = handle
        self._path = path
        # Where `from_pretrained` got it, so a voice named but not on disk can be fetched from the same
        # repo and revision. None for a file loaded from disk.
        self._hub: dict | None = None
        self._contract = dict(handle.contract())
        # Every interface is reachable as `model.<name>`, all of them, always -- see the properties
        # attached after this class. Most raise (`_interfaces.Interface` says why that is better than a
        # method that is absent), but "can this model do X" stays a question you can ask.

    # -- construction --------------------------------------------------------------------------

    @classmethod
    def from_file(cls, path: str | os.PathLike, device: str = "",
                  verify: "bool | str | None" = None, trusted_keys=None) -> "Model":
        """Load a GGUF from disk.

        `device` says where it runs: `""` (the default) defers to `$LOOM_DEVICE` and then to
        autodetection, `"cpu"` pins it to the CPU, `"gpu"` demands a GPU or iGPU, `"npu"` demands an
        accelerator with its own memory, and a device name like `"Vulkan0"` names one exactly. Both
        `"gpu"` and `"npu"` raise rather than fall back, and they do not overlap -- `"gpu"` will not
        answer with an accelerator. With no accelerator package installed there is only a CPU to find,
        so the default resolves there and nothing changes.

        The default ranks by what a device IS -- GPU/iGPU, then an accelerator with its own memory,
        then a host-memory accelerator such as BLAS, then the CPU -- rather than by the order ggml
        registered things, which differs between a linked build and the dynamically loaded one this
        wheel ships (see `loom.cpp` BACKLOG.md P4.8b).

        The default also skips a device whose free memory cannot hold the weights -- a second large
        model on an iGPU, say -- and warns with the numbers when it does. A device you NAME is never
        skipped: if the weights do not fit there, this raises before allocating anything.

        `verify` is who-published-it checking for this load (loom.cpp ADR-148). The engine checks the
        file against `<file>.sig` beside it before reading it, and by default loads only files signed
        by a key you trust:

        * `None` (the default): `LOOM_VERIFY` decides, and its default is `"require"`.
        * `False`: no check, for a file you trust -- your own export, say. The same as `"off"`.
        * `True`: only a file signed by a trusted key, whatever `LOOM_VERIFY` says. The same as `"require"`.
        * `"warn"`: an unsigned file, or one by a key you do not trust, loads with a warning; a file that
          does not match its signature is still refused.

        `trusted_keys` are publishers' keys trusted for this load, besides the ones this machine trusts
        (see :func:`loom.trust_key`): a `.pub` line (`ed25519 <base64 key> [name]`), a `.pub` file, or a
        list of either.

        Both hold for this load and the voice files this model loads, and nothing else: another load, on
        this thread or another, still gets `LOOM_VERIFY` and the machine's keys.
        """
        return cls._open(path, device, _verify_policy(verify), _keys(trusted_keys), origin="")

    @classmethod
    def _open(cls, path, device: str, policy: str, keys: list[str], origin: str) -> "Model":
        resolved = Path(path).expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"no such model file: {resolved}")
        handle = _loom.Model(str(resolved), device, policy, keys, origin)
        # A warning rather than silence: the caller asked for the best device and got a slower one.
        note = handle.device_selection_note()
        if note:
            warnings.warn(note, RuntimeWarning, stacklevel=2)
        return cls(handle, resolved)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        filename: str | None = None,
        revision: str = "main",
        cache_dir: str | os.PathLike | None = None,
        token: str | None = None,
        device: str = "",
        verify: "bool | str | None" = None,
        trusted_keys=None,
    ) -> "Model":
        """Download a GGUF from a HuggingFace repo and load it.

        `filename` may be omitted when the repo holds exactly one `.gguf`, which is the shape a
        single-model repo has; when it holds several, the error lists them rather than guessing, since
        picking one for you is how somebody ends up benchmarking a quantisation they did not choose.

        `device`, `verify` and `trusted_keys` are :meth:`from_file`'s. The file's signature is downloaded
        with it either way, and a key trusted for `hf://<repo_id>/*` vouches for it.

        **A third party's key is pinned on first use** (loom.cpp ADR-149). Under `require`, for a repo
        outside loom-ai-org and with no `trusted_keys` given, the repo's own `*.pub` is trusted for that
        repo the first time, with a warning, and recorded in the user's trusted-keys file. From then on a
        key there that was not pinned is refused before anything is downloaded: a repo whose key changes
        may have been taken over. `trusted_keys` skips this.
        """
        policy = _verify_policy(verify)  # a bad value fails before the download, not after it
        keys = _keys(trusted_keys)
        hub = _require_hub()
        filename = resolve_filename(hub, repo_id, filename, revision, token)
        if trusted_keys is None and _trust.effective_policy(policy) == "require":
            _trust.pin_repo_keys(hub, repo_id, revision, cache_dir, token)
        path = download(repo_id, filename=filename, revision=revision, cache_dir=cache_dir, token=token)
        model = cls._open(path, device, policy, keys, origin=f"hf://{repo_id}/{filename}")
        # The snapshot's root, so a voice found in it is known to come from the repo (its origin).
        root = path.parents[len(PurePosixPath(filename).parts) - 1]
        model._hub = dict(repo_id=repo_id, revision=revision, cache_dir=cache_dir, token=token, root=root)
        return model

    # -- what the file says about itself -------------------------------------------------------

    @property
    def architecture(self) -> str:
        """The `loom.architecture` this GGUF declares -- what the exporter called it.

        A per-MODEL name, and deliberately not what anything here dispatches on: code keyed to it would
        be a table of architecture names living in this package, which is the one thing loom-py is not
        allowed to grow. :attr:`task` and :attr:`contract` are what the high-level doors read.
        """
        return self._handle.architecture()

    @property
    def contract(self) -> dict:
        """What this file says it IS: its task, the modality pair it maps between, and the facts a host
        needs to call it -- sample rate, fixed clip length, whether it can encode text itself.

        `contract["declared"]` is False for a GGUF exported before models stated any of this, which is
        most of them today. That is not an error and not a gap to fill by guessing: the high-level
        interfaces below stay unavailable and the low-level API is unchanged, which is exactly what such
        a file supports.
        """
        return dict(self._contract)

    @property
    def task(self) -> str:
        """The canonical task this model was exported under -- `"text-generation"`,
        `"automatic-speech-recognition"`, `"text-to-speech"` -- or `""` when the file declares none."""
        return self._contract.get("task", "")

    @property
    def capabilities(self) -> tuple:
        """The names of the interfaces this model actually answers to, usually exactly one.

        The same information the interfaces give by raising, without having to call one to find out.
        Empty for a file that declares no contract.
        """
        return tuple(cls.name for cls in ALL_INTERFACES if getattr(self, cls.name).supported)

    @property
    def topologies(self) -> list[str]:
        """Every graph topology the file declares, by name."""
        return list(self._handle.topologies())

    @property
    def has_driver(self) -> bool:
        """Whether the file carries a driver script. Without one it can be inspected but not run."""
        return self._handle.has_driver()

    @property
    def driver_source(self) -> str:
        """The embedded Lua, verbatim. Its header comment documents the inputs `infer` accepts."""
        return self._handle.driver_source()

    @property
    def device(self) -> str:
        """The ggml device this session resolved to -- `"CPU"`, `"Vulkan0"`, ...

        Worth reading even when you did not choose one: the default is "decide for me".
        """
        return self._handle.device_name()

    @property
    def device_description(self) -> str:
        """That device in words, e.g. `"AMD Radeon Vega 3 Graphics (RADV RAVEN2)"`."""
        return self._handle.device_description()

    @property
    def path(self) -> Path:
        return self._path

    # -- voices --------------------------------------------------------------------------------

    @property
    def voices(self) -> list[str]:
        """The voices this model can use by NAME: the ones the file carries (`contract["voices"]`, the
        first being what it uses when you name none), then the voice files in a `voices/` directory
        beside it -- and, for a model from :meth:`from_pretrained`, in its repo's `voices/`.

        Empty for a model whose voice is not something you pick this way."""
        names = list(self._contract.get("voices") or [])
        if self._handle.takes_voice_files():
            found = {p.stem for p in (self._path.parent / "voices").glob("*.gguf")}
            if self._hub is not None:
                found |= {Path(n).stem for n in list_files(self._hub["repo_id"], "voices/",
                                                           self._hub["revision"], self._hub["token"])
                          if n.endswith(".gguf")}
            names += sorted(found - set(names))
        return names

    def voice(self, voice: "str | os.PathLike | Voice") -> "Voice":
        """A voice file loaded for THIS model (loom.cpp ADR-045), by path or by name.

        A name is looked up as `voices/<name>.gguf` beside the model file, then -- for a model from
        :meth:`from_pretrained` -- in its repo, downloaded to the same place. The engine refuses a file
        made for other weights: a voice is the model's own state after hearing the speaker, and it only
        fits the weights that produced it.

        Its signature is checked under the `verify` the model was loaded with.
        """
        if isinstance(voice, Voice):
            return voice
        if not self._handle.takes_voice_files():
            raise ValueError(
                f"{self._path.name} takes no voice files (it declares no voice fingerprint); "
                f"its voices, if it has several, are chosen through its own driver inputs")
        path = Path(voice).expanduser()
        if not path.is_file():
            name = str(voice)
            if os.sep in name or "/" in name or name.endswith(".gguf"):
                raise FileNotFoundError(f"no such voice file: {path}")
            path = self._path.parent / "voices" / f"{name}.gguf"
            if not path.is_file() and self._hub is not None:
                path = download(self._hub["repo_id"], filename=f"voices/{name}.gguf",
                                revision=self._hub["revision"], cache_dir=self._hub["cache_dir"],
                                token=self._hub["token"])
            if not path.is_file():
                raise FileNotFoundError(
                    f"no voice {name!r} for {self._path.name}: looked for {path}. "
                    f"Available by name: {self.voices or 'none'}")
        origin = ""  # its own path, unless it is in the snapshot of the repo the model came from
        if self._hub is not None and self._hub.get("root") is not None:
            try:
                origin = f"hf://{self._hub['repo_id']}/{path.relative_to(self._hub['root']).as_posix()}"
            except ValueError:
                pass
        loaded = self._handle.load_voice(str(path), origin)
        return Voice(name=loaded["name"] or path.stem, license=loaded["license"],
                     origin=loaded["origin"], inputs=dict(loaded["inputs"]), path=path)

    def hparam(self, key: str, kind: str = "u32") -> Any:
        """One `loom.*` hyperparameter, by the type the GGUF stored it as.

        The type is explicit because GGUF's is: a key written as u32 and read as f32 is an error the
        engine raises, and guessing here would only move that error somewhere less clear.
        """
        readers = {"u32": self._handle.hparam_u32, "f32": self._handle.hparam_f32,
                   "str": self._handle.hparam_str}
        if kind not in readers:
            raise ValueError(f"unknown hparam kind {kind!r}; expected one of {sorted(readers)}")
        return readers[kind](key)

    # -- text in, text out ---------------------------------------------------------------------

    @property
    def tokenizer(self) -> "Tokenizer | None":
        """The vocabulary this GGUF embeds, or None if it carries none.

        None is the honest answer for the phoneme-input TTS families (Matcha, VITS, Kokoro,
        StyleTTS2): they consume phoneme ids that a phonemiser produces outside the engine, so there
        is no vocabulary in the file to encode text with. It is NOT true of every TTS model -- one
        that encodes graphemes directly, such as Supertonic, carries its own table and reads back
        here like any other vocabulary. See :meth:`generate` for what that means in practice.
        """
        return Tokenizer(self._handle) if self._handle.has_tokenizer() else None

    def tokenize(self, text: str, lang: str | None = None) -> list[int]:
        """Text to token ids, using the model's own embedded vocabulary.

        `lang` is accepted only by a vocabulary that tags its input by language (Supertonic wraps
        text in `<lang>...</lang>` before looking codepoints up); passing one to any other family is
        an error rather than a silently dropped argument. Omit it and the model's own declared
        default is used -- `model.tokenizer.default_lang`, which the export writes into the file.
        """
        return list(self._handle.encode(text, "" if lang is None else lang))

    def detokenize(self, ids: Sequence[float | int]) -> str:
        """Token ids back to text. Floats are accepted because floats are what `infer` returns."""
        return self._handle.decode([int(i) for i in ids])

    @property
    def chat_roles(self) -> list[str]:
        """The message roles this checkpoint's chat template can express, or [] if it has none.

        Empty for a base model, and for any GGUF exported before 1.0.0-rc7. **Not always all three**:
        Gemma 3's template folds a system message into the text of the first user turn rather than
        emitting a block for it, so it declares `["user", "assistant"]` and passing it a system message
        is an error rather than a silently dropped argument.
        """
        return list(self._handle.chat_roles())

    def apply_chat_template(
        self,
        messages: Sequence[tuple[str, str]] | Sequence[dict],
        add_generation_prompt: bool = True,
    ) -> str:
        """A conversation as the prompt text this checkpoint was trained on.

        `messages` is `[("user", "..."), ("assistant", "...")]`, or the `{"role": ..., "content": ...}`
        dicts `transformers` uses -- both, because a caller moving code across should not have to
        rewrite the data.

        `add_generation_prompt` appends the opening of the reply the model is being ASKED for, which is
        what turns a transcript into a question. Leave it on unless you are building a training-shaped
        transcript.

        The template itself is data in the GGUF, reduced from the checkpoint's own Jinja at export time
        and verified there against `apply_chat_template`; this package renders no Jinja and carries no
        per-model strings.
        """
        pairs = [(m["role"], m["content"]) if isinstance(m, dict) else (m[0], m[1]) for m in messages]
        return self._handle.apply_chat_template(pairs, bool(add_generation_prompt))

    def chat(
        self,
        messages: str | Sequence[tuple[str, str]] | Sequence[dict],
        max_new_tokens: int = 256,
        **options,
    ) -> str:
        """Ask the model something, in the format it was instruction-tuned on.

        A bare string is the user's turn. Anything else is the whole conversation.

        This is `generate` with the template applied, and applying it is not optional cosmetics: an
        instruction-tuned model given an un-templated prompt behaves like a base model and continues in
        the prompt's own format, which reads exactly like it is repeating you back.

        Sampling and stopping follow the same rules as `generate` -- the checkpoint's own
        `generation_config.json` unless you name something else.
        """
        if isinstance(messages, str):
            messages = [("user", messages)]
        return self.generate(self.apply_chat_template(messages, add_generation_prompt=True),
                             max_new_tokens=max_new_tokens, **options)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        eos_token: int | None = None,
        *,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        **inputs: float | int | Sequence[float],
    ) -> str:
        """Text in, text out: tokenize, run the driver, detokenize.

        The same call as ``model.text2text.infer(prompt)``, which is the door this package now names
        every task's end-to-end entry by. Kept because it shipped -- it is public API as of 1.0.0-rc3
        and removing it would break installed code for a rename -- and because for the one task it was
        written for it reads better than the general form.

        The LOOP is the engine's (`loom::text::generate`), not this package's. A Python one lived here
        and was correct, and was still a second copy of a per-task loop: `loom_cli`'s differed in three
        ways -- it ran to the token ceiling with no end-of-sequence stop, took the first element of a
        list return where the new token is the last, and silently rewrote any id >= 65536 to 0. Nothing
        but coincidence kept the two in step, and nothing would have caught them diverging further.

        `eos_token` defaults to the model's own stop SET -- `tokenizer.ggml.eos_token_ids`, which for an
        instruction-tuned checkpoint holds both its base end-of-text and the id a chat turn ends on --
        so generation stops where the checkpoint says it should. Naming one replaces the set rather than
        joining it: "stop here" is an instruction.

        `temperature`/`top_k`/`top_p` default to what the checkpoint's own `generation_config.json`
        declared, which for most models is greedy. `seed` makes a sampled generation reproducible.

        Extra keyword arguments are forwarded to the driver verbatim, for a model whose `infer` takes
        more than tokens.
        """
        return self.detokenize(self.generate_ids(
            self.tokenize(prompt), max_new_tokens=max_new_tokens, eos_token=eos_token,
            temperature=temperature, top_k=top_k, top_p=top_p, seed=seed, **inputs))

    def generate_ids(
        self,
        tokens: Sequence[int],
        max_new_tokens: int = 64,
        eos_token: int | None = None,
        *,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        **inputs: float | int | Sequence[float],
    ) -> list[int]:
        """The token ids `generate` produces, without the encode/decode either side.

        Separate because the ids are sometimes the answer -- comparing against a reference decode, or
        feeding a model whose vocabulary this package cannot read.
        """
        # -2 is "ask the file", which is how the engine distinguishes a caller who named no stop token
        # from one who passed -1 to mean "do not stop early" -- the generated drivers' own reading of a
        # negative eos, and a distinction a single sentinel could not carry.
        return list(self._handle.generate(
            [int(t) for t in tokens], int(max_new_tokens),
            -2 if eos_token is None else int(eos_token),
            {k: _as_value(k, v) for k, v in inputs.items()},
            # None all the way down: unset means "decode the way this checkpoint says to", and a
            # checkpoint that says nothing decodes greedily. A default filled in here would silently
            # overrule every file for every caller who named nothing.
            None if temperature is None else float(temperature),
            None if top_k is None else int(top_k),
            None if top_p is None else float(top_p),
            None if seed is None else int(seed)))

    # -- running it ----------------------------------------------------------------------------

    def infer(self, **inputs: float | int | Sequence[float]) -> list[float] | float:
        """Call the model's own driver.

        Keyword arguments become the driver's `inputs` table, so which ones are accepted is a property
        of the model -- `waveform` and `audio_samples` for a speech model, `tokens` for a text one.
        Numbers pass through as numbers; anything sequence-like is flattened to an array of floats,
        which is what the bridge marshals.

        Returns whatever the driver returns: a list for a token sequence or a waveform, a float for a
        single value.

        This is the RAW call and stays raw: one driver invocation, your inputs, no interpretation. For
        speech, `transcribe` is almost certainly what you want -- a model whose graph is built at one
        clip length (Whisper) needs its audio windowed and its decode arguments supplied, and doing
        that yourself is the thing `transcribe` exists to save you.
        """
        return self.call("infer", inputs)

    def transcribe(
        self,
        waveform: Sequence[float],
        *,
        language: str | None = None,
        task: str | None = None,
        target_language: str | None = None,
        timestamps: bool = False,
        condition_on_previous: bool = True,
    ) -> "Transcription":
        """Transcribe a waveform, with everything a long file needs.

        This is the engine's own transcription loop -- the same one `loom_cli` runs, not a reduced
        version of it. Audio for a model whose graph is built at one clip length is windowed and
        zero-padded; each window is decoded with the driver's early stop armed; the output is split
        into timestamped segments; and **the next window starts where the model closed its last
        segment** rather than a fixed stride on, so an utterance straddling a window edge is
        re-decoded whole instead of arriving as two fragments.

        `waveform` is mono floats in [-1, 1] at the rate the model expects -- 16 kHz for every ASR
        family exported so far.

        `language` and `task` are NAMES -- `"en"`, `"translate"` -- not token ids. The engine resolves
        them against the vocabulary the GGUF embeds, which is the only thing that can: `<|en|>` is a
        vocabulary entry, and a caller has no way to look up its id. Leaving them None omits the
        argument, which is how a driver is told to detect or fall back to its own default rather than
        being handed one; naming something this model does not have raises, rather than quietly
        transcribing as if you had not asked.

        `target_language` is the language to WRITE, for a model that chooses it separately from the one
        it hears (Canary: `language="de", target_language="en"` translates German speech into English).
        None leaves it to the model's own default -- English, for Canary. A model that cannot choose
        raises when one is named, rather than answering in its own language.

        Returns a `Transcription`: `.text` for the joined transcript, `.segments` for timed spans.
        """
        options: dict[str, Any] = {"timestamps": timestamps,
                                   "condition_on_previous": condition_on_previous}
        if language is not None:
            options["language"] = str(language)
        if task is not None:
            options["task"] = str(task)
        if target_language is not None:
            options["target_language"] = str(target_language)
        raw = self._handle.transcribe([float(x) for x in waveform], options)
        # An argument this file has nothing to select with was IGNORED rather than refused -- `language`
        # on a monolingual checkpoint names exactly what it was always going to do. A warning rather
        # than an exception, because the call is correct and its result is what was asked for; a
        # warning rather than silence, because the caller clearly believed the argument did something.
        # A request the model cannot SERVE (a language a multilingual file lacks, `translate` on a file
        # with no task tokens) still raises from the engine.
        for message in raw.get("warnings", ()):
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        return Transcription(
            text=raw["text"],
            segments=[Segment(**s) for s in raw["segments"]],
            windows=int(raw["windows"]),
            timestamped=bool(raw["timestamped"]),
        )

    def generate_stream(
        self,
        prompt: str | Sequence[int],
        max_new_tokens: int = 64,
        eos_token: int | None = None,
        *,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        per_pull: int = 1,
        **inputs: float | int | Sequence[float],
    ) -> "TextStream":
        """`generate`, handed back as it is drawn: iterate it for each new piece of text.

            for piece in model.generate_stream("Once upon a time"):
                print(piece, end="", flush=True)

        The engine's `GenerationStream` (loom.cpp ADR-099): greedy or seeded, the ids are exactly
        `generate`'s with the same arguments. `prompt` may be text or token ids. `per_pull` is how many
        tokens each step of the iteration draws. Each stream is independent of the others on this
        model and of one-pass calls between its steps; how their caches are kept apart is
        `stream_caches`.

        Raises `RuntimeError` on a file whose loop runs inside one call and has no stream functions --
        one exported before them; `can_stream_tokens` asks first.
        """
        tokens = self.tokenize(prompt) if isinstance(prompt, str) else [int(t) for t in prompt]
        handle = self._handle.open_token_stream(
            tokens, int(max_new_tokens), -2 if eos_token is None else int(eos_token),
            {k: _as_value(k, v) for k, v in inputs.items()},
            None if temperature is None else float(temperature),
            None if top_k is None else int(top_k),
            None if top_p is None else float(top_p),
            None if seed is None else int(seed))
        decode = self._handle.decode_bytes if self.tokenizer is not None else None
        return TextStream(handle, decode, per_pull=int(per_pull))

    def chat_stream(self, messages: str | Sequence[tuple[str, str]] | Sequence[dict],
                    max_new_tokens: int = 256, **options) -> "TextStream":
        """`chat`, streamed: the template applied, then `generate_stream`."""
        if isinstance(messages, str):
            messages = [("user", messages)]
        return self.generate_stream(self.apply_chat_template(messages, add_generation_prompt=True),
                                    max_new_tokens=max_new_tokens, **options)

    @property
    def eos_token_ids(self) -> list[int]:
        """The ids generation stops on, from the file (`tokenizer.ggml.eos_token_ids` or its single id)."""
        return [int(i) for i in self._handle.eos_token_ids()]

    @property
    def can_translate(self) -> bool:
        """Whether this file's driver builds a translation prompt (`text2text.translate`, ADR-132)."""
        try:
            return self.has_driver and "function translation_prompt(" in (self.driver_source or "")
        except AttributeError:      # a handle that cannot say (an older extension, a test double)
            return False

    @property
    def can_stream_tokens(self) -> bool:
        """Whether `generate_stream` can run this file: its driver has the stream functions, or draws
        one token per call already."""
        return bool(self._handle.can_stream_tokens())

    @property
    def can_stream_speech(self) -> bool:
        """Whether this file's driver hands its audio back a piece at a time (loom.cpp ADR-100), so
        `text2speech.stream` is cut by the model and exact. Without it the stream is cut by sentence."""
        return bool(self._handle.can_stream_speech())

    def _open_codec_stream(self, inputs: Mapping[str, Any]):
        return self._handle.open_codec_stream({k: _as_value(k, v) for k, v in inputs.items()})

    def _open_speech_stream(self, inputs: Mapping[str, Any]):
        return self._handle.open_speech_stream({k: _as_value(k, v) for k, v in inputs.items()})

    @property
    def stream_caches(self) -> str:
        return getattr(self, "_stream_caches", "auto")

    @stream_caches.setter
    def stream_caches(self, mode: str) -> None:
        """How streams on this model keep their rows of its KV and conv caches apart (loom.cpp ADR-099):
        ``"park"`` copies a stream's rows out while another runs, ``"per-stream"`` gives each stream a
        cache of its own, ``"auto"`` (the default) does the second on a discrete GPU and the first
        elsewhere. Set it before opening streams."""
        self._handle.set_stream_caches(str(mode))
        self._stream_caches = str(mode)

    @property
    def hold_compute_buffers(self) -> bool:
        return getattr(self, "_hold_compute_buffers", False)

    @hold_compute_buffers.setter
    def hold_compute_buffers(self, hold: bool) -> None:
        """Keep every module's compute buffer at its largest size instead of shrinking it after a
        stretch of smaller calls (loom.cpp ADR-072). A server that alternates long and short requests
        wants this: a buffer given back has to be faulted in again by the next long one, which on an LM
        is each request's prefill. Off by default. Applies to modules that have not run yet too."""
        if not isinstance(hold, bool):
            raise TypeError(f"hold_compute_buffers takes True or False, not {type(hold).__name__}")
        self._handle.hold_compute_buffers(hold)
        self._hold_compute_buffers = hold

    def release_compute_buffers(self) -> None:
        """Give every module's compute buffer back now, e.g. before a host goes idle. The weights, the
        caches and anything a stream keeps are untouched; the next call rebuilds at the size it needs."""
        self._handle.release_compute_buffers()

    @property
    def compute_buffer_bytes(self) -> int:
        """Bytes every module's compute buffer holds right now: the model's working memory beyond its
        weights and caches."""
        return int(self._handle.compute_buffer_bytes())

    @property
    def can_stream(self) -> bool:
        """Whether this file's driver has a live path (`stream_open` / `stream_feed` /
        `stream_finish`), which `stream()` needs. False for every file exported before streaming, whose
        one-pass doors are unchanged, and for a model that is not speech2text: an LM has the same three
        functions for its token stream (`can_stream_tokens`)."""
        return bool(self._handle.can_stream()) and self.speech2text.supported

    @property
    def can_stream_frames(self) -> bool:
        """Whether `speech2class.stream()` / `speech2embeddings.stream()` can open (loom.cpp ADR-106): the
        driver has its live path and the file answers per frame."""
        if not (bool(self._handle.can_stream()) and self.contract.get("input_kind") == "audio"):
            return False
        return self.contract.get("output_granularity") == "frame" and (
            self.speech2class.supported or self.speech2embeddings.supported)

    def frame_stream(self, **options: Any) -> "FrameStream":
        """A live frame classifier or embedder (`FrameStream`); `speech2class.stream()` and
        `speech2embeddings.stream()` land here. The engine's `FrameStream` refuses a clip model, a file
        without a declared row width and one with no live path, each by name. `options` go to the driver's
        `stream_open`; a file ignores one it does not read."""
        return FrameStream(self._handle.open_frame_stream({k: _as_value(k, v) for k, v in options.items()}))

    def line_stream(self, vad: "Model", *, language: str | None = None, task: str | None = None,
                    **options: Any) -> "LineStream":
        """Any recogniser live in Moonshine's VAD lines (loom.cpp ADR-127): `vad` (silero-vad with its live
        door) cuts the audio into lines, and this model's one pass re-transcribes each line a push touches.
        `options` are the loop's numbers, Moonshine's defaults: `update_seconds` (0.5), `threshold` (0.5),
        `window_seconds` (0.5), `max_line_seconds` (15; upstream's fade closes a line of continuous speech
        at about 10 s), `look_behind` (8192 samples), `decode_incomplete` (True), `max_tokens_per_second`
        (0: the model's own budget; 6.5 is Moonshine's per line). `language`/`task` as `transcribe` takes
        them, for every line."""
        if not self.speech2text.supported:
            raise self.speech2text._unsupported()
        return LineStream(self._handle.open_line_stream(vad._handle, {k: float(v) for k, v in options.items()},
                                                        language or "", task or ""))

    def stream(self, *, language: str | None = None, **options: Any) -> "TranscriptStream":
        """Open a live transcription: push audio as it arrives, read the transcript as it grows.

        `language` is a name, as `transcribe` takes it (Nemotron 3.5 ASR: `"de-DE"`, `"auto"`); the
        engine resolves it from the file's declared table and refuses one the file does not declare.
        Omitted, the file decodes with its own default.

        `options` go to the driver's `stream_open`: a re-decoding file takes `update_seconds`, how much new
        audio waits for each decode (Moonshine streaming: 0.5 s by default). It is a cost knob -- the
        transcript at `finish` does not depend on it -- and a file ignores an option it does not read.
        Nemotron-Labs-Unified-ASR takes its streaming mode's `left_seconds`, `chunk_seconds` and
        `right_seconds` (5.6, 0.56, 0.56 by default; latency is chunk + right, from 0.16 s): those do
        change the transcript, as they do in NeMo's own streaming. Parakeet TDT and RNN-T take the same
        three, at NeMo's streaming script's defaults (10, 2, 2; loom.cpp ADR-122); below about 1 s of
        right context NeMo's own stream of these offline models falls apart, and so does this one.
        Conformer-CTC and Citrinet stream as NeMo's `FrameBatchASR` does (loom.cpp ADR-123):
        `chunk_seconds` of mel at a time into a `total_seconds` buffer (1.6 and 4 by default; the
        latency is about chunk + (total - chunk) / 2); the transcript is NeMo's buffered one, not the
        one pass's. Canary streams as NeMo's AED streaming script does (loom.cpp ADR-124): the same
        `left_seconds`/`chunk_seconds`/`right_seconds` (10, 2, 2) and `policy`, 0 for wait-k (one
        token a chunk, the rest at the end; NeMo's default) or 1 for AlignAtt (tokens as the decoder's
        attention moves past them, a phrase a chunk); `language`/`target_language` as `transcribe`
        takes them. Its prompt is NeMo's streaming one, so the text opens with `<|emo:undefined|>`
        as NeMo's does.
        Qwen3-ASR and oruk-loop stream the
        way upstream's `streaming_transcribe` does (loom.cpp ADR-121): every `update_seconds` (2 s) all
        the audio so far is re-decoded, from the third update with the previous answer minus its last
        `unfixed_tokens` (5) ids as the start of the reply (`unfixed_chunks`, 2, updates go without).
        Only the encoder's 8 s window still filling is re-encoded; the transcript so far is re-read at
        every update, so an update still costs more late in a stream than early. The stream is refused
        once it outgrows the decoder's cache (about four minutes for Qwen3-ASR, 45 s for oruk-loop):
        split it at a pause. The cadence changes the transcript.
        HuBERT, data2vec-audio and wav2vec 2.0 CTC files stream the way the transformers ASR pipeline
        chunks them (loom.cpp ADR-126): `chunk_seconds` of raw audio (4 by default) overlapping by
        `stride_seconds` each side (a sixth of the chunk; or `left_stride_seconds`/`right_stride_seconds`),
        each chunk's middle decoded once a sample past its end arrives. The transcript is
        `pipeline(chunk_length_s=..., stride_length_s=...)`'s, which at short chunks is not the one pass's.
        Whisper streams as ufal's SimulStreaming does (loom.cpp ADR-128): every `chunk_seconds` (1.2) of
        audio joins a 30 s buffer and the decoder re-reads what it has committed, then decodes until a
        token's attention is within `frame_threshold` frames (25, 0.5 s) of the audio's end;
        `rewind_threshold` (200 frames) is SimulStreaming's own; `language` as `transcribe` takes it
        (English by default). Any recogniser streams in VAD lines with `speech2text.stream(vad=...)`
        (`line_stream`, loom.cpp ADR-127).

        The engine's own `TranscriptionStream`, the same one `loom_cli --stream` runs. Each stream's
        state -- caches, cursors, audio not yet decoded -- is the engine's and belongs to that stream
        alone (loom.cpp ADR-098), so several streams on one `Model` are independent, and a one-pass
        `transcribe` between two pushes disturbs none of them.

        Raises `RuntimeError` when the file has no live path; `can_stream` asks first.
        """
        if not self.speech2text.supported:
            # An LM has `stream_open` too, for its tokens; the transcript door would feed it audio.
            raise self.speech2text._unsupported()
        # A file exported before the contract carried a rate was read at 16 kHz, as `transcribe` assumes.
        rate = int(self.contract.get("sample_rate") or 0) or 16000
        return TranscriptStream(self._handle.open_stream({k: _as_value(k, v) for k, v in options.items()},
                                                         language or ""),
                                sample_rate=rate)

    def classify(self, tokens: Sequence[int], *, strip_special: bool = True,
                 **driver_inputs: Any) -> "Classification":
        """Label already-encoded tokens, one declared class each.

        The ids door, matching `generate_ids` beside `generate`: `model.text2class.infer("...")`
        encodes for you and lands here. What this adds over `infer` is the file's own label NAMES and
        the decision about the framing tokens -- both of which are the engine's
        (`loom::text::classify`), so the two front ends cannot disagree about either.

        Returns a `Classification`: the labelled tokens, and the label set they were chosen from.
        """
        ids = [int(t) for t in tokens]
        raw = self._handle.classify(ids, bool(strip_special),
                                    {k: _as_value(k, v) for k, v in driver_inputs.items()})
        return Classification(
            tokens=[TokenClass(token=int(entry["token"]), label_id=int(entry["label_id"]),
                                label=entry["label"], piece=self.detokenize([entry["token"]]))
                    for entry in raw],
            labels=list(self._contract.get("labels") or []),
        )

    def fill_mask(self, tokens: Sequence[int], *, top_k: int = 5) -> "MaskFills":
        """The `top_k` likeliest tokens for each mask in already-encoded `tokens`, for a masked language
        model. `model.text2class.infer("... [MASK] ...")` encodes for you and lands here.

        Which ids are masks, and the cut of the answer into candidates, are the engine's
        (`loom::text::fill_mask`).
        """
        ids = [int(t) for t in tokens]
        if isinstance(top_k, bool) or int(top_k) != top_k or top_k < 1:
            raise ValueError(f"top_k is a count of candidates per mask, got {top_k!r}")
        fills, filled = [], list(ids)
        for position, candidates in self._handle.fill_mask(ids, int(top_k)):
            fills.append(MaskFill(position=int(position), candidates=[
                (self.detokenize([token]), float(p), int(token)) for token, p in candidates]))
            filled[position] = int(candidates[0][0])
        # The framing the encode added is not part of the caller's sentence.
        bos = self._handle.kv_i32("tokenizer.ggml.bos_token_id", -1)
        sep = self._handle.kv_i32("tokenizer.ggml.seperator_token_id", -1)
        if filled and filled[0] == bos:
            filled = filled[1:]
        if filled and filled[-1] == sep:
            filled = filled[:-1]
        return MaskFills(fills=fills, text=self.detokenize(filled))

    def embed_text(self, tokens: Sequence[int]) -> "TokenEmbeddings":
        """The encoder's rows for already-encoded `tokens`, one vector each --
        `model.text2embeddings.infer("...")` encodes for you and lands here."""
        ids = [int(t) for t in tokens]
        raw = self._handle.embed_text(ids)
        dim, flat = int(raw["dim"]), raw["values"]
        return TokenEmbeddings(rows=[list(flat[r * dim:(r + 1) * dim]) for r in range(raw["n_rows"])],
                               tokens=ids, dim=dim)

    def classify_audio(self, waveform: Sequence[float]) -> "AudioClasses":
        """Run an audio classifier over one clip and shape its answer by the file's contract.

        `model.speech2class.infer(waveform)` lands here. The engine (`loom::audio::classify`) cuts the
        driver's flat answer into rows of the declared labels and refuses one that is not whole rows;
        this only turns the rows into lists.
        """
        raw = self._handle.classify_audio([float(x) for x in waveform])
        width = len(raw["labels"])
        flat = raw["probabilities"]
        return AudioClasses(
            granularity=raw["granularity"], labels=list(raw["labels"]),
            probabilities=[list(flat[r * width:(r + 1) * width]) for r in range(raw["n_rows"])],
            frame_rate=float(raw["frame_rate"]), frame_offset=float(raw["frame_offset"]),
        )

    def embed(self, waveform: Sequence[float]) -> "list[float] | FrameEmbeddings":
        """Run an audio embedder over one clip -- `model.speech2embeddings.infer(waveform)` lands here.

        The engine (`loom::audio::embed`) cuts the driver's flat answer into rows of the file's declared
        `embedding_dim` and refuses one that is not whole rows. A `clip` file's one row comes back as
        the bare vector, as it always has (a published card depends on it); a `frame` file's rows come
        back as a `FrameEmbeddings`, which carries the time each row starts at (ADR-062's 2026-10-08
        amendment).
        """
        raw = self._handle.embed([float(x) for x in waveform])
        flat = raw["values"]
        if raw["granularity"] != "frame":
            return list(flat)
        dim = int(raw["dim"])
        return FrameEmbeddings(
            rows=[list(flat[r * dim:(r + 1) * dim]) for r in range(raw["n_rows"])], dim=dim,
            frame_rate=float(raw["frame_rate"]), frame_offset=float(raw["frame_offset"]),
        )

    def call(self, fn_name: str, inputs: Mapping[str, Any]) -> list[float] | float:
        """`infer` by another name, for a model whose driver exposes more than one entry point."""
        return self._handle.call(fn_name, {k: _as_value(k, v) for k, v in inputs.items()})

    def __repr__(self) -> str:
        vocab = self._handle.tokenizer_kind() or "none"
        return (f"<loom.Model {self.architecture!r} topologies={self.topologies} "
                f"driver={'yes' if self.has_driver else 'no'} tokenizer={vocab} "
                f"path={self._path.name!r}>")


@dataclass(frozen=True)
class Segment:
    """One span of a transcript, in whole-file seconds.

    `closed` is False for text the model had not finished when a window ran out: real transcript, but
    its `end` is the window edge rather than a boundary the model chose -- which matters if you are
    using these times for anything but display.
    """
    start: float
    end: float
    text: str
    closed: bool


@dataclass(frozen=True)
class Transcription:
    """What `Model.transcribe` returns.

    `text` is the segments joined, which is what most callers want. `segments` is there because
    discarding the times would be throwing away something the model computed -- subtitles and seeking
    need them, and re-deriving them is impossible after the fact.

    `timestamped` is False when the model exposes no timestamp tokens at all: the segments are then
    window slices rather than boundaries the model chose, and the long-form seek degrades to fixed
    cuts. Worth checking before trusting the times.
    """
    text: str
    segments: list[Segment]
    windows: int
    timestamped: bool


@dataclass(frozen=True)
class TranscriptUpdate:
    """What one `TranscriptStream.push` or `finish` returns.

    `delta` is the text this call added and `text` the whole transcript so far. `revised` is set when
    earlier text changed, and `delta` is then the whole of `text`. A transducer's emissions are final, so
    it is False for those files; an encoder-decoder that re-decodes as audio arrives (Moonshine streaming,
    loom.cpp ADR-106) revises, and its text at `finish` is the one-pass transcript. `tokens` are the ids
    this call decoded -- for a re-decoding file, the whole hypothesis; `seconds` is the audio pushed so far.
    """
    text: str
    delta: str
    tokens: list[int]
    revised: bool
    seconds: float


class TranscriptStream:
    """A live transcription, from `Model.stream()` or `model.speech2text.stream()`.

        stream = model.speech2text.stream()
        for piece in microphone():   # mono floats at contract["sample_rate"], any length
            print(stream.push(piece).delta, end="", flush=True)
        print(stream.finish().delta)

    A piece can be any length, down to a single sample; the model decodes a chunk once the audio it
    needs has arrived, so where the pieces break never changes the transcript.
    """

    def __init__(self, handle: "_loom.Stream", sample_rate: int):
        self._handle = handle
        self._rate = sample_rate

    def push(self, samples: Sequence[float]) -> TranscriptUpdate:
        """Add audio and decode every chunk it completes."""
        return self._update(self._handle.push([float(x) for x in samples]))

    def finish(self) -> TranscriptUpdate:
        """End the input: decode what is left. Takes no push afterwards until `reset`."""
        return self._update(self._handle.finish())

    def reset(self) -> None:
        """Drop everything and start again on the same model."""
        self._handle.reset()

    @property
    def text(self) -> str:
        return self._handle.text()

    @property
    def tokens(self) -> list[int]:
        return list(self._handle.tokens())

    @property
    def finished(self) -> bool:
        return bool(self._handle.finished())

    @property
    def state_bytes(self) -> int:
        """What this stream's state holds, on the device and on the host."""
        return int(self._handle.state_bytes())

    def _update(self, raw: dict) -> TranscriptUpdate:
        return TranscriptUpdate(text=raw["text"], delta=raw["delta"], tokens=[int(t) for t in raw["tokens"]],
                                revised=bool(raw["revised"]), seconds=int(raw["samples"]) / self._rate)


@dataclass(frozen=True)
class Line:
    """One line of a `LineStream`: where it starts and how long it is (seconds), its text, and whether it
    has closed. An open line's text is revised as it grows; a closed line's is final. `index` is its place
    in `LineStream.lines`."""
    index: int
    start: float
    seconds: float
    text: str
    complete: bool


class LineStream:
    """Any recogniser, live, in Moonshine's VAD lines (loom.cpp ADR-127), from `Model.line_stream(vad)` or
    `model.speech2text.stream(vad=vad)`:

        vad = loom.Model("silero-vad.gguf")
        stream = model.speech2text.stream(vad=vad)
        for piece in microphone():
            for line in stream.push(piece):
                print(("final " if line.complete else "...   ") + line.text)

    The VAD cuts the audio into lines of speech; every push that brings `update_seconds` (0.5) of audio
    re-transcribes each line it touched with the recogniser's one pass, the open one included. `push` and
    `finish` return the lines that changed.
    """

    def __init__(self, handle: "_loom.LineStream"):
        self._handle = handle
        self._rate = int(handle.sample_rate())

    def push(self, samples: Sequence[float]) -> list[Line]:
        """Add audio; once enough has gathered, run the VAD over it and re-transcribe the lines it touched."""
        return self._lines(self._handle.push([float(x) for x in samples]))

    def finish(self) -> list[Line]:
        """End the input: run what has gathered and close the open line."""
        return self._lines(self._handle.finish())

    def reset(self) -> None:
        self._handle.reset()

    @property
    def lines(self) -> list[Line]:
        return [self._line(i, d) for i, d in enumerate(self._handle.lines())]

    @property
    def text(self) -> str:
        return self._handle.text()

    @property
    def finished(self) -> bool:
        return bool(self._handle.finished())

    def _line(self, index: int, d: dict) -> Line:
        return Line(index=index, start=int(d["start"]) / self._rate, seconds=int(d["samples"]) / self._rate,
                    text=d["text"], complete=bool(d["complete"]))

    def _lines(self, raw: dict) -> list[Line]:
        return [self._line(int(d["index"]), d) for d in raw["touched"]]


class TextStream:
    """A generation handed back as it is drawn, from `Model.generate_stream` or `chat_stream`.

    Iterating yields each new piece of text (the ids, for a file without a vocabulary). A piece never
    ends inside a character: a byte-level token that does is held until the next one completes it.
    `next(n)` draws up to n more ids directly.
    """

    def __init__(self, handle: "_loom.TokenStream", decode, per_pull: int = 1):
        if per_pull < 1:
            raise ValueError(f"per_pull draws at least one token, not {per_pull}")
        self._handle = handle
        self._decode = decode
        self._per_pull = per_pull
        self._restart()

    def _restart(self) -> None:
        self._bytes = b""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._text = ""

    def __iter__(self):
        while not self.finished:
            ids = self.next(self._per_pull)
            if self._decode is None:
                yield from ids
                continue
            piece = self._advance()
            if piece:
                yield piece

    def next(self, max_tokens: int = 1) -> list[int]:
        """Up to `max_tokens` more ids; [] once finished."""
        return [int(t) for t in self._handle.next(int(max_tokens))]

    def _advance(self) -> str:
        raw = bytes(self._decode(self._handle.tokens()))
        if not raw.startswith(self._bytes):
            # A vocabulary whose spelling of a token depends on what follows it; never seen on a
            # byte-level BPE, and the honest answer is the whole text again.
            self._restart()
        new, self._bytes = raw[len(self._bytes):], raw
        piece = self._decoder.decode(new, final=self.finished)
        self._text += piece
        return piece

    def reset(self) -> None:
        """Back to the prompt, nothing generated."""
        self._handle.reset()
        self._restart()

    @property
    def text(self) -> str:
        """What has been handed back so far."""
        return self._text

    @property
    def tokens(self) -> list[int]:
        return [int(t) for t in self._handle.tokens()]

    @property
    def finished(self) -> bool:
        return bool(self._handle.finished())

    @property
    def stopped_on_eos(self) -> bool:
        """Whether it ended on a stop token (dropped from `tokens`) rather than at `max_new_tokens`."""
        return bool(self._handle.stopped_on_eos())

    @property
    def state_bytes(self) -> int:
        """What this stream holds: its values, any rows parked on the host, any caches of its own."""
        return int(self._handle.state_bytes())


class Tokenizer:
    """The vocabulary a GGUF embeds, in whichever of the six families it uses.

    Reached as `model.tokenizer`; `model.tokenize` / `model.detokenize` are the same two calls without
    the intermediate object, which is what most code wants. This exists for the cases where the
    vocabulary itself is the question -- checking `kind` before assuming a model is a text model, or
    `size` against a checkpoint's config.
    """

    def __init__(self, handle: "_loom.Model"):
        self._handle = handle

    @property
    def kind(self) -> str:
        """`gpt2` (byte-level BPE), `bert` (WordPiece), `byt5` (byte-level), `supertonic` (grapheme
        codepoints), `ctc` (a CTC head's character table, DECODE-ONLY), `phonemes`, or a SentencePiece
        family name such as `llama` or `t5` -- the GGUF's own `tokenizer.ggml.model`."""
        return self._handle.tokenizer_kind()

    @property
    def size(self) -> int:
        return self._handle.tokenizer_size()

    @property
    def default_lang(self) -> str:
        """The language tag :meth:`encode` uses when the caller names none, or `""` for a vocabulary
        that has no such concept -- which is every family but `supertonic`."""
        return self._handle.tokenizer_default_lang()

    def encode(self, text: str, lang: str | None = None) -> list[int]:
        """See :meth:`Model.tokenize`, which is this call without the intermediate object.

        Raises for a `ctc` vocabulary, which decodes only: a CTC model takes audio, so its table names
        the classes its head emits and there is no segmentation rule to invert."""
        return list(self._handle.encode(text, "" if lang is None else lang))

    def decode(self, ids: Sequence[float | int]) -> str:
        return self._handle.decode([int(i) for i in ids])

    # -- the phonemizer a voice carries (loom.cpp ADR-145) -------------------------------------------

    @property
    def has_phonemizer(self) -> bool:
        """Whether this `phonemes` vocabulary comes with the rule-based phonemizer its voice was trained
        with (`loom.phonemizer.*`). `text2speech.infer(text)` then needs no installed provider."""
        return bool(self._handle.has_phonemizer())

    def phonemize(self, text: str, lang: str | None = None) -> tuple[str, str]:
        """Text to IPA through the file's phonemizer: `(ipa, dropped)`, where `dropped` is the text it
        could not read and left out, in order (digits, symbols, another script). `lang` is a code from
        `model.contract["languages"]`; omitted, the file's first. :meth:`encode` takes the IPA.

        Raises for a file without a phonemizer and for a language it does not declare."""
        ipa, dropped = self._handle.phonemize(text, "" if lang is None else lang)
        return str(ipa), str(dropped)

    def set_lexicon(self, entries: Mapping[str, str], lang: str | None = None) -> None:
        """Merge `{word: ipa}` entries into this loaded file's phonemizer for `lang` (the first language
        when omitted). They last until the model is loaded again; there is no call that takes them out.
        `loom.phonemizers.set_lexicon` reaches every such voice and reads the lexicon formats
        orthography2ipa reads; this is the direct door, and needs no orthography2ipa.

        Raises when the file's script takes no lexicon."""
        if isinstance(entries, (str, bytes)) or not isinstance(entries, Mapping):
            raise TypeError(f"entries is a {{word: ipa}} mapping, not {type(entries).__name__}")
        self._handle.set_lexicon("" if lang is None else lang,
                                 [(str(word), str(ipa)) for word, ipa in entries.items()])

    def __repr__(self) -> str:
        lang = f" lang={self.default_lang!r}" if self.default_lang else ""
        return f"<loom.Tokenizer {self.kind!r} size={self.size}{lang}>"


def _interface_property(cls):
    return property(lambda self: cls(self), doc=f"`{cls.name}`: {cls.summary}")


# **Built on access, not stored on the instance, and that is a memory fix.** Storing one interface per
# door on the model made every `Model` a reference CYCLE (model -> interface -> model), so `del model`
# freed nothing until Python's cycle collector happened to run: the engine's weights -- 16.8 GB for
# MOSS-TTS -- stayed resident, and the model-card gate was OOM-killed loading the next row's pair on
# top of the last one's. An interface holds its model; the model holds no interface. A door kept on
# its own (`door = model.text2codes`) still keeps its model alive, which is the direction that matters.
for _cls in ALL_INTERFACES:
    setattr(Model, _cls.name, _interface_property(_cls))
del _cls


def _as_value(name: str, value: Any) -> float | list[float]:
    """Coerce one driver input to a number or a list of numbers.

    numpy arrays, array.array, lists and tuples all arrive here; `float(x)` on each element is enough
    for every one of them and avoids making numpy a hard dependency of a package whose whole job is to
    hand arrays to C++.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, bool):
        raise TypeError(
            f"input {name!r} is a bool. A driver's inputs are numbers and arrays of numbers, and a "
            f"bool silently becoming 1.0 is the kind of thing that is only noticed in the output."
        )
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"input {name!r} is a string. Tokenisation happens inside the model -- pass the numbers "
            f"its driver expects, which `model.driver_source` documents."
        )
    if isinstance(value, (Mapping, set, frozenset)):
        # Both are iterable, so without this they would take the sequence path below: a dict would be
        # marshalled as its KEYS, and a set as its elements in whatever order it happened to hold them.
        # A driver input is an ordered array of numbers, and an unordered one arriving as a plausible
        # array is a bug that shows up as bad output rather than as an error.
        raise TypeError(
            f"input {name!r} is a {type(value).__name__}, which has no order to marshal. A driver "
            f"input is a number or an ordered sequence of numbers."
        )
    if isinstance(value, Iterable):
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError) as error:
            raise TypeError(f"input {name!r} is a sequence with a non-numeric element: {error}") from None
    raise TypeError(f"input {name!r} is a {type(value).__name__}, which is neither a number nor a sequence")
