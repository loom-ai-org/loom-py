"""Getting a loom GGUF out of a HuggingFace repo.

Separate from `__init__.py` because it shares nothing with the engine: it is `huggingface_hub` and a
rule for picking a file, and keeping it here means `import loom` does not need the hub installed to
load a model from disk.
"""
from __future__ import annotations

import os
import re
import warnings
from pathlib import Path, PurePosixPath

GGUF_SUFFIX = ".gguf"
SIGNATURE_SUFFIX = ".sig"
_COMMIT = re.compile(r"[0-9a-f]{40}")


def _require_hub():
    try:
        import huggingface_hub  # noqa: PLC0415 -- optional, and only for this path
    except ImportError:
        raise ImportError(
            "loading from a HuggingFace repo needs `huggingface_hub`:\n"
            "    pip install loom-py-rt[hub]\n"
            "Loading a GGUF you already have with `loom.Model.from_file` needs nothing."
        ) from None
    return huggingface_hub


def download(
    repo_id: str,
    filename: str | None = None,
    revision: str = "main",
    cache_dir: str | os.PathLike | None = None,
    token: str | None = None,
) -> Path:
    """The local path of a GGUF in `repo_id`, downloading it if it is not already cached.

    **Choosing the file when the caller did not.** A repo publishing one model has one `.gguf` and
    naming it every time is noise. A repo publishing several -- quantisations, or a family -- has no
    obvious default, so this raises and lists them instead of picking. Guessing there means somebody
    eventually reports numbers for a quantisation they did not choose and cannot tell they got.
    """
    hub = _require_hub()
    filename = resolve_filename(hub, repo_id, filename, revision, token)
    path = Path(hub.hf_hub_download(
        repo_id=repo_id, filename=filename, revision=revision,
        cache_dir=str(cache_dir) if cache_dir else None, token=token,
    ))
    _fetch_signature(hub, path, repo_id, filename, revision, cache_dir, token)
    return path


def resolve_filename(hub, repo_id: str, filename: str | None, revision: str, token: str | None) -> str:
    """`filename`, or the repo's one top-level GGUF when it is None (see `download`)."""
    if filename is None:
        listing = hub.list_repo_files(repo_id, revision=revision, token=token)
        # Top-level files only: a repo's MODEL sits at its root, and a subdirectory holds what goes with
        # it -- `voices/*.gguf` are voice files (loom.cpp ADR-045), not models, and counting them would
        # make every repo that ships voices ask which "model" you meant.
        candidates = sorted(name for name in listing if name.endswith(GGUF_SUFFIX) and "/" not in name)
        if not candidates:
            raise FileNotFoundError(f"{repo_id} (revision {revision}) contains no {GGUF_SUFFIX} file")
        if len(candidates) > 1:
            listed = "\n  ".join(candidates)
            raise ValueError(
                f"{repo_id} contains {len(candidates)} GGUF files; name the one you want with "
                f"`filename=`:\n  {listed}"
            )
        filename = candidates[0]
    return filename


def _fetch_signature(hub, path: Path, repo_id, filename, revision, cache_dir, token) -> None:
    """Download `<filename>.sig` beside `path`, which is where the engine looks for it (loom.cpp ADR-148).

    Nothing here checks it: the engine does, when the file is loaded, under `LOOM_VERIFY`. So a repo with no
    signature is not an error HERE; under `require` (the default) the engine refuses the file and says why.

    **Same commit as the file.** `revision` may be a branch, and the repo can change between the two
    downloads. The snapshot directory `hf_hub_download` put the file in is named by its commit, so the
    signature is asked for at that commit.

    **A signature that could not be fetched is not one that does not exist.** Offline (`HF_HUB_OFFLINE`,
    or no network) with no cached copy, this warns with the reason and lets the engine decide, rather than
    letting a refusal say only "no signature". Any other failure -- authentication, a server error --
    raises, as the file's own download would have.
    """
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError  # noqa: PLC0415

    snapshot = path.parents[len(PurePosixPath(filename).parts) - 1]
    at = snapshot.name if _COMMIT.fullmatch(snapshot.name) else revision
    name = f"{filename}{SIGNATURE_SUFFIX}"
    try:
        signature = Path(hub.hf_hub_download(
            repo_id=repo_id, filename=name, revision=at,
            cache_dir=str(cache_dir) if cache_dir else None, token=token,
        ))
    except LocalEntryNotFoundError as e:  # a subclass of EntryNotFoundError: test it first
        warnings.warn(f"could not fetch {name} from {repo_id} to check {filename} ({e}); whether the file "
                      f"loads without it is the engine's policy's (LOOM_VERIFY, or verify=)", RuntimeWarning, stacklevel=3)
        return
    except EntryNotFoundError:
        return  # the repo publishes no signature for this file
    beside = path.with_name(path.name + SIGNATURE_SUFFIX)
    if signature != beside:
        warnings.warn(f"{name} was downloaded to {signature}, not beside {path}, so the engine will not find "
                      f"it", RuntimeWarning, stacklevel=3)


def list_files(repo_id: str, prefix: str, revision: str = "main", token: str | None = None) -> list[str]:
    """The repo's files under `prefix`, e.g. `"voices/"`."""
    hub = _require_hub()
    return sorted(n for n in hub.list_repo_files(repo_id, revision=revision, token=token) if n.startswith(prefix))
