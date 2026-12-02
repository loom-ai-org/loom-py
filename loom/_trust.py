"""Which publishers' keys this machine trusts (loom.cpp ADR-148, ADR-149).

The engine checks every model and voice file against `<file>.sig` before reading it, and by default loads only
files signed by a key it trusts: the loom-ai-org key built into it, the files `LOOM_TRUSTED_KEYS` names, and the
user's own `~/.config/loom/trusted_keys`. This module manages the user's file, and pins a third-party Hub repo's
key the first time a model is downloaded from it.

A key line is `ed25519 <base64 key> [name] [scope=<pattern>]...`. A key with scopes vouches only for files whose
origin matches one: `hf://<org>/<repo>/<file>` for a Hub download, the file's absolute path otherwise; `*` is any
run of characters. Parsing a line is the engine's (`_loom.parse_key_line`), so this module and the engine cannot
disagree about what one means.
"""
from __future__ import annotations

import datetime
import os
import warnings
from pathlib import Path
from typing import Iterable, Sequence

from . import _loom

# The org whose models are signed by the key built into the engine; its repos are never asked for a key.
OFFICIAL_ORG = "loom-ai-org"
PUB_SUFFIX = ".pub"

KeySpec = "str | os.PathLike"


def _is_key_line(text: str) -> bool:
    return text.lstrip().startswith("ed25519 ")


def key_lines(spec: "KeySpec | Iterable[KeySpec]") -> list[str]:
    """Key lines from a line, a `.pub` file, or several of either. Every line is checked by the engine."""
    if isinstance(spec, (str, os.PathLike)):
        specs: list = [spec]
    else:
        specs = list(spec)
    lines = []
    for one in specs:
        if isinstance(one, str) and _is_key_line(one):
            found = [one.strip()]
        else:
            path = Path(one).expanduser()
            if not path.is_file():
                raise ValueError(f"{one!r} is neither a key line ('ed25519 <base64 key> [name]') nor a key file")
            found = [ln.split("#", 1)[0].strip() for ln in path.read_text(encoding="utf-8").splitlines()]
            found = [ln for ln in found if ln]
            if not found:
                raise ValueError(f"{path} holds no key")
        for line in found:
            _parse(line)
            lines.append(line)
    return lines


def _parse(line: str) -> dict:
    try:
        return _loom.parse_key_line(line)
    except _loom.LoomError as e:
        raise ValueError(str(e)) from None


def _user_file() -> Path:
    path = _loom.user_keys_file()
    if not path:
        raise RuntimeError("this platform has no user trusted-keys file (no HOME, XDG_CONFIG_HOME or APPDATA)")
    return Path(path)


def _entries(path: Path) -> list[tuple[str, dict | None]]:
    """The file's lines, each with its parsed key, or None for a comment or a blank line."""
    if not path.is_file():
        return []
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        body = raw.split("#", 1)[0].strip()
        out.append((raw, _parse(body) if body else None))
    return out


def _line_for(key: dict, line: str, scopes: Sequence[str]) -> str:
    base64_key = line.split()[1]
    words = ["ed25519", base64_key] + ([key["name"]] if key["name"] else []) + [f"scope={s}" for s in scopes]
    return " ".join(words)


def trusted_keys() -> list[dict]:
    """Every key this machine trusts, as the engine reads them: `id`, `name`, `scopes` (empty: any origin) and
    `source` (`"built in"`, or the file and line)."""
    return list(_loom.trusted_keys())


def trust_key(key: KeySpec, scope: "str | Sequence[str] | None" = None, comment: str = "") -> str:
    """Trust a publisher's key from now on, by adding it to the user's trusted-keys file. Returns its key id.

    `key` is its `.pub` line (`ed25519 <base64 key> [name]`) or the `.pub` file. `scope` limits what it may
    vouch for, by origin: `"hf://acme/*"` for the Hub user acme's models, `"/srv/models/acme/*"` for a directory;
    scopes on the line itself are kept. Without any, the key vouches for every file, so give one for a third
    party's key: what a scope buys is that one publisher's key cannot vouch for another's files.

    A key already in the file with the same scopes is not added twice.
    """
    lines = key_lines(key)
    if len(lines) != 1:
        raise ValueError(f"{key!r} holds {len(lines)} keys; trust them one at a time")
    parsed = _parse(lines[0])
    scopes = list(parsed["scopes"]) + ([scope] if isinstance(scope, str) else list(scope or []))
    scopes = list(dict.fromkeys(scopes))
    for s in scopes:
        if not s or any(c.isspace() for c in s):
            raise ValueError(f"scope {s!r}: an origin pattern, with no spaces (e.g. 'hf://acme/*')")
    path = _user_file()
    for _, existing in _entries(path):
        if existing and existing["id"] == parsed["id"] and sorted(existing["scopes"]) == sorted(scopes):
            return parsed["id"]
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    if text and not text.endswith("\n"):
        text += "\n"
    line = _line_for(parsed, lines[0], scopes) + (f"  # {comment}" if comment else "")
    path.write_text(text + line + "\n", encoding="utf-8")
    return parsed["id"]


def untrust_key(key_id: str, scope: str | None = None) -> int:
    """Stop trusting a key: remove its lines from the user's trusted-keys file (only those with `scope` among
    their scopes, when given). Returns how many lines went. A key that is built in, or in a file
    `LOOM_TRUSTED_KEYS` names, is not in the user's file, and this raises rather than pretending."""
    path = _user_file()
    kept, removed = [], 0
    for raw, entry in _entries(path):
        if entry and entry["id"] == key_id and (scope is None or scope in entry["scopes"]):
            removed += 1
            continue
        kept.append(raw)
    if removed:
        path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        return removed
    elsewhere = [k["source"] for k in trusted_keys() if k["id"] == key_id]
    if elsewhere:
        raise ValueError(f"key {key_id} is not in {path}; it is trusted from {', '.join(elsewhere)}, which this "
                         f"does not edit")
    raise ValueError(f"no key {key_id}{f' with scope {scope}' if scope else ''} in {path}")


def effective_policy(verify_word: str) -> str:
    """The policy a load gets: the host's `verify=` word, else `LOOM_VERIFY`, else require."""
    return verify_word or os.environ.get("LOOM_VERIFY") or "require"


def _trusted_for(key_id: str, origin: str) -> bool:
    return any(k["id"] == key_id and (not k["scopes"] or any(_loom.scope_matches(s, origin) for s in k["scopes"]))
               for k in trusted_keys())


def pin_repo_keys(hub, repo_id: str, revision: str, cache_dir, token) -> None:
    """Trust on first use, then pinning, for a third-party Hub owner's key (loom.cpp ADR-149).

    **One key per Hub owner.** The first repo of `acme` a model is downloaded from has its `*.pub` trusted for
    `hf://acme/*`, every repo of that user or org; from then on every acme repo must be signed by that key, and
    one publishing a different key is refused. A repo publishing more than one key is refused outright: which of
    them speaks for the owner is not something to guess. So one hijacked repo cannot bring in a key of its own.

    A repo's `*.pub` is not evidence of who published it: whoever controls the repo can sign a harmful file and
    put their own key beside it. What pinning gives is that a key which later CHANGES is refused. The first time
    is trusted on the repo's word, with a warning that says so.

    Called before the model is downloaded, so a refused key costs no download.
    """
    owner = repo_id.split("/", 1)[0]
    if owner.lower() == OFFICIAL_ORG:
        return  # signed by the built-in key, and by nothing a repo could publish
    scope = f"hf://{owner}/*"
    try:
        listing = hub.list_repo_files(repo_id, revision=revision, token=token)
    except Exception as e:  # offline, say: the pinned key, if any, still applies
        warnings.warn(f"could not list {repo_id} to look for its key ({e}); loading with the keys already "
                      f"trusted", RuntimeWarning, stacklevel=3)
        return
    pubs = sorted(name for name in listing if name.endswith(PUB_SUFFIX) and "/" not in name)
    repo_keys: dict[str, tuple[dict, str]] = {}
    for name in pubs:
        path = Path(hub.hf_hub_download(repo_id=repo_id, filename=name, revision=revision,
                                        cache_dir=str(cache_dir) if cache_dir else None, token=token))
        for line in key_lines(path):
            repo_keys[_parse(line)["id"]] = (_parse(line), line)
    if not repo_keys:
        return  # nothing to pin; the pinned key, if any, still applies, and the engine refuses an unknown signer
    if len(repo_keys) > 1:
        raise _loom.LoomError(
            f"{repo_id} publishes {len(repo_keys)} keys ({', '.join(sorted(repo_keys))}) in {', '.join(pubs)}, and a "
            f"Hub owner signs with one (loom.cpp ADR-149), so nothing was downloaded. If you know which is "
            f"{owner}'s, trust it yourself: `python -m loom trust add <key> --scope '{scope}'`, or pass "
            f"trusted_keys= for this load.")
    [(key_id, (parsed, line))] = repo_keys.items()
    # From the user's file, not the merged list: the engine drops a key's scopes when it is also listed unscoped,
    # and a pin is only ever written there. A key the user added by hand for the same scope counts as one.
    try:
        user_entries = _entries(_user_file())
    except RuntimeError:
        user_entries = []
    pinned = {e["id"] for _, e in user_entries if e and scope in e["scopes"]}
    if pinned:
        if key_id not in pinned:
            raise _loom.LoomError(
                f"{repo_id} publishes key {key_id}, but this machine pinned {', '.join(sorted(pinned))} for "
                f"{scope}, every repo of {owner}, the first time one was used (loom.cpp ADR-149). A repo whose key "
                f"differs may have been taken over, so nothing was downloaded. If {owner} did replace its key, and "
                f"you have confirmed that with them, stop trusting the old one with `python -m loom trust remove "
                f"<id> --scope '{scope}'` (or loom.untrust_key) and load again.")
        return
    # Pinned even when the user already trusts the key some other way (unscoped, say): the pin is what makes a
    # later swap visible. The warning is only for a key nothing vouched for before.
    unvouched = not _trusted_for(key_id, f"hf://{repo_id}/")
    try:
        path = _user_file()
    except RuntimeError as e:
        if unvouched:
            warnings.warn(f"{repo_id} publishes a key, but it cannot be pinned: {e}", RuntimeWarning, stacklevel=3)
        return
    trust_key(line, scope=scope,
              comment=f"pinned on first use from hf://{repo_id}, {datetime.date.today().isoformat()}")
    if unvouched:
        warnings.warn(
            f"trusting key {key_id} ({parsed['name'] or 'unnamed'}) for {scope}, every repo of {owner}, on first "
            f"use: it came from {repo_id} itself, so it says the files are the ones its owner signed, not who the "
            f"owner is. Check it against a key {owner} publishes elsewhere (its website, its model card). Pinned in "
            f"{path}: every {owner} repo must now be signed by it, and a different key is refused (loom.cpp "
            f"ADR-149).", RuntimeWarning, stacklevel=3)
