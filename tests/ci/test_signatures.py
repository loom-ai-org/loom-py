"""Signed model files (loom.cpp ADR-148) as loom-py sees them.

The check is the engine's: every `from_file`, `from_pretrained` and `voice(...)` reaches
`trust::check_file` before the GGUF is parsed, under `LOOM_VERIFY`. What is pinned here is loom-py's part:

* the engine in this wheel refuses what it should, through the Python door, against signatures made by
  the engine's own signing script (`vendor/loom.cpp/scripts/loom_sign.py`);
* `from_pretrained` and a voice fetched by name bring `<file>.sig` from the Hub into the same snapshot
  directory as the file, at the same commit, which is where the engine looks for it;
* a repo with no signature is the engine's decision, a signature that could not be fetched says so, and
  any other failure raises.
"""
import base64
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFWriter

import loom

SIGNER = Path(__file__).resolve().parents[2] / "vendor" / "loom.cpp" / "scripts" / "loom_sign.py"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
DRIVER = """
function infer(inputs)
    return inputs.voice_kv or {7}
end
"""


def _model(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), "signature-test")
    w.add_string("loom.architecture", "signature_test")
    w.add_string("model.graph_topology", '{"version": 1, "nodes": []}')
    w.add_string("model.driver_script", DRIVER)
    w.add_string("loom.voice.compat", "ab" * 16)
    w.add_tensor("test.placeholder", np.zeros(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _voice(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), "loom-voice")
    w.add_string("loom.voice.architecture", "signature_test")
    w.add_string("loom.voice.compat", "ab" * 16)
    w.add_string("loom.voice.name", path.stem)
    w.add_tensor("voice_kv", np.asarray([3.0], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


# -- the engine's check, through loom-py -------------------------------------------------------------


@pytest.fixture
def signer(tmp_path, monkeypatch):
    """`sign(path)` with a fixed test key that this process trusts, and nothing else trusted: no user
    keys file, no persistent cache written outside `tmp_path`."""
    pytest.importorskip("cryptography")
    if not SIGNER.is_file():
        pytest.skip(f"needs the engine's signing script at {SIGNER}")
    spec = importlib.util.spec_from_file_location("loom_sign", SIGNER)
    loom_sign = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loom_sign)
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: PLC0415

    secret = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
    keys = tmp_path / "trusted_keys"
    keys.write_text(f"ed25519 {base64.b64encode(loom_sign.raw_public(secret.public_key())).decode()} test\n")
    monkeypatch.setenv("LOOM_TRUSTED_KEYS", str(keys))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "no-config"))
    monkeypatch.setenv("LOOM_VERIFY_CACHE", "off")
    monkeypatch.setenv("LOOM_VERIFY", "require")
    return lambda path: loom_sign.write_signature(path, loom_sign.signature_for(path, secret))


def test_require_loads_a_file_signed_by_a_trusted_key(signer, tmp_path):
    path = _model(tmp_path / "m.gguf")
    signer(path)
    assert loom.Model.from_file(path).call("infer", {}) == [7.0]


def test_require_refuses_an_unsigned_file_and_says_what_to_do(signer, tmp_path):
    path = _model(tmp_path / "m.gguf")
    with pytest.raises(Exception, match=r"has no signature.*LOOM_VERIFY=warn"):
        loom.Model.from_file(path)


def test_a_file_changed_after_signing_is_refused_under_every_policy_but_off(signer, tmp_path, monkeypatch):
    path = _model(tmp_path / "m.gguf")
    signer(path)
    with open(path, "ab") as f:
        f.write(b"\0")
    for policy in ("require", "warn"):
        monkeypatch.setenv("LOOM_VERIFY", policy)
        with pytest.raises(Exception, match="fails its signature check"):
            loom.Model.from_file(path)
    monkeypatch.setenv("LOOM_VERIFY", "off")
    assert loom.Model.from_file(path).call("infer", {}) == [7.0]


def test_warn_loads_an_unsigned_file(signer, tmp_path, monkeypatch):
    monkeypatch.setenv("LOOM_VERIFY", "warn")
    path = _model(tmp_path / "m.gguf")
    assert loom.Model.from_file(path).call("infer", {}) == [7.0]


def test_a_voice_file_is_checked_on_its_own(signer, tmp_path):
    path = _model(tmp_path / "m.gguf")
    signer(path)
    model = loom.Model.from_file(path)
    voice = _voice(tmp_path / "voices" / "v.gguf")
    with pytest.raises(Exception, match="has no signature"):
        model.voice(voice)
    signer(voice)
    assert model.voice(voice).inputs["voice_kv"] == [3.0]


def test_a_misspelt_policy_is_an_error_not_a_weaker_one(signer, tmp_path, monkeypatch):
    path = _model(tmp_path / "m.gguf")
    signer(path)
    monkeypatch.setenv("LOOM_VERIFY", "reqiure")
    with pytest.raises(Exception, match="off, warn or require"):
        loom.Model.from_file(path)


# -- verify=: the policy for one load ----------------------------------------------------------------


def test_verify_false_loads_an_unsigned_file_under_require(signer, tmp_path):
    path = _model(tmp_path / "m.gguf")
    assert loom.Model.from_file(path, verify=False).call("infer", {}) == [7.0]
    assert loom.contract_of(path, verify=False) is not None
    # For that load only: the next one is LOOM_VERIFY's again.
    with pytest.raises(Exception, match="has no signature"):
        loom.Model.from_file(path)
    with pytest.raises(Exception, match="has no signature"):
        loom.contract_of(path)


def test_verify_false_skips_even_a_broken_signature(signer, tmp_path):
    path = _model(tmp_path / "m.gguf")
    signer(path)
    with open(path, "ab") as f:
        f.write(b"\0")
    for off in (False, "off"):  # no check at all, not warn: warn refuses this file
        assert loom.Model.from_file(path, verify=off).call("infer", {}) == [7.0]


def test_verify_warn_loads_unsigned_but_refuses_a_changed_file(signer, tmp_path):
    unsigned = _model(tmp_path / "u.gguf")
    assert loom.Model.from_file(unsigned, verify="warn").call("infer", {}) == [7.0]
    changed = _model(tmp_path / "c.gguf")
    signer(changed)
    with open(changed, "ab") as f:
        f.write(b"\0")
    with pytest.raises(Exception, match="fails its signature check"):
        loom.Model.from_file(changed, verify="warn")


def test_verify_true_requires_a_signature_whatever_loom_verify_says(signer, tmp_path, monkeypatch):
    monkeypatch.setenv("LOOM_VERIFY", "off")
    path = _model(tmp_path / "m.gguf")
    with pytest.raises(Exception, match=r"has no signature.*the loader's policy \(require\)"):
        loom.Model.from_file(path, verify=True)
    signer(path)
    assert loom.Model.from_file(path, verify=True).call("infer", {}) == [7.0]


def test_a_models_voices_are_checked_under_its_verify(signer, tmp_path):
    model = loom.Model.from_file(_model(tmp_path / "m.gguf"), verify=False)
    assert model.voice(_voice(tmp_path / "voices" / "v.gguf")).inputs["voice_kv"] == [3.0]
    signer(path := _model(tmp_path / "s.gguf"))
    strict = loom.Model.from_file(path)
    with pytest.raises(Exception, match="has no signature"):
        strict.voice(tmp_path / "voices" / "v.gguf")


@pytest.mark.parametrize("bad", ["reqiure", "Off", 0, 1])
def test_a_misspelt_verify_is_an_error_not_a_weaker_check(tmp_path, bad):
    path = _model(tmp_path / "m.gguf")
    with pytest.raises(ValueError, match="verify="):
        loom.Model.from_file(path, verify=bad)
    with pytest.raises(ValueError, match="verify="):
        loom.contract_of(path, verify=bad)


def test_from_pretrained_passes_verify_through(hub, monkeypatch):
    _model(hub.repo / "m.gguf")
    monkeypatch.setenv("LOOM_VERIFY", "require")
    monkeypatch.setenv("LOOM_TRUSTED_KEYS", "")
    assert loom.Model.from_pretrained("org/m", verify=False).call("infer", {}) == [7.0]


# -- fetching the signature from the Hub -------------------------------------------------------------


class _EntryNotFound(Exception):
    pass


class _LocalEntryNotFound(_EntryNotFound):  # as in huggingface_hub: the offline error IS-A not-found
    pass


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A stand-in `huggingface_hub` serving `tmp_path/repo` the way the real cache lays a download out:
    `snapshots/<commit>/<filename>`. `hub.calls` records (filename, revision); `hub.fail[filename]` is
    raised instead of serving that file."""
    repo = tmp_path / "repo"
    snapshot = tmp_path / "cache" / "models--org--m" / "snapshots" / COMMIT
    module = types.ModuleType("huggingface_hub")
    utils = types.ModuleType("huggingface_hub.utils")
    utils.EntryNotFoundError, utils.LocalEntryNotFoundError = _EntryNotFound, _LocalEntryNotFound
    module.utils = utils
    module.calls, module.fail, module.repo = [], {}, repo

    def hf_hub_download(repo_id, filename, revision=None, cache_dir=None, token=None):
        module.calls.append((filename, revision))
        if filename in module.fail:
            raise module.fail[filename]
        if not (repo / filename).is_file():
            raise _EntryNotFound(f"404 {filename}")
        out = snapshot / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((repo / filename).read_bytes())
        return str(out)

    module.hf_hub_download = hf_hub_download
    module.list_repo_files = lambda repo_id, revision=None, token=None: sorted(
        str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file())
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return module


def test_from_pretrained_brings_the_signature_beside_the_file_at_the_same_commit(signer, hub):
    signer(_model(hub.repo / "m.gguf"))
    model = loom.Model.from_pretrained("org/m")
    assert model.call("infer", {}) == [7.0]
    assert hub.calls == [("m.gguf", "main"), ("m.gguf.sig", COMMIT)]
    assert model.path.with_name("m.gguf.sig").is_file()


def test_a_voice_fetched_by_name_brings_its_signature(signer, hub):
    signer(_model(hub.repo / "m.gguf"))
    signer(_voice(hub.repo / "voices" / "v.gguf"))
    model = loom.Model.from_pretrained("org/m")
    assert model.voice("v").inputs["voice_kv"] == [3.0]
    assert ("voices/v.gguf.sig", COMMIT) in hub.calls


def test_a_repo_without_signatures_is_the_engines_decision(hub, monkeypatch, recwarn):
    _model(hub.repo / "m.gguf")
    monkeypatch.setenv("LOOM_VERIFY", "off")
    assert loom.Model.from_pretrained("org/m").call("infer", {}) == [7.0]
    assert not [w for w in recwarn if "m.gguf.sig" in str(w.message)]
    monkeypatch.setenv("LOOM_VERIFY", "require")
    with pytest.raises(Exception, match="has no signature"):
        loom.Model.from_pretrained("org/m")


def test_a_signature_that_could_not_be_fetched_says_so(hub, monkeypatch):
    _model(hub.repo / "m.gguf")
    hub.fail["m.gguf.sig"] = _LocalEntryNotFound("offline, and not in the cache")
    monkeypatch.setenv("LOOM_VERIFY", "off")
    with pytest.warns(RuntimeWarning, match=r"could not fetch m\.gguf\.sig.*offline"):
        loom.Model.from_pretrained("org/m")


def test_any_other_failure_fetching_the_signature_raises(hub):
    _model(hub.repo / "m.gguf")
    hub.fail["m.gguf.sig"] = PermissionError("401 for m.gguf.sig")
    with pytest.raises(PermissionError, match="401"):
        loom.Model.from_pretrained("org/m")
