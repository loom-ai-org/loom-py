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


def _user_config(monkeypatch, directory):
    """Where the engine looks for the user's keys file: `%APPDATA%` on Windows, `$XDG_CONFIG_HOME` elsewhere."""
    for name in ("XDG_CONFIG_HOME", "APPDATA"):
        monkeypatch.setenv(name, str(directory))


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
    _user_config(monkeypatch, tmp_path / "no-config")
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
    raised instead of serving that file. `hub.repos[repo_id]` serves another repo from its own directory, into
    its own snapshot."""
    repo = tmp_path / "repo"
    module = types.ModuleType("huggingface_hub")
    utils = types.ModuleType("huggingface_hub.utils")
    utils.EntryNotFoundError, utils.LocalEntryNotFoundError = _EntryNotFound, _LocalEntryNotFound
    module.utils = utils
    module.calls, module.fail, module.repo, module.repos = [], {}, repo, {}

    def source(repo_id):
        return module.repos.get(repo_id, module.repo)

    def hf_hub_download(repo_id, filename, revision=None, cache_dir=None, token=None):
        module.calls.append((filename, revision))
        if filename in module.fail:
            raise module.fail[filename]
        if not (source(repo_id) / filename).is_file():
            raise _EntryNotFound(f"404 {filename}")
        out = tmp_path / "cache" / f"models--{repo_id.replace('/', '--')}" / "snapshots" / COMMIT / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((source(repo_id) / filename).read_bytes())
        return str(out)

    module.hf_hub_download = hf_hub_download
    module.list_repo_files = lambda repo_id, revision=None, token=None: sorted(
        p.relative_to(source(repo_id)).as_posix() for p in source(repo_id).rglob("*") if p.is_file())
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


# -- trusted keys: the user's file, per-load keys, and a third party's key pinned on first use (ADR-149) -----


@pytest.fixture
def publisher(tmp_path, monkeypatch):
    """Two publishers' keys, `sign(path, who=0)` and `line(who=0)`, with NOTHING trusted: no LOOM_TRUSTED_KEYS,
    and a user config directory of the test's own, so `trust_key` writes into `tmp_path`."""
    pytest.importorskip("cryptography")
    if not SIGNER.is_file():
        pytest.skip(f"needs the engine's signing script at {SIGNER}")
    spec = importlib.util.spec_from_file_location("loom_sign", SIGNER)
    loom_sign = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loom_sign)
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: PLC0415

    secrets = [Ed25519PrivateKey.from_private_bytes(bytes([who + 1]) * 32) for who in (0, 1)]
    monkeypatch.setenv("LOOM_TRUSTED_KEYS", "")
    _user_config(monkeypatch, tmp_path / "config")
    monkeypatch.setenv("LOOM_VERIFY_CACHE", "off")
    monkeypatch.setenv("LOOM_VERIFY", "require")
    ns = types.SimpleNamespace()
    ns.sign = lambda path, who=0: loom_sign.write_signature(path, loom_sign.signature_for(path, secrets[who]))
    ns.line = lambda who=0: (f"ed25519 {base64.b64encode(loom_sign.raw_public(secrets[who].public_key())).decode()} "
                             f"publisher-{who}")
    ns.id = lambda who=0: loom_sign.key_id(loom_sign.raw_public(secrets[who].public_key()))
    ns.user_file = tmp_path / "config" / "loom" / "trusted_keys"
    return ns


def test_trust_key_adds_lists_and_removes_a_key_in_the_users_file(publisher, tmp_path):
    pub = tmp_path / "acme.pub"
    pub.write_text(publisher.line() + "\n")
    assert loom.trust_key(pub, scope="hf://acme/*") == publisher.id()
    assert loom.trust_key(publisher.line(), scope="hf://acme/*") == publisher.id()  # not added twice
    assert publisher.user_file.read_text().count("ed25519") == 1
    [key] = [k for k in loom.trusted_keys() if k["id"] == publisher.id()]
    assert key["name"] == "publisher-0" and key["scopes"] == ["hf://acme/*"]
    assert key["source"] == f"{publisher.user_file}:1"
    with publisher.user_file.open("a") as f:
        f.write("# my own note\n")
    assert loom.untrust_key(publisher.id()) == 1
    assert "my own note" in publisher.user_file.read_text()  # other lines kept
    assert not [k for k in loom.trusted_keys() if k["id"] == publisher.id()]
    with pytest.raises(ValueError, match="no key"):
        loom.untrust_key(publisher.id())


def test_trust_key_refuses_what_is_not_a_key(publisher, tmp_path):
    for bad in ("ed25519 bm90IGEga2V5 x", "rsa AAAA x", str(tmp_path / "missing.pub")):
        with pytest.raises(ValueError):
            loom.trust_key(bad)
    with pytest.raises(ValueError, match="scope"):
        loom.trust_key(publisher.line(), scope="hf://a b/*")
    assert not publisher.user_file.exists()


def test_a_scoped_key_vouches_only_for_its_own_origins(publisher, tmp_path):
    mine = _model(tmp_path / "acme" / "m.gguf")
    other = _model(tmp_path / "other" / "m.gguf")
    publisher.sign(mine)
    publisher.sign(other)
    loom.trust_key(publisher.line(), scope=f"{tmp_path.as_posix()}/acme/*")
    assert loom.Model.from_file(mine).call("infer", {}) == [7.0]
    with pytest.raises(Exception, match=r"trusted only for .*/acme/\*"):
        loom.Model.from_file(other)


def test_every_path_may_hold_characters_outside_the_code_page(publisher, tmp_path, monkeypatch):
    # `C:\Users\José` holds the Hub cache and the keys file. On Windows a path opened as a narrow string is read
    # in the system's code page; no one code page has both of these names.
    home = tmp_path / "José 日本"
    _user_config(monkeypatch, home / "config")
    path = _model(home / "m.gguf")
    voice = _voice(home / "voices" / "v.gguf")
    with pytest.raises(Exception, match="has no signature"):
        loom.Model.from_file(path)
    publisher.sign(path)
    publisher.sign(voice)
    loom.trust_key(publisher.line(), scope=f"{tmp_path.as_posix()}/José*")
    [key] = [k for k in loom.trusted_keys() if k["id"] == publisher.id()]
    assert key["source"] == f"{home / 'config' / 'loom' / 'trusted_keys'}:1"
    model = loom.Model.from_file(path)
    assert model.call("infer", {}) == [7.0]
    assert model.voice(voice).inputs["voice_kv"] == [3.0]


def test_trusted_keys_holds_for_one_load_and_its_voices(publisher, tmp_path):
    path = _model(tmp_path / "m.gguf")
    voice = _voice(tmp_path / "voices" / "v.gguf")
    publisher.sign(path)
    publisher.sign(voice)
    with pytest.raises(Exception, match="not a trusted key"):
        loom.Model.from_file(path)
    model = loom.Model.from_file(path, trusted_keys=publisher.line())
    assert model.voice(voice).inputs["voice_kv"] == [3.0]
    pub = tmp_path / "p.pub"
    pub.write_text(publisher.line() + "\n")
    assert loom.Model.from_file(path, trusted_keys=[pub]).call("infer", {}) == [7.0]
    assert loom.contract_of(path, trusted_keys=pub) is not None
    with pytest.raises(Exception, match="not a trusted key"):
        loom.Model.from_file(path)  # that load only
    assert not publisher.user_file.exists()


def _publish(hub, publisher, who=0, pub=True, repo_voice=False, repo_id=None):
    root = hub.repo if repo_id is None else hub.repos.setdefault(repo_id, hub.repo.parent / repo_id.replace("/", "--"))
    publisher.sign(_model(root / "m.gguf"), who)
    if repo_voice:
        publisher.sign(_voice(root / "voices" / "v.gguf"), who)
    if pub:
        (root / "acme.pub").write_text(publisher.line(who) + "\n")


def test_a_third_party_repos_key_is_pinned_on_first_use(publisher, hub, recwarn):
    _publish(hub, publisher, repo_voice=True)
    with pytest.warns(RuntimeWarning, match=r"trusting key .*publisher-0.* for hf://acme/\*, every repo of acme"):
        model = loom.Model.from_pretrained("acme/m")
    assert model.call("infer", {}) == [7.0]
    assert model.voice("v").inputs["voice_kv"] == [3.0]  # a voice from the repo: same origin, same key
    text = publisher.user_file.read_text()
    assert "scope=hf://acme/* " in text and "pinned on first use from hf://acme/m" in text
    recwarn.clear()
    loom.Model.from_pretrained("acme/m")
    assert not [w for w in recwarn if "first use" in str(w.message)]  # the second time is not a first use
    with pytest.raises(Exception, match=r"trusted only for hf://acme/\*"):
        loom.Model.from_file(model.path)  # the pin is for the owner's repos, not for the file wherever it is


def test_a_repo_whose_key_changed_is_refused_before_the_download(publisher, hub):
    _publish(hub, publisher)
    with pytest.warns(RuntimeWarning, match="first use"):
        loom.Model.from_pretrained("acme/m")
    _publish(hub, publisher, who=1)  # model and key swapped together, as a takeover would
    hub.calls.clear()
    with pytest.raises(loom.LoomError, match=rf"publishes key {publisher.id(1)}.*pinned {publisher.id(0)} for hf://acme/\*"):
        loom.Model.from_pretrained("acme/m")
    assert ("m.gguf", "main") not in hub.calls
    # A rotation the user confirmed: drop the old pin, and the new key is pinned on its first use.
    loom.untrust_key(publisher.id(0), scope="hf://acme/*")
    with pytest.warns(RuntimeWarning, match="first use"):
        assert loom.Model.from_pretrained("acme/m").call("infer", {}) == [7.0]


def test_an_official_repo_is_never_asked_for_a_key(publisher, hub):
    _publish(hub, publisher)
    with pytest.raises(Exception, match="not a trusted key"):
        loom.Model.from_pretrained("loom-ai-org/m")
    assert not [c for c in hub.calls if c[0].endswith(".pub")]
    assert not publisher.user_file.exists()


def test_a_repo_with_no_key_is_refused_under_require(publisher, hub):
    _publish(hub, publisher, pub=False)
    with pytest.raises(Exception, match="not a trusted key"):
        loom.Model.from_pretrained("acme/m")
    assert not publisher.user_file.exists()


def test_nothing_is_pinned_when_the_caller_chose(publisher, hub, monkeypatch):
    _publish(hub, publisher)
    assert loom.Model.from_pretrained("acme/m", trusted_keys=publisher.line()).call("infer", {}) == [7.0]
    assert loom.Model.from_pretrained("acme/m", verify="warn").call("infer", {}) == [7.0]
    monkeypatch.setenv("LOOM_VERIFY", "off")
    assert loom.Model.from_pretrained("acme/m").call("infer", {}) == [7.0]
    assert not publisher.user_file.exists()


def test_the_trust_command(publisher, tmp_path, capsys):
    from loom.__main__ import main  # noqa: PLC0415

    pub = tmp_path / "acme.pub"
    pub.write_text(publisher.line() + "\n")
    assert main(["trust", "add", str(pub), "--scope", "hf://acme/*"]) == 0
    assert main(["trust", "list"]) == 0
    assert f"{publisher.id()}  publisher-0  for hf://acme/*" in capsys.readouterr().out
    assert main(["trust", "remove", publisher.id()]) == 0
    assert main(["trust", "remove", publisher.id()]) == 1
    assert "no key" in capsys.readouterr().err


def test_a_key_trusted_already_is_still_pinned_for_the_repo(publisher, hub, recwarn):
    # Trusted everywhere by hand: no first-use warning, but the repo's key is pinned all the same, so a later
    # swap is caught. Read from the user's file: the engine's merged list drops a key's scopes when it is also
    # listed unscoped.
    loom.trust_key(publisher.line())
    _publish(hub, publisher)
    loom.Model.from_pretrained("acme/m")
    assert not [w for w in recwarn if "first use" in str(w.message)]
    assert "scope=hf://acme/* " in publisher.user_file.read_text()
    _publish(hub, publisher, who=1)
    with pytest.raises(loom.LoomError, match="publishes key .* but this machine pinned"):
        loom.Model.from_pretrained("acme/m")


def test_one_key_per_hub_owner_across_its_repos(publisher, hub):
    _publish(hub, publisher)
    with pytest.warns(RuntimeWarning, match="first use"):
        loom.Model.from_pretrained("acme/m")
    # Another acme repo, with no key of its own: the owner's pinned key vouches for it.
    _publish(hub, publisher, pub=False, repo_id="acme/two")
    assert loom.Model.from_pretrained("acme/two").call("infer", {}) == [7.0]
    # Another acme repo with a key of its own: refused before its download, whatever it signed.
    _publish(hub, publisher, who=1, repo_id="acme/three")
    hub.calls.clear()
    with pytest.raises(loom.LoomError, match=rf"publishes key {publisher.id(1)}.*every repo of acme"):
        loom.Model.from_pretrained("acme/three")
    assert ("m.gguf", "main") not in hub.calls
    # Another OWNER is another domain: its own key, pinned on its own first use.
    _publish(hub, publisher, who=1, repo_id="other/three")
    with pytest.warns(RuntimeWarning, match=r"for hf://other/\*"):
        assert loom.Model.from_pretrained("other/three").call("infer", {}) == [7.0]


def test_a_repo_publishing_two_keys_is_refused(publisher, hub):
    _publish(hub, publisher)
    (hub.repo / "second.pub").write_text(publisher.line(1) + "\n")
    with pytest.raises(loom.LoomError, match="publishes 2 keys"):
        loom.Model.from_pretrained("acme/m")
    assert not publisher.user_file.exists()
