"""What the binding does with a GGUF whose vocabulary it has never seen.

Still CI, still no checkpoint: every file here is a few hundred bytes written by `gguf` in a tmpdir --
a `tokenizer.ggml.model` tag, the one KV `GgufModel::load` insists on, and a placeholder tensor. What
they exercise is the one decision a fake handle cannot reach, because the C++ makes it during
construction: `Tokenizer::load`'s dispatch on that tag.

The regression these exist for: that dispatch used to end in an `else` that handed every unrecognized
tag to `Vocab::load`, which THROWS on anything but "llama"/"t5" -- and it threw inside `Model`'s
constructor, so a GGUF carrying a vocabulary the binding had not been taught was not a model missing a
tokenizer, it was a model that would not load. Teaching the exporter to write Supertonic's grapheme
table into its GGUF would have bricked every Supertonic model, which is how this was found.
"""
import numpy as np
import pytest
from gguf import GGUFWriter

import loom

# GgufModel::load requires this KV even when there is no graph to run.
EMPTY_TOPOLOGY = '{"version": 1, "nodes": []}'


def _write_gguf(path, tokenizer_model=None, extra=None):
    w = GGUFWriter(str(path), "loom-vocab-dispatch-fixture")
    w.add_string("loom.architecture", "vocab_dispatch_test")
    w.add_string("model.graph_topology", EMPTY_TOPOLOGY)
    if tokenizer_model is not None:
        w.add_tokenizer_model(tokenizer_model)
    for key, value in (extra or {}).items():
        if isinstance(value, str):
            w.add_string(key, value)
        else:
            w.add_array(key, value)
    # A GGUF with zero tensors hits a ggml_backend edge case when the buffer is sized; nothing reads it.
    w.add_tensor("test.placeholder", np.zeros(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _supertonic_table():
    """Printable ASCII -> 0.., in the same flat BMP-sized shape as the real unicode_indexer.json."""
    table = [-1] * 65536
    for cp in range(32, 127):
        table[cp] = cp - 32
    return table


class TestUnknownVocabularyDoesNotBreakLoading:
    def test_an_unrecognized_tokenizer_tag_leaves_the_model_loadable(self, tmp_path):
        path = _write_gguf(tmp_path / "unknown.gguf", tokenizer_model="some-future-family")
        model = loom.Model.from_file(path)  # the regression: this used to raise
        assert model.tokenizer is None

    def test_a_recognized_tag_with_no_vocabulary_data_is_loud_rather_than_silent(self, tmp_path):
        """The other half of the same decision, and it goes the other way on purpose. An UNKNOWN tag is
        a valid file this binding has not been taught, so it degrades to "no tokenizer". A tag it DOES
        know, with the data missing, is a malformed file -- silently reporting no tokenizer there would
        turn a broken export into a mystery at the call site instead of an error at the load."""
        path = _write_gguf(tmp_path / "empty_bert.gguf", tokenizer_model="bert")
        with pytest.raises(loom.LoomError, match="tokenizer.ggml.tokens"):
            loom.Model.from_file(path)

    def test_no_tokenizer_kv_at_all_is_still_the_no_vocabulary_answer(self, tmp_path):
        path = _write_gguf(tmp_path / "none.gguf")
        model = loom.Model.from_file(path)
        assert model.tokenizer is None
        with pytest.raises(RuntimeError, match="no tokenizer vocabulary"):
            model.tokenize("hello")


class TestSupertonicGraphemeVocabulary:
    """The family the dispatch fix was needed for: a TTS model that encodes text itself."""

    @pytest.fixture
    def model(self, tmp_path):
        path = _write_gguf(
            tmp_path / "supertonic.gguf", tokenizer_model="supertonic",
            extra={"tokenizer.ggml.supertonic.codepoint_to_id": _supertonic_table(),
                    "tokenizer.ggml.supertonic.default_lang": "es"},
        )
        return loom.Model.from_file(path)

    def test_it_reads_back_as_a_tokenizer_like_any_other_family(self, model):
        assert model.tokenizer is not None
        assert model.tokenizer.kind == "supertonic"
        # The VOCABULARY (95 printable ASCII ids), not the 65536-entry lookup table. Reporting the
        # table's length here would be off by three orders of magnitude.
        assert model.tokenizer.size == 95

    def test_an_omitted_lang_uses_the_file_s_own_default(self, model):
        expected = [ord(c) - 32 for c in "<es>hi.</es>"]
        assert model.tokenize("hi") == expected
        assert model.tokenize("hi", lang="es") == expected

    def test_a_named_lang_wins(self, model):
        assert model.tokenize("hi", lang="ko") == [ord(c) - 32 for c in "<ko>hi.</ko>"]

    def test_ids_round_trip_back_to_the_preprocessed_text(self, model):
        # detokenize inverts the codepoint table, not the preprocessing -- so the wrap and the
        # inserted period come back too, and asserting the whole string is what says so.
        assert model.detokenize(model.tokenize("hi")) == "<es>hi.</es>"

    def test_floats_detokenize_because_floats_are_what_infer_returns(self, model):
        assert model.detokenize([float(ord(c) - 32) for c in "hi"]) == "hi"


    def test_an_absent_default_lang_kv_falls_back_to_en(self, tmp_path):
        """Every Supertonic GGUF written before that KV existed has none, and "en" is the real
        `tokenize_str`'s own default -- so an old file tokenizes the same way it always did."""
        path = _write_gguf(
            tmp_path / "no_lang.gguf", tokenizer_model="supertonic",
            extra={"tokenizer.ggml.supertonic.codepoint_to_id": _supertonic_table()},
        )
        model = loom.Model.from_file(path)
        assert model.tokenizer.default_lang == "en"
        assert model.tokenize("hi") == [ord(c) - 32 for c in "<en>hi.</en>"]


class TestADecodeOnlyVocabularySaysSo:
    """Family 4's CTC character table is the first vocabulary here with no `encode` at all, and the
    point is that asking for one is an ERROR rather than an empty list: a CTC model takes audio, so
    there is nothing for an encode to be the inverse of (loom.cpp ADR-033)."""

    @pytest.fixture
    def ctc_model(self, tmp_path):
        path = str(tmp_path / "ctc.gguf")
        w = GGUFWriter(path, "loom-vocab-dispatch-fixture")
        w.add_string("loom.architecture", "vocab_dispatch_test")
        w.add_string("model.graph_topology", EMPTY_TOPOLOGY)
        w.add_tokenizer_model("ctc")
        w.add_token_list(["<pad>", "<s>", "</s>", "<unk>", "|", "H", "I"])
        w.add_pad_token_id(0)
        w.add_unk_token_id(3)
        w.add_uint32("tokenizer.ggml.word_delimiter_id", 4)
        w.add_tensor("test.placeholder", np.zeros(4, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return loom.Model.from_file(path)

    def test_the_tag_is_recognized_and_the_model_carries_a_tokenizer(self, ctc_model):
        assert ctc_model.tokenizer is not None
        assert ctc_model.tokenizer.kind == "ctc"
        assert ctc_model.tokenizer.size == 7

    def test_it_decodes_with_the_word_delimiter_as_a_space(self, ctc_model):
        assert ctc_model.detokenize([5, 6, 4, 5, 6]) == "HI HI"

    def test_encoding_raises_rather_than_returning_nothing(self, ctc_model):
        with pytest.raises(loom.LoomError, match="decodes only"):
            ctc_model.tokenize("HI")


class TestPocketTtsTextDoor:
    """Family 9's fifth leaf: a SentencePiece unigram whose `encode` is the reference's whole text path,
    sentence chunking included.

    Pinned here: the tag reaches `loom::PocketTtsVocab`, `tokenize` prepares the text (capital, full
    stop) and opens each chunk it cuts with the header carrying its tail (`<s>` for at most four words),
    and `detokenize` drops the headers. The exact ids are
    the engine's to prove (tests/ci/test_pocket_tts_vocab.cpp, and 7000/7000 against the reference).
    """

    @pytest.fixture
    def model(self, tmp_path):
        path = str(tmp_path / "pocket_tts.gguf")
        w = GGUFWriter(path, "loom-vocab-dispatch-fixture")
        w.add_string("loom.architecture", "vocab_dispatch_test")
        w.add_string("model.graph_topology", EMPTY_TOPOLOGY)
        w.add_tokenizer_model("pocket_tts")
        pieces = ["<unk>", "<s>", "</s>", "\u2581Hi", "\u2581the", "\u2581The", ".", "!"]
        w.add_token_list(pieces)
        w.add_token_scores([0.0, 0.0, 0.0] + [-1.0] * 5)
        w.add_token_types([2, 3, 3] + [1] * 5)
        w.add_unk_token_id(0)
        w.add_add_space_prefix(True)
        w.add_remove_extra_whitespaces(False)
        p = "tokenizer.ggml.pocket_tts."
        w.add_array(p + "replace_from", ["\n", "\r", "  "])
        w.add_array(p + "replace_to", [" ", " ", " "])
        w.add_array(p + "terminal", list(".!?"))
        w.add_array(p + "weak", list(",;:"))
        w.add_array(p + "closers", list("\"')"))
        w.add_array(p + "full_stop", ["."])
        w.add_array(p + "upper_from", ["h", "t"])
        w.add_array(p + "upper_to", ["H", "T"])
        w.add_array(p + "digits", list("0123456789"))
        w.add_array(p + "sentence_end_ids", [6, 7])
        w.add_array(p + "clause_end_ids", [0])
        w.add_int32(p + "max_tokens_per_chunk", 2)
        w.add_int32(p + "chunk_header_short", 1)
        w.add_int32(p + "chunk_header_long", 2)
        w.add_int32(p + "short_chunk_max_words", 4)
        w.add_tensor("test.placeholder", np.zeros(4, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return loom.Model.from_file(path)

    def test_the_tag_is_recognized_and_the_model_carries_a_tokenizer(self, model):
        assert model.tokenizer is not None
        assert model.tokenizer.kind == "pocket_tts"
        assert model.tokenizer.size == 8

    def test_tokenize_is_the_whole_text_path(self, model):
        # "hi the. the!" -> "Hi the. the!" -> two sentences over a budget of two -> "Hi the." and
        # "The!", each prepared on its own, each opened by `<s>` (two words and one: the short tail).
        assert model.tokenize("hi the. the!") == [1, 3, 4, 6, 1, 5, 7]

    def test_ids_decode_back_without_the_headers(self, model):
        assert model.detokenize([1, 3, 4, 6, 2, 5, 7]) == "Hi the. The!"


class TestVoxCpm2TextDoor:
    """Family 9's sixth leaf: a rank-merged character BPE with byte fallback, whose `encode` is the
    reference's text path -- whitespace runs to one space, the BPE, then multi-character Chinese pieces
    split back into characters.

    Pinned here: the tag reaches `loom::VoxCpmVocab`, `tokenize` is the whole path (no BOS, the split
    applied), and `detokenize` undoes the `▁`. The exact ids are the engine's to prove
    (tests/ci/test_voxcpm_vocab.cpp, and 4992/4992 against the reference).
    """

    @pytest.fixture
    def model(self, tmp_path):
        path = str(tmp_path / "voxcpm2.gguf")
        w = GGUFWriter(path, "loom-vocab-dispatch-fixture")
        w.add_string("loom.architecture", "vocab_dispatch_test")
        w.add_string("model.graph_topology", EMPTY_TOPOLOGY)
        w.add_tokenizer_model("voxcpm2")
        pieces = ["<unk>", "<s>"] + [f"<0x{b:02X}>" for b in range(256)] + \
            ["\u2581", "H", "i", "Hi", "\u2581Hi", "\u4f60", "\u597d", "\u4f60\u597d", "\u2581\u4f60\u597d"]
        ids = {p: i for i, p in enumerate(pieces)}
        w.add_token_list(pieces)
        w.add_token_types([3, 3] + [6] * 256 + [1] * 9)
        w.add_token_merges(["H i", "\u2581 Hi", "\u4f60 \u597d", "\u2581 \u4f60\u597d"])
        w.add_unk_token_id(0)
        p = "tokenizer.ggml.voxcpm2."
        w.add_array(p + "added_tokens", ["<unk>", "<s>"])
        w.add_string(p + "prepend", "\u2581")
        w.add_string(p + "space", "\u2581")
        w.add_array(p + "split_from", [ids["\u4f60\u597d"], ids["\u2581\u4f60\u597d"]])
        w.add_array(p + "split_offsets", [0, 2, 4])
        w.add_array(p + "split_to", [ids["\u4f60"], ids["\u597d"]] * 2)
        w.add_tensor("test.placeholder", np.zeros(4, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return loom.Model.from_file(path)

    def test_the_tag_is_recognized_and_the_model_carries_a_tokenizer(self, model):
        assert model.tokenizer is not None
        assert model.tokenizer.kind == "voxcpm2"
        assert model.tokenizer.size == 267

    def test_tokenize_is_the_whole_text_path(self, model):
        # "Hi\n\n你好" -> "Hi 你好" -> ▁Hi ▁你好 -> the Chinese piece split, its `▁` with it. No BOS.
        assert model.tokenize("Hi\n\n\u4f60\u597d") == [262, 263, 264]

    def test_ids_decode_back(self, model):
        assert model.detokenize([262, 258]) == "Hi "


class TestChatterboxTextDoor:
    """Family 9's fourth leaf: a character-level BPE whose `encode` is the reference's whole text path.

    The point for this binding is that the tag reaches `loom::ChatterboxVocab` and that `tokenize` is
    the WHOLE path -- `punc_norm` included -- so a caller hands over the sentence as typed. The exact
    ids are the engine's to prove (tests/ci/test_chatterbox_vocab.cpp, and 3000/3000 against the
    reference); what is pinned here is that this door is the engine's and not a second implementation.
    """

    @pytest.fixture
    def model(self, tmp_path):
        path = str(tmp_path / "chatterbox.gguf")
        w = GGUFWriter(path, "loom-vocab-dispatch-fixture")
        w.add_string("loom.architecture", "vocab_dispatch_test")
        w.add_string("model.graph_topology", EMPTY_TOPOLOGY)
        w.add_tokenizer_model("chatterbox")
        tokens = ["[STOP]", "[UNK]", "[SPACE]", ".", "H", "i", "t", "h", "e", "th", "the"]
        w.add_token_list(tokens)
        w.add_token_merges(["t h", "th e"])
        w.add_unk_token_id(1)
        p = "tokenizer.ggml.chatterbox."
        w.add_array(p + "added_tokens", ["[STOP]", "[UNK]", "[SPACE]"])
        w.add_array(p + "word_chars", ["H", "i", "t", "h", "e"])
        w.add_array(p + "replace_from", [";"])
        w.add_array(p + "replace_to", [", "])
        w.add_array(p + "sentence_enders", [".", "!", "?", "-", ","])
        w.add_array(p + "upper_from", ["h"])
        w.add_array(p + "upper_to", ["H"])
        w.add_array(p + "decode_drop", ["[STOP]", "[UNK]"])
        w.add_string(p + "space_token", "[SPACE]")
        w.add_string(p + "terminal", ".")
        w.add_string(p + "empty_text", "Hi.")
        w.add_tensor("test.placeholder", np.zeros(4, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return loom.Model.from_file(path)

    def test_the_tag_is_recognized_and_the_model_carries_a_tokenizer(self, model):
        assert model.tokenizer is not None
        assert model.tokenizer.kind == "chatterbox"
        assert model.tokenizer.size == 11

    def test_tokenize_is_the_whole_text_path(self, model):
        # "hi the" -> punc_norm -> "Hi the." -> "Hi[SPACE]the." -> H, i, [SPACE], the, .
        assert model.tokenize("hi the") == [4, 5, 2, 10, 3]

    def test_ids_decode_back_to_the_normalized_sentence(self, model):
        assert model.detokenize([4, 5, 2, 10, 3]) == "Hi the."


class TestLanguageArgumentIsRejectedWhereItCannotBeHonoured:
    """A dropped argument is the failure this rejection prevents: a caller asking for Korean and
    quietly getting whatever the tokenizer does by default."""

    @pytest.fixture
    def byte_model(self, tmp_path):
        # A minimal real ByT5-family vocabulary: pad/eos/unk then one id per byte.
        path = str(tmp_path / "byt5.gguf")
        w = GGUFWriter(path, "loom-vocab-dispatch-fixture")
        w.add_string("loom.architecture", "vocab_dispatch_test")
        w.add_string("model.graph_topology", EMPTY_TOPOLOGY)
        w.add_tokenizer_model("byt5")
        w.add_token_list(["<pad>", "</s>", "<unk>"] + [""] * 256)
        w.add_pad_token_id(0)
        w.add_eos_token_id(1)
        w.add_unk_token_id(2)
        w.add_tensor("test.placeholder", np.zeros(4, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return loom.Model.from_file(path)

    def test_a_vocabulary_with_no_language_concept_refuses_a_lang(self, byte_model):
        assert byte_model.tokenizer.kind == "byt5"
        with pytest.raises(loom.LoomError, match="takes no language argument"):
            byte_model.tokenize("hi", lang="ko")

    def test_the_same_vocabulary_tokenizes_fine_without_one(self, byte_model):
        assert byte_model.tokenize("hi") == [ord("h") + 3, ord("i") + 3, 1]


class TestCosyVoice3TextDoor:
    """Family 9's seventh leaf: Qwen2's byte-level BPE whose `encode` is the reference's text
    normalisation -- numbers spelled out, the paragraph split into pieces, each piece opened by
    `<|endoftext|>` so the driver can generate them in turn.

    Pinned here: the tag reaches `loom::CosyVoice3Vocab`, `tokenize` is the whole path (spelling and
    chunk headers), and `detokenize` drops the headers. The exact ids are the engine's to prove
    (tests/ci/test_cosyvoice3_vocab.cpp, and 9000/9000 against the reference). The file is the engine
    test's own fixture, written by its generator: a byte-level table with no merges the texts reach, so
    ids are UTF-8 bytes, `<|endoftext|>` is 256, and the chunk budgets are 12/6/4 tokens.
    """

    @pytest.fixture
    def model(self, tmp_path):
        import runpy
        import sys
        from pathlib import Path

        generator = Path(__file__).resolve().parents[2] / "vendor/loom.cpp/tests/fixtures/make_cosyvoice3_vocab_gguf.py"
        path = tmp_path / "cosyvoice3.gguf"
        argv = sys.argv
        sys.argv = [str(generator), str(path)]
        try:
            runpy.run_path(str(generator), run_name="__main__")
        finally:
            sys.argv = argv
        return loom.Model.from_file(str(path))

    def test_the_tag_is_recognized_and_the_model_carries_a_tokenizer(self, model):
        assert model.tokenizer is not None
        assert model.tokenizer.kind == "cosyvoice3"

    def test_tokenize_spells_numbers_and_opens_every_chunk(self, model):
        ids = model.tokenize("Aa. Bb. Cc. Dd.")
        assert ids == [256, *b"Aa. Bb. Cc.", 256, *b" Dd."]
        assert model.tokenize("I am 12") == [256, *b"I am twelve."]

    def test_detokenize_drops_the_headers(self, model):
        assert model.detokenize(model.tokenize("Aa. Bb. Cc. Dd.")) == "Aa. Bb. Cc. Dd."


class TestSopranoTextDoor:
    """Family 9's eighth leaf: a character BPE whose `encode` is the reference's text path --
    tortoise-tts's English normaliser, the sentence split and merge, each sentence wrapped as
    `[STOP][TEXT]{sentence}[START]` so the driver can generate them in turn.

    Pinned here: the tag reaches `loom::SopranoVocab`, `tokenize` is the whole path (normalisation and
    prompts), and `detokenize` drops the prompt's control ids. The exact ids are the engine's to prove
    (tests/ci/test_soprano_vocab.cpp, and 20,000/20,000 against the reference). The file is the engine
    test's own fixture: the reference's rule tables, and a character table where ' ' is 4, '.' is 13,
    'a'..'z' are 25..50 and the merges make "th" 51 and "the" 52.
    """

    @pytest.fixture
    def model(self, tmp_path):
        import runpy
        import sys
        from pathlib import Path

        generator = Path(__file__).resolve().parents[2] / "vendor/loom.cpp/tests/fixtures/make_soprano_vocab_gguf.py"
        path = tmp_path / "soprano.gguf"
        argv = sys.argv
        sys.argv = [str(generator), str(path)]
        try:
            runpy.run_path(str(generator), run_name="__main__")
        finally:
            sys.argv = argv
        return loom.Model.from_file(str(path))

    def test_the_tag_is_recognized_and_the_model_carries_a_tokenizer(self, model):
        assert model.tokenizer is not None
        assert model.tokenizer.kind == "soprano"

    def test_tokenize_normalises_and_wraps_every_sentence(self, model):
        letter = lambda c: 25 + ord(c) - ord("a")
        # "Hi 2." is cleaned to "hi two." and wrapped: [STOP] [TEXT] ... [START].
        assert model.tokenize("Hi 2.") == [3, 1, letter("h"), letter("i"), 4, letter("t"), letter("w"),
                                          letter("o"), 13, 2]

    def test_detokenize_drops_the_prompt(self, model):
        assert model.detokenize(model.tokenize("Hi 2.")) == "hi two."


# -- the phonemizer a voice carries (loom.cpp ADR-145) -----------------------------------------------

# The script contract: `phonemize(codepoints, lang) -> ipa, dropped` with `lang` the 0-based index into
# `loom.text.languages`, an optional `set_lexicon(lang, entries)` that merges, and the host's
# `phonemizer_data(lang)`. Language "x" maps a -> ɑ and b -> β from its data; "y" has none, so everything
# it is given comes back dropped.
_PHONEMIZER = r'''
local tables, lexicons = {}, {}
local function table_of(lang)
  local t = tables[lang]
  if t == nil then
    t = {}
    for from, to in (phonemizer_data(lang) or ""):gmatch("(%d+)=(%d+);") do t[tonumber(from)] = tonumber(to) end
    tables[lang] = t
  end
  return t
end
function phonemize(cps, lang)
  local word = lexicons[lang] and lexicons[lang][table.concat(cps, ",")]
  if word then return word, {} end
  local t, ipa, dropped = table_of(lang), {}, {}
  for _, cp in ipairs(cps) do
    if t[cp] then ipa[#ipa + 1] = t[cp] else dropped[#dropped + 1] = cp end
  end
  return ipa, dropped
end
function set_lexicon(lang, entries)
  lexicons[lang] = lexicons[lang] or {}
  for _, e in ipairs(entries) do lexicons[lang][table.concat(e[1], ",")] = e[2] end
end
'''


def _write_phoneme_voice(path, phonemizer=None, kind="lua"):
    """A `phonemes` vocabulary with Piper's framing, and the phonemizer keys when `phonemizer` is given."""
    w = GGUFWriter(str(path), "loom-phonemizer-fixture")
    w.add_string("loom.architecture", "phonemizer_test")
    w.add_string("model.graph_topology", EMPTY_TOPOLOGY)
    w.add_tokenizer_model("phonemes")
    w.add_array("tokenizer.ggml.tokens", ["<blank>", "<bos>", "<eos>", "ɑ", "β"])
    w.add_int32("tokenizer.ggml.phoneme.bos_id", 1)
    w.add_int32("tokenizer.ggml.phoneme.eos_id", 2)
    w.add_int32("tokenizer.ggml.phoneme.blank_id", -1)
    w.add_bool("tokenizer.ggml.phoneme.interleave_blank", False)
    if phonemizer is not None:
        w.add_array("loom.text.languages", ["x", "y"])
        w.add_string("loom.phonemizer.kind", kind)
        w.add_string("loom.phonemizer.script", phonemizer)
        w.add_string("loom.phonemizer.data.x", "97=593;98=946;")
    w.add_tensor("test.placeholder", np.zeros(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


class TestAFilesOwnPhonemizer:
    """The binding's half of ADR-145: a `phonemes` file that carries its phonemizer loads it with the
    vocabulary, through the engine's `loom::Tokenizer`, so the language code maps to the script's index in
    one place for every host."""

    @pytest.fixture
    def tokenizer(self, tmp_path):
        return loom.Model.from_file(_write_phoneme_voice(tmp_path / "voice.gguf", _PHONEMIZER)).tokenizer

    def test_it_phonemizes_by_language_code_and_reports_what_it_dropped(self, tokenizer):
        assert tokenizer.kind == "phonemes" and tokenizer.has_phonemizer
        assert tokenizer.phonemize("ab") == ("ɑβ", ""), "no language is the file's first"
        assert tokenizer.phonemize("ba1", "x") == ("βɑ", "1")
        assert tokenizer.phonemize("ab", "y") == ("", "ab")
        assert tokenizer.encode(tokenizer.phonemize("ba")[0]) == [1, 4, 3, 2], "the voice's table encodes it"

    def test_a_language_the_file_does_not_declare_is_refused(self, tokenizer):
        with pytest.raises(loom.LoomError, match="'z' is not in this file's loom.text.languages"):
            tokenizer.phonemize("a", "z")

    def test_a_lexicon_merges_into_the_one_language(self, tokenizer):
        tokenizer.set_lexicon({"ab": "β"}, lang="y")
        assert tokenizer.phonemize("ab", "y") == ("β", "")
        assert tokenizer.phonemize("ab", "x") == ("ɑβ", ""), "only the language it was given"
        tokenizer.set_lexicon({"ba": "ɑ"}, lang="y")
        assert tokenizer.phonemize("ab", "y") == ("β", ""), "a second lexicon merges, it does not replace"
        with pytest.raises(TypeError):
            tokenizer.set_lexicon("ab\tβ", lang="y")

    def test_a_voice_without_the_keys_has_no_phonemizer(self, tmp_path):
        tokenizer = loom.Model.from_file(_write_phoneme_voice(tmp_path / "plain.gguf")).tokenizer
        assert tokenizer.kind == "phonemes" and not tokenizer.has_phonemizer
        assert tokenizer.encode("βɑ") == [1, 4, 3, 2]
        with pytest.raises(loom.LoomError, match="carries no phonemizer"):
            tokenizer.phonemize("ab")

    def test_a_script_without_set_lexicon_refuses_a_lexicon(self, tmp_path):
        script = _PHONEMIZER.split("function set_lexicon")[0]
        tokenizer = loom.Model.from_file(_write_phoneme_voice(tmp_path / "v.gguf", script)).tokenizer
        with pytest.raises(loom.LoomError, match="set_lexicon"):
            tokenizer.set_lexicon({"ab": "β"})

    def test_a_phonemizer_of_another_kind_is_a_malformed_file(self, tmp_path):
        """A tag the engine knows with data it cannot run fails the load, as a known vocabulary tag with
        its data missing does: that file is broken, not new."""
        with pytest.raises(loom.LoomError, match="'python', not 'lua'"):
            loom.Model.from_file(_write_phoneme_voice(tmp_path / "py.gguf", _PHONEMIZER, kind="python"))
