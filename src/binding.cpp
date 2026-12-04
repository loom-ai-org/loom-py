// The pybind11 layer: one class, because a loom model is one thing.
//
// **What a binding for this engine has to expose is unusually small**, and that is the architecture
// showing through rather than an unfinished job. A loom GGUF carries its own graph topologies and its
// own driver script, so there is no per-architecture Python to write: loading a model means
// registering every topology it declares and handing the engine the Lua it shipped with, and running
// one means calling that driver's entry point. A model this layer has never heard of works the day
// the exporter can produce it.
//
// So the C++ here is deliberately the same sequence every one of the engine's own end-to-end tests
// performs by hand -- register modules, attach a cache to the ones that declare they need it, load
// the script, call `infer` -- with the per-test hardcoding replaced by `topology_names()` and
// `GraphTopology::uses_kv_cache()`. Everything else, including how a host is supposed to shape its
// inputs, belongs in `loom/__init__.py` where it can be read and changed without a compiler.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "loom/loom.h"
#include "loom/core/model_contract.h"
#include "loom/core/model_trust.h"
#include "loom/core/chat_template.h"
#include "loom/core/text_generate.h"
#include "loom/core/text_classify.h"
#include "loom/core/transcribe.h"
#include "loom/core/transcribe_stream.h"

#include <ggml.h>

#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// The model's own tokenizer, if it carries one.
//
// **Six vocabulary families and one dispatch, taken from `tools/loom_cli/main.cpp`** -- the only
// other host that does this, and the one that learned the ordering the hard way. A GGUF says which it
// has in `tokenizer.ggml.model`: "gpt2" is byte-level BPE, "bert" is WordPiece, "byt5" is byte-level,
// "llama"/"t5" are SentencePiece, "supertonic" is SupertonicTTS's grapheme codepoint table, and "ctc"
// is family 4's character table. The six classes share no base, so this holds one of each and asks
// whichever is non-null.
//
// **"ctc" is the one that can only DECODE**, and it is a property of the scheme rather than a gap: a
// CTC model has no text input, so its ids come out of a head's argmax and there is nothing for an
// encode to be the inverse of (loom.cpp ADR-033). `encode` on one raises naming that, which is the
// same shape as the language-argument rejection below -- a method that silently returned nothing
// would be the failure this dispatch exists to prevent.
//
// **Every family is dispatched by NAME, and an unrecognized tag yields no tokenizer rather than an
// error.** This used to be four `if`s and an `else` that fell through to `Vocab::load`, which throws on
// any tag that is not "llama"/"t5" (loom.cpp `src/core/vocab.cpp`) -- and that throw happened inside
// `Model`'s constructor, so a GGUF carrying a vocabulary this binding had not been taught yet did not
// merely lack a tokenizer, it FAILED TO LOAD AT ALL. Adding "supertonic" to the exporter's output would
// have broken loading every Supertonic model, which is how this was found. A name-per-family cascade
// keeps `Vocab::load` seeing only the two tags it accepts, and makes the next new family a missing
// feature instead of a broken file.
//
// **A model may carry none, and that is not a defect.** The phoneme-input TTS families (Matcha, VITS,
// Kokoro, StyleTTS2) consume ids a phonemiser produces outside the engine, so their GGUFs have no
// vocabulary to embed. `kind()` is empty for those and `Model.tokenizer` is None on the Python side,
// which is a better answer than an object whose every method raises.
class Tokenizer {
public:
    static std::unique_ptr<Tokenizer> load(const loom::GgufModel& model) {
        if (!model.has_kv("tokenizer.ggml.model")) return nullptr;
        std::unique_ptr<Tokenizer> tokenizer(new Tokenizer());
        tokenizer->kind_ = model.kv_str("tokenizer.ggml.model");
        if (tokenizer->kind_ == "bert") {
            tokenizer->wordpiece_ = loom::WordPieceVocab::load(model);
        } else if (tokenizer->kind_ == "byt5") {
            tokenizer->byte_ = loom::ByteVocab::load(model);
        } else if (tokenizer->kind_ == "gpt2") {
            tokenizer->bpe_ = loom::BpeVocab::load(model);
        } else if (tokenizer->kind_ == "phonemes") {
            // The phoneme-input TTS families, which had no vocabulary at all until the symbol table
            // their checkpoints always carried was exported (loom/core/phoneme_vocab.h). `tokenize`
            // takes IPA and returns model-ready ids, assembly included -- the same shape Supertonic's
            // grapheme table already had, one step further down the pipeline.
            //
            // Through the engine's `loom::Tokenizer` (ADR-139) rather than `PhonemeVocab` directly,
            // because for this family it also loads the rule-based phonemizer a file may carry
            // (loom.cpp ADR-145) and maps a language code to it. That mapping then has one copy, the
            // engine's, for loom-py, `loom_cli` and the web binding alike.
            tokenizer->phonemes_ = loom::Tokenizer::load(model);
        } else if (tokenizer->kind_ == "ctc") {
            tokenizer->ctc_ = loom::CtcVocab::load(model);
        } else if (tokenizer->kind_ == "supertonic") {
            tokenizer->supertonic_ = loom::SupertonicTextVectorizer::load(model);
        } else if (tokenizer->kind_ == "f5") {
            // Family 9's third leaf. A CHARACTER table, so `encode` is a codepoint scan -- and it is a
            // PARTIAL door by construction: F5-TTS's own front end runs rjieba segmentation and
            // pypinyin before a single id, and only the table half can ship in a GGUF. It reproduces
            // that function exactly for ordinary English prose and raises by name on CJK rather than
            // mapping Chinese character by character, which would return the unknown id for a whole
            // sentence and synthesise confident nonsense.
            tokenizer->f5_ = loom::F5Vocab::load(model);
        } else if (tokenizer->kind_ == "chatterbox") {
            // Family 9's fourth leaf. A character-level BPE (NOT byte-level "gpt2") whose `encode` is
            // the reference's whole text path: `punc_norm`, spaces to `[SPACE]`, then the BPE. So a
            // caller hands it the sentence as typed, exactly as `ChatterboxTTS.generate` takes it.
            tokenizer->chatterbox_ = loom::ChatterboxVocab::load(model);
        } else if (tokenizer->kind_ == "pocket_tts") {
            // Family 9's fifth leaf. A SentencePiece unigram whose `encode` is the reference's whole
            // text path: prepare the text, split it into sentence chunks, prepare and tokenize each,
            // `</s>` between them -- the driver generates each chunk from a fresh copy of the voice.
            // So a caller hands it the text as typed, however long.
            tokenizer->pocket_tts_ = loom::PocketTtsVocab::load(model);
        } else if (tokenizer->kind_ == "voxcpm2") {
            // Family 9's sixth leaf. A character-level BPE merged by rank, with byte fallback, whose
            // `encode` is the reference's text path: whitespace runs to one space, the BPE, then its
            // multi-character Chinese pieces split back into characters. The driver appends
            // `<|audio_start|>`, as the reference does after tokenizing.
            tokenizer->voxcpm_ = loom::VoxCpmVocab::load(model);
        } else if (tokenizer->kind_ == "cosyvoice3") {
            // Family 9's seventh leaf. Qwen2's byte-level BPE whose `encode` is the reference's text
            // normalisation: numbers spelled out, the paragraph split into pieces, each piece's ids
            // opened by `<|endoftext|>` -- the driver generates the pieces in turn and joins the audio.
            tokenizer->cosyvoice3_ = loom::CosyVoice3Vocab::load(model);
        } else if (tokenizer->kind_ == "soprano") {
            // Family 9's eighth leaf. A character BPE whose `encode` is the reference's text path:
            // tortoise-tts's English normaliser, the sentence split, each sentence wrapped in the
            // prompt `[STOP][TEXT]...[START]` -- the driver generates the sentences in turn.
            tokenizer->soprano_ = loom::SopranoVocab::load(model);
        } else if (tokenizer->kind_ == "kale_tts") {
            // kale-tts-1-tiny: upstream's JavaScript front end (dizione's rules, its lexicons, homographs and GRU
            // guesser, British files for en-GB) and Ettin's sub-tokens, packed per sentence for the driver
            // (loom.cpp ADR-142). The language picks the accent; the text door passes the voice's.
            tokenizer->kale_tts_ = loom::KaleTtsVocab::load(model);
        } else if (tokenizer->kind_ == "plamo") {
            // PFN's PLaMo: a scored unigram decoded by Viterbi with byte fallback (loom.cpp ADR-132).
            tokenizer->plamo_ = loom::PlamoVocab::load(model);
        } else if (tokenizer->kind_ == "llama" || tokenizer->kind_ == "t5") {
            tokenizer->spm_ = loom::Vocab::load(model);
        }
        if (!tokenizer->valid()) return nullptr;
        return tokenizer;
    }

    bool valid() const {
        return spm_ || bpe_ || wordpiece_ || byte_ || supertonic_ || phonemes_ || ctc_ || f5_ ||
               chatterbox_ || pocket_tts_ || voxcpm_ || cosyvoice3_ || soprano_ || plamo_ || kale_tts_;
    }
    const std::string& kind() const { return kind_; }

    size_t size() const {
        if (spm_) return spm_->size();
        if (bpe_) return bpe_->size();
        if (wordpiece_) return wordpiece_->size();
        if (byte_) return byte_->size();
        if (phonemes_) return phonemes_->size();
        if (ctc_) return ctc_->size();
        if (f5_) return f5_->size();
        if (chatterbox_) return chatterbox_->size();
        if (pocket_tts_) return pocket_tts_->size();
        if (voxcpm_) return voxcpm_->size();
        if (cosyvoice3_) return cosyvoice3_->size();
        if (soprano_) return soprano_->size();
        if (plamo_) return plamo_->size();
        if (kale_tts_) return kale_tts_->size();
        // n_tokens(), not vocab_size() -- the latter is the 65536-entry BMP lookup table, which is not
        // what any caller reading `tokenizer.size()` means.
        return supertonic_->n_tokens();
    }

    // `lang` is the "optional argument, else the model's own declared default" shape: only a vocabulary
    // that is parameterized by language can honour it, and the rest say so rather than ignoring it. An
    // argument silently dropped is the failure mode this rejection exists to prevent -- a caller asking
    // for Korean and quietly getting English.
    std::vector<int32_t> encode(const std::string& text, const std::string& lang) const {
        if (kale_tts_) return kale_tts_->encode(text, lang);
        if (!lang.empty() && !supertonic_) {
            throw loom::SchemaError("tokenizer kind '" + kind_ + "' takes no language argument; only a "
                                    "vocabulary that tags its input by language (supertonic, kale_tts) does");
        }
        if (ctc_) {
            throw loom::SchemaError("tokenizer kind 'ctc' decodes only: a CTC model takes audio, so its "
                                    "vocabulary is the table its head's classes are named by and there "
                                    "is no segmentation rule to invert. Use decode().");
        }
        if (spm_) return spm_->encode(text);
        if (bpe_) return bpe_->encode(text);
        if (wordpiece_) return wordpiece_->encode(text);
        if (byte_) return byte_->encode(text);
        if (phonemes_) return phonemes_->encode(text);
        // TABLE ids, not graph ids: the driver adds the filler-token offset the embedding reserves
        // row 0 for, the same way it does for a caller who built the ids elsewhere.
        if (f5_) return f5_->encode(text);
        // Without the start/stop ids, which the driver adds -- as `generate` does after tokenizing.
        if (chatterbox_) return chatterbox_->encode(text);
        if (pocket_tts_) return pocket_tts_->encode(text);
        if (voxcpm_) return voxcpm_->encode(text);
        if (cosyvoice3_) return cosyvoice3_->encode(text);
        if (soprano_) return soprano_->encode(text);
        if (plamo_) return plamo_->encode(text);
        return supertonic_->tokenize(text, lang);  // empty lang -> the file's own default_lang
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        if (spm_) return spm_->decode(ids);
        if (bpe_) return bpe_->decode(ids);
        if (wordpiece_) return wordpiece_->decode(ids);
        if (byte_) return byte_->decode(ids);
        if (phonemes_) return phonemes_->decode(ids);
        if (ctc_) return ctc_->decode(ids);
        if (f5_) return f5_->decode(ids);
        if (chatterbox_) return chatterbox_->decode(ids);
        if (pocket_tts_) return pocket_tts_->decode(ids);
        if (voxcpm_) return voxcpm_->decode(ids);
        if (cosyvoice3_) return cosyvoice3_->decode(ids);
        if (soprano_) return soprano_->decode(ids);
        if (plamo_) return plamo_->decode(ids);
        if (kale_tts_) return kale_tts_->decode(ids);
        return supertonic_->detokenize(ids);
    }

    // Empty for every family that has no such concept, which is every family but supertonic.
    std::string default_lang() const { return supertonic_ ? supertonic_->default_lang() : std::string{}; }

    // The rule-based phonemizer a "phonemes" file carries (loom.cpp ADR-145). `lang` is a code from
    // `loom.text.languages`, empty for the first; the engine refuses a code the file does not declare.
    bool has_phonemizer() const { return phonemes_ && phonemes_->has_phonemizer(); }
    loom::RuleBasedPhonemizer::Result phonemize(const std::string& text, const std::string& lang) const {
        return require_phonemizer().phonemize(text, lang);
    }
    void set_lexicon(const std::string& lang,
                     const std::vector<std::pair<std::string, std::string>>& entries) const {
        require_phonemizer().set_lexicon(lang, entries);
    }

private:
    Tokenizer() = default;
    const loom::Tokenizer& require_phonemizer() const {
        if (!has_phonemizer()) {
            throw loom::SchemaError("this file carries no phonemizer (no `loom.phonemizer.kind`): its "
                                    "phonemes come from an installed provider, `loom.phonemizers`");
        }
        return *phonemes_;
    }
    std::string kind_;
    std::unique_ptr<loom::Vocab> spm_;
    std::unique_ptr<loom::BpeVocab> bpe_;
    std::unique_ptr<loom::WordPieceVocab> wordpiece_;
    std::unique_ptr<loom::ByteVocab> byte_;
    std::unique_ptr<loom::SupertonicTextVectorizer> supertonic_;
    std::unique_ptr<loom::PlamoVocab> plamo_;
    std::unique_ptr<loom::Tokenizer> phonemes_;  // the engine's dispatch, for its phonemizer
    std::unique_ptr<loom::CtcVocab> ctc_;
    std::unique_ptr<loom::F5Vocab> f5_;
    std::unique_ptr<loom::ChatterboxVocab> chatterbox_;
    std::unique_ptr<loom::PocketTtsVocab> pocket_tts_;
    std::unique_ptr<loom::VoxCpmVocab> voxcpm_;
    std::unique_ptr<loom::CosyVoice3Vocab> cosyvoice3_;
    std::unique_ptr<loom::SopranoVocab> soprano_;
    std::unique_ptr<loom::KaleTtsVocab> kale_tts_;
};

// One driver input, marshalled. A driver's world is numbers and arrays of numbers -- the bridge's own
// Value variant is exactly those two -- so this is the whole conversion, and it is a free function
// because two entry points need it: `call`, and the extra inputs a `generate` forwards.
loom::LoomLuaBridge::Value to_value(const std::string& key, const py::handle& value) {
    if (py::isinstance<py::float_>(value) || py::isinstance<py::int_>(value)) {
        return value.cast<double>();
    }
    try {
        return value.cast<std::vector<double>>();
    } catch (const py::cast_error&) {
        throw std::runtime_error(
            "input '" + key + "' is neither a number nor a sequence of numbers. A driver's "
            "inputs are numbers and arrays of numbers; anything with more structure than "
            "that belongs in the model, not in the call.");
    }
}

// Owns everything the engine needs alive for the duration of a session, in an order that matters:
// the bridge holds non-owning references to the model and the cache, so they are declared first and
// destroyed last.
// One live transcription on a loaded model: the engine's `TranscriptionStream`, whose state is its own
// (ADR-098), so several of these on one `Model` do not see each other. Python keeps the `Model` alive for
// as long as a stream of it is (`keep_alive` below), since the stream holds its bridge by reference.
class Stream {
public:
    Stream(loom::LoomLuaBridge& bridge, const loom::GgufModel& model,
           loom::audio::TranscriptionStream::Inputs inputs)
        : stream_(bridge, model, std::move(inputs)) {}

    py::dict push(const std::vector<float>& samples) { return update(stream_.push(samples)); }
    py::dict finish() { return update(stream_.finish()); }
    void reset() { stream_.reset(); }
    std::string text() const { return stream_.text(); }
    std::vector<int32_t> tokens() const { return stream_.tokens(); }
    bool finished() const { return stream_.finished(); }
    size_t state_bytes() const { return stream_.state().tensor_bytes() + stream_.state().value_bytes(); }

private:
    static py::dict update(const loom::audio::TranscriptUpdate& u) {
        py::dict d;
        d["tokens"] = u.tokens;
        d["text"] = u.text;
        d["delta"] = u.delta;
        d["revised"] = u.revised;
        d["samples"] = u.samples;
        return d;
    }

    loom::audio::TranscriptionStream stream_;
};

// VAD lines on two loaded models (loom.cpp ADR-127): the engine's `LineStream`, Silero cutting the audio into
// lines and the recogniser re-run over each line a push touched. Python keeps both Models alive.
class LineStream {
public:
    LineStream(loom::LoomLuaBridge& asr_bridge, const loom::GgufModel& asr, loom::LoomLuaBridge& vad_bridge,
               const loom::GgufModel& vad, loom::audio::LineOptions options)
        : stream_(asr_bridge, asr, vad_bridge, vad, std::move(options)) {}

    py::dict push(const std::vector<float>& samples) { return update(stream_.push(samples)); }
    py::dict finish() { return update(stream_.finish()); }
    void reset() { stream_.reset(); }
    bool finished() const { return stream_.finished(); }
    std::string text() const { return stream_.text(); }
    uint32_t sample_rate() const { return stream_.sample_rate(); }
    py::list lines() const {
        py::list out;
        for (const auto& line : stream_.lines()) out.append(as_dict(line));
        return out;
    }

private:
    static py::dict as_dict(const loom::audio::Line& line) {
        py::dict d;
        d["start"] = line.start;
        d["samples"] = line.samples;
        d["text"] = line.text;
        d["complete"] = line.complete;
        return d;
    }
    py::dict update(const loom::audio::LineUpdate& u) const {
        py::dict d;
        py::list touched;
        for (size_t k : u.touched) {
            py::dict line = as_dict(stream_.lines()[k]);
            line["index"] = k;
            touched.append(line);
        }
        d["touched"] = touched;
        d["ran"] = u.ran;
        d["samples"] = u.samples;
        return d;
    }

    loom::audio::LineStream stream_;
};

// One frame stream on a loaded model: the engine's `FrameStream` (ADR-106) -- a frame classifier's or
// frame embedder's rows, each handed back once its audio has arrived. The rows stay flat here; the
// Python side cuts them by `width`, which the engine has already checked divides them.
class FrameStream {
public:
    FrameStream(loom::LoomLuaBridge& bridge, const loom::GgufModel& model, loom::audio::FrameStream::Inputs inputs)
        : stream_(bridge, model, std::move(inputs)) {}

    py::dict push(const std::vector<float>& samples) { return update(stream_.push(samples)); }
    py::dict finish() { return update(stream_.finish()); }
    void reset() { stream_.reset(); }
    bool finished() const { return stream_.finished(); }
    uint32_t rows() const { return stream_.rows(); }
    py::dict layout() const {
        py::dict d;
        d["kind"] = stream_.output_kind();
        d["labels"] = stream_.labels();
        d["width"] = stream_.width();
        d["frame_rate"] = stream_.frame_rate();
        d["frame_offset"] = stream_.frame_offset();
        return d;
    }
    size_t state_bytes() const { return stream_.state().tensor_bytes() + stream_.state().value_bytes(); }

private:
    static py::dict update(const loom::audio::FrameUpdate& u) {
        py::dict d;
        d["values"] = u.values;
        d["first_row"] = u.first_row;
        d["n_rows"] = u.n_rows;
        d["samples"] = u.samples;
        d["row_start"] = u.row_start;
        d["row_duration"] = u.row_duration;
        return d;
    }

    loom::audio::FrameStream stream_;
};

// One token stream on a loaded model: the engine's `GenerationStream` (ADR-099), the same ids
// `generate` returns, handed back as they are drawn. Like `Stream`, its state is its own and it keeps
// the Model alive.
class TokenStream {
public:
    TokenStream(loom::LoomLuaBridge& bridge, const loom::GgufModel& model, std::vector<int32_t> prompt,
                loom::text::GenerateOptions options)
        : stream_(bridge, model, std::move(prompt), std::move(options)) {}

    std::vector<int32_t> next(uint32_t max_tokens) { return stream_.next(max_tokens); }
    void reset() { stream_.reset(); }
    std::vector<int32_t> tokens() const { return stream_.tokens(); }
    bool finished() const { return stream_.finished(); }
    bool stopped_on_eos() const { return stream_.stopped_on_eos(); }
    size_t state_bytes() const {
        const loom::StreamState& s = stream_.state();
        return s.tensor_bytes() + s.value_bytes() + s.parked_bytes() + s.cache_bytes();
    }

private:
    loom::text::GenerationStream stream_;
};

// Audio out (loom.cpp ADR-100): a TTS's waveform a piece at a time. The inputs are `infer`'s, marshalled
// once at open.
class SpeechStream {
public:
    SpeechStream(loom::LoomLuaBridge& bridge, loom::audio::SpeechStream::Inputs inputs)
        : stream_(bridge, std::move(inputs)) {}

    std::vector<float> next() { return stream_.next(); }
    void reset() { stream_.reset(); }
    bool finished() const { return stream_.finished(); }
    size_t pieces_done() const { return stream_.pieces_done(); }
    size_t pieces_total() const { return stream_.pieces_total(); }
    size_t samples() const { return stream_.samples(); }
    size_t state_bytes() const {
        const loom::StreamState& s = stream_.state();
        return s.tensor_bytes() + s.value_bytes() + s.parked_bytes() + s.cache_bytes();
    }

private:
    loom::audio::SpeechStream stream_;
};

// The codec half of a streamed pair (loom.cpp ADR-102): codes pushed as an LM makes them, samples back.
class CodecStream {
public:
    CodecStream(loom::LoomLuaBridge& bridge, loom::audio::CodecStream::Inputs inputs)
        : stream_(bridge, std::move(inputs)) {}

    std::vector<float> push(const std::vector<int32_t>& codes) { return stream_.push(codes); }
    std::vector<float> finish() { return stream_.finish(); }
    void reset() { stream_.reset(); }
    bool finished() const { return stream_.finished(); }
    size_t samples() const { return stream_.samples(); }
    size_t state_bytes() const {
        const loom::StreamState& s = stream_.state();
        return s.tensor_bytes() + s.value_bytes() + s.parked_bytes() + s.cache_bytes();
    }

private:
    loom::audio::CodecStream stream_;
};

// `verify=` and `trusted_keys=` (loom.cpp ADR-148, ADR-149) as the engine's per-load argument: "" leaves the
// policy to LOOM_VERIFY, `keys` are trusted for this load besides the configured ones, and `origin` is where the
// file came from (`hf://org/repo/file`), which a scoped key must match; "" is the file's own path. Arguments and
// not environment variables, which are process-wide: a load another Python thread makes meanwhile keeps its own.
loom::trust::Options load_options(const std::string& verify, const std::vector<std::string>& keys,
                                  const std::string& origin) {
    loom::trust::Options options;
    if (!verify.empty()) options.verify = loom::trust::parse_policy(verify, "verify");
    options.keys = keys;
    options.origin = origin;
    return options;
}

py::dict key_dict(const loom::trust::TrustedKey& k) {
    py::dict d;
    d["id"] = k.id;
    d["name"] = k.name;
    d["scopes"] = k.scopes;
    d["source"] = k.source;
    return d;
}

class Model {
public:
    // `device` is a loom device spec -- "" (which defers to $LOOM_DEVICE, then autodetection), "auto",
    // "cpu", "gpu", or a device name like "Vulkan0". The default is empty rather than "cpu" so that a
    // wheel built with a GPU backend uses it without every caller having to ask, while a wheel built
    // without one resolves to exactly the CPU it always did.
    explicit Model(const std::string& path, const std::string& device = std::string{},
                   const std::string& verify = std::string{}, const std::vector<std::string>& keys = {},
                   const std::string& origin = std::string{})
        // With the weights' size, so that "auto" passes over a device that cannot hold them -- one
        // that has run out does not say so at allocation, and the run dies later as ErrorDeviceLost.
        : device_(std::make_unique<loom::Device>(
              loom::Device::open(device, loom::GgufModel::load_metadata(path, load_options(verify, keys, origin))
                                             ->weight_bytes()))),
          verify_(verify),
          keys_(keys) {
        const loom::Backends backends = device_->backends();
        model_ = loom::GgufModel::load(path, backends, load_options(verify, keys, origin));
        if (model_ == nullptr) throw std::runtime_error("could not load a loom GGUF from " + path);

        bridge_ = std::make_unique<loom::LoomLuaBridge>(backends);
        names_ = model_->topology_names();

        // **`loom::register_topologies`, not a loop here.** A cache is made only if some topology
        // says it wants one, there are TWO kinds, and one of them now has two SCOPES -- attention
        // blocks want a `KvCache`, a hybrid's ShortConv blocks want a `ConvStateCache` (BACKLOG.md
        // P4.0.10), and a module declaring `kv_cache_scope: "private"` wants a KV cache of its own
        // rather than the shared one, which is what a classifier-free-guidance decode's second
        // stream is (loom.cpp ADR-023).
        //
        // This used to be that loop, written out, and it is why the engine grew a shared function:
        // the copy here did not learn the third rule, so a guided generation through this binding
        // would have run both streams into one cache and returned plausible, wrong tokens. The
        // engine's `Session` cannot simply be used instead -- it requires a driver script, and this
        // binding deliberately loads a GGUF without one -- so the part that decides correctness is
        // shared and the part that differs is not.
        //
        // Every cache is sized from the file's own declared geometry, which is why no caller passes
        // a context length: the model states it, `make_*_cache` reads it.
        caches_ = loom::register_topologies(*model_, device_->backends(), *bridge_);

        // Guarded, not bare: `kv_str` THROWS on a missing key, so an unconditional read here made a
        // GGUF without a driver fail to construct at all -- even though `has_driver()` below is written
        // for exactly that state and `call()` already refuses with a real message when it is empty. Same
        // shape of bug as the tokenizer dispatch above, in the same constructor: an optional property of
        // the file read as if it were mandatory.
        if (model_->has_kv("model.driver_script")) driver_ = model_->kv_str("model.driver_script");
        if (!driver_.empty()) bridge_->load_script(driver_);

        tokenizer_ = Tokenizer::load(*model_);
        chat_ = loom::ChatTemplate::load(*model_);
    }

    // What this session actually resolved to -- the ggml device name and its human-readable
    // description. Worth exposing because "device=''" means "decide for me", and a caller who did not
    // choose still needs to be able to find out what was chosen.
    std::string device_name() const { return device_->name(); }
    std::string device_description() const { return device_->description(); }
    // Empty unless "auto" passed a device over because the weights would not fit on it.
    std::string device_selection_note() const { return device_->selection_note(); }

    bool has_tokenizer() const { return tokenizer_ != nullptr; }
    std::string tokenizer_kind() const { return tokenizer_ ? tokenizer_->kind() : std::string{}; }
    size_t tokenizer_size() const { return require_tokenizer().size(); }
    std::string tokenizer_default_lang() const {
        return tokenizer_ ? tokenizer_->default_lang() : std::string{};
    }
    std::vector<int32_t> encode(const std::string& text, const std::string& lang) const {
        return require_tokenizer().encode(text, lang);
    }
    std::string decode(const std::vector<int32_t>& ids) const { return require_tokenizer().decode(ids); }

    // The phonemizer the file carries, if any (loom.cpp ADR-145): text to IPA, and what the script
    // could not read, which the Python layer warns about.
    bool has_phonemizer() const { return tokenizer_ && tokenizer_->has_phonemizer(); }
    py::tuple phonemize(const std::string& text, const std::string& lang) const {
        const loom::RuleBasedPhonemizer::Result result = require_tokenizer().phonemize(text, lang);
        return py::make_tuple(result.ipa, result.dropped);
    }
    void set_lexicon(const std::string& lang,
                     const std::vector<std::pair<std::string, std::string>>& entries) const {
        require_tokenizer().set_lexicon(lang, entries);
    }

    std::vector<std::string> topologies() const { return names_; }
    std::string architecture() const { return model_->architecture(); }

    // A VOICE FILE for this model (`loom::load_voice`, loom.cpp ADR-045): its tensors are driver inputs
    // by name, and the engine refuses one made for other weights. The check and the format live in the
    // engine so this binding and `loom_cli --voice` cannot disagree about either.
    bool takes_voice_files() const { return model_->has_kv("loom.voice.compat"); }
    // Under the policy and keys the model itself was loaded with: a voice is a file from the same publisher,
    // and `verify=False` on the model is the caller saying they trust what goes with it. Its origin is its own.
    py::dict load_voice(const std::string& path, const std::string& origin) const {
        const loom::VoiceFile voice = loom::load_voice(*model_, path, load_options(verify_, keys_, origin));
        py::dict inputs;
        for (const auto& [name, values] : voice.inputs) inputs[py::str(name)] = py::cast(values);
        py::dict out;
        out["name"] = voice.name;
        out["license"] = voice.license;
        out["origin"] = voice.origin;
        out["inputs"] = inputs;
        return out;
    }

    // WHAT THIS FILE SAYS IT IS, which is what the Python layer dispatches its end-to-end doors on.
    // `architecture` above is a per-MODEL name, so anything keyed on it would be a table of model names
    // living in this package -- exactly what loom-py's CLAUDE.md forbids and what the declared contract
    // exists to replace (loom.cpp docs/HIGH-LEVEL-API.md).
    //
    // Marshalled as a dict rather than a bound struct: every field is optional and absence is
    // meaningful, and a dict says "this key was not declared" in the one way Python already reads
    // without a sentinel per field. `declared` is separate because a host must be able to tell a file
    // that states its contract from one it has to be told about.
    py::dict contract() const { return contract_dict(*model_); }

    // One builder, used by `Model.contract` and by the module-level `contract_of` below. A second
    // spelling of this dict is a second answer to "what is this file", which is the one question the
    // declared contract exists to have exactly one of.
    static py::dict contract_dict(const loom::GgufModel& model) {
        const loom::ModelContract c = loom::ModelContract::read(model);
        py::dict out;
        out["declared"] = c.declared();
        out["task"] = c.task;
        out["input_kind"] = c.input_kind;
        out["output_kind"] = c.output_kind;
        out["interface"] = c.interface_name();
        // Every interface the file answers: the pair above, then a second entry point's (ADR-151).
        out["interfaces"] = c.interfaces();
        out["sample_rate"] = c.sample_rate;
        out["channels"] = c.channels;
        out["clip_samples"] = c.clip_samples;
        out["max_input_tokens"] = c.max_input_tokens;
        out["text_frontend"] = c.text_frontend;
        out["phoneme_alphabet"] = c.phoneme_alphabet;
        out["phonemizer_ruleset"] = c.phonemizer_ruleset;
        out["languages"] = c.languages;
        out["entry_points"] = c.entry_points;
        out["default_steps"] = c.default_steps;
        out["voices"] = c.voices;
        out["voice_languages"] = c.voice_languages;
        out["labels"] = c.labels;
        // How many answers a `class`/`embeddings` output gives, and the time a frame row covers
        // (ADR-062). Empty/0 for every other output.
        out["output_granularity"] = c.output_granularity;
        out["frame_rate"] = c.frame_rate;
        out["frame_offset"] = c.frame_offset;
        // The width of one `embeddings` row; 0 when undeclared (ADR-062's 2026-10-08 amendment).
        out["embedding_dim"] = c.embedding_dim;
        // The ASR names a caller may pass, as DECLARED -- read with no vocabulary, so a pre-contract
        // Whisper file (whose names resolve by spelling) reports none rather than a guess. These are
        // the lists `transcribe`'s refusals point at.
        if (c.task == loom::task_names::ASR) {
            const loom::audio::AsrDecodeTable t = loom::audio::AsrDecodeTable::read(model, nullptr, c);
            out["asr_languages"] = t.language_names;
            out["asr_tasks"] = t.task_names;
            out["asr_target_languages"] = t.target_language_names;
        }
        return out;
    }

    // The causal-LM decode loop, which is the ENGINE's (loom/core/text_generate.h) rather than a Python
    // reimplementation of it. The Python one that used to live in `Model.generate_ids` was correct and
    // was still a second copy: loom_cli's differed in three ways, and nothing but coincidence kept this
    // one in step. Both hosts call the same function now.
    std::vector<int32_t> generate(const std::vector<int32_t>& tokens, uint32_t max_new_tokens,
                                  int32_t eos_token, const py::dict& extra_inputs,
                                  const std::optional<float>& temperature,
                                  const std::optional<int32_t>& top_k,
                                  const std::optional<float>& top_p,
                                  const std::optional<uint32_t>& seed) {
        if (driver_.empty()) {
            throw std::runtime_error(
                "this GGUF carries no driver script, so there is nothing to generate with.");
        }
        return loom::text::generate(*bridge_, *model_, tokens,
                                    generate_options(max_new_tokens, eos_token, extra_inputs, temperature,
                                                     top_k, top_p, seed));
    }

    // A token stream over the same options `generate` takes. Raises when the file's driver loops inside
    // one call and has no stream functions.
    std::unique_ptr<TokenStream> open_token_stream(const std::vector<int32_t>& tokens, uint32_t max_new_tokens,
                                                   int32_t eos_token, const py::dict& extra_inputs,
                                                   const std::optional<float>& temperature,
                                                   const std::optional<int32_t>& top_k,
                                                   const std::optional<float>& top_p,
                                                   const std::optional<uint32_t>& seed) {
        if (driver_.empty()) {
            throw std::runtime_error("this GGUF carries no driver script, so there is nothing to stream.");
        }
        return std::make_unique<TokenStream>(*bridge_, *model_, tokens,
                                             generate_options(max_new_tokens, eos_token, extra_inputs,
                                                              temperature, top_k, top_p, seed));
    }

    // A speech stream over `infer`'s inputs. Raises when the file's driver has no stream functions.
    std::unique_ptr<SpeechStream> open_speech_stream(const py::dict& inputs) {
        if (driver_.empty()) {
            throw std::runtime_error("this GGUF carries no driver script, so there is nothing to stream.");
        }
        loom::audio::SpeechStream::Inputs args;
        for (auto item : inputs) {
            const std::string key = item.first.cast<std::string>();
            args.emplace(key, to_value(key, item.second));
        }
        return std::make_unique<SpeechStream>(*bridge_, std::move(args));
    }

    // A codec stream over the codec's own inputs (none, for every codec today).
    std::unique_ptr<CodecStream> open_codec_stream(const py::dict& inputs) {
        if (driver_.empty()) {
            throw std::runtime_error("this GGUF carries no driver script, so there is nothing to stream.");
        }
        loom::audio::CodecStream::Inputs args;
        for (auto item : inputs) {
            const std::string key = item.first.cast<std::string>();
            args.emplace(key, to_value(key, item.second));
        }
        return std::make_unique<CodecStream>(*bridge_, std::move(args));
    }

    bool can_stream_speech() const {
        return bridge_ && !driver_.empty() && loom::audio::SpeechStream::supported(*bridge_);
    }

    bool can_stream_tokens() const {
        return bridge_ && !driver_.empty() && loom::text::GenerationStream::supported(*bridge_, *model_);
    }

    // ADR-099: how streams keep their rows of the model's caches apart. Set before opening streams.
    void set_stream_caches(const std::string& mode) {
        if (mode == "auto") bridge_->set_stream_caches(loom::StreamCaches::Auto);
        else if (mode == "park") bridge_->set_stream_caches(loom::StreamCaches::Park);
        else if (mode == "per-stream") bridge_->set_stream_caches(loom::StreamCaches::PerStream);
        else throw std::invalid_argument("stream_caches is 'auto', 'park' or 'per-stream', not '" + mode + "'");
    }

    // The bridge-wide compute-buffer controls (loom.cpp ADR-072). When to hold or give back memory is the
    // host's call, not the driver's, which is why they are here and not in Lua.
    void hold_compute_buffers(bool hold) { bridge_->hold_compute_buffers(hold); }
    void release_compute_buffers() { bridge_->release_compute_buffers(); }
    size_t compute_buffer_bytes() const { return bridge_->compute_buffer_bytes(); }

    loom::text::GenerateOptions generate_options(uint32_t max_new_tokens, int32_t eos_token,
                                                 const py::dict& extra_inputs,
                                                 const std::optional<float>& temperature,
                                                 const std::optional<int32_t>& top_k,
                                                 const std::optional<float>& top_p,
                                                 const std::optional<uint32_t>& seed) {
        loom::text::GenerateOptions options;
        options.max_new_tokens = max_new_tokens;
        options.eos_token = eos_token;
        // Optional all the way down (P4.24): unset means "use what the file declared", and a file
        // declaring nothing means greedy. Filling in a Python-side default here would silently overrule
        // the checkpoint for every caller who named nothing, which is the thing `GenerateOptions`'
        // sentinels exist to prevent.
        options.temperature = temperature;
        options.top_k = top_k;
        options.top_p = top_p;
        options.seed = seed;
        // Anything else the caller named, forwarded verbatim to the driver -- a model whose `infer`
        // takes more than tokens (a style vector, a speaker id) is driven through the same loop.
        for (auto item : extra_inputs) {
            const auto key = item.first.cast<std::string>();
            options.extra_inputs[key] = to_value(key, item.second);
        }
        return options;
    }
    // -- the chat door (P4.23) --------------------------------------------------------------------
    //
    // The template is DATA in the file (`tokenizer.chat_template.*`), reduced from the checkpoint's own
    // Jinja by the exporter and verified there against `apply_chat_template`. Assembling it is the
    // engine's `loom::ChatTemplate`, not a Python reimplementation -- the same reason the decode loop
    // is `loom::text::generate`: a second renderer is a second thing to disagree with.
    bool has_chat_template() const { return chat_ != nullptr; }
    std::vector<std::string> chat_roles() const {
        return chat_ ? chat_->roles() : std::vector<std::string>{};
    }
    std::string apply_chat_template(const std::vector<std::pair<std::string, std::string>>& messages,
                                     bool add_generation_prompt) const {
        if (chat_ == nullptr) {
            throw std::runtime_error(
                "this GGUF carries no chat template. A base model has none, and an instruction-tuned "
                "one exported before P4.23 -- or whose template could not be reduced to role tags -- "
                "has none either. `model.generate(...)` still completes a raw prompt.");
        }
        std::vector<loom::ChatMessage> converted;
        converted.reserve(messages.size());
        for (const auto& m : messages) converted.push_back({m.first, m.second});
        return chat_->apply(converted, add_generation_prompt);
    }
    // Every id that ends generation, which for an instruction-tuned checkpoint is more than one.
    std::vector<int32_t> eos_token_ids() const { return loom::text::eos_token_ids(*model_); }

    bool has_driver() const { return !driver_.empty(); }
    std::string driver_source() const { return driver_; }

    uint32_t hparam_u32(const std::string& key) const { return model_->hparam_u32(key); }
    float hparam_f32(const std::string& key) const { return model_->hparam_f32(key); }
    std::string hparam_str(const std::string& key) const { return model_->hparam_str(key); }
    // Full-key, with a default: the eos id lives at `tokenizer.ggml.eos_token_id`, outside the `loom.`
    // namespace the hparam_* accessors prefix, and a model may not declare one at all.
    int32_t kv_i32(const std::string& key, int32_t fallback) const { return model_->kv_i32(key, fallback); }

    // `inputs` is {name: float | sequence[float]}, which is exactly the bridge's own Value variant --
    // a driver's world is numbers and arrays of numbers, and nothing here needs to know that one
    // model's array is a waveform and another's is a run of token ids.
    // TOKEN CLASSIFICATION, the engine's `loom::text::classify` (see loom/core/text_classify.h). Thin
    // for the same reason `transcribe` is not: what the engine owns here is the one POLICY decision --
    // whether the framing tokens the encode added come back labelled -- and this side owns only the
    // marshalling. Returned as a list of dicts, matching `transcribe`'s segments, so the token id
    // travels with its label and a caller can detokenize a labelled span without re-encoding.
    py::object classify(const std::vector<int32_t>& tokens, bool strip_special,
                        const py::dict& extra_inputs) {
        if (driver_.empty()) {
            throw std::runtime_error(
                "this GGUF carries no driver script, so there is nothing to classify.");
        }
        loom::text::ClassifyOptions opts;
        opts.strip_special = strip_special;
        for (auto item : extra_inputs) {
            const std::string name = item.first.cast<std::string>();
            opts.extra_inputs.emplace(name, to_value(name, item.second));
        }
        const std::vector<loom::text::TokenLabel> labelled =
            loom::text::classify(*bridge_, *model_, tokens, opts);
        py::list out;
        for (const loom::text::TokenLabel& entry : labelled) {
            py::dict d;
            d["token"] = entry.token;
            d["label_id"] = entry.label_id;
            d["label"] = entry.label;
            out.append(d);
        }
        return out;
    }

    // A masked language model's two doors, the engine's `loom::text::fill_mask`/`embed` (ADR-151).
    py::object fill_mask(const std::vector<int32_t>& tokens, uint32_t top_k) {
        py::list out;
        for (const loom::text::MaskFill& fill : loom::text::fill_mask(*bridge_, *model_, tokens, top_k)) {
            py::list candidates;
            for (const loom::text::MaskCandidate& c : fill.candidates) {
                candidates.append(py::make_tuple(c.token, c.probability));
            }
            out.append(py::make_tuple(fill.position, candidates));
        }
        return out;
    }

    py::object embed_text(const std::vector<int32_t>& tokens) {
        const loom::text::TokenEmbeddings r = loom::text::embed(*bridge_, *model_, tokens);
        py::dict out;
        out["n_rows"] = r.n_rows;
        out["dim"] = r.dim;
        out["values"] = r.values;
        return out;
    }

    // AUDIO CLASSIFICATION and EMBEDDING, the engine's `loom::audio::classify`/`embed` (see
    // loom/core/audio_classify.h). What the engine owns is the CUT -- rows of the declared labels, the
    // time each frame row covers, and the refusal of an answer that is not whole rows -- so this side
    // only marshals. The probabilities (or embedding values) come back flat with their row count;
    // `Model.classify_audio` / `Model.embed` shape them into the result object.
    py::object classify_audio(const std::vector<float>& waveform) {
        if (driver_.empty()) {
            throw std::runtime_error(
                "this GGUF carries no driver script, so there is nothing to classify.");
        }
        const loom::audio::ClassProbabilities r = loom::audio::classify(*bridge_, *model_, waveform);
        py::dict out;
        out["granularity"] = r.granularity;
        out["labels"] = r.labels;
        out["n_rows"] = r.n_rows;
        out["frame_rate"] = r.frame_rate;
        out["frame_offset"] = r.frame_offset;
        out["probabilities"] = r.probabilities;
        return out;
    }

    py::object embed(const std::vector<float>& waveform) {
        if (driver_.empty()) {
            throw std::runtime_error("this GGUF carries no driver script, so there is nothing to embed.");
        }
        const loom::audio::Embeddings r = loom::audio::embed(*bridge_, *model_, waveform);
        py::dict out;
        out["granularity"] = r.granularity;
        out["n_rows"] = r.n_rows;
        out["dim"] = r.dim;
        out["frame_rate"] = r.frame_rate;
        out["frame_offset"] = r.frame_offset;
        out["values"] = r.values;
        return out;
    }

    // TRANSCRIPTION, which is the engine's `loom::audio::transcribe` and nothing else (see
    // loom/core/transcribe.h). An earlier draft of this method reimplemented the windowing here and
    // accepted that Python would transcribe long audio worse than the CLI, because the timestamp-aware
    // seek "belonged" to the CLI. It did not: the timestamp ids come from the vocabulary the GGUF
    // embeds and the frame duration is arithmetic on declared hparams, so the engine can do it for
    // everyone. Both front ends now run the identical loop -- windowing, segment splitting, seeking on
    // the model's own boundaries, prev_tokens conditioning.
    //
    // Returns the segments, because throwing them away here would be inventing the same asymmetry in a
    // different place: a caller who wants one string joins them, and a caller building subtitles or
    // seeking in a player needs the times. `Model.transcribe` in loom/__init__.py is what turns this
    // into either shape.
    py::object transcribe(const std::vector<float>& waveform, const py::dict& options) {
        if (driver_.empty()) {
            throw std::runtime_error(
                "this GGUF carries no driver script, so there is nothing to transcribe.");
        }
        loom::audio::TranscribeOptions opts;
        // Names, resolved by the engine against the file's own vocabulary -- a Python caller has no
        // way to look up the id of `<|en|>`, and used to have to.
        if (options.contains("language")) opts.language = options["language"].cast<std::string>();
        if (options.contains("task")) opts.task = options["task"].cast<std::string>();
        if (options.contains("target_language")) {
            opts.target_language = options["target_language"].cast<std::string>();
        }
        if (options.contains("timestamps")) opts.timestamps = options["timestamps"].cast<bool>();
        if (options.contains("condition_on_previous")) {
            opts.condition_on_previous = options["condition_on_previous"].cast<bool>();
        }

        const loom::audio::Transcription result =
            loom::audio::transcribe(*bridge_, *model_, waveform, opts);

        py::list segments;
        for (const loom::audio::Segment& seg : result.segments) {
            py::dict d;
            d["start"] = seg.start;
            d["end"] = seg.end;
            d["text"] = seg.text;
            d["closed"] = seg.closed;
            segments.append(d);
        }
        py::dict out;
        out["segments"] = segments;
        out["text"] = result.text;
        out["windows"] = result.windows;
        out["timestamped"] = result.timestamped;
        // Arguments the engine ignored because this file has nothing for them to select. Passed up as
        // data rather than raised here: the engine has no logger and no opinion about stderr, and
        // `Model.transcribe` is the layer that already turns this sort of thing into a Python warning.
        py::list warnings;
        for (const std::string& w : result.warnings) warnings.append(w);
        out["warnings"] = warnings;
        return out;
    }

    // Whether the driver exports the live door's three functions (`TranscriptionStream::supported`).
    bool can_stream() const { return bridge_ && !driver_.empty() && loom::audio::TranscriptionStream::supported(*bridge_); }

    // A new live transcription. Raises when the file's driver has no live path.
    // `language` is a NAME, resolved as `transcribe` resolves it (the engine's `language_input`, ADR-109);
    // empty leaves the driver its default.
    std::unique_ptr<Stream> open_stream(const py::dict& inputs, const std::string& language) {
        if (driver_.empty()) {
            throw std::runtime_error("this GGUF carries no driver script, so there is nothing to stream.");
        }
        loom::audio::TranscriptionStream::Inputs args;
        for (auto item : inputs) {
            const std::string key = item.first.cast<std::string>();
            args.emplace(key, to_value(key, item.second));
        }
        if (!language.empty()) {
            args["language"] = loom::audio::TranscriptionStream::language_input(*model_, language);
        }
        return std::make_unique<Stream>(*bridge_, *model_, std::move(args));
    }

    // VAD lines with `vad` cutting (loom.cpp ADR-127). `options` are `LineOptions`' numbers by name; the
    // recogniser's `language` / `task` go to every line's `transcribe`.
    std::unique_ptr<LineStream> open_line_stream(Model& vad, const py::dict& options, const std::string& language,
                                                 const std::string& task) {
        if (driver_.empty() || vad.driver_.empty()) {
            throw std::runtime_error("both GGUFs need a driver script to stream lines.");
        }
        loom::audio::LineOptions o;
        o.transcribe.language = language;
        o.transcribe.task = task;
        for (auto item : options) {
            const std::string key = item.first.cast<std::string>();
            const double v = item.second.cast<double>();
            if (key == "update_seconds") o.update_seconds = v;
            else if (key == "threshold") o.threshold = static_cast<float>(v);
            else if (key == "window_seconds") o.window_seconds = static_cast<float>(v);
            else if (key == "max_line_seconds") o.max_line_seconds = static_cast<float>(v);
            else if (key == "look_behind") o.look_behind = static_cast<size_t>(v);
            else if (key == "max_tokens_per_second") o.max_tokens_per_second = static_cast<float>(v);
            else if (key == "decode_incomplete") o.decode_incomplete = v != 0.0;
            else throw std::invalid_argument("not a line option: " + key + " (update_seconds, threshold, "
                                             "window_seconds, max_line_seconds, look_behind, "
                                             "max_tokens_per_second, decode_incomplete)");
        }
        return std::make_unique<LineStream>(*bridge_, *model_, *vad.bridge_, *vad.model_, std::move(o));
    }

    // `inputs` go to the driver's `stream_open` (MarbleNet's `lookahead_frames`, loom.cpp ADR-120).
    std::unique_ptr<FrameStream> open_frame_stream(const py::dict& inputs) {
        if (driver_.empty()) {
            throw std::runtime_error("this GGUF carries no driver script, so there is nothing to stream.");
        }
        loom::audio::FrameStream::Inputs args;
        for (auto item : inputs) {
            const std::string key = item.first.cast<std::string>();
            args.emplace(key, to_value(key, item.second));
        }
        return std::make_unique<FrameStream>(*bridge_, *model_, std::move(args));
    }

    py::object call(const std::string& fn_name, const py::dict& inputs) {
        if (driver_.empty()) {
            throw std::runtime_error(
                "this GGUF carries no driver script, so there is nothing to call. Its topologies can "
                "still be listed and built, but running it is the host's job.");
        }
        std::unordered_map<std::string, loom::LoomLuaBridge::Value> args;
        for (auto item : inputs) {
            args.emplace(item.first.cast<std::string>(), to_value(item.first.cast<std::string>(),
                                                                   item.second));
        }
        // Held in a named local before converting: `call` returns by value, and binding a reference
        // into the returned variant reads freed memory -- the bug that cost a full bisect on the C++
        // side, and there is no reason to rediscover it here.
        const loom::LoomLuaBridge::Value result = bridge_->call(fn_name, args);
        if (std::holds_alternative<double>(result)) return py::float_(std::get<double>(result));
        return py::cast(std::get<std::vector<double>>(result));
    }

private:
    // Declared first so it outlives everything holding its backend handles -- the model's weight
    // buffer, the caches and every graph the bridge builds. Held by pointer only because loom::Device
    // has no default constructor and this member is initialized in the constructor's body order.
    std::unique_ptr<loom::Device> device_;
    std::string verify_;             // the `verify=` it was loaded with, for its voice files
    std::vector<std::string> keys_;  // and the `trusted_keys=`
    std::unique_ptr<loom::GgufModel> model_;
    // Declared before `bridge_`: the bridge holds non-owning pointers into these for its whole life,
    // so they must be destroyed after it. `loom::ModuleCaches` is one object rather than three so
    // that ordering is a single thing to get right -- see its declaration in session.h.
    loom::ModuleCaches caches_;
    std::unique_ptr<loom::LoomLuaBridge> bridge_;
    std::unique_ptr<Tokenizer> tokenizer_;
    // Null for a base model, and for any GGUF exported before P4.23. Absence is the honest answer
    // rather than an error at load: a file with no template still completes a raw prompt.
    std::unique_ptr<loom::ChatTemplate> chat_;
    std::vector<std::string> names_;
    std::string driver_;

    const Tokenizer& require_tokenizer() const {
        if (tokenizer_ == nullptr) {
            throw std::runtime_error(
                "this GGUF carries no tokenizer vocabulary. Its driver takes ids directly -- the "
                "phoneme-input TTS families (Matcha, VITS, Kokoro, StyleTTS2) consume ids a phonemiser "
                "produces outside the engine, so there is nothing here to encode text with.");
        }
        return *tokenizer_;
    }
};

} // namespace

namespace {

// ggml logs the loading of every backend at INFO, so a GGML_BACKEND_DL build prints a line like
//   load_backend: loaded CPU backend from .../loom/libggml-cpu-haswell.so
// to stderr on `import loom`. A statically linked build never did -- there was nothing to load -- so
// this is noise the packaging change introduced rather than something the engine always did, and a
// library that writes to stderr when merely imported is a library that shows up in somebody else's
// clean output.
//
// Dropped rather than silenced wholesale: WARN and ERROR still go to stderr, because those are the
// messages that explain a backend which loaded and then found no usable device -- the exact failure
// `loom.devices()` exists to make visible, and one that would be much worse to hide.
//
// GGML_LOG_LEVEL_CONT means "a continuation of the previous message", so it has no level of its own
// and has to inherit the decision made for what it continues; otherwise a dropped INFO can be followed
// by a printed fragment of itself.
void forward_ggml_log(ggml_log_level level, const char* text, void* /*user_data*/) {
    static bool last_was_printed = false;
    if (level != GGML_LOG_LEVEL_CONT) {
        last_was_printed = level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR;
    }
    if (last_was_printed && text != nullptr) {
        std::fputs(text, stderr);
    }
}

} // namespace

PYBIND11_MODULE(_loom, m) {
    m.doc() = "Low-level bindings to loom.cpp. The API you want is in `loom`, not here.";

    // Before anything can load a backend -- which, in this build, is the first thing that happens.
    ggml_log_set(forward_ggml_log, nullptr);

    // loom::Error is what the engine raises for every bad-model / bad-input condition; letting it
    // reach Python as a plain RuntimeError would lose the distinction between "your GGUF is wrong"
    // and "this binding is wrong".
    static py::exception<loom::Error> loom_error(m, "LoomError", PyExc_RuntimeError);
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const loom::Error& e) {
            py::set_error(loom_error, e.what());
        }
    });

    // Where ggml looks for backend .so files. Its own default search is the executable's directory and
    // the current directory, and inside an interpreter the executable is `python` -- so a wheel that
    // did not call this would find no backends at all, the CPU included (BACKLOG.md P4.8). Called from
    // loom/__init__.py with this package's directory and every installed `loom_rt_*` accelerator
    // package, which is why that discovery lives in Python where it can use importlib.
    m.def("add_backend_search_path", &loom::add_backend_search_path, py::arg("directory"),
          "Add a directory to search for dynamically loaded ggml backends.");

    // **What a file IS, without loading what it holds.** `Model(path).contract` answers the same
    // question and pays for every tensor to be allocated on a backend and streamed off disk first --
    // for the largest model here that is 6.4 GB and several seconds to read a handful of strings that
    // sit in the GGUF header, ahead of the tensor data. This reads the KV table and stops.
    //
    // It exists because that cost is paid by exactly the callers who should not: anything deciding
    // *whether* a file is the one it wants. loom-py's own model-card gate is the case that forced it
    // -- six of its rows opened a whole model to read one `interface` string and threw it away, which
    // on a 6.4 GB card was half the row's memory and got the run OOM-killed.
    //
    // The dict is built by the same function `Model.contract` uses, so the cheap answer and the
    // expensive one cannot drift.
    // The missing-file check stays in `loom/__init__.py`, where `Model.from_file`'s already is: a
    // FileNotFoundError naming the path is a better answer than a LoadError from the parser, and
    // `test_a_missing_file_says_so_before_the_engine_sees_it` pins that for the other door.
    m.def("contract_of", [](const std::string& path, const std::string& verify, const std::vector<std::string>& keys,
                            const std::string& origin) {
        return Model::contract_dict(*loom::GgufModel::load_metadata(path, load_options(verify, keys, origin)));
    }, py::arg("path"), py::arg("verify") = std::string{}, py::arg("keys") = std::vector<std::string>{},
       py::arg("origin") = std::string{},
       "What a loom GGUF declares itself to be -- the same dict as `Model.contract`, read from the "
       "file's metadata without loading its weights.");

    // The engine's trusted keys (loom.cpp ADR-148, ADR-149), for loom/_trust.py: listing them, and reading and
    // writing the user's file with the engine's own rules, so the two cannot disagree about what a line means.
    m.def("trusted_keys", [] {
        py::list out;
        for (const auto& k : loom::trust::trusted_keys()) out.append(key_dict(k));
        return out;
    }, "Every trusted key: id, name, scopes (empty: any origin) and source.");
    m.def("parse_key_line", [](const std::string& line) { return key_dict(loom::trust::parse_key_line(line, "key")); },
          py::arg("line"), "One trusted-keys line, as the engine reads it; raises LoomError for one that is not a key.");
    m.def("user_keys_file", &loom::trust::user_keys_file, "The user's trusted-keys file; '' where there is none.");
    m.def("scope_matches", &loom::trust::scope_matches, py::arg("pattern"), py::arg("origin"));

    // What actually got loaded. The point of exposing it is that a wheel's accelerator is now an
    // install-time question: `loom.devices()` is how a caller checks whether `loom-py-rt-vulkan` did
    // anything, without loading a model to find out.
    m.def("devices", [] {
        py::list out;
        for (const loom::DeviceInfo& dev : loom::available_devices()) {
            py::dict entry;
            entry["name"] = dev.name;
            entry["description"] = dev.description;
            entry["is_cpu"] = dev.is_cpu;
            entry["memory_free"] = dev.memory_free;
            entry["memory_total"] = dev.memory_total;
            out.append(std::move(entry));
        }
        return out;
    }, "Every ggml device visible to this process, in registration order.");

    py::class_<SpeechStream>(m, "SpeechStream")
        .def("next", &SpeechStream::next)
        .def("reset", &SpeechStream::reset)
        .def("finished", &SpeechStream::finished)
        .def("pieces_done", &SpeechStream::pieces_done)
        .def("pieces_total", &SpeechStream::pieces_total)
        .def("samples", &SpeechStream::samples)
        .def("state_bytes", &SpeechStream::state_bytes);

    py::class_<CodecStream>(m, "CodecStream")
        .def("push", &CodecStream::push, py::arg("codes"))
        .def("finish", &CodecStream::finish)
        .def("reset", &CodecStream::reset)
        .def("finished", &CodecStream::finished)
        .def("samples", &CodecStream::samples)
        .def("state_bytes", &CodecStream::state_bytes);

    py::class_<TokenStream>(m, "TokenStream")
        .def("next", &TokenStream::next, py::arg("max_tokens"))
        .def("reset", &TokenStream::reset)
        .def("tokens", &TokenStream::tokens)
        .def("finished", &TokenStream::finished)
        .def("stopped_on_eos", &TokenStream::stopped_on_eos)
        .def("state_bytes", &TokenStream::state_bytes);

    py::class_<Stream>(m, "Stream")
        .def("push", &Stream::push, py::arg("samples"))
        .def("finish", &Stream::finish)
        .def("reset", &Stream::reset)
        .def("text", &Stream::text)
        .def("tokens", &Stream::tokens)
        .def("finished", &Stream::finished)
        .def("state_bytes", &Stream::state_bytes);

    py::class_<LineStream>(m, "LineStream")
        .def("push", &LineStream::push, py::arg("samples"))
        .def("finish", &LineStream::finish)
        .def("reset", &LineStream::reset)
        .def("finished", &LineStream::finished)
        .def("text", &LineStream::text)
        .def("lines", &LineStream::lines)
        .def("sample_rate", &LineStream::sample_rate);

    py::class_<FrameStream>(m, "FrameStream")
        .def("push", &FrameStream::push, py::arg("samples"))
        .def("finish", &FrameStream::finish)
        .def("reset", &FrameStream::reset)
        .def("finished", &FrameStream::finished)
        .def("rows", &FrameStream::rows)
        .def("layout", &FrameStream::layout)
        .def("state_bytes", &FrameStream::state_bytes);

    py::class_<Model>(m, "Model")
        .def(py::init<const std::string&, const std::string&, const std::string&, const std::vector<std::string>&,
                      const std::string&>(),
             py::arg("path"), py::arg("device") = std::string{}, py::arg("verify") = std::string{},
             py::arg("keys") = std::vector<std::string>{}, py::arg("origin") = std::string{})
        .def("device_name", &Model::device_name)
        .def("device_description", &Model::device_description)
        .def("device_selection_note", &Model::device_selection_note)
        .def("topologies", &Model::topologies)
        .def("architecture", &Model::architecture)
        .def("takes_voice_files", &Model::takes_voice_files)
        .def("load_voice", &Model::load_voice, py::arg("path"), py::arg("origin") = std::string{})
        .def("has_driver", &Model::has_driver)
        .def("driver_source", &Model::driver_source)
        .def("hparam_u32", &Model::hparam_u32, py::arg("key"))
        .def("hparam_f32", &Model::hparam_f32, py::arg("key"))
        .def("hparam_str", &Model::hparam_str, py::arg("key"))
        .def("kv_i32", &Model::kv_i32, py::arg("key"), py::arg("fallback"))
        .def("has_tokenizer", &Model::has_tokenizer)
        .def("tokenizer_kind", &Model::tokenizer_kind)
        .def("tokenizer_size", &Model::tokenizer_size)
        .def("tokenizer_default_lang", &Model::tokenizer_default_lang)
        .def("encode", &Model::encode, py::arg("text"), py::arg("lang") = std::string{})
        .def("decode", &Model::decode, py::arg("ids"))
        .def("has_phonemizer", &Model::has_phonemizer)
        .def("phonemize", &Model::phonemize, py::arg("text"), py::arg("lang") = std::string{})
        .def("set_lexicon", &Model::set_lexicon, py::arg("lang"), py::arg("entries"))
        // The same bytes before UTF-8 decoding: a token stream stops between any two tokens, and a
        // byte-level BPE token can end inside a character, which `decode`'s strict str would refuse.
        .def("decode_bytes", [](const Model& self, const std::vector<int32_t>& ids) {
            return py::bytes(self.decode(ids));
        }, py::arg("ids"))
        .def("call", &Model::call, py::arg("fn_name"), py::arg("inputs"))
        .def("transcribe", &Model::transcribe, py::arg("waveform"), py::arg("options"))
        .def("can_stream", &Model::can_stream)
        .def("open_stream", &Model::open_stream, py::arg("inputs") = py::dict(), py::arg("language") = "",
             py::keep_alive<0, 1>())
        .def("open_frame_stream", &Model::open_frame_stream, py::arg("inputs") = py::dict(), py::keep_alive<0, 1>())
        .def("open_line_stream", &Model::open_line_stream, py::arg("vad"), py::arg("options") = py::dict(),
             py::arg("language") = "", py::arg("task") = "", py::keep_alive<0, 1>(), py::keep_alive<0, 2>())
        .def("can_stream_speech", &Model::can_stream_speech)
        .def("open_speech_stream", &Model::open_speech_stream, py::arg("inputs"), py::keep_alive<0, 1>())
        .def("open_codec_stream", &Model::open_codec_stream, py::arg("inputs"), py::keep_alive<0, 1>())
        .def("can_stream_tokens", &Model::can_stream_tokens)
        .def("open_token_stream", &Model::open_token_stream, py::arg("tokens"), py::arg("max_new_tokens"),
             py::arg("eos_token"), py::arg("extra_inputs"), py::arg("temperature"), py::arg("top_k"),
             py::arg("top_p"), py::arg("seed"), py::keep_alive<0, 1>())
        .def("set_stream_caches", &Model::set_stream_caches, py::arg("mode"))
        .def("hold_compute_buffers", &Model::hold_compute_buffers, py::arg("hold"))
        .def("release_compute_buffers", &Model::release_compute_buffers)
        .def("compute_buffer_bytes", &Model::compute_buffer_bytes)
        .def("classify", &Model::classify, py::arg("tokens"), py::arg("strip_special"),
             py::arg("extra_inputs"))
        .def("fill_mask", &Model::fill_mask, py::arg("tokens"), py::arg("top_k"))
        .def("embed_text", &Model::embed_text, py::arg("tokens"))
        .def("classify_audio", &Model::classify_audio, py::arg("waveform"))
        .def("embed", &Model::embed, py::arg("waveform"))
        .def("contract", &Model::contract)
        .def("has_chat_template", &Model::has_chat_template)
        .def("chat_roles", &Model::chat_roles)
        .def("apply_chat_template", &Model::apply_chat_template, py::arg("messages"),
             py::arg("add_generation_prompt"))
        .def("eos_token_ids", &Model::eos_token_ids)
        .def("generate", &Model::generate, py::arg("tokens"), py::arg("max_new_tokens"),
             py::arg("eos_token"), py::arg("extra_inputs"), py::arg("temperature"),
             py::arg("top_k"), py::arg("top_p"), py::arg("seed"));
}
