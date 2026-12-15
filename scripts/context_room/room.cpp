// s98 (docs/context-room-brief.md, CR-INSTRUMENT): one loaded model, one or two contexts, each with
// its own KV cache. The adapter, if given, is attached once to the second context only, at scale 1.
//
//   room --model GGUF [--lora GGUF] --text FILE --contexts 1|2 --ctx N --cache f16|q8_0
//        --mode probe|confirm|decode [--threads N]
//
// probe:   every context allocates, then prefills 512 tokens, the contexts one after the other.
// confirm: every context prefills its whole window, one after the other.
// decode:  every context prefills the first 64 tokens of the text, then 32 greedy tokens.
//
// One JSON line on stdout; the engine's own log on stderr, with "room:" marker lines between the
// steps so the driver can tell the contexts' buffers apart.

#include "llama.h"

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string model, lora, text, cache = "f16", mode = "probe";
    int contexts = 1, n_ctx = 4096, threads = 4;
};

const int PROBE_TOKENS = 512, DECODE_PROMPT = 64, DECODE_TOKENS = 32, N_BATCH = 2048, N_UBATCH = 512;

std::string out;  // the JSON line, built field by field

void field(const std::string & key, const std::string & raw) {
    out += (out.empty() ? "{" : ",") + ("\"" + key + "\":" + raw);
}

std::string str(const std::string & s) {
    std::string r = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        if (static_cast<unsigned char>(c) < 0x20) continue;
        r += c;
    }
    return r + "\"";
}

[[noreturn]] void finish(const std::string & status, int code) {
    field("status", str(status));
    std::printf("%s}\n", out.c_str());
    std::fflush(stdout);
    std::exit(code);
}

void mark(const std::string & what) {
    std::fprintf(stderr, "room: %s\n", what.c_str());
    std::fflush(stderr);
}

double used_mib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
    return (double) (total_b - free_b) / (1024.0 * 1024.0);
}

Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") a.model = v;
        else if (k == "--lora") a.lora = v;
        else if (k == "--text") a.text = v;
        else if (k == "--contexts") a.contexts = std::atoi(v.c_str());
        else if (k == "--ctx") a.n_ctx = std::atoi(v.c_str());
        else if (k == "--cache") a.cache = v;
        else if (k == "--mode") a.mode = v;
        else if (k == "--threads") a.threads = std::atoi(v.c_str());
        else { field("error", str("unknown argument " + k)); finish("usage", 2); }
    }
    if (a.model.empty() || a.text.empty() || (a.contexts != 1 && a.contexts != 2) || a.n_ctx < 1 ||
        (a.cache != "f16" && a.cache != "q8_0") ||
        (a.mode != "probe" && a.mode != "confirm" && a.mode != "decode") || (a.contexts == 1 && !a.lora.empty())) {
        field("error", str("bad arguments"));
        finish("usage", 2);
    }
    return a;
}

std::vector<llama_token> tokens_of(const llama_vocab * vocab, const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();
    int n = -llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, false, false);
    std::vector<llama_token> ids(n > 0 ? n : 0);
    if (n <= 0 || llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), n, false, false) != n) {
        field("error", str("the text did not tokenize"));
        finish("error", 4);
    }
    return ids;
}

// n tokens of the text, repeated from its start when the window is longer (QM-TEXT).
std::vector<llama_token> filler(const std::vector<llama_token> & ids, int n) {
    std::vector<llama_token> r;
    r.reserve(n);
    while ((int) r.size() < n) r.push_back(ids[r.size() % ids.size()]);
    return r;
}

// Prefill; returns llama_decode's code (0 on success) and the seconds taken.
int prefill(llama_context * ctx, std::vector<llama_token> toks, double & seconds) {
    auto t0 = std::chrono::steady_clock::now();
    llama_memory_clear(llama_get_memory(ctx), true);
    for (size_t i = 0; i < toks.size(); i += N_BATCH) {
        int m = (int) std::min<size_t>(N_BATCH, toks.size() - i);
        int rc = llama_decode(ctx, llama_batch_get_one(toks.data() + i, m));
        if (rc != 0) return rc;
    }
    llama_synchronize(ctx);
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    Args a = parse(argc, argv);
    field("contexts", std::to_string(a.contexts));
    field("ctx_requested", std::to_string(a.n_ctx));
    field("cache", str(a.cache));
    field("mode", str(a.mode));
    field("adapter", a.lora.empty() ? "null" : str(a.lora));

    llama_backend_init();
    mark("load model");
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.main_gpu = 0;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) finish("model_failed", 5);
    field("used_mib_model", std::to_string(used_mib()));
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> text = tokens_of(vocab, a.text);
    field("text_tokens", std::to_string(text.size()));

    llama_adapter_lora * adapter = nullptr;
    if (!a.lora.empty()) {
        mark("load adapter");
        adapter = llama_adapter_lora_init(model, a.lora.c_str());
        if (!adapter) finish("adapter_failed", 6);
        field("used_mib_adapter", std::to_string(used_mib()));
    }

    std::vector<llama_context *> ctxs;
    std::string made = "[";
    for (int c = 0; c < a.contexts; ++c) {
        mark("context " + std::to_string(c + 1) + " make");
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = a.n_ctx;
        cp.n_batch = N_BATCH;
        cp.n_ubatch = N_UBATCH;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = a.threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = (a.cache == "f16") ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
        cp.offload_kqv = true;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            field("failed_context", std::to_string(c + 1));
            finish("alloc_failed", 3);
        }
        if (c == 1 && adapter) {
            float scale = 1.0f;
            if (llama_set_adapters_lora(ctx, &adapter, 1, &scale) != 0) finish("adapter_attach_failed", 6);
            mark("context 2 adapter attached");
        }
        mark("context " + std::to_string(c + 1) + " made");
        made += std::string(c ? "," : "") + "{\"n_ctx\":" + std::to_string(llama_n_ctx(ctx)) +
                ",\"used_mib\":" + std::to_string(used_mib()) + "}";
        ctxs.push_back(ctx);
    }
    field("made", made + "]");

    std::string runs = "[";
    for (int c = 0; c < a.contexts; ++c) {
        llama_context * ctx = ctxs[c];
        int n = a.mode == "probe" ? PROBE_TOKENS : a.mode == "confirm" ? (int) llama_n_ctx(ctx) : DECODE_PROMPT;
        mark("context " + std::to_string(c + 1) + " prefill " + std::to_string(n));
        double sec = 0;
        int rc = prefill(ctx, filler(text, n), sec);
        std::string run = "{\"context\":" + std::to_string(c + 1) + ",\"prefill_tokens\":" + std::to_string(n) +
                          ",\"decode_rc\":" + std::to_string(rc) + ",\"prefill_seconds\":" + std::to_string(sec) +
                          ",\"used_mib\":" + std::to_string(used_mib());
        if (rc != 0) {
            field("runs", runs + (c ? "," : "") + run + "}]");
            field("failed_context", std::to_string(c + 1));
            finish("prefill_failed", 7);
        }
        if (a.mode == "decode") {
            llama_sampler * smpl = llama_sampler_init_greedy();
            std::string ids = "[";
            for (int i = 0; i < DECODE_TOKENS; ++i) {  // end-of-text ignored: always 32 tokens
                llama_token t = llama_sampler_sample(smpl, ctx, -1);
                ids += std::string(i ? "," : "") + std::to_string(t);
                if (llama_decode(ctx, llama_batch_get_one(&t, 1)) != 0) finish("decode_failed", 7);
            }
            llama_sampler_free(smpl);
            run += ",\"ids\":" + ids + "]";
        }
        mark("context " + std::to_string(c + 1) + " done");
        runs += std::string(c ? "," : "") + run + "}";
    }
    field("runs", runs + "]");
    for (auto * ctx : ctxs) llama_free(ctx);
    if (adapter) llama_adapter_lora_free(adapter);
    llama_model_free(model);
    llama_backend_free();
    finish("ok", 0);
}
