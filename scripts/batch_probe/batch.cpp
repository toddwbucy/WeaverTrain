// s101 (docs/batch-replay-brief.md, BR-INSTRUMENT): run-to-run, solo shape and same-scale co-batching.
//
//   batch --model GGUF [--lora GGUF] --prompt FILE [--prompt FILE ...] --mode solo|cobatch
//         [--window N] [--gen N] [--batch N] [--ubatch N] [--chunk N] [--outputs all|last]
//         [--repeats N] [--prefill solo|joint] [--kv-unified 0|1]
//         [--occupy none|other|removed] [--occupy-prompt FILE] [--occupy-tokens N]
//         [--ref-dir DIR] [--dump-dir DIR] --records FILE [--threads N]
//   batch --selftest FILE      sha256 of FILE's bytes and of the fixed test strings; no model
//
// solo:    one context, the prompts one after the other (the cache cleared between), each repeated.
// cobatch: one context, n_seq_max = the number of prompts, one sequence id per prompt (stream).
//          The prompts prefill one after the other (--prefill solo) or packed together (joint);
//          then every stream decodes one token per llama_decode call, all streams in one call.
//
// Positions: the prompt is P tokens; the run generates --gen G tokens. Logit row p (p = 0 .. P+G-2)
// is the output at position p. With --outputs last only rows P-1 .. P+G-2 exist.
// With a reference (--ref-dir, or the first repeat's dump when only --dump-dir is given) every row is
// compared to the reference row bitwise, and the decode is forced: the token fed at position P+j is
// the reference's, so every row compares like with like. Each row's own argmax is recorded; the first
// argmax that differs from the reference's next token is where a free greedy run would part.
//
// The adapter, if given, is attached to the context at scale 1 (every stream, the same scale).
// One JSON line on stdout; one JSON line per row in --records; the engine's own log on stderr.

#include "llama.h"

#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------- sha256 (FIPS 180-4)
struct Sha256 {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf[64];
    size_t n = 0;
    uint64_t total = 0;

    static uint32_t rotr(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }

    void block(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total += len;
        if (n) {
            size_t take = std::min(len, 64 - n);
            std::memcpy(buf + n, p, take);
            n += take; p += take; len -= take;
            if (n == 64) { block(buf); n = 0; }
        }
        for (; len >= 64; p += 64, len -= 64) block(p);
        std::memcpy(buf, p, len);
        n += len;
    }

    std::string hex() {
        uint64_t bits = total * 8;
        uint8_t pad = 0x80, zero = 0;
        update(&pad, 1);
        while (n != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = (uint8_t) (bits >> (56 - 8 * i));
        update(len, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
        return std::string(out, 64);
    }
};

std::string sha256(const void * data, size_t len) {
    Sha256 s;
    s.update(data, len);
    return s.hex();
}

// ---------------------------------------------------------------- output
std::string out;  // the stdout JSON line, built field by field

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

std::string ints(const std::vector<llama_token> & v) {
    std::string r = "[";
    for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + std::to_string(v[i]);
    return r + "]";
}

[[noreturn]] void finish(const std::string & status, int code) {
    field("status", str(status));
    std::printf("%s}\n", out.c_str());
    std::fflush(stdout);
    std::exit(code);
}

[[noreturn]] void fail(const std::string & status, const std::string & why, int code) {
    field("error", str(why));
    finish(status, code);
}

void mark(const std::string & what) {
    std::fprintf(stderr, "batch: %s\n", what.c_str());
    std::fflush(stderr);
}

double used_mib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
    return (double) (total_b - free_b) / (1024.0 * 1024.0);
}

std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("usage", "cannot read " + path, 2);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// ---------------------------------------------------------------- arguments
struct Args {
    std::string model, lora, mode, outputs = "all", prefill = "solo", occupy = "none", occupy_prompt, ref_dir,
                dump_dir, records, selftest;
    std::vector<std::string> prompts;
    int window = 2048, gen = 128, n_batch = 2048, n_ubatch = 512, chunk = 0, repeats = 1, kv_unified = 0,
        occupy_tokens = 1000, threads = 4;
};

Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") a.model = v;
        else if (k == "--lora") a.lora = v;
        else if (k == "--prompt") a.prompts.push_back(v);
        else if (k == "--mode") a.mode = v;
        else if (k == "--window") a.window = std::atoi(v.c_str());
        else if (k == "--gen") a.gen = std::atoi(v.c_str());
        else if (k == "--batch") a.n_batch = std::atoi(v.c_str());
        else if (k == "--ubatch") a.n_ubatch = std::atoi(v.c_str());
        else if (k == "--chunk") a.chunk = std::atoi(v.c_str());
        else if (k == "--outputs") a.outputs = v;
        else if (k == "--repeats") a.repeats = std::atoi(v.c_str());
        else if (k == "--prefill") a.prefill = v;
        else if (k == "--kv-unified") a.kv_unified = std::atoi(v.c_str());
        else if (k == "--occupy") a.occupy = v;
        else if (k == "--occupy-prompt") a.occupy_prompt = v;
        else if (k == "--occupy-tokens") a.occupy_tokens = std::atoi(v.c_str());
        else if (k == "--ref-dir") a.ref_dir = v;
        else if (k == "--dump-dir") a.dump_dir = v;
        else if (k == "--records") a.records = v;
        else if (k == "--threads") a.threads = std::atoi(v.c_str());
        else if (k == "--selftest") a.selftest = v;
        else fail("usage", "unknown argument " + k, 2);
    }
    if (!a.selftest.empty()) return a;
    bool ok = !a.model.empty() && !a.prompts.empty() && !a.records.empty() &&
              (a.mode == "solo" || a.mode == "cobatch") && (a.outputs == "all" || a.outputs == "last") &&
              (a.prefill == "solo" || a.prefill == "joint") &&
              (a.occupy == "none" || a.occupy == "other" || a.occupy == "removed") && a.window > 0 && a.gen >= 2 &&
              a.n_batch > 0 && a.n_ubatch > 0 && a.n_ubatch <= a.n_batch && a.chunk >= 0 && a.chunk <= a.n_batch &&
              a.repeats >= 1 && (a.kv_unified == 0 || a.kv_unified == 1);
    if (!ok) fail("usage", "bad arguments", 2);
    if (a.mode == "cobatch" && a.occupy != "none") fail("usage", "--occupy is for solo mode", 2);
    if (a.occupy != "none" && (a.occupy_prompt.empty() || a.occupy_tokens < 1))
        fail("usage", "--occupy needs --occupy-prompt and --occupy-tokens", 2);
    if (!a.dump_dir.empty() && a.outputs != "all") fail("usage", "a dump needs --outputs all", 2);
    return a;
}

// ---------------------------------------------------------------- tokens
std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    // add_special and parse_special true: llama-server's /completion rule at e21cdc11.
    int n = -llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, true, true);
    std::vector<llama_token> ids(n > 0 ? n : 0);
    if (n <= 0 || llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), n, true, true) != n)
        fail("error", "a prompt did not tokenize", 4);
    return ids;
}

int argmax(const float * row, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (row[i] > row[best]) best = i;
    return best;
}

// ---------------------------------------------------------------- references
struct Ref {
    std::vector<llama_token> tokens;  // P + G tokens: the prompt and the generated ones
    int P = 0;
    const float * rows = nullptr;      // P + G - 1 rows of n_vocab floats, mmap'd
    size_t bytes = 0;
    bool owned = false;                // mapped for this group only: unmapped at its end

    bool have() const { return rows != nullptr; }
};

std::vector<llama_token> parse_ints(const std::string & s, const std::string & key) {
    std::vector<llama_token> r;
    size_t at = s.find("\"" + key + "\":[");
    if (at == std::string::npos) return r;
    at = s.find('[', at) + 1;
    size_t end = s.find(']', at);
    std::stringstream ss(s.substr(at, end - at));
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) r.push_back(std::atoi(tok.c_str()));
    return r;
}

int parse_int(const std::string & s, const std::string & key) {
    size_t at = s.find("\"" + key + "\":");
    if (at == std::string::npos) return -1;
    return std::atoi(s.c_str() + at + key.size() + 3);
}

Ref load_ref(const std::string & dir, int stream, int n_vocab, int gen) {
    Ref r;
    std::string base = dir + "/ref-" + std::to_string(stream);
    std::string meta = read_file(base + ".json");
    r.tokens = parse_ints(meta, "tokens");
    r.P = parse_int(meta, "prompt_tokens");
    if (parse_int(meta, "n_vocab") != n_vocab || r.P < 1 || (int) r.tokens.size() != r.P + gen)
        fail("ref_mismatch", "reference " + base + " does not fit this run", 8);
    int fd = open((base + ".f32").c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) fail("ref_mismatch", "cannot open " + base + ".f32", 8);
    r.bytes = (size_t) (r.P + gen - 1) * n_vocab * sizeof(float);
    if ((size_t) st.st_size != r.bytes) fail("ref_mismatch", base + ".f32 has the wrong size", 8);
    void * p = mmap(nullptr, r.bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) fail("ref_mismatch", "cannot map " + base + ".f32", 8);
    r.rows = static_cast<const float *>(p);
    return r;
}

// ---------------------------------------------------------------- one stream's account
struct Stream {
    int index = 0;
    std::vector<llama_token> prompt;
    Ref ref;
    std::vector<llama_token> fed;       // the tokens fed after the prompt (generated or forced)
    std::vector<llama_token> own;       // each generation row's own argmax
    FILE * dump = nullptr;              // repeat 0's rows, when dumping
    int rows = 0, compared = 0, equal = 0, nan_rows = 0;
    int first_diff = -1, first_argmax_part = -1;
    double max_abs = 0;
};

FILE * records = nullptr;

// Record one logit row: hash, argmax, and the comparison with the reference row.
void take_row(Stream & s, int rep, int pos, const float * row, int n_vocab) {
    const size_t nb = (size_t) n_vocab * sizeof(float);
    std::string h = sha256(row, nb);
    int am = argmax(row, n_vocab);
    int P = (int) s.prompt.size();
    s.rows++;
    std::string cmp = "";
    if (s.ref.have()) {
        const float * rr = s.ref.rows + (size_t) pos * n_vocab;
        bool eq = std::memcmp(row, rr, nb) == 0;
        double mx = 0;
        bool nan = false;
        if (!eq) {
            for (int i = 0; i < n_vocab; ++i) {
                if (std::isnan(row[i]) || std::isnan(rr[i])) { nan = true; continue; }
                mx = std::max(mx, (double) std::fabs(row[i] - rr[i]));
            }
        }
        s.compared++;
        if (eq) s.equal++;
        else if (s.first_diff < 0) s.first_diff = pos;
        if (nan) s.nan_rows++;
        s.max_abs = std::max(s.max_abs, mx);
        int ref_next = s.ref.tokens[pos + 1];
        // only the rows that choose a token (P-1 onward): a prompt row's argmax is a guess at a fixed token
        if (pos >= P - 1 && am != ref_next && s.first_argmax_part < 0) s.first_argmax_part = pos;
        char b[160];
        std::snprintf(b, sizeof b, ",\"eq\":%s,\"max_abs\":%.9g,\"nan\":%s,\"ref_next\":%d", eq ? "true" : "false", mx,
                      nan ? "true" : "false", ref_next);
        cmp = b;
    }
    std::fprintf(records, "{\"rep\":%d,\"stream\":%d,\"pos\":%d,\"gen\":%s,\"sha256\":\"%s\",\"argmax\":%d%s}\n", rep,
                 s.index, pos, pos >= P - 1 ? "true" : "false", h.c_str(), am, cmp.c_str());
    if (s.dump) {
        if (std::fwrite(row, 1, nb, s.dump) != nb) fail("dump_failed", "a dump write failed", 9);
    }
}

// The token fed at position P + j (j >= 0): the reference's when forced, else the row's own argmax.
llama_token next_token(Stream & s, int pos, const float * row, int n_vocab) {
    int am = argmax(row, n_vocab);
    s.own.push_back(am);
    llama_token t = s.ref.have() ? s.ref.tokens[pos + 1] : am;
    s.fed.push_back(t);
    return t;
}

// ---------------------------------------------------------------- decoding
struct Timer {
    double seconds = 0;  // llama_decode plus llama_synchronize only: hashing and comparing are not timed
};

int decode(llama_context * ctx, llama_batch & b, Timer & t) {
    auto t0 = std::chrono::steady_clock::now();
    int rc = llama_decode(ctx, b);
    llama_synchronize(ctx);
    t.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rc;
}

struct Item {
    int stream, pos;
    llama_token tok;
    bool out;
};

std::vector<Item> prompt_items(const Stream & s, bool all_outputs) {
    std::vector<Item> v;
    int P = (int) s.prompt.size();
    for (int p = 0; p < P; ++p) v.push_back({s.index, p, s.prompt[p], all_outputs || p == P - 1});
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    Args a = parse(argc, argv);

    if (!a.selftest.empty()) {
        std::string data = read_file(a.selftest);
        field("file_sha256", str(sha256(data.data(), data.size())));
        field("abc", str(sha256("abc", 3)));
        field("empty", str(sha256("", 0)));
        std::string m(1000000, 'a');
        field("million_a", str(sha256(m.data(), m.size())));
        finish("ok", 0);
    }

    const int k = (int) a.prompts.size();
    const bool cob = a.mode == "cobatch";
    const int seq_max = cob ? k : (a.occupy == "none" ? 1 : 2);
    field("mode", str(a.mode));
    field("streams", std::to_string(k));
    field("seq_max", std::to_string(seq_max));
    field("kv_unified", a.kv_unified ? "true" : "false");
    field("window", std::to_string(a.window));
    field("gen", std::to_string(a.gen));
    field("n_batch", std::to_string(a.n_batch));
    field("n_ubatch", std::to_string(a.n_ubatch));
    field("chunk", std::to_string(a.chunk));
    field("outputs", str(a.outputs));
    field("prefill", str(a.prefill));
    field("occupy", str(a.occupy));
    field("adapter", a.lora.empty() ? "null" : str(a.lora));

    records = std::fopen(a.records.c_str(), "w");
    if (!records) fail("usage", "cannot write " + a.records, 2);

    llama_backend_init();
    mark("load model");
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.main_gpu = 0;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) finish("model_failed", 5);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    field("n_vocab", std::to_string(n_vocab));
    field("system_info", str(llama_print_system_info()));

    llama_adapter_lora * adapter = nullptr;
    if (!a.lora.empty()) {
        mark("load adapter");
        adapter = llama_adapter_lora_init(model, a.lora.c_str());
        if (!adapter) finish("adapter_failed", 6);
    }

    std::vector<Stream> ss(k);
    std::string lens = "[";
    for (int i = 0; i < k; ++i) {
        ss[i].index = cob ? i : 0;
        ss[i].prompt = tokenize(vocab, read_file(a.prompts[i]));
        int P = (int) ss[i].prompt.size();
        if (P + a.gen > a.window) fail("usage", "prompt " + std::to_string(i) + " does not fit the window", 2);
        lens += (i ? "," : "") + std::to_string(P);
    }
    field("prompt_tokens", lens + "]");
    std::vector<llama_token> occupy;
    if (a.occupy != "none") {
        std::vector<llama_token> t = tokenize(vocab, read_file(a.occupy_prompt));
        for (int i = 0; i < a.occupy_tokens; ++i) occupy.push_back(t[i % t.size()]);
        if (a.occupy_tokens > a.window) fail("usage", "--occupy-tokens exceeds the window", 2);
    }

    mark("context make");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.window * seq_max;
    cp.n_batch = a.n_batch;
    cp.n_ubatch = a.n_ubatch;
    cp.n_seq_max = seq_max;
    cp.kv_unified = a.kv_unified == 1;
    cp.n_threads = cp.n_threads_batch = a.threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = true;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) finish("alloc_failed", 3);
    if (adapter) {
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &adapter, 1, &scale) != 0) finish("adapter_attach_failed", 6);
        mark("adapter attached");
    }
    field("n_ctx", std::to_string(llama_n_ctx(ctx)));
    field("used_mib_ready", std::to_string(used_mib()));
    llama_memory_t mem = llama_get_memory(ctx);
    const int chunk = a.chunk ? a.chunk : a.n_batch;
    const bool all = a.outputs == "all";

    // References given up front: one per prompt (index = the prompt's place in the list).
    std::vector<Ref> given(k);
    if (!a.ref_dir.empty())
        for (int i = 0; i < k; ++i) given[i] = load_ref(a.ref_dir, i, n_vocab, a.gen);

    std::string reps = "[";
    for (int rep = 0; rep < a.repeats; ++rep) {
        // solo mode walks the prompts one by one; cobatch takes them all at once
        int groups = cob ? 1 : k;
        for (int g = 0; g < groups; ++g) {
            std::vector<int> members;
            if (cob) for (int i = 0; i < k; ++i) members.push_back(i);
            else members.push_back(g);
            std::vector<Stream> run(k);
            for (int i : members) {
                run[i].index = ss[i].index;
                run[i].prompt = ss[i].prompt;
                run[i].ref = given[i];
            }
            // without a given reference, the first repeat's dump becomes the reference for the rest
            if (a.ref_dir.empty() && !a.dump_dir.empty() && rep > 0)
                for (int i : members) {
                    run[i].ref = load_ref(a.dump_dir, i, n_vocab, a.gen);
                    run[i].ref.owned = true;
                }
            if (rep == 0 && !a.dump_dir.empty())
                for (int i : members) {
                    run[i].dump = std::fopen((a.dump_dir + "/ref-" + std::to_string(i) + ".f32").c_str(), "wb");
                    if (!run[i].dump) fail("dump_failed", "cannot write a dump", 9);
                }

            llama_memory_clear(mem, true);
            Timer t_occ, t_pre, t_dec;
            if (a.occupy != "none") {
                std::vector<Item> occ;
                for (int p = 0; p < (int) occupy.size(); ++p) occ.push_back({-1, p, occupy[p], false});
                // the occupying tokens are sequence 1; Item.stream -1 marks "not recorded"
                llama_batch b = llama_batch_init(chunk, 0, 1);
                for (size_t i = 0; i < occ.size(); i += chunk) {
                    int m = (int) std::min<size_t>(chunk, occ.size() - i);
                    b.n_tokens = m;
                    for (int j = 0; j < m; ++j) {
                        b.token[j] = occ[i + j].tok;
                        b.pos[j] = occ[i + j].pos;
                        b.n_seq_id[j] = 1;
                        b.seq_id[j][0] = 1;
                        b.logits[j] = (i + j + 1 == occ.size());
                    }
                    if (decode(ctx, b, t_occ) != 0) fail("decode_failed", "the occupying prefill failed", 7);
                }
                llama_batch_free(b);
                if (a.occupy == "removed" && !llama_memory_seq_rm(mem, 1, -1, -1))
                    fail("decode_failed", "llama_memory_seq_rm failed", 7);
            }

            // prefill: solo = each member's prompt in its own calls; joint = all members' tokens packed
            // a solo-mode member decodes as sequence 0 but is recorded under its prompt's index
            std::vector<Stream> & S = run;
            auto items_of = [&](int i) {
                std::vector<Item> v = prompt_items(S[i], all);
                for (auto & it : v) it.stream = i;
                return v;
            };
            // calls of at most `chunk` tokens; the sequence id of member i is S[i].index; every output
            // row is recorded, and the rows that choose a token feed the next step
            auto send_seq = [&](std::vector<Item> items, Timer & t, bool gen_rows) {
                llama_batch b = llama_batch_init(chunk, 0, 1);
                for (size_t i = 0; i < items.size(); i += chunk) {
                    int m = (int) std::min<size_t>(chunk, items.size() - i);
                    b.n_tokens = m;
                    for (int j = 0; j < m; ++j) {
                        const Item & it = items[i + j];
                        b.token[j] = it.tok;
                        b.pos[j] = it.pos;
                        b.n_seq_id[j] = 1;
                        b.seq_id[j][0] = S[it.stream].index;
                        b.logits[j] = it.out;
                    }
                    if (decode(ctx, b, t) != 0) fail("decode_failed", "llama_decode failed", 7);
                    for (int j = 0; j < m; ++j) {
                        const Item & it = items[i + j];
                        if (!it.out) continue;
                        Stream & s = S[it.stream];
                        const float * row = llama_get_logits_ith(ctx, j);
                        if (!row) fail("decode_failed", "no logits for an output row", 7);
                        take_row(s, rep, it.pos, row, n_vocab);
                        if (gen_rows || it.pos == (int) s.prompt.size() - 1) next_token(s, it.pos, row, n_vocab);
                    }
                }
                llama_batch_free(b);
            };
            if (a.prefill == "joint" && cob) {
                std::vector<Item> v;
                for (int i : members) {
                    auto w = items_of(i);
                    v.insert(v.end(), w.begin(), w.end());
                }
                send_seq(v, t_pre, false);
            } else {
                for (int i : members) send_seq(items_of(i), t_pre, false);
            }
            // decode: G-1 steps; each step one token per member, all members in one call
            for (int j = 0; j + 1 < a.gen; ++j) {
                std::vector<Item> v;
                for (int i : members) {
                    int P = (int) S[i].prompt.size();
                    v.push_back({i, P + j, S[i].fed.back(), true});
                }
                send_seq(v, t_dec, true);
            }
            double dec_tokens = (double) members.size() * (a.gen - 1);
            for (int i : members) {
                Stream & s = S[i];
                if (s.dump) {
                    std::fclose(s.dump);
                    s.dump = nullptr;
                    std::vector<llama_token> all_t = s.prompt;
                    all_t.insert(all_t.end(), s.fed.begin(), s.fed.end());
                    std::ofstream m(a.dump_dir + "/ref-" + std::to_string(i) + ".json");
                    m << "{\"prompt_tokens\":" << s.prompt.size() << ",\"n_vocab\":" << n_vocab
                      << ",\"tokens\":" << ints(all_t) << "}\n";
                }
                char b[512];
                std::snprintf(b, sizeof b,
                              "{\"rep\":%d,\"stream\":%d,\"prompt_tokens\":%zu,\"rows\":%d,\"compared\":%d,\"equal\":%d,"
                              "\"first_diff\":%d,\"first_argmax_part\":%d,\"max_abs\":%.9g,\"nan_rows\":%d,"
                              "\"forced\":%s,\"occupy_seconds\":%.6f,\"prefill_seconds\":%.6f,\"decode_seconds\":%.6f,"
                              "\"decode_tokens_total\":%.0f,",
                              rep, i, s.prompt.size(), s.rows, s.compared, s.equal, s.first_diff, s.first_argmax_part,
                              s.max_abs, s.nan_rows, s.ref.have() ? "true" : "false", t_occ.seconds, t_pre.seconds,
                              t_dec.seconds, dec_tokens);
                reps += std::string(reps.size() > 1 ? "," : "") + b + "\"own\":" + ints(s.own) +
                        ",\"fed\":" + ints(s.fed) + "}";
                if (s.ref.owned) munmap(const_cast<float *>(s.ref.rows), s.ref.bytes);
            }
        }
    }
    field("runs", reps + "]");
    field("used_mib_end", std::to_string(used_mib()));
    std::fclose(records);
    llama_free(ctx);
    if (adapter) llama_adapter_lora_free(adapter);
    llama_model_free(model);
    llama_backend_free();
    finish("ok", 0);
}
