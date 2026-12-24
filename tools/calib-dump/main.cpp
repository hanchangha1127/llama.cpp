#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

struct dump_state {
    std::string outdir;
    std::unordered_set<std::string> seen;
    std::vector<std::string> prefixes;
    int layer_min = -1;
    int layer_max = -1;
    int n_chunks = 0;
    int n_tokens = 0;
};

static bool is_target(const dump_state & st, const char * name) {
    for (const auto & pfx : st.prefixes) {
        if (std::strncmp(name, pfx.c_str(), pfx.size()) == 0) {
            if (st.layer_min >= 0 || st.layer_max >= 0) {
                char * endp = nullptr;
                long lid = std::strtol(name + pfx.size(), &endp, 10);
                if (endp == name + pfx.size() || *endp != '\0') {
                    return false;
                }
                if (st.layer_min >= 0 && lid < st.layer_min) return false;
                if (st.layer_max >= 0 && lid > st.layer_max) return false;
            }
            return true;
        }
    }
    return false;
}

static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    if (!is_target(*st, t->name)) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32) {
        std::fprintf(stderr, "unexpected tensor type for %s: %d\n", t->name, (int) t->type);
        return false;
    }
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(t, buf.data(), 0, nbytes);
    const std::string path = st->outdir + "/" + t->name + ".bin";
    const bool first_write = st->seen.insert(t->name).second;
    std::ofstream f(path, std::ios::binary | (first_write ? std::ios::trunc : std::ios::app));
    if (!f) {
        std::fprintf(stderr, "failed to open %s\n", path.c_str());
        return false;
    }
    f.write((const char *) buf.data(), (std::streamsize) nbytes);
    return true;
}

static void usage(const char * argv0) {
    std::fprintf(stderr, "usage: %s -m model.gguf -f text.txt -o outdir [--chunks N] [--chunk-offset N] [--ctx N] [--tensors ffn_norm,ffn_out] [--layers A-B] [--parse-special] [-ngl N] [-t N]\n", argv0);
}

int main(int argc, char ** argv) {
    std::string model_path, text_path, outdir;
    std::string tensors_arg = "ffn_norm,ffn_out";
    std::string layers_arg;
    int chunks = 2;
    int chunk_offset = 0;
    int n_ctx = 512;
    int ngl = 99;
    int n_threads = 8;
    bool parse_special = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (std::strcmp(argv[i], "-f") == 0 && i + 1 < argc) text_path = argv[++i];
        else if (std::strcmp(argv[i], "-o") == 0 && i + 1 < argc) outdir = argv[++i];
        else if (std::strcmp(argv[i], "--chunks") == 0 && i + 1 < argc) chunks = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--chunk-offset") == 0 && i + 1 < argc) chunk_offset = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--tensors") == 0 && i + 1 < argc) tensors_arg = argv[++i];
        else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) layers_arg = argv[++i];
        else if (std::strcmp(argv[i], "--parse-special") == 0) parse_special = true;
        else if (std::strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty() || text_path.empty() || outdir.empty()) {
        usage(argv[0]); return 1;
    }

    std::vector<std::string> prefixes;
    {
        size_t pos = 0;
        while (pos < tensors_arg.size()) {
            size_t comma = tensors_arg.find(',', pos);
            std::string tok = (comma == std::string::npos) ? tensors_arg.substr(pos) : tensors_arg.substr(pos, comma - pos);
            if (!tok.empty()) {
                if (tok.back() != '-') tok.push_back('-');
                prefixes.push_back(tok);
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    int layer_min = -1, layer_max = -1;
    if (!layers_arg.empty()) {
        size_t dash = layers_arg.find('-');
        if (dash != std::string::npos) {
            layer_min = std::atoi(layers_arg.substr(0, dash).c_str());
            layer_max = std::atoi(layers_arg.substr(dash + 1).c_str());
        } else {
            layer_min = layer_max = std::atoi(layers_arg.c_str());
        }
    }

    std::error_code ec;
    std::filesystem::create_directories(outdir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create output dir %s: %s\n", outdir.c_str(), ec.message().c_str());
        return 1;
    }

    std::ifstream tf(text_path, std::ios::binary);
    if (!tf) { std::fprintf(stderr, "cannot read %s\n", text_path.c_str()); return 1; }
    std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "failed to load model\n"); return 1; }

    dump_state st{outdir, {}, prefixes, layer_min, layer_max, 0, 0};
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_ubatch = n_ctx;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &st;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "failed to create context\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n_tok = -llama_tokenize(vocab, text.data(), (int) text.size(), nullptr, 0, true, parse_special);
    if (n_tok <= 0) { std::fprintf(stderr, "tokenization failed\n"); return 1; }
    std::vector<llama_token> tokens(n_tok);
    if (llama_tokenize(vocab, text.data(), (int) text.size(), tokens.data(), n_tok, true, parse_special) < 0) {
        std::fprintf(stderr, "tokenization failed\n"); return 1;
    }
    std::fprintf(stderr, "tokens=%d chunks=%d offset=%d ctx=%d\n", n_tok, chunks, chunk_offset, n_ctx);

    for (int c = 0; c < chunks && (chunk_offset + c + 1) * n_ctx <= n_tok; ++c) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_init(n_ctx, 0, 1);
        for (int i = 0; i < n_ctx; ++i) {
            batch.token[i] = tokens[(chunk_offset + c) * n_ctx + i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        batch.n_tokens = n_ctx;
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "decode failed at chunk %d\n", c);
            return 1;
        }
        llama_batch_free(batch);
        std::fprintf(stderr, "chunk %d done\n", c);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
