// Reference dump: runs a prompt through llama.cpp and writes named graph tensors to files.
// The engine's layers are compared against these. Uses only llama.cpp's public API (the eval callback).
//
//   dump-ref <model.gguf> <prompt file> <out dir> [--ngl N] [--steps] [--names a,b,c | --names all] [--threads N]
//
// --ngl N    layers on the GPU (default 0: all on the CPU)
// --steps    one llama_decode per token, as in generation; tensors of token i go to <out dir>/t<i>/
// --names    tensor names to keep, without the "-<layer>" suffix
//
// Output per decode: one raw little-endian file per tensor, and manifest.txt with a line
//   <file> <type> <ne0> <ne1> <ne2> <ne3> <tensor name>
// Also tokens.txt, and logits.bin (f32, last token).

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <sys/stat.h>

struct dump_state {
    std::set<std::string> names;
    bool all = false;
    std::string dir;
    FILE * manifest = nullptr;
    std::map<std::string, int> seen;
    std::vector<uint8_t> buf;
};

static std::string base_name(const char * name) {
    std::string s = name;
    // drop " (view)" and similar, then the "-<layer>" suffix
    s = s.substr(0, s.find(' '));
    const size_t dash = s.rfind('-');
    if (dash != std::string::npos && dash + 1 < s.size() && s.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
        s = s.substr(0, dash);
    }
    return s;
}

static bool wanted(const dump_state & st, const ggml_tensor * t) {
    if (strncmp(t->name, "node_", 5) == 0 || strncmp(t->name, "leaf_", 5) == 0 || t->name[0] == 0) {
        return false;
    }
    return st.all || st.names.count(base_name(t->name)) > 0;
}

static bool cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    auto & st = *(dump_state *) user_data;
    if (ask) {
        return wanted(st, t);
    }
    if (!wanted(st, t) || ggml_is_quantized(t->type)) {
        return true;
    }
    std::string file = t->name;
    for (char & c : file) {
        if (!isalnum((unsigned char) c) && c != '_' && c != '.' && c != '-') {
            c = '_';
        }
    }
    // a name can be given to more than one tensor of a graph
    const int n = ++st.seen[file];
    if (n > 1) {
        file += "#" + std::to_string(n);
    }
    file += ".bin";

    st.buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, st.buf.data(), 0, st.buf.size());
    FILE * f = fopen((st.dir + "/" + file).c_str(), "wb");
    if (!f || fwrite(st.buf.data(), 1, st.buf.size(), f) != st.buf.size()) {
        fprintf(stderr, "cannot write %s/%s\n", st.dir.c_str(), file.c_str());
        exit(1);
    }
    fclose(f);
    fprintf(st.manifest, "%s %s %lld %lld %lld %lld %s\n", file.c_str(), ggml_type_name(t->type),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->name);
    return true;
}

static void open_dir(dump_state & st, const std::string & dir) {
    if (st.manifest) {
        fclose(st.manifest);
    }
    mkdir(dir.c_str(), 0755);
    st.dir = dir;
    st.seen.clear();
    st.manifest = fopen((dir + "/manifest.txt").c_str(), "w");
    if (!st.manifest) {
        fprintf(stderr, "cannot write to %s\n", dir.c_str());
        exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model.gguf> <prompt file> <out dir> [--ngl N] [--steps] [--names a,b,c|all] [--threads N]\n", argv[0]);
        return 1;
    }
    const std::string out = argv[3];
    int ngl = 0;
    int threads = 0;
    bool steps = false;
    std::string names = "model.input_embed,ple_embd,hc_init,hc_norm,hc_mixed,hc_combine,linear_attn_out,attn_output,"
                        "ffn_moe_out,ffn_out,l_last,layer_inp,h_nextn,result_norm,result_output";
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--steps") {
            steps = true;
        } else if (a == "--ngl" && i + 1 < argc) {
            ngl = atoi(argv[++i]);
        } else if (a == "--threads" && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (a == "--names" && i + 1 < argc) {
            names = argv[++i];
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 1;
        }
    }

    dump_state st;
    st.all = names == "all";
    std::stringstream ss(names);
    for (std::string n; std::getline(ss, n, ',');) {
        st.names.insert(n);
    }

    std::ifstream in(argv[2], std::ios::binary);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", argv[2]);
        return 1;
    }
    const std::string prompt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens(prompt.size() + 8);
    const int n = llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), tokens.data(), (int32_t) tokens.size(), true, true);
    if (n <= 0) {
        fprintf(stderr, "the prompt has no tokens\n");
        return 1;
    }
    tokens.resize(n);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n + 16;
    cparams.n_batch = n;
    cparams.n_ubatch = n;
    cparams.cb_eval = cb_eval;
    cparams.cb_eval_user_data = &st;
    if (threads > 0) {
        cparams.n_threads = threads;
        cparams.n_threads_batch = threads;
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        return 1;
    }

    mkdir(out.c_str(), 0755);
    {
        std::ofstream tf(out + "/tokens.txt");
        for (int i = 0; i < n; i++) {
            tf << tokens[i] << (i + 1 < n ? " " : "\n");
        }
    }

    if (steps) {
        for (int i = 0; i < n; i++) {
            open_dir(st, out + "/t" + std::to_string(i));
            if (llama_decode(ctx, llama_batch_get_one(&tokens[i], 1)) != 0) {
                fprintf(stderr, "llama_decode failed at token %d\n", i);
                return 1;
            }
        }
    } else {
        open_dir(st, out);
        if (llama_decode(ctx, llama_batch_get_one(tokens.data(), n)) != 0) {
            fprintf(stderr, "llama_decode failed\n");
            return 1;
        }
    }
    fclose(st.manifest);

    const float * logits = llama_get_logits_ith(ctx, -1);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    FILE * lf = fopen((out + "/logits.bin").c_str(), "wb");
    if (!lf || !logits || fwrite(logits, sizeof(float), n_vocab, lf) != (size_t) n_vocab) {
        fprintf(stderr, "cannot write logits\n");
        return 1;
    }
    fclose(lf);

    int best = 0;
    for (int i = 1; i < n_vocab; i++) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    fprintf(stderr, "%d tokens decoded, top next token %d, dumps in %s\n", n, best, out.c_str());

    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
