// Reference dump of a prompt with one image: runs it through llama.cpp and writes named graph tensors to files.
// The engine's trunk is compared against these. Uses only the public API of llama.cpp and mtmd.
//
//   dump-image <model.gguf> <mmproj.gguf> <image file> <out dir> [--before text] [--after text]
//              [--names a,b,c | --names all] [--image-names a,b,c] [--threads N]
//
// The prompt is the text before, the image, the text after. A text token is one llama_decode; the image is one
// llama_decode for all of its rows. Decode i writes to <out dir>/t<i>/ as dump-ref does.
// --names        tensor names to keep, without the "-<layer>" suffix (default l_last,result_norm)
// --image-names  the same for the image's decode (default: as --names)
//
// Also items.txt with a line per decode, "tok <id>" or "img <columns> <rows> <count>"; rows.bin, the encoder's
// rows as the language model got them (f32, [count][width]); logits.bin (f32, last token).

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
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

static std::set<std::string> split(const std::string & names) {
    std::set<std::string> out;
    std::stringstream ss(names);
    for (std::string s; std::getline(ss, s, ',');) {
        out.insert(s);
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model.gguf> <mmproj.gguf> <image file> <out dir> [--before text] [--after text] [--names a,b,c|all] [--image-names a,b,c] [--threads N]\n", argv[0]);
        return 1;
    }
    const std::string out = argv[4];
    std::string before = "<|im_start|>user\n";
    std::string after = "What is in this picture?<|im_end|>\n<|im_start|>assistant\n";
    std::string names = "l_last,result_norm";
    std::string image_names;
    int threads = 0;
    for (int i = 5; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--before" && i + 1 < argc) {
            before = argv[++i];
        } else if (a == "--after" && i + 1 < argc) {
            after = argv[++i];
        } else if (a == "--names" && i + 1 < argc) {
            names = argv[++i];
        } else if (a == "--image-names" && i + 1 < argc) {
            image_names = argv[++i];
        } else if (a == "--threads" && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 1;
        }
    }
    dump_state st;
    st.all = names == "all";
    const std::set<std::string> text_names = split(names);
    const std::set<std::string> img_names = image_names.empty() ? text_names : split(image_names);

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu = false;
    mp.warmup = false;
    if (threads > 0) {
        mp.n_threads = threads;
    }
    mtmd_context * mctx = mtmd_init_from_file(argv[2], model, mp);
    if (!mctx) {
        fprintf(stderr, "cannot load %s\n", argv[2]);
        return 1;
    }
    mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(mctx, argv[3], false, mtmd_helper_init_opt_default());
    if (!bw.bitmap) {
        fprintf(stderr, "cannot read %s\n", argv[3]);
        return 1;
    }
    const std::string prompt = before + mtmd_default_marker() + after;
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text text = {prompt.c_str(), prompt.size(), true, true};
    const mtmd_bitmap * bitmaps[1] = {bw.bitmap};
    if (mtmd_tokenize(mctx, chunks, &text, bitmaps, 1) != 0) {
        fprintf(stderr, "mtmd_tokenize failed\n");
        return 1;
    }
    size_t n_cells = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        n_cells += mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(chunks, i));
    }

    const int n_batch = (int) n_cells + 16;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_batch;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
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
    FILE * items = fopen((out + "/items.txt").c_str(), "w");
    if (!items) {
        fprintf(stderr, "cannot write to %s\n", out.c_str());
        return 1;
    }
    int n_dec = 0;
    llama_pos n_past = 0;
    llama_batch one = llama_batch_init(1, 0, 1);
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        const auto type = mtmd_input_chunk_get_type(c);
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(c, &n);
            st.names = text_names;
            for (size_t k = 0; k < n; k++) {
                open_dir(st, out + "/t" + std::to_string(n_dec++));
                one.n_tokens = 1;
                one.token[0] = toks[k];
                one.pos[0] = n_past++;
                one.n_seq_id[0] = 1;
                one.seq_id[0][0] = 0;
                one.logits[0] = 1;
                if (llama_decode(ctx, one) != 0) {
                    fprintf(stderr, "llama_decode failed\n");
                    return 1;
                }
                fprintf(items, "tok %d\n", toks[k]);
            }
        } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            if (mtmd_encode_chunk(mctx, c) != 0) {
                fprintf(stderr, "mtmd_encode_chunk failed\n");
                return 1;
            }
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(c);
            const size_t n = mtmd_input_chunk_get_n_tokens(c);
            float * embd = mtmd_get_output_embd(mctx);
            FILE * rf = fopen((out + "/rows.bin").c_str(), "wb");
            const size_t n_val = n * (size_t) llama_model_n_embd_inp(model);
            if (!rf || fwrite(embd, sizeof(float), n_val, rf) != n_val) {
                fprintf(stderr, "cannot write rows.bin\n");
                return 1;
            }
            fclose(rf);
            st.names = img_names;
            open_dir(st, out + "/t" + std::to_string(n_dec++));
            llama_pos next = 0;
            if (mtmd_helper_decode_image_chunk(mctx, ctx, c, embd, n_past, 0, n_batch, &next, nullptr, nullptr) != 0) {
                return 1;
            }
            fprintf(items, "img %zu %zu %zu\n", mtmd_image_tokens_get_nx(it), mtmd_image_tokens_get_ny(it), n);
            fprintf(stderr, "image: %zu rows, a grid of %zu by %zu, positions %d to %d\n", n, mtmd_image_tokens_get_nx(it), mtmd_image_tokens_get_ny(it), n_past, next);
            n_past = next;
        } else {
            fprintf(stderr, "a chunk that is neither text nor image\n");
            return 1;
        }
    }
    fclose(items);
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
    fprintf(stderr, "%d decodes, %d positions, top next token %d, dumps in %s\n", n_dec, n_past, best, out.c_str());
    return 0;
}
