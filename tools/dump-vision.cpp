// Runs llama.cpp's vision encoder on one image file and writes what it computes.
//
//   dump-vision <model.gguf> <mmproj.gguf> <image file> <out dir> [--gpu] [--detail a,b,c] [--threads N] [--no-flash]
//
// --gpu      the encoder on the GPU (the default is the CPU, as --no-mmproj-offload)
// --detail   layers whose inner tensors are kept too (default 0); layer_out is kept for every layer
// --no-flash the encoder's attention without the flash attention operation
//
// Output: one raw little-endian file per tensor, and manifest.txt with a line
//   <file> <type> <ne0> <ne1> <ne2> <ne3> <tensor name>
// final.bin holds the rows that go to the language model. size.txt holds the image's size after the resize.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <sys/stat.h>

struct dump_state {
    std::set<int> detail;
    std::string dir;
    FILE * manifest = nullptr;
    std::map<std::string, int> seen;
    std::vector<uint8_t> buf;
};

static const char * const EVERY_LAYER[] = {"layer_out"};
static const char * const DETAIL[] = {"ln1", "Qcur_rope", "Kcur_rope", "kqv_out", "attn_out", "ffn_inp", "ffn_inp_normed", "ffn_out",
    // names of the graph for Mistral 5 Nano's file
    "layer_inp_normed", "Qcur_pos", "Kcur_pos"};
static const char * const ONCE[] = {"patch_bias", "inp_pos_emb", "pre_ln"};

static bool wanted(const dump_state & st, const ggml_tensor * t) {
    std::string s = t->name;
    if (s.find(' ') != std::string::npos) {
        return false;
    }
    for (const char * n : ONCE) {
        if (s == n) {
            return true;
        }
    }
    const size_t dash = s.rfind('-');
    if (dash == std::string::npos || dash + 1 >= s.size() || s.find_first_not_of("0123456789", dash + 1) != std::string::npos) {
        return false;
    }
    const std::string base = s.substr(0, dash);
    const int layer = atoi(s.c_str() + dash + 1);
    for (const char * n : EVERY_LAYER) {
        if (base == n) {
            return true;
        }
    }
    for (const char * n : DETAIL) {
        if (base == n) {
            return st.detail.count(layer) > 0;
        }
    }
    return false;
}

static void write_file(dump_state & st, const std::string & file, const char * type, const int64_t ne[4], const char * name, const void * data, size_t size) {
    FILE * f = fopen((st.dir + "/" + file).c_str(), "wb");
    if (!f || fwrite(data, 1, size, f) != size) {
        fprintf(stderr, "cannot write %s/%s\n", st.dir.c_str(), file.c_str());
        exit(1);
    }
    fclose(f);
    fprintf(st.manifest, "%s %s %lld %lld %lld %lld %s\n", file.c_str(), type, (long long) ne[0], (long long) ne[1], (long long) ne[2], (long long) ne[3], name);
}

static bool cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    auto & st = *(dump_state *) user_data;
    if (ask) {
        // the prepared pixels are an input of the graph and no step of it: taken when the first step that reads them comes
        for (const ggml_tensor * s : t->src) {
            if (s && strcmp(s->name, "inp_raw") == 0 && st.seen[s->name]++ == 0) {
                st.buf.resize(ggml_nbytes(s));
                ggml_backend_tensor_get(s, st.buf.data(), 0, st.buf.size());
                write_file(st, "inp_raw.bin", ggml_type_name(s->type), s->ne, s->name, st.buf.data(), st.buf.size());
            }
        }
        return wanted(st, t);
    }
    if (!wanted(st, t)) {
        return true;
    }
    std::string file = t->name;
    // a name can be given to more than one tensor of a graph
    const int n = ++st.seen[file];
    if (n > 1) {
        file += "#" + std::to_string(n);
    }
    file += ".bin";
    st.buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, st.buf.data(), 0, st.buf.size());
    write_file(st, file, ggml_type_name(t->type), t->ne, t->name, st.buf.data(), st.buf.size());
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model.gguf> <mmproj.gguf> <image file> <out dir> [--gpu] [--detail a,b,c] [--threads N] [--no-flash]\n", argv[0]);
        return 1;
    }
    dump_state st;
    st.detail.insert(0);
    bool gpu = false;
    bool flash = true;
    int threads = 8;
    for (int i = 5; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--gpu") {
            gpu = true;
        } else if (a == "--no-flash") {
            flash = false;
        } else if (a == "--threads" && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (a == "--detail" && i + 1 < argc) {
            st.detail.clear();
            for (char * p = strtok(argv[++i], ","); p; p = strtok(nullptr, ",")) {
                st.detail.insert(atoi(p));
            }
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 1;
        }
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }

    st.dir = argv[4];
    mkdir(st.dir.c_str(), 0755);
    st.manifest = fopen((st.dir + "/manifest.txt").c_str(), "w");
    if (!st.manifest) {
        fprintf(stderr, "cannot write to %s\n", st.dir.c_str());
        return 1;
    }

    // the model is loaded without its settings, so the width of a row comes from the mmproj file
    int64_t n_embd = 0;
    {
        gguf_init_params gp = {true, nullptr};
        gguf_context * g = gguf_init_from_file(argv[2], gp);
        const int64_t k = g ? gguf_find_key(g, "clip.vision.projection_dim") : -1;
        if (k < 0) {
            fprintf(stderr, "%s: clip.vision.projection_dim is missing\n", argv[2]);
            return 1;
        }
        n_embd = gguf_get_val_u32(g, k);
        gguf_free(g);
    }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.n_threads = threads;
    cp.warmup = false;
    cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &st;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) {
        fprintf(stderr, "cannot load %s\n", argv[2]);
        return 1;
    }

    mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, argv[3], false, mtmd_helper_init_opt_default());
    if (!bw.bitmap) {
        fprintf(stderr, "cannot read %s\n", argv[3]);
        return 1;
    }
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const char * marker = mtmd_default_marker();
    mtmd_input_text text = {marker, strlen(marker), false, true};
    const mtmd_bitmap * bitmaps[1] = {bw.bitmap};
    if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) {
        fprintf(stderr, "mtmd_tokenize failed\n");
        return 1;
    }
    bool done = false;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            continue;
        }
        if (mtmd_encode_chunk(ctx, c) != 0) {
            fprintf(stderr, "mtmd_encode_chunk failed\n");
            return 1;
        }
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(c);
        const int64_t n = (int64_t) mtmd_input_chunk_get_n_tokens(c);
        const int64_t ne[4] = {n_embd, n, 1, 1};
        write_file(st, "final.bin", "f32", ne, "final", mtmd_get_output_embd(ctx), (size_t) (ne[0] * n) * sizeof(float));
        FILE * f = fopen((st.dir + "/size.txt").c_str(), "w");
        fprintf(f, "%zu %zu\n", mtmd_image_tokens_get_nx(it), mtmd_image_tokens_get_ny(it));
        fclose(f);
        printf("%lld rows of %lld, a grid of %zu by %zu\n", (long long) n, (long long) ne[0], mtmd_image_tokens_get_nx(it), mtmd_image_tokens_get_ny(it));
        done = true;
        break;
    }
    fclose(st.manifest);
    if (!done) {
        fprintf(stderr, "no image chunk\n");
        return 1;
    }
    return 0;
}
