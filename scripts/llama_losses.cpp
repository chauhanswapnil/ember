// Scores token ids with llama.cpp exactly as `ember perplexity` does: windows do
// not overlap, each starts from an empty cache, and a window of n tokens gives
// n - 1 losses in nats. Reading ids rather than text means that a difference
// between tokenisers cannot affect the comparison.
//
//   LLAMA=path/to/llama.cpp   # built in $LLAMA/build
//   c++ -std=c++17 -O3 scripts/llama_losses.cpp -o llama_losses \
//       -I$LLAMA/include -I$LLAMA/ggml/include -L$LLAMA/build/bin \
//       -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin
//   ./llama_losses model.gguf ids.u32 WINDOW WINDOWS losses.f32

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: llama_losses model.gguf ids.u32 WINDOW WINDOWS losses.f32\n");
        return 1;
    }
    const int window = atoi(argv[3]);

    std::vector<llama_token> ids;
    std::ifstream in(argv[2], std::ios::binary);
    for (llama_token id; in.read(reinterpret_cast<char *>(&id), sizeof id);) {
        ids.push_back(id);
    }
    const int windows = std::min<int>(atoi(argv[4]), ids.size() / window);

    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    llama_context_params params = llama_context_default_params();
    params.n_ctx = params.n_batch = window;
    llama_context * context = model ? llama_init_from_model(model, params) : nullptr;
    if (!context) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::vector<float> losses;
    llama_batch batch = llama_batch_init(window, 0, 1);
    batch.n_tokens = window;
    for (int w = 0; w < windows; w++) {
        const llama_token * tokens = &ids[size_t(w) * window];
        for (int i = 0; i < window; i++) {
            batch.token[i] = tokens[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = true;
        }
        llama_memory_clear(llama_get_memory(context), true);
        if (llama_decode(context, batch) != 0) {
            fprintf(stderr, "decoding failed\n");
            return 1;
        }
        for (int i = 0; i + 1 < window; i++) {
            const float * logits = llama_get_logits_ith(context, i);
            const float max = *std::max_element(logits, logits + vocab_size);
            double sum = 0;
            for (int t = 0; t < vocab_size; t++) {
                sum += std::exp(double(logits[t] - max));
            }
            losses.push_back(float(std::log(sum) - (logits[tokens[i + 1]] - max)));
        }
    }

    double total = 0;
    for (float loss : losses) {
        total += loss;
    }
    printf("%zu predictions, perplexity %.4f\n", losses.size(), std::exp(total / losses.size()));
    std::ofstream(argv[5], std::ios::binary)
        .write(reinterpret_cast<const char *>(losses.data()), losses.size() * sizeof(float));
}
