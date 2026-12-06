#pragma once

// An MLX affine 4-bit build (64 weights a group, bf16 scale and bias) repacked, not requantized, into the runtime's
// A4T tiles: the same weights the MLX build holds, read by the runtime's A4T kernels. The metadata and the
// small tensors come from a GGUF of the same model, which also checks the two agree. Qwen 3.5 dense models only: the
// head reorders below are that architecture's.

#include "gguf_io.h"
#include "rco.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace llmash {
namespace mlx4 {

constexpr uint32_t kTypeA4T  = 44;
constexpr uint32_t kTypeF32  = 0;
constexpr uint32_t kTypeBF16 = 30;

// One tensor of a safetensors shard, its offsets from the start of the file.
struct StTensor {
    std::string          dtype;
    std::vector<int64_t> shape;
    int                  shard = 0;
    int64_t              from  = 0;
    int64_t              bytes = 0;
};
using StMap = std::map<std::string, StTensor>;

// The header's length from a shard's first 8 bytes, or -1.
int64_t st_header_bytes(const std::string & first8);
// `head` holds the first 8 + n bytes of shard `shard`.
bool    st_parse(const std::string & head, int shard, StMap & out, std::string & err);

// Why config.json's build can't be repacked, or "" when it can.
std::string check_config(const nlohmann::json & config);

struct Source {
    nlohmann::json config;  // config.json
    StMap          tensors; // every shard's
    ggufio::Layout ref;     // a GGUF of the same model, every part
    std::string    name;    // general.name of the build
};

// One tensor of the build, in the order written.
struct Job {
    enum Kind { A4T, EMBED, REF } kind = REF;
    size_t               ref        = 0;  // its tensor in Source::ref
    std::string          prefix;          // the MLX "x" of x.weight, x.scales, x.biases
    std::vector<int64_t> row_perm;        // output row r takes MLX row row_perm[r]
    std::vector<int64_t> group_perm;      // output group g takes MLX group group_perm[g]
    int64_t              n_src = 0, n = 0, k = 0;
    bool                 check = false;   // compared with the GGUF's own rows
};

// The build's header and what makes each tensor, or why it can't be made.
std::string plan(const Source & s, ggufio::Layout & out, std::vector<Job> & jobs);

// Reads `bytes` at `from` of an MLX shard (src >= 0) or of part p of the GGUF (src = -1 - p). Called from many
// threads at once.
using ReadFn = std::function<bool(int src, int64_t from, int64_t bytes, char * out, std::string & err)>;
// Takes the build's bytes in order: the header (tensor = -1), then each tensor's data in pieces. Padding is the
// writer's.
using WriteFn = std::function<bool(int tensor, const char * data, int64_t bytes, std::string & err)>;
using ProgressFn = std::function<void(int64_t done, int64_t total)>;

// `ggml` dequantizes the GGUF's rows for the comparison; without it nothing is compared.
bool build(const Source & s, const ReadFn & read, const WriteFn & write, const ProgressFn & progress,
           const rco::Ggml * ggml, std::string & err);

// The pieces, for the tests.
std::vector<int64_t> v_perm(int64_t hd, int64_t nk, int64_t nv);
uint16_t             bf16_rne(float x);
// Output rows [r0, r1) (multiples of 64) as A4T words. `w` holds MLX rows from w_row0 on, k / 8 words each.
void pack_words(const uint32_t * w, int64_t w_row0, int64_t k, int64_t r0, int64_t r1, int64_t n_src,
                const std::vector<int64_t> & row_perm, const std::vector<int64_t> & group_perm, uint32_t * out);
// Whether every card listed (nvidia-smi compute_cap lines) runs the A4T kernels: Ampere on.
bool all_ampere(const std::string & compute_caps);

} // namespace mlx4
} // namespace llmash
