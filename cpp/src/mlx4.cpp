#include "mlx4.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <regex>
#include <sstream>
#include <thread>

namespace llmash {
namespace mlx4 {

using nlohmann::json;

namespace {

float bf16_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

int64_t align_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

bool starts_with(const std::string & s, const std::string & p) { return s.rfind(p, 0) == 0; }

bool ends_with(const std::string & s, const std::string & p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// Qwen 3.5's vision-language wrapper keeps the language model's settings under text_config.
const json & text_config(const json & c) {
    const auto it = c.find("text_config");
    return it != c.end() && it->is_object() ? *it : c;
}

int64_t cfg_int(const json & c, const char * key) {
    const auto it = c.find(key);
    return it != c.end() && it->is_number_integer() ? it->get<int64_t>() : 0;
}

void put_u32(std::string & s, uint32_t v) { s.append(reinterpret_cast<const char *>(&v), 4); }
void put_u64(std::string & s, uint64_t v) { s.append(reinterpret_cast<const char *>(&v), 8); }
void put_str(std::string & s, const std::string & v) {
    put_u64(s, v.size());
    s += v;
}

std::string kv_string(const std::string & key, const std::string & v) {
    std::string r;
    put_str(r, key);
    put_u32(r, 8);
    put_str(r, v);
    return r;
}

// An integer entry in the width it was written with.
std::string kv_int(const std::string & key, uint32_t type, int64_t v) {
    std::string r;
    put_str(r, key);
    if (type == 10 || type == 11) {
        put_u32(r, type);
        put_u64(r, static_cast<uint64_t>(v));
    } else {
        put_u32(r, type == 5 ? 5u : 4u);
        put_u32(r, static_cast<uint32_t>(v));
    }
    return r;
}

uint32_t kv_type(const ggufio::KvEntry & e) {
    uint32_t t = 0;
    if (e.raw.size() >= 12 + e.key.size()) {
        std::memcpy(&t, e.raw.data() + 8 + e.key.size(), 4);
    }
    return t;
}

std::string kv_value_string(const ggufio::Layout & l, const std::string & key) {
    for (const ggufio::KvEntry & e : l.kv) {
        if (e.key != key || kv_type(e) != 8) {
            continue;
        }
        const size_t at = 12 + e.key.size();
        uint64_t     n  = 0;
        if (e.raw.size() < at + 8) {
            return "";
        }
        std::memcpy(&n, e.raw.data() + at, 8);
        return e.raw.size() >= at + 8 + n ? e.raw.substr(at + 8, static_cast<size_t>(n)) : "";
    }
    return "";
}

std::string dims_text(const std::vector<int64_t> & d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); i++) {
        s += (i ? ", " : "") + std::to_string(d[i]);
    }
    return s + "]";
}

// Runs fn(from, to) over [0, n) on the cores, one core left for the fetches.
template <typename F> void parallel_rows(int64_t n, F fn) {
    const int64_t hw = (std::max)(1, static_cast<int>(std::thread::hardware_concurrency()) - 1);
    const int64_t nt = (std::min)(hw, (std::max<int64_t>)(1, n));
    if (nt <= 1) {
        fn(0, n);
        return;
    }
    const int64_t            step = (n + nt - 1) / nt;
    std::vector<std::thread> pool;
    for (int64_t t = 0; t < nt; t++) {
        const int64_t a = t * step, b = (std::min)(n, a + step);
        if (a < b) {
            pool.emplace_back([=] { fn(a, b); });
        }
    }
    for (auto & p : pool) {
        p.join();
    }
}

// What one piece of the build reads: MLX rows, or a GGUF tensor whole.
struct Unit {
    size_t  job  = 0;
    int64_t r0   = 0, r1 = 0; // output rows
    int64_t w0   = 0;         // the first MLX row fetched
    bool    first = false, last = false;
};

struct Data {
    std::string w, sc, bi, ref;
};

} // namespace

int64_t st_header_bytes(const std::string & first8) {
    if (first8.size() < 8) {
        return -1;
    }
    uint64_t n = 0;
    std::memcpy(&n, first8.data(), 8);
    return n > (256ull << 20) ? -1 : static_cast<int64_t>(n);
}

bool st_parse(const std::string & head, int shard, StMap & out, std::string & err) {
    const int64_t n = st_header_bytes(head);
    if (n < 0 || static_cast<int64_t>(head.size()) < 8 + n) {
        err = "a safetensors header longer than what was read";
        return false;
    }
    const json doc = json::parse(head.substr(8, static_cast<size_t>(n)), nullptr, false);
    if (!doc.is_object()) {
        err = "a safetensors header that is not JSON";
        return false;
    }
    for (auto it = doc.begin(); it != doc.end(); ++it) {
        if (it.key() == "__metadata__" || !it->is_object()) {
            continue;
        }
        const json & offs = (*it)["data_offsets"];
        if (!offs.is_array() || offs.size() != 2) {
            err = it.key() + " has no data offsets";
            return false;
        }
        StTensor t;
        t.dtype = it->value("dtype", "");
        for (const auto & d : it->value("shape", json::array())) {
            t.shape.push_back(d.get<int64_t>());
        }
        t.shard = shard;
        t.from  = 8 + n + offs[0].get<int64_t>();
        t.bytes = offs[1].get<int64_t>() - offs[0].get<int64_t>();
        out[it.key()] = std::move(t);
    }
    return true;
}

std::string check_config(const json & config) {
    json q = config.contains("quantization") ? config["quantization"] : config.value("quantization_config", json());
    if (!q.is_object()) {
        return "it is not quantized";
    }
    for (auto it = q.begin(); it != q.end(); ++it) {
        if (it.key() != "group_size" && it.key() != "bits" && it.key() != "mode") {
            return "some of its layers are quantized differently";
        }
    }
    if (q.value("bits", 0) != 4) {
        return "it is " + std::to_string(q.value("bits", 0)) + "-bit, not 4-bit";
    }
    if (q.value("group_size", 0) != 64) {
        return "its groups are " + std::to_string(q.value("group_size", 0)) + " weights, not 64";
    }
    if (q.value("mode", std::string("affine")) != "affine") {
        return "its quantization is " + q.value("mode", std::string()) + ", not affine";
    }
    bool dense = false;
    for (const auto & a : config.value("architectures", json::array())) {
        dense = dense || (a.is_string() && (a == "Qwen3_5ForConditionalGeneration" || a == "Qwen3_5ForCausalLM"));
    }
    if (!dense) {
        return "it is not a Qwen 3.5 dense model";
    }
    const json & t = text_config(config);
    const int64_t nk = cfg_int(t, "linear_num_key_heads"), nv = cfg_int(t, "linear_num_value_heads");
    if (nk <= 0 || nv <= 0 || nv % nk != 0 || cfg_int(t, "linear_key_head_dim") <= 0 ||
        cfg_int(t, "linear_value_head_dim") % 64 != 0 || cfg_int(t, "linear_value_head_dim") <= 0 ||
        cfg_int(t, "num_hidden_layers") <= 0) {
        return "its config.json lacks the linear attention sizes";
    }
    return "";
}

std::vector<int64_t> v_perm(int64_t hd, int64_t nk, int64_t nv) {
    // HF groups the value heads by key head; the GGUF tiles them
    const int64_t        vpk = nv / nk;
    std::vector<int64_t> out(static_cast<size_t>(nv * hd));
    for (int64_t j = 0; j < vpk; j++) {
        for (int64_t g = 0; g < nk; g++) {
            for (int64_t d = 0; d < hd; d++) {
                out[static_cast<size_t>((j * nk + g) * hd + d)] = (g * vpk + j) * hd + d;
            }
        }
    }
    return out;
}

uint16_t bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return static_cast<uint16_t>((static_cast<uint64_t>(u) + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

void pack_words(const uint32_t * w, int64_t w_row0, int64_t k, int64_t r0, int64_t r1, int64_t n_src,
                const std::vector<int64_t> & row_perm, const std::vector<int64_t> & group_perm, uint32_t * out) {
    // Tile layout [n/64][k/64][8][32][2]: lane l of row group j holds row j * 8 + l / 4, and its two words take
    // columns 2 (l % 4) + {0, 8, 16, 24} and the odd ones after, which in MLX's packing is nibbles 2c and 2c + 1 of
    // four neighbouring words.
    const int64_t kg = k / 64, k8 = k / 8;
    parallel_rows((r1 - r0) / 64, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; t++) {
            for (int64_t g = 0; g < kg; g++) {
                const int64_t gs  = group_perm.empty() ? g : group_perm[static_cast<size_t>(g)];
                uint32_t *    dst = out + (t * kg + g) * 512;
                for (int64_t j = 0; j < 8; j++) {
                    for (int64_t lane = 0; lane < 32; lane++) {
                        const int64_t r = r0 + t * 64 + j * 8 + lane / 4;
                        uint32_t *    o = dst + (j * 32 + lane) * 2;
                        if (r >= n_src) {
                            o[0] = o[1] = 0;
                            continue;
                        }
                        const int64_t src   = row_perm.empty() ? r : row_perm[static_cast<size_t>(r)];
                        const int     shift = static_cast<int>(lane % 4) * 8;
                        for (int v = 0; v < 2; v++) {
                            const uint32_t * s    = w + (src - w_row0) * k8 + gs * 8 + v * 4;
                            uint32_t         word = 0;
                            for (int m = 0; m < 4; m++) {
                                word |= ((s[m] >> shift) & 0xFu) << (4 * m);
                                word |= ((s[m] >> (shift + 4)) & 0xFu) << (4 * (m + 4));
                            }
                            o[v] = word;
                        }
                    }
                }
            }
        }
    });
}

bool all_ampere(const std::string & compute_caps) {
    std::istringstream in(compute_caps);
    std::string        line;
    int                n = 0;
    while (std::getline(in, line)) {
        line.erase(std::remove_if(line.begin(), line.end(), [](unsigned char c) { return std::isspace(c) != 0; }),
                   line.end());
        if (line.empty()) {
            continue;
        }
        try {
            if (std::stod(line) < 8.0) {
                return false;
            }
        } catch (const std::exception &) {
            return false;
        }
        n++;
    }
    return n > 0;
}

std::string plan(const Source & s, ggufio::Layout & out, std::vector<Job> & jobs) {
    if (const std::string why = check_config(s.config); !why.empty()) {
        return why;
    }
    const std::string arch = kv_value_string(s.ref, "general.architecture");
    if (arch != "qwen35") {
        return "the GGUF is " + (arch.empty() ? std::string("of no known architecture") : arch) +
               ", and only Qwen 3.5 dense models repack";
    }
    const json &  t  = text_config(s.config);
    const int64_t nk = cfg_int(t, "linear_num_key_heads"), nv = cfg_int(t, "linear_num_value_heads");
    const int64_t hk = cfg_int(t, "linear_key_head_dim"), hv = cfg_int(t, "linear_value_head_dim");
    const int64_t n_layer = cfg_int(t, "num_hidden_layers");

    const std::string P    = s.tensors.count("language_model.model.embed_tokens.weight") ? "language_model.model." : "model.";
    const std::string head = P == "model." ? "lm_head" : "language_model.lm_head";

    std::vector<int64_t> qkv_perm(static_cast<size_t>(2 * nk * hk + nv * hv));
    for (int64_t i = 0; i < 2 * nk * hk; i++) {
        qkv_perm[static_cast<size_t>(i)] = i;
    }
    const std::vector<int64_t> vp = v_perm(hv, nk, nv), ab = v_perm(1, nk, nv);
    for (size_t i = 0; i < vp.size(); i++) {
        qkv_perm[static_cast<size_t>(2 * nk * hk) + i] = 2 * nk * hk + vp[i];
    }
    const int64_t        hg = hv / 64;
    std::vector<int64_t> out_groups(static_cast<size_t>(nv * hg));
    for (int64_t i = 0; i < nv; i++) {
        for (int64_t h = 0; h < hg; h++) {
            out_groups[static_cast<size_t>(i * hg + h)] = ab[static_cast<size_t>(i)] * hg + h;
        }
    }

    out         = ggufio::Layout{};
    out.version = s.ref.version;
    out.align   = 32;
    bool named  = false;
    for (const ggufio::KvEntry & e : s.ref.kv) {
        if (e.key == "general.file_type" || e.key == "general.alignment" || starts_with(e.key, "quantize.")) {
            continue;
        }
        if (e.key == arch + ".block_count") {
            out.kv.push_back(ggufio::KvEntry{e.key, kv_int(e.key, kv_type(e), n_layer)});
        } else if (e.key == arch + ".nextn_predict_layers") {
            // the MTP head is the GGUF's, not this build's, so it is left out
            out.kv.push_back(ggufio::KvEntry{e.key, kv_int(e.key, kv_type(e), 0)});
        } else if (e.key == "general.name") {
            out.kv.push_back(ggufio::KvEntry{e.key, kv_string(e.key, s.name)});
            named = true;
        } else {
            out.kv.push_back(e);
        }
    }
    if (!named) {
        out.kv.push_back(ggufio::KvEntry{"general.name", kv_string("general.name", s.name)});
    }

    static const std::regex blk(R"(blk\.(\d+)\.(.+))");
    static const std::vector<std::string> mapped = {
        "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ssm_alpha.weight",
        "ssm_beta.weight"};
    jobs.clear();
    bool checked_q = false;
    for (size_t i = 0; i < s.ref.tensors.size(); i++) {
        const ggufio::TensorEntry & rt = s.ref.tensors[i];
        std::smatch                 m;
        int64_t                     L = -1;
        std::string                 tail;
        if (std::regex_match(rt.name, m, blk)) {
            L    = std::stoll(m[1].str());
            tail = m[2].str();
        }
        if (L >= n_layer) {
            continue;
        }
        // an FP8 or NVFP4 checkpoint's scales go with the weights they scale
        if (ends_with(rt.name, ".scale") || ends_with(rt.name, ".input_scale")) {
            const std::string base = rt.name.substr(0, rt.name.rfind('.')) + ".weight";
            const std::string bt   = L >= 0 ? base.substr(base.find('.', 4) + 1) : base;
            if (base == "output.weight" || base == "token_embd.weight" ||
                std::find(mapped.begin(), mapped.end(), bt) != mapped.end()) {
                continue;
            }
        }
        Job                 j;
        ggufio::TensorEntry e;
        j.ref  = i;
        e.name = rt.name;
        const auto a4t = [&](const std::string & prefix, const std::vector<int64_t> & rp,
                             const std::vector<int64_t> & gp, bool pad) -> std::string {
            const auto w = s.tensors.find(prefix + ".weight"), sc = s.tensors.find(prefix + ".scales"),
                       bi = s.tensors.find(prefix + ".biases");
            if (w == s.tensors.end() || sc == s.tensors.end() || bi == s.tensors.end()) {
                return rt.name + ": the MLX build has no quantized " + prefix;
            }
            if (w->second.dtype != "U32" || sc->second.dtype != "BF16" || bi->second.dtype != "BF16" ||
                w->second.shape.size() != 2 || sc->second.shape != bi->second.shape || sc->second.shape.size() != 2) {
                return rt.name + ": " + prefix + " is not MLX affine 4-bit";
            }
            const int64_t n_src = w->second.shape[0], k = w->second.shape[1] * 8;
            if (sc->second.shape[0] != n_src || sc->second.shape[1] * 64 != k) {
                return rt.name + ": " + prefix + "'s scales do not fit its weights";
            }
            if (rt.dims.size() != 2 || rt.dims[0] != k || rt.dims[1] != n_src) {
                return rt.name + ": the GGUF's is " + dims_text(rt.dims) + ", the MLX build's [" + std::to_string(k) +
                       ", " + std::to_string(n_src) + "]";
            }
            const int64_t n = pad ? align_up(n_src, 128) : n_src;
            if (n % 128 != 0 || k % 64 != 0) {
                return rt.name + ": " + std::to_string(n) + " rows, and A4T tiles want a multiple of 128";
            }
            if ((!rp.empty() && static_cast<int64_t>(rp.size()) != n_src) ||
                (!gp.empty() && static_cast<int64_t>(gp.size()) != k / 64)) {
                return rt.name + ": its heads are not laid out as config.json says";
            }
            j.kind       = Job::A4T;
            j.prefix     = prefix;
            j.row_perm   = rp;
            j.group_perm = gp;
            j.n_src      = n_src;
            j.n          = n;
            j.k          = k;
            e.dims       = {k, n};
            e.type       = kTypeA4T;
            e.bytes      = n * k / 64 * 36;
            return "";
        };
        std::string why;
        if (rt.name == "output.weight") {
            why = a4t(head, {}, {}, false);
        } else if (rt.name == "token_embd.weight") {
            const std::string prefix = P + "embed_tokens";
            const auto w = s.tensors.find(prefix + ".weight"), sc = s.tensors.find(prefix + ".scales"),
                       bi = s.tensors.find(prefix + ".biases");
            if (w == s.tensors.end() || sc == s.tensors.end() || bi == s.tensors.end() || w->second.dtype != "U32" ||
                w->second.shape.size() != 2 || rt.dims.size() != 2 || rt.dims[0] != w->second.shape[1] * 8 ||
                rt.dims[1] != w->second.shape[0]) {
                why = rt.name + ": the MLX build's embedding is not 4-bit or not this vocabulary";
            } else {
                // the rows are looked up, not multiplied, so they are expanded once here
                j.kind   = Job::EMBED;
                j.prefix = prefix;
                j.n_src = j.n = w->second.shape[0];
                j.k           = w->second.shape[1] * 8;
                e.dims        = rt.dims;
                e.type        = kTypeBF16;
                e.bytes       = j.n * j.k * 2;
            }
        } else if (L >= 0 && std::find(mapped.begin(), mapped.end(), tail) != mapped.end()) {
            const std::string lp = P + "layers." + std::to_string(L) + ".";
            const std::string la = lp + "linear_attn.", sa = lp + "self_attn.", mlp = lp + "mlp.";
            if (tail == "attn_qkv.weight") why = a4t(la + "in_proj_qkv", qkv_perm, {}, false);
            else if (tail == "attn_gate.weight") why = a4t(la + "in_proj_z", vp, {}, false);
            else if (tail == "ssm_out.weight") why = a4t(la + "out_proj", {}, out_groups, false);
            else if (tail == "attn_q.weight") why = a4t(sa + "q_proj", {}, {}, false);
            else if (tail == "attn_k.weight") why = a4t(sa + "k_proj", {}, {}, false);
            else if (tail == "attn_v.weight") why = a4t(sa + "v_proj", {}, {}, false);
            else if (tail == "attn_output.weight") why = a4t(sa + "o_proj", {}, {}, false);
            else if (tail == "ffn_gate.weight") why = a4t(mlp + "gate_proj", {}, {}, false);
            else if (tail == "ffn_up.weight") why = a4t(mlp + "up_proj", {}, {}, false);
            else if (tail == "ffn_down.weight") why = a4t(mlp + "down_proj", {}, {}, false);
            else if (tail == "ssm_alpha.weight") why = a4t(la + "in_proj_a", ab, {}, true);
            else why = a4t(la + "in_proj_b", ab, {}, true);
            j.check = (L == 0 && (tail == "attn_qkv.weight" || tail == "attn_gate.weight" ||
                                  tail == "ssm_out.weight" || tail == "ffn_down.weight")) ||
                      (tail == "attn_q.weight" && !checked_q);
            checked_q = checked_q || tail == "attn_q.weight";
        } else if ((rt.type == kTypeF32 || rt.type == 1 || rt.type == kTypeBF16) && rt.dims.size() <= 2 &&
                   rt.bytes < (64ll << 20)) {
            // norms, the conv and the decay terms: the GGUF's own, already in its conventions
            j.kind  = Job::REF;
            e.dims  = rt.dims;
            e.type  = rt.type;
            e.bytes = rt.bytes;
        } else {
            why = rt.name + ": nothing in the MLX build makes it";
        }
        if (!why.empty()) {
            return why;
        }
        out.tensors.push_back(std::move(e));
        jobs.push_back(std::move(j));
    }
    return out.tensors.empty() ? "the GGUF lists no tensors" : "";
}

bool build(const Source & s, const ReadFn & read, const WriteFn & write, const ProgressFn & progress,
           const rco::Ggml * ggml, std::string & err) {
    ggufio::Layout   out;
    std::vector<Job> jobs;
    err = plan(s, out, jobs);
    if (!err.empty()) {
        return false;
    }
    const std::string h = ggufio::header_bytes(out);
    if (!write(-1, h.data(), static_cast<int64_t>(h.size()), err)) {
        return false;
    }
    int64_t total = static_cast<int64_t>(h.size()), done = total;
    for (const auto & t : out.tensors) {
        total += align_up(t.bytes, out.align);
    }

    // Pieces of about 64 MB of MLX rows. A reordered tensor is read whole, being small.
    std::vector<Unit> units;
    for (size_t i = 0; i < jobs.size(); i++) {
        const Job & j = jobs[i];
        if (j.kind == Job::REF) {
            units.push_back(Unit{i, 0, 0, 0, true, true});
            continue;
        }
        const bool whole = j.kind == Job::A4T && (!j.row_perm.empty() || j.n != j.n_src);
        const int64_t rows =
            whole ? j.n : (std::max<int64_t>)(64, (64ll << 20) / (std::max<int64_t>)(1, j.k / 2) / 64 * 64);
        for (int64_t r0 = 0; r0 < j.n; r0 += rows) {
            Unit u;
            u.job   = i;
            u.r0    = r0;
            u.r1    = (std::min)(j.n, r0 + rows);
            u.w0    = whole ? 0 : r0;
            u.first = r0 == 0;
            u.last  = u.r1 == j.n;
            units.push_back(u);
        }
    }

    const auto fetch = [&](const Unit & u, Data & d, std::string & ferr) {
        const Job & j = jobs[u.job];
        if (j.kind == Job::REF) {
            const ggufio::TensorEntry & rt = s.ref.tensors[j.ref];
            d.ref.assign(static_cast<size_t>(rt.bytes), '\0');
            return read(-1 - static_cast<int>(rt.part), s.ref.file_offset(rt), rt.bytes, &d.ref[0], ferr);
        }
        const bool    whole = u.w0 == 0 && (!j.row_perm.empty() || j.n != j.n_src);
        const int64_t a = whole ? 0 : u.r0, b = whole ? j.n_src : (std::min)(u.r1, j.n_src);
        const auto    span = [&](const std::string & name, int64_t row_bytes, std::string & into, std::string & e2) {
            const StTensor & t = s.tensors.at(name);
            into.assign(static_cast<size_t>((b - a) * row_bytes), '\0');
            return read(t.shard, t.from + a * row_bytes, (b - a) * row_bytes, &into[0], e2);
        };
        std::string e1, e2, e3;
        auto        fs = std::async(std::launch::async, [&] { return span(j.prefix + ".scales", j.k / 64 * 2, d.sc, e2); });
        auto        fb = std::async(std::launch::async, [&] { return span(j.prefix + ".biases", j.k / 64 * 2, d.bi, e3); });
        const bool  ok = span(j.prefix + ".weight", j.k / 2, d.w, e1);
        const bool  ok2 = fs.get(), ok3 = fb.get();
        ferr = !e1.empty() ? e1 : !e2.empty() ? e2 : e3;
        return ok && ok2 && ok3;
    };

    // The build's rows against the GGUF's: a layout slip or another model shows as rows pointing elsewhere.
    const auto compare = [&](const Job & j, const Unit & u, const Data & d) -> std::string {
        const ggufio::TensorEntry & rt   = s.ref.tensors[j.ref];
        const int64_t               kg   = j.k / 64, k8 = j.k / 8;
        const int64_t               nrow = (std::min<int64_t>)(16, j.n_src);
        const int64_t first = u.w0 == 0 && (!j.row_perm.empty() || j.n != j.n_src) ? (j.n_src / 2) / 16 * 16 : u.r0;
        const size_t  row_bytes = ggml->row_size(static_cast<int>(rt.type), j.k);
        std::string   raw(row_bytes * static_cast<size_t>(nrow), '\0'), rerr;
        if (!read(-1 - static_cast<int>(rt.part), s.ref.file_offset(rt) + first * static_cast<int64_t>(row_bytes),
                  static_cast<int64_t>(raw.size()), &raw[0], rerr)) {
            return rerr;
        }
        std::vector<float> ref(static_cast<size_t>(nrow * j.k));
        if (rt.type == kTypeF32) {
            std::memcpy(ref.data(), raw.data(), ref.size() * 4);
        } else {
            ggml->dequantize(static_cast<int>(rt.type), raw.data(), ref.data(), nrow * j.k);
        }
        const auto * w  = reinterpret_cast<const uint32_t *>(d.w.data());
        const auto * sc = reinterpret_cast<const uint16_t *>(d.sc.data());
        const auto * bi = reinterpret_cast<const uint16_t *>(d.bi.data());
        double       worst = 1.0;
        for (int64_t i = 0; i < nrow; i++) {
            const int64_t r   = first + i;
            const int64_t src = (j.row_perm.empty() ? r : j.row_perm[static_cast<size_t>(r)]) - u.w0;
            double        xy = 0, xx = 0, yy = 0;
            for (int64_t c = 0; c < j.k; c++) {
                const int64_t g   = c / 64;
                const int64_t gs  = j.group_perm.empty() ? g : j.group_perm[static_cast<size_t>(g)];
                const int64_t col = gs * 64 + c % 64;
                const float   q   = static_cast<float>((w[src * k8 + col / 8] >> (4 * (col % 8))) & 0xF);
                const double  x   = q * bf16_f32(sc[src * kg + gs]) + bf16_f32(bi[src * kg + gs]);
                const double  y   = ref[static_cast<size_t>(i * j.k + c)];
                xy += x * y;
                xx += x * x;
                yy += y * y;
            }
            const double cs = xx > 0 && yy > 0 ? xy / std::sqrt(xx * yy) : 0.0;
            worst           = (std::min)(worst, cs);
        }
        if (!(worst > 0.9)) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.3f", worst);
            return rt.name + ": the MLX build's rows and the GGUF's disagree (cosine " + buf +
                   "), so they are not the same model";
        }
        return "";
    };

    const int                      depth = 3;
    std::vector<Data>              slot(depth);
    std::vector<std::string>       slot_err(depth);
    std::vector<std::future<bool>> pending(depth);
    const auto start = [&](size_t i) {
        const size_t k = i % depth;
        slot[k]        = Data{};
        pending[k]     = std::async(std::launch::async, [&, i, k] { return fetch(units[i], slot[k], slot_err[k]); });
    };
    for (size_t i = 0; i < units.size() && i < static_cast<size_t>(depth); i++) {
        start(i);
    }
    std::vector<uint16_t> S, B;
    std::vector<uint32_t> words;
    std::vector<uint16_t> rows16;
    for (size_t i = 0; i < units.size(); i++) {
        const size_t k = i % depth;
        if (!pending[k].get()) {
            err = slot_err[k].empty() ? "a read failed" : slot_err[k];
            return false;
        }
        Data       d = std::move(slot[k]);
        const Unit u = units[i];
        if (i + depth < units.size()) {
            start(i + depth);
        }
        const Job &                 j  = jobs[u.job];
        const ggufio::TensorEntry & ot = out.tensors[u.job];
        if (j.check && u.first && ggml != nullptr && ggml->ok()) {
            if (err = compare(j, u, d); !err.empty()) {
                return false;
            }
        }
        if (j.kind == Job::REF) {
            if (!write(static_cast<int>(u.job), d.ref.data(), static_cast<int64_t>(d.ref.size()), err)) {
                return false;
            }
        } else if (j.kind == Job::EMBED) {
            const int64_t n = u.r1 - u.r0, kg = j.k / 64, k8 = j.k / 8;
            const auto *  w  = reinterpret_cast<const uint32_t *>(d.w.data());
            const auto *  sc = reinterpret_cast<const uint16_t *>(d.sc.data());
            const auto *  bi = reinterpret_cast<const uint16_t *>(d.bi.data());
            rows16.assign(static_cast<size_t>(n * j.k), 0);
            parallel_rows(n, [&](int64_t a, int64_t b) {
                for (int64_t r = a; r < b; r++) {
                    for (int64_t c = 0; c < j.k; c++) {
                        const float q = static_cast<float>((w[r * k8 + c / 8] >> (4 * (c % 8))) & 0xF);
                        const float p = q * bf16_f32(sc[r * kg + c / 64]);
                        rows16[static_cast<size_t>(r * j.k + c)] = bf16_rne(p + bf16_f32(bi[r * kg + c / 64]));
                    }
                }
            });
            if (!write(static_cast<int>(u.job), reinterpret_cast<const char *>(rows16.data()), n * j.k * 2, err)) {
                return false;
            }
        } else {
            const int64_t kg = j.k / 64;
            if (u.first) {
                S.assign(static_cast<size_t>(kg * j.n), 0);
                B.assign(static_cast<size_t>(kg * j.n), 0);
            }
            words.assign(static_cast<size_t>((u.r1 - u.r0) / 64 * kg * 512), 0);
            pack_words(reinterpret_cast<const uint32_t *>(d.w.data()), u.w0, j.k, u.r0, u.r1, j.n_src, j.row_perm,
                       j.group_perm, words.data());
            const auto * sc = reinterpret_cast<const uint16_t *>(d.sc.data());
            const auto * bi = reinterpret_cast<const uint16_t *>(d.bi.data());
            for (int64_t r = u.r0; r < (std::min)(u.r1, j.n_src); r++) {
                const int64_t src = (j.row_perm.empty() ? r : j.row_perm[static_cast<size_t>(r)]) - u.w0;
                for (int64_t g = 0; g < kg; g++) {
                    const int64_t gs                         = j.group_perm.empty() ? g : j.group_perm[static_cast<size_t>(g)];
                    S[static_cast<size_t>(g * j.n + r)] = sc[src * kg + gs];
                    B[static_cast<size_t>(g * j.n + r)] = bi[src * kg + gs];
                }
            }
            if (!write(static_cast<int>(u.job), reinterpret_cast<const char *>(words.data()),
                       static_cast<int64_t>(words.size() * 4), err)) {
                return false;
            }
            if (u.last && (!write(static_cast<int>(u.job), reinterpret_cast<const char *>(S.data()),
                                  static_cast<int64_t>(S.size() * 2), err) ||
                           !write(static_cast<int>(u.job), reinterpret_cast<const char *>(B.data()),
                                  static_cast<int64_t>(B.size() * 2), err))) {
                return false;
            }
        }
        if (u.last) {
            const int64_t pad = align_up(ot.bytes, out.align) - ot.bytes;
            if (pad > 0) {
                const std::string zeros(static_cast<size_t>(pad), '\0');
                if (!write(static_cast<int>(u.job), zeros.data(), pad, err)) {
                    return false;
                }
            }
            done += align_up(ot.bytes, out.align);
            if (progress) {
                progress(done, total);
            }
        }
    }
    return true;
}

} // namespace mlx4
} // namespace llmash
