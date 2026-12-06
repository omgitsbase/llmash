// Whitebox test for mlx4.cpp: the tile packing against the layout written out longhand, the head reorders, a small
// made-up Qwen 3.5 through the whole build, and, when LLMASH_MLX4_E2E_MLX / _REF / _CMP name an MLX build, a GGUF of
// the same model and an A4T GGUF made from that MLX build, every tensor of a real build checked against the latter.
#include "mlx4.cpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <set>

using namespace llmash;
using namespace llmash::mlx4;
using nlohmann::json;

namespace {

int failures = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        failures++;
        std::printf("FAIL %s\n", what);
    }
}

// The reference packing, written out longhand: nibble p of word [t][g][j][lane][v] is column 32 v + 2 (lane % 4) + OFFS[p]
std::vector<uint32_t> pack_longhand(const std::vector<uint8_t> & q, int64_t n_src, int64_t k, int64_t n,
                                    const std::vector<int64_t> & rp, const std::vector<int64_t> & gp) {
    static const int OFFS[8] = {0, 8, 16, 24, 1, 9, 17, 25};
    const int64_t    kg      = k / 64;
    std::vector<uint32_t> out(static_cast<size_t>(n / 64 * kg * 512), 0);
    for (int64_t t = 0; t < n / 64; t++) {
        for (int64_t g = 0; g < kg; g++) {
            for (int64_t j = 0; j < 8; j++) {
                for (int64_t lane = 0; lane < 32; lane++) {
                    for (int64_t v = 0; v < 2; v++) {
                        const int64_t r = t * 64 + j * 8 + lane / 4;
                        uint32_t      w = 0;
                        if (r < n_src) {
                            const int64_t src = rp.empty() ? r : rp[static_cast<size_t>(r)];
                            const int64_t gs  = gp.empty() ? g : gp[static_cast<size_t>(g)];
                            for (int p = 0; p < 8; p++) {
                                const int64_t col = gs * 64 + 32 * v + 2 * (lane % 4) + OFFS[p];
                                w |= static_cast<uint32_t>(q[static_cast<size_t>(src * k + col)]) << (4 * p);
                            }
                        }
                        out[static_cast<size_t>((((t * kg + g) * 8 + j) * 32 + lane) * 2 + v)] = w;
                    }
                }
            }
        }
    }
    return out;
}

// MLX's packing: element c of a row in bits 4 (c % 8) of word c / 8
std::vector<uint32_t> mlx_words(const std::vector<uint8_t> & q, int64_t n, int64_t k) {
    std::vector<uint32_t> w(static_cast<size_t>(n * k / 8), 0);
    for (int64_t r = 0; r < n; r++) {
        for (int64_t c = 0; c < k; c++) {
            w[static_cast<size_t>(r * k / 8 + c / 8)] |= static_cast<uint32_t>(q[static_cast<size_t>(r * k + c)]) << (4 * (c % 8));
        }
    }
    return w;
}

void test_pieces() {
    check(v_perm(2, 2, 4) == std::vector<int64_t>({0, 1, 4, 5, 2, 3, 6, 7}), "v_perm tiles the grouped value heads");
    check(bf16_rne(1.0f) == 0x3F80, "bf16 of 1");
    float half_even, half_odd;
    uint32_t a = 0x3F808000u, b = 0x3F818000u;
    std::memcpy(&half_even, &a, 4);
    std::memcpy(&half_odd, &b, 4);
    check(bf16_rne(half_even) == 0x3F80 && bf16_rne(half_odd) == 0x3F82, "bf16 rounds a tie to even");
    check(all_ampere("8.6\n12.0\n") && !all_ampere("7.5\n12.0\n") && !all_ampere(""), "Ampere on, every card");

    std::mt19937        rng(7);
    const int64_t       n_src = 100, k = 192, n = 128;
    std::vector<uint8_t> q(static_cast<size_t>(n_src * k));
    for (auto & x : q) {
        x = static_cast<uint8_t>(rng() & 15);
    }
    const std::vector<uint32_t> w = mlx_words(q, n_src, k);
    std::vector<int64_t> rp(static_cast<size_t>(n_src)), gp = {2, 0, 1};
    for (int64_t i = 0; i < n_src; i++) {
        rp[static_cast<size_t>(i)] = (i * 37) % n_src;
    }
    std::vector<uint32_t> got(static_cast<size_t>(n / 64 * (k / 64) * 512));
    pack_words(w.data(), 0, k, 0, n, n_src, rp, gp, got.data());
    check(got == pack_longhand(q, n_src, k, n, rp, gp), "tiles match the longhand layout, rows and groups reordered, padded");
    // the second tile row on its own, from rows fetched from 64 on
    const std::vector<int64_t> none;
    std::vector<uint32_t>      all(static_cast<size_t>(n / 64 * (k / 64) * 512)), part(all.size() / 2);
    pack_words(w.data(), 0, k, 0, n, n_src, none, none, all.data());
    pack_words(w.data() + 64 * k / 8, 64, k, 64, 128, n_src, none, none, part.data());
    check(std::equal(part.begin(), part.end(), all.begin() + static_cast<std::ptrdiff_t>(part.size())),
          "a later piece packs as the same rows of the whole");

    json c = json::parse(R"({"architectures":["Qwen3_5ForConditionalGeneration"],
        "quantization":{"group_size":64,"bits":4,"mode":"affine"},
        "text_config":{"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,
                       "linear_value_head_dim":128,"num_hidden_layers":64}})");
    check(check_config(c).empty(), "a uniform 4-bit Qwen 3.5 config repacks");
    json mixed = c;
    mixed["quantization"]["language_model.model.embed_tokens"] = json{{"bits", 8}, {"group_size", 64}};
    check(!check_config(mixed).empty(), "a build with layers at other widths does not");
    json eight = c;
    eight["quantization"]["bits"] = 8;
    check(!check_config(eight).empty(), "an 8-bit build does not");
    json moe = c;
    moe["architectures"] = json::array({"Qwen3_5MoeForConditionalGeneration"});
    check(!check_config(moe).empty(), "a mixture of experts does not");

    std::string hdr = R"({"__metadata__":{"format":"mlx"},"a.weight":{"dtype":"U32","shape":[4,2],"data_offsets":[0,32]}})";
    std::string head(8, '\0');
    const uint64_t hn = hdr.size();
    std::memcpy(&head[0], &hn, 8);
    head += hdr;
    StMap       st;
    std::string err;
    check(st_parse(head, 1, st, err) && st.count("a.weight") && st["a.weight"].from == 8 + static_cast<int64_t>(hn) &&
              st["a.weight"].bytes == 32 && st["a.weight"].shard == 1,
          "safetensors offsets count from the file's start");
}

// A made-up Qwen 3.5: one linear-attention layer, one full-attention layer, an MTP layer the GGUF has and the MLX
// build lacks. Every MLX tensor is random; the build is read back and checked.
struct Fake {
    Source                                    s;
    std::map<std::string, std::vector<uint8_t>> nib;     // MLX tensors' nibbles, by prefix
    std::vector<std::string>                  blobs;     // shard 0's bytes, and the GGUF's
};

void add_kv_str(ggufio::Layout & l, const std::string & key, const std::string & v) { l.kv.push_back({key, kv_string(key, v)}); }
void add_kv_u32(ggufio::Layout & l, const std::string & key, uint32_t v) { l.kv.push_back({key, kv_int(key, 4, v)}); }

void test_build() {
    const int64_t H = 128, NK = 2, NV = 4, HK = 32, HV = 64, V = 128, FF = 256, QN = 256, KN = 128;
    Fake          f;
    f.s.config = json{{"architectures", {"Qwen3_5ForConditionalGeneration"}},
                      {"quantization", {{"group_size", 64}, {"bits", 4}, {"mode", "affine"}}},
                      {"text_config",
                       {{"linear_num_key_heads", NK}, {"linear_num_value_heads", NV}, {"linear_key_head_dim", HK},
                        {"linear_value_head_dim", HV}, {"num_hidden_layers", 2}}}};
    f.s.name = "Fake MLX4";
    std::mt19937 rng(11);
    std::string  shard;
    const std::string P = "language_model.model.";
    const auto add_q = [&](const std::string & prefix, int64_t n, int64_t k) {
        std::vector<uint8_t> q(static_cast<size_t>(n * k));
        for (auto & x : q) {
            x = static_cast<uint8_t>(rng() & 15);
        }
        const std::vector<uint32_t> w = mlx_words(q, n, k);
        std::vector<uint16_t>       sc(static_cast<size_t>(n * k / 64)), bi(sc.size());
        for (size_t i = 0; i < sc.size(); i++) {
            sc[i] = bf16_rne(0.01f + static_cast<float>(rng() % 100) / 1000.0f);
            bi[i] = bf16_rne(-0.05f + static_cast<float>(rng() % 100) / 1000.0f);
        }
        const auto put = [&](const std::string & name, const std::string & dtype, std::vector<int64_t> shape, const void * p, size_t bytes) {
            StTensor t;
            t.dtype = dtype;
            t.shape = std::move(shape);
            t.shard = 0;
            t.from  = static_cast<int64_t>(shard.size());
            t.bytes = static_cast<int64_t>(bytes);
            shard.append(static_cast<const char *>(p), bytes);
            f.s.tensors[name] = t;
        };
        put(prefix + ".weight", "U32", {n, k / 8}, w.data(), w.size() * 4);
        put(prefix + ".scales", "BF16", {n, k / 64}, sc.data(), sc.size() * 2);
        put(prefix + ".biases", "BF16", {n, k / 64}, bi.data(), bi.size() * 2);
        f.nib[prefix] = q;
    };
    add_q(P + "embed_tokens", V, H);
    add_q("language_model.lm_head", V, H);
    const std::string la = P + "layers.0.linear_attn.", sa = P + "layers.1.self_attn.";
    add_q(la + "in_proj_qkv", 2 * NK * HK + NV * HV, H);
    add_q(la + "in_proj_z", NV * HV, H);
    add_q(la + "in_proj_a", NV, H);
    add_q(la + "in_proj_b", NV, H);
    add_q(la + "out_proj", H, NV * HV);
    add_q(sa + "q_proj", QN, H);
    add_q(sa + "k_proj", KN, H);
    add_q(sa + "v_proj", KN, H);
    add_q(sa + "o_proj", H, QN);
    for (int L = 0; L < 2; L++) {
        const std::string mlp = P + "layers." + std::to_string(L) + ".mlp.";
        add_q(mlp + "gate_proj", FF, H);
        add_q(mlp + "up_proj", FF, H);
        add_q(mlp + "down_proj", H, FF);
    }

    // the GGUF: metadata, F32 small tensors with data, Q8_0 placeholders for the projections
    ggufio::Layout & r = f.s.ref;
    r.version          = 3;
    add_kv_str(r, "general.architecture", "qwen35");
    add_kv_str(r, "general.name", "Fake Q8_0");
    add_kv_u32(r, "general.file_type", 7);
    add_kv_u32(r, "qwen35.block_count", 3);
    add_kv_u32(r, "qwen35.nextn_predict_layers", 1);
    std::string ref_data;
    const auto  add_t = [&](const std::string & name, std::vector<int64_t> dims, uint32_t type) {
        ggufio::TensorEntry t;
        t.name   = name;
        t.dims   = std::move(dims);
        t.type   = type;
        t.offset = static_cast<int64_t>(ref_data.size());
        int64_t ne = 1;
        for (const int64_t d : t.dims) {
            ne *= d;
        }
        t.bytes = type == 0 ? ne * 4 : ne / 32 * 34;
        for (int64_t i = 0; i < t.bytes; i++) {
            ref_data.push_back(static_cast<char>(rng() & 0xFF));
        }
        ref_data.append(static_cast<size_t>(align_up(static_cast<int64_t>(ref_data.size()), 32)) - ref_data.size(), '\0');
        r.tensors.push_back(t);
    };
    add_t("token_embd.weight", {H, V}, 8);
    add_t("output.weight", {H, V}, 8);
    add_t("output_norm.weight", {H}, 0);
    add_t("blk.0.attn_norm.weight", {H}, 0);
    add_t("blk.0.attn_qkv.weight", {H, 2 * NK * HK + NV * HV}, 8);
    add_t("blk.0.attn_gate.weight", {H, NV * HV}, 8);
    add_t("blk.0.ssm_alpha.weight", {H, NV}, 8);
    add_t("blk.0.ssm_beta.weight", {H, NV}, 8);
    add_t("blk.0.ssm_a", {NV}, 0);
    add_t("blk.0.ssm_conv1d.weight", {4, 2 * NK * HK + NV * HV}, 0);
    add_t("blk.0.ssm_out.weight", {NV * HV, H}, 8);
    add_t("blk.0.ffn_gate.weight", {H, FF}, 8);
    add_t("blk.0.ffn_up.weight", {H, FF}, 8);
    add_t("blk.0.ffn_down.weight", {FF, H}, 8);
    add_t("blk.1.attn_q.weight", {H, QN}, 8);
    add_t("blk.1.attn_k.weight", {H, KN}, 8);
    add_t("blk.1.attn_v.weight", {H, KN}, 8);
    add_t("blk.1.attn_output.weight", {QN, H}, 8);
    add_t("blk.1.attn_q_norm.weight", {64}, 0);
    add_t("blk.1.ffn_gate.weight", {H, FF}, 8);
    add_t("blk.1.ffn_up.weight", {H, FF}, 8);
    add_t("blk.1.ffn_down.weight", {FF, H}, 8);
    add_t("blk.2.attn_q.weight", {H, QN}, 8);
    add_t("blk.2.nextn.eh_proj.weight", {2 * H, H}, 8);
    r.data_start = {0};

    const ReadFn read = [&](int src, int64_t from, int64_t bytes, char * out, std::string & e) {
        const std::string & blob = src >= 0 ? shard : ref_data;
        if (from < 0 || from + bytes > static_cast<int64_t>(blob.size())) {
            e = "read past the end";
            return false;
        }
        std::memcpy(out, blob.data() + from, static_cast<size_t>(bytes));
        return true;
    };
    std::string built;
    const WriteFn write = [&](int, const char * p, int64_t n, std::string &) {
        built.append(p, static_cast<size_t>(n));
        return true;
    };
    std::string err;
    check(build(f.s, read, write, nullptr, nullptr, err), ("the made-up model builds: " + err).c_str());

    const ggufio::Layout back = ggufio::layout_from(built);
    check(back.error.empty(), "the build's header reads back");
    std::map<std::string, const ggufio::TensorEntry *> by;
    for (const auto & t : back.tensors) {
        by[t.name] = &t;
    }
    check(by.count("blk.2.attn_q.weight") == 0 && by.count("blk.2.nextn.eh_proj.weight") == 0, "the MTP layer is left out");
    check(back.tensors.size() == r.tensors.size() - 2, "every other tensor is there");
    check(kv_value_string(back, "general.name") == "Fake MLX4", "it is named for the build");
    bool file_type = false;
    uint32_t blocks = 0, nextn = 9;
    for (const auto & e : back.kv) {
        file_type = file_type || e.key == "general.file_type";
        if (e.key == "qwen35.block_count") std::memcpy(&blocks, e.raw.data() + 12 + e.key.size(), 4);
        if (e.key == "qwen35.nextn_predict_layers") std::memcpy(&nextn, e.raw.data() + 12 + e.key.size(), 4);
    }
    check(!file_type && blocks == 2 && nextn == 0, "file type dropped, 2 blocks, no MTP layer");
    check(by["token_embd.weight"]->type == kTypeBF16 && by["output.weight"]->type == kTypeA4T, "embedding bf16, head A4T");
    check(by["blk.0.ssm_alpha.weight"]->dims == std::vector<int64_t>({H, 128}), "a and b padded to 128 rows");
    int64_t total = static_cast<int64_t>(ggufio::header_bytes(back).size());
    for (const auto & t : back.tensors) {
        total += align_up(t.bytes, 32);
    }
    check(static_cast<int64_t>(built.size()) == total, "every tensor's bytes are where the header says");

    // tensor data against the longhand layout, with the head reorders
    const auto data_of = [&](const std::string & name) {
        const ggufio::TensorEntry * t = by[name];
        return built.substr(static_cast<size_t>(back.file_offset(*t)), static_cast<size_t>(t->bytes));
    };
    const std::vector<int64_t> vp = v_perm(HV, NK, NV), ab = v_perm(1, NK, NV);
    std::vector<int64_t>       qkv(static_cast<size_t>(2 * NK * HK));
    for (int64_t i = 0; i < 2 * NK * HK; i++) qkv[static_cast<size_t>(i)] = i;
    for (const int64_t x : vp) qkv.push_back(2 * NK * HK + x);
    const auto words_of = [&](const std::string & name, const std::string & prefix, int64_t n_src, int64_t k, int64_t n,
                              const std::vector<int64_t> & rp, const std::vector<int64_t> & gp) {
        const std::vector<uint32_t> want = pack_longhand(f.nib[prefix], n_src, k, n, rp, gp);
        const std::string           got  = data_of(name);
        return got.size() == static_cast<size_t>(n * k / 64 * 36) && std::memcmp(got.data(), want.data(), want.size() * 4) == 0;
    };
    check(words_of("blk.0.attn_qkv.weight", la + "in_proj_qkv", 2 * NK * HK + NV * HV, H, 2 * NK * HK + NV * HV, qkv, {}),
          "qkv: value rows tiled");
    check(words_of("blk.0.attn_gate.weight", la + "in_proj_z", NV * HV, H, NV * HV, vp, {}), "gate: value rows tiled");
    check(words_of("blk.0.ssm_alpha.weight", la + "in_proj_a", NV, H, 128, ab, {}), "alpha: heads tiled, padded");
    check(words_of("blk.0.ssm_out.weight", la + "out_proj", H, NV * HV, H, {}, ab), "out: input groups tiled");
    check(words_of("blk.1.ffn_down.weight", P + "layers.1.mlp.down_proj", H, FF, H, {}, {}), "a plain projection");
    check(words_of("output.weight", "language_model.lm_head", V, H, V, {}, {}), "the head");
    {
        // scales after the words, transposed and reordered
        const std::string got = data_of("blk.0.ssm_out.weight");
        const StTensor &  sc  = f.s.tensors[la + "out_proj.scales"];
        const auto *      src = reinterpret_cast<const uint16_t *>(shard.data() + sc.from);
        const auto *      dst = reinterpret_cast<const uint16_t *>(got.data() + H * (NV * HV) / 2);
        bool              ok  = true;
        for (int64_t g = 0; g < NV * HV / 64; g++) {
            for (int64_t rr = 0; rr < H; rr++) {
                ok = ok && dst[g * H + rr] == src[rr * (NV * HV / 64) + ab[static_cast<size_t>(g)]];
            }
        }
        check(ok, "scales transposed, groups reordered");
    }
    {
        const ggufio::TensorEntry & rt = r.tensors[9];  // blk.0.ssm_conv1d.weight
        check(data_of("blk.0.ssm_conv1d.weight") == ref_data.substr(static_cast<size_t>(rt.offset), static_cast<size_t>(rt.bytes)),
              "small tensors are the GGUF's own");
    }
    {
        const std::string got = data_of("token_embd.weight");
        const StTensor &  sc  = f.s.tensors[P + "embed_tokens.scales"];
        const StTensor &  bi  = f.s.tensors[P + "embed_tokens.biases"];
        const auto *      s16 = reinterpret_cast<const uint16_t *>(shard.data() + sc.from);
        const auto *      b16 = reinterpret_cast<const uint16_t *>(shard.data() + bi.from);
        const auto *      e16 = reinterpret_cast<const uint16_t *>(got.data());
        const int64_t     rr = 77, cc = 99;
        const float       q  = static_cast<float>(f.nib[P + "embed_tokens"][static_cast<size_t>(rr * H + cc)]);
        const float       p  = q * bf16_f32(s16[rr * (H / 64) + cc / 64]);
        check(e16[rr * H + cc] == bf16_rne(p + bf16_f32(b16[rr * (H / 64) + cc / 64])), "embedding rows expanded to bf16");
    }
}

// The real thing, against an A4T GGUF made from the same MLX build by an independent reference packer.
void test_e2e() {
    const char * mlx = std::getenv("LLMASH_MLX4_E2E_MLX");
    const char * ref = std::getenv("LLMASH_MLX4_E2E_REF");
    const char * cmp = std::getenv("LLMASH_MLX4_E2E_CMP");
    if (mlx == nullptr || ref == nullptr || cmp == nullptr) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    Source     s;
    s.name = "e2e MLX4";
    {
        std::ifstream c(std::string(mlx) + "/config.json");
        s.config = json::parse(c, nullptr, false);
    }
    std::vector<std::string> shards;
    {
        std::ifstream idx(std::string(mlx) + "/model.safetensors.index.json");
        const json    j = json::parse(idx, nullptr, false);
        std::set<std::string> names;
        for (const auto & e : j["weight_map"].items()) names.insert(e.value().get<std::string>());
        shards.assign(names.begin(), names.end());
    }
    std::string err;
    for (size_t i = 0; i < shards.size(); i++) {
        std::ifstream in(std::string(mlx) + "/" + shards[i], std::ios::binary);
        std::string   head(8, '\0');
        in.read(&head[0], 8);
        const int64_t n = st_header_bytes(head);
        head.resize(static_cast<size_t>(8 + n));
        in.read(&head[8], n);
        check(st_parse(head, static_cast<int>(i), s.tensors, err), "e2e: shard headers parse");
    }
    s.ref = ggufio::read_layout(ref);
    check(s.ref.error.empty(), "e2e: the GGUF's header reads");
    const ggufio::Layout c = ggufio::read_layout(cmp);
    std::map<std::string, const ggufio::TensorEntry *> cby;
    for (const auto & t : c.tensors) cby[t.name] = &t;
    ggufio::Layout   out;
    std::vector<Job> jobs;
    err = plan(s, out, jobs);
    check(err.empty(), ("e2e: plan: " + err).c_str());
    if (!err.empty()) return;

    const ReadFn read = [&](int src, int64_t from, int64_t bytes, char * into, std::string & e) {
        const std::string path = src >= 0 ? std::string(mlx) + "/" + shards[static_cast<size_t>(src)] : std::string(ref);
        std::ifstream     in(path, std::ios::binary);
        in.seekg(from);
        in.read(into, bytes);
        if (in.gcount() != bytes) {
            e = "short read of " + path;
            return false;
        }
        return true;
    };
    std::ifstream          cin(cmp, std::ios::binary);
    std::vector<int64_t>   seen(out.tensors.size(), 0);
    int                    exact = 0, close = 0, differ = 0, missing = 0;
    std::vector<int>       state(out.tensors.size(), 0);  // 0 exact so far, 1 close, 2 differs
    std::string            buf;
    const WriteFn write = [&](int ti, const char * p, int64_t n, std::string &) {
        if (ti < 0) return true;
        const ggufio::TensorEntry & t  = out.tensors[static_cast<size_t>(ti)];
        const auto                  it = cby.find(t.name);
        int64_t &                   at = seen[static_cast<size_t>(ti)];
        const int64_t               use = (std::min)(n, (std::max<int64_t>)(0, t.bytes - at));
        if (it == cby.end() || it->second->bytes != t.bytes || it->second->type != t.type) {
            state[static_cast<size_t>(ti)] = 3;
        } else if (use > 0) {
            buf.resize(static_cast<size_t>(use));
            cin.seekg(c.file_offset(*it->second) + at);
            cin.read(&buf[0], use);
            if (std::memcmp(buf.data(), p, static_cast<size_t>(use)) != 0) {
                if (t.type == kTypeF32) {
                    const auto * x = reinterpret_cast<const float *>(p);
                    const auto * y = reinterpret_cast<const float *>(buf.data());
                    bool         near = true;
                    for (int64_t i = 0; i < use / 4; i++) {
                        // the GGUF keeps norms at f32, MLX rounded them to bf16
                        near = near && std::fabs(x[i] - y[i]) <= std::fabs(y[i]) / 128.0f + 1e-6f;
                    }
                    state[static_cast<size_t>(ti)] = (std::max)(state[static_cast<size_t>(ti)], near ? 1 : 2);
                } else {
                    state[static_cast<size_t>(ti)] = 2;
                }
            }
        }
        at += n;
        return true;
    };
    rco::Ggml   ggml;
    Config      cfg;
    const char * bin = std::getenv("LLMASH_MLX4_E2E_BIN");
    bool         have_ggml = false;
    if (bin != nullptr) {
        cfg.llama_bin = bin;
        have_ggml     = ggml.load(cfg, err);
        check(have_ggml, ("e2e: ggml loads: " + err).c_str());
        check(ggml.has_type(static_cast<int>(kTypeA4T), "a4t"), "e2e: this runtime has A4T");
    }
    int64_t last_pct = -1;
    const ProgressFn progress = [&](int64_t done, int64_t total) {
        const int64_t pct = done * 10 / total;
        if (pct != last_pct) {
            last_pct = pct;
            std::printf("  e2e %lld%%\n", static_cast<long long>(pct * 10));
            std::fflush(stdout);
        }
    };
    const bool ok = build(s, read, write, progress, have_ggml ? &ggml : nullptr, err);
    check(ok, ("e2e: build: " + err).c_str());
    for (size_t i = 0; i < out.tensors.size(); i++) {
        if (state[i] == 0) exact++;
        else if (state[i] == 1) close++;
        else if (state[i] == 2) differ++;
        else missing++;
        if (state[i] >= 2) std::printf("  e2e %s: %s\n", out.tensors[i].name.c_str(), state[i] == 2 ? "differs" : "not in the A4T GGUF as built");
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  e2e: %d exact, %d within bf16 rounding, %d differ, %d missing, %.0f s\n", exact, close, differ, missing, sec);
    check(differ == 0 && missing == 0, "e2e: every tensor matches the A4T GGUF");
}

} // namespace

int main() {
    test_pieces();
    test_build();
    test_e2e();
    if (failures == 0) {
        std::printf("mlx4_test: all passed\n");
    }
    return failures == 0 ? 0 : 1;
}
