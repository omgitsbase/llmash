#include "config.h"
#include "platform.h"
#include "gguf.h"
#include "registry.h"
#include "cli_console.h"
#include "ablate_view.h"
#include "manager.h"
#include "launch.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
using namespace llmash;

namespace {

int failures = 0;

void check(bool ok, const char * what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) {
        failures++;
    }
}

void eq(const std::string & got, const std::string & want, const char * what) {
    check(got == want, what);
    if (got != want) {
        std::printf("      got  [%s]\n      want [%s]\n", got.c_str(), want.c_str());
    }
}

// A GGUF header with one metadata key and one tensor, enough to be read.
void write_gguf(const fs::path & p, const std::string & arch, const char * tensor) {
    std::ofstream out(p, std::ios::binary);
    const auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char *>(&v), 4); };
    const auto u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char *>(&v), 8); };
    const auto str = [&](const std::string & s) { u64(s.size()); out.write(s.data(), s.size()); };

    out.write("GGUF", 4);
    u32(3);
    u64(1);                       // tensors
    u64(1);                       // kv pairs
    str("general.architecture");
    u32(8);                       // string
    str(arch);

    str(tensor);
    u32(1);                       // dims
    u64(16);
    u32(0);                       // type
    u64(0);                       // offset
}

} // namespace

void test_plan_slots() {
    // Qwen3.8 27B MLX4 on a 98 GB card: 1.23 GB of state a slot (16 rollback rows), 34.8 KB of q8_0 cache a token
    const double tok = 34.8e3 / (1ull << 30), slot = 1.23, fixed = 17.85 * 1.05 + 2.0;
    const int    ctx = 262144;
    SlotPlan     p   = plan_slots(80.0, fixed, slot, tok, ctx, 8, 2, false);
    check(p.slots == 8 && p.pool == 2 * ctx, "a big card: eight slots sharing two contexts");
    p = plan_slots(80.0, fixed, slot, tok, ctx, 8, 8, false);
    check(p.slots == 8 && p.pool > ctx && p.pool < 8 * ctx && p.pool % 256 == 0, "a larger pool stops at what fits");
    p = plan_slots(fixed + slot * 3 + tok * ctx + 0.1, fixed, slot, tok, ctx, 8, 2, false);
    check(p.slots == 3 && p.pool >= ctx && p.pool < ctx + 4096, "a tighter card: the slots that fit beside one whole conversation");
    p = plan_slots(fixed + tok * ctx, fixed, slot, tok, ctx, 8, 2, false);
    check(p.slots == 1 && p.pool == ctx, "no room for a second slot: one");
    p = plan_slots(fixed + 1.0, fixed, slot, tok, ctx, 4, 2, true);
    check(p.slots == 4 && p.pool == ctx, "a configured count is kept, the pool never under one context");
    p = plan_slots(200.0, fixed, slot, tok, ctx, 4, 2, true);
    check(p.slots == 4 && p.pool == 4 * ctx, "a configured count gets a whole context each when it fits");
    p = plan_slots(80.0, fixed, slot, 0.0, ctx, 8, 2, false);
    check(p.slots == 2 && p.pool == ctx, "an unsized cache keeps two slots in one context");
}

int main() {
    test_plan_slots();
    const fs::path dir = fs::temp_directory_path() / "llmash_cpp_test";
    fs::remove_all(dir);
    fs::create_directories(dir / "nested");

    write_gguf(dir / "Qwen3-8B-Q8_0.gguf", "qwen3", "blk.0.attn_norm.weight");
    write_gguf(dir / "nested" / "Nail-A3B.gguf", "qwen35moe", "blk.0.nextn.eh_proj.weight");
    write_gguf(dir / "Qwen3-8B-Q8_0.mtp.gguf", "qwen3", "blk.0.nextn.weight");
    { std::ofstream(dir / "notes.txt") << "not a model"; }

    // the drafter offer: asked once per model, or never with ask_drafter off
    {
        nlohmann::json local;
        check(drafter_offer_due(local, "gemma4:e4b"), "a model never asked about is asked");
        drafter_offer_answered(local, "gemma4:e4b", 1);
        check(!drafter_offer_due(local, "gemma4:e4b"), "a no is not asked again");
        check(drafter_offer_due(local, "qwen3:8b"), "while another model still is");
        drafter_offer_answered(local, "qwen3:8b", 0);
        check(!drafter_offer_due(local, "qwen3:8b"), "a model searched for is not asked again");
        drafter_offer_answered(local, "qwen3:8b", 0);
        check(local["drafter_asked"].size() == 2, "and is remembered once");
        drafter_offer_answered(local, "glm:9b", 2);
        check(!drafter_offer_due(local, "anything:new"), "no for any model stops every offer");
        check(!drafter_offer_due(nlohmann::json{{"ask_drafter", false}}, "x"), "as ask_drafter: false always has");
    }

    const auto files = walk_gguf(dir.string());
    check(files.size() == 3, "walk finds every gguf, subfolders included");

    Config cfg;
    cfg.root        = dir.string();
    cfg.models_root = dir.string();
    Registry reg(cfg);

    const auto models = reg.all();
    check(models.size() == 2, "sidecars are not listed as models");

    const std::optional<Model> nail = reg.find("nail-a3b");
    check(nail.has_value(), "a model in a subfolder is found by name");
    check(nail && nail->has_mtp, "an mtp head in the weights is seen");
    check(nail && nail->arch == "qwen35moe", "the architecture is read from the header");

    // The Ollama library writes the quantisation into the tag, underscores
    // kept: llama3.2:1b-instruct-q8_0. Dropping it gave two builds one name.
    check(nail && nail->name == "nail-a3b:gguf", "no quantisation in the file name leaves the gguf tag");
    eq(loose_name("D:/m/Qwen3-8B-Q8_0.gguf"), "qwen3-8b:q8_0", "the quantisation is the tag");
    eq(loose_name("D:/m/Llama-3.2-1B-Instruct-RCO-3.9.gguf"), "llama-3.2-1b-instruct:rco-3.9",
       "a build assembled here is tagged by its width");
    eq(loose_name("D:/m/Qwen3-8B-Q4_K_M-00001-of-00002.gguf"), "qwen3-8b:q4_k_m", "shards resolve to one name");
    eq(loose_name("D:/m/Some_Model.gguf"), "some-model:gguf", "underscores in the name become dashes");
    eq(loose_name("D:/m/Model.i1-Q6_K.gguf"), "model:q6_k", "an imatrix marker is not part of the name");
    eq(loose_name("D:/m/Long-Name-NM-DAU.i1-RCO-2.4.gguf"), "long-name-nm-dau:rco-2.4", "nor before a custom width");

    {
        GGUFInfo g;
        g.n_layer = 65, g.attn_every = 4, g.head_kv = 4, g.key_len = 256, g.value_len = 256;
        g.ssm_state = 128, g.ssm_inner = 6144;
        check(g.kv_bytes_per_token() == 65536.0, "a hybrid model's cache counts only the layers that attend");
        check(g.state_bytes() == 49.0 * 6144 * 128 * 4, "its recurrent layers hold a fixed state");
        GGUFInfo d;
        d.n_layer = 28, d.head_kv = 8, d.key_len = 128, d.value_len = 128;
        check(d.kv_bytes_per_token() == 28.0 * 8 * 256 * 2, "a dense model's cache counts every layer");
        check(kv_type_scale("q8_0") == 34.0 / 64.0, "q8_0 spends about half of f16");
    }

    const std::optional<Model> qwen = reg.find("qwen3-8b");
    check(qwen.has_value(), "a model at the top level is found");
    check(qwen && qwen->name == "qwen3-8b:q8_0", "and it is listed under its quantisation");
    check(qwen && !qwen->has_mtp, "a model without an mtp head is not claimed to have one");
    check(qwen && !qwen->mtp_path.empty(), "a sidecar drafter beside it is picked up");
    {
        Manager     mgr(cfg, &reg);
        std::string err;
        check(mgr.get("qwen3-8b:q8_0", 0, 0, true, err) == nullptr && err.rfind(kNoProjector, 0) == 0,
              "an image turn for a model with no projector is refused before anything loads");
        check(err.find("Qwen3-8B-Q8_0.mmproj.gguf") != std::string::npos, "and names the file it would take");
    }

    {
        const auto env = claude_launch_env({"PATH=C:\\bin", "anthropic_api_key=sk-real", "ANTHROPIC_MODEL=claude-x"},
                                           "http://127.0.0.1:11434", "qwen3.8-27b:rco-3", 262144);
        const auto has = [&](const std::string & e) { return std::find(env.begin(), env.end(), e) != env.end(); };
        check(has("PATH=C:\\bin"), "claude: the rest of the environment is kept");
        check(!has("anthropic_api_key=sk-real") && !has("ANTHROPIC_MODEL=claude-x"), "claude: no Anthropic key or model leaks through");
        check(has("ANTHROPIC_BASE_URL=http://127.0.0.1:11434") && has("ANTHROPIC_AUTH_TOKEN=llmash"), "claude: pointed at this server");
        check(has("ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.8-27b:rco-3") && has("CLAUDE_CODE_SUBAGENT_MODEL=qwen3.8-27b:rco-3"),
              "claude: the background and subagent models are the picked one");
        check(has("CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144"), "claude: told the window the model runs at");
    }

    {
        // Claude Code's own installer leaves it in ~/.local/bin and that folder off PATH
        const fs::path home = fs::temp_directory_path() / "llmash_cpp_test_home";
        fs::remove_all(home);
        fs::create_directories(home / ".local" / "bin");
#ifdef _WIN32
        const fs::path exe = home / ".local" / "bin" / "claude.exe";
        const char *   var = "USERPROFILE";
#else
        const fs::path exe = home / ".local" / "bin" / "claude";
        const char *   var = "HOME";
#endif
        std::ofstream(exe) << "x";
        const std::string saved = env_str(var);
#ifdef _WIN32
        _putenv_s(var, home.string().c_str());
#else
        setenv(var, home.string().c_str(), 1);
#endif
        std::string found = which_in("claude", usual_tool_dirs());
        std::string want  = exe.string();
#ifdef _WIN32
        for (std::string * s : {&found, &want}) {  // PATHEXT spells it .EXE
            std::transform(s->begin(), s->end(), s->begin(), [](unsigned char c) { return (char) std::tolower(c); });
        }
#endif
        eq(found, want, "launch: a tool its installer kept off PATH is found");
        check(which_in("claude", {}).empty(), "launch: and nothing is found where nothing is");
#ifdef _WIN32
        _putenv_s(var, saved.c_str());
#else
        setenv(var, saved.c_str(), 1);
#endif
        fs::remove_all(home);
    }

    {
        const fs::path sdir = fs::temp_directory_path() / "llmash_cpp_test_split";
        fs::remove_all(sdir);
        fs::create_directories(sdir);
        write_gguf(sdir / "Splitty-IQ3_XXS-00001-of-00002.gguf", "qwen4exp", "blk.0.attn_norm.weight");
        write_gguf(sdir / "Splitty-IQ3_XXS-00002-of-00002.gguf", "qwen4exp", "blk.1.attn_norm.weight");
        write_gguf(sdir / "Splitty-IQ3_XXS.mmproj.gguf", "clip", "v.blk.0.attn_q.weight");
        Config scfg;
        scfg.root        = sdir.string();
        scfg.models_root = sdir.string();
        Registry sreg(scfg);
        const std::optional<Model> split = sreg.find("splitty");
        check(split.has_value(), "a split model is found");
        eq(split ? split->projector : std::string(), (sdir / "Splitty-IQ3_XXS.mmproj.gguf").string(),
           "a split model's projector is the one named for the model, not its first shard");
        fs::remove_all(sdir);
    }

    const auto found_as = [&](const std::string & asked, bool loose = true) {
        const std::optional<Model> m = reg.find(asked, loose);
        return m ? m->name : std::string("(none)");
    };
    eq(found_as("Qwen3-8B:Q8_0"), "qwen3-8b:q8_0", "case does not matter");
    eq(found_as("qwen3_8b"), "qwen3-8b:q8_0", "nor do separators");
    eq(found_as("qwen3-8b:latest"), "qwen3-8b:q8_0", "latest means whichever build there is");
    eq(found_as("Qwen3-8B-Q8_0.gguf"), "qwen3-8b:q8_0", "the file's own name finds it");
    eq(found_as("qwen3-8b:q4_k_m"), "(none)", "a build asked for by tag is not swapped for another");
    eq(found_as("nail"), "nail-a3b:gguf", "a prefix finds the one model it starts");
    eq(found_as("a3b"), "nail-a3b:gguf", "and so does a fragment");
    eq(found_as("nail", false), "(none)", "but not where a guess could cost something");
    eq(found_as("3"), "(none)", "a fragment in more than one name finds none");

    check(reg.in_library((dir / "Qwen3-8B-Q8_0.gguf").string()), "a file in the folder is library");
#ifdef _WIN32
    check(!reg.in_library("C:/somewhere/else/x.gguf"), "a file outside it is not");
    check(same_dir("C:/A/B", "c:\\a\\b\\"), "paths compare the way Windows means it");
#else
    check(!reg.in_library("/somewhere/else/x.gguf"), "a file outside it is not");
    check(same_dir("/A/B", "/A/B/"), "a trailing separator is the same folder");
#endif

    // Run from the bin copy on PATH, the install is the folder above it.
    {
        const fs::path root = dir / "installed";
        const fs::path bin  = root / "bin";
        fs::create_directories(bin);
        { std::ofstream f(root / llmash_exe()); }
        { std::ofstream f(bin / llmash_exe()); }
        check(same_dir(install_root(bin.string()), root.string()), "the bin copy resolves to the install above it");
        check(same_dir(install_root(root.string()), root.string()), "the install itself resolves to itself");

        const fs::path lone = dir / "lonely" / "bin";
        fs::create_directories(lone);
        check(same_dir(install_root(lone.string()), lone.string()),
              "a bin folder with no program above it is left alone");
    }

    // Model folders found on their own: a store by its shape, a folder by its name, LM Studio by its index.
    {
        const fs::path home  = dir / "home";
        const fs::path drive = dir / "drive";
        fs::create_directories(home / ".ollama" / "models" / "manifests");
        fs::create_directories(home / ".lmstudio" / ".internal");
        fs::create_directories(dir / "lms" / "pub" / "repo");
        fs::create_directories(drive / "gguf" / "deeper");
        fs::create_directories(drive / "random");
        fs::create_directories(drive / "ollama-x" / "manifests");
        fs::create_directories(drive / "empty-models");
        { std::ofstream f(dir / "lms" / "pub" / "repo" / "m.gguf"); }
        { std::ofstream f(drive / "gguf" / "deeper" / "a.gguf"); }
        { std::ofstream f(drive / "random" / "b.gguf"); }
        {
            std::ofstream f(home / ".lmstudio" / ".internal" / "model-index-cache.json");
            f << "{\"models\":[{\"containingDirAbsolutePath\":\"" << (dir / "lms" / "pub" / "repo").generic_string()
              << "\",\"containingDirSubpath\":\"pub/repo\"},{\"containingDirAbsolutePath\":"
              << "\"C:/Program Files/LM Studio/resources/app/x/nomic\",\"containingDirSubpath\":\"nomic\"}]}";
        }
        Config cfg;
        cfg.ignore_roots.push_back((drive / "ollama-x").string());
        const auto found = find_model_roots(cfg, home.string(), {drive.string()});
        const auto has   = [&](const fs::path & p, const char * what) {
            return std::any_of(found.begin(), found.end(), [&](const Config::FoundRoot & f) {
                return same_dir(f.dir, p.string()) && f.what == what;
            });
        };
        check(has(home / ".ollama" / "models", "Ollama"), "found: Ollama's own store");
        check(has(dir / "lms", "LM Studio"), "found: the folder LM Studio's index points into");
        check(has(drive / "gguf", "folder"), "found: a top-level folder named for models, GGUFs deeper in it");
        check(!has(drive / "random", "folder"), "a folder with any other name is left alone");
        check(!has(drive / "empty-models", "folder"), "a model folder with nothing in it is not listed");
        check(!has(drive / "ollama-x", "Ollama"), "an ignored folder stays ignored");
        check(std::none_of(found.begin(), found.end(), [](const Config::FoundRoot & f) {
                  return f.dir.find("Program Files") != std::string::npos;
              }), "LM Studio's bundled models are not a model folder");
        cfg.ignore_roots.clear();
        cfg.gguf_dir = (drive / "gguf").string();
        const auto again = find_model_roots(cfg, home.string(), {drive.string()});
        check(std::none_of(again.begin(), again.end(), [&](const Config::FoundRoot & f) {
                  return same_dir(f.dir, (drive / "gguf").string());
              }), "a folder already configured is not found twice");
        check(std::any_of(again.begin(), again.end(), [&](const Config::FoundRoot & f) {
                  return same_dir(f.dir, (drive / "ollama-x").string());
              }), "found: a store by its shape at the top of a drive");
    }

    fs::remove_all(dir);
    check(kv_type_problem("q8_0").empty() && kv_type_problem("F16").empty() && kv_type_problem("auto").empty() &&
          kv_type_problem("f8_e4m3").empty(), "the cache types llama.cpp takes pass");
    check(kv_type_problem("q16_0").find("q16_0 is not a cache type; the types are auto, f16, bf16, q8_0, f8_e4m3") == 0, "a made-up cache type is named with the list");
    {
        Config            cfg;
        const std::string why = explain_load_failure("error while handling argument \"--cache-type-k\": Unsupported cache type: q16_0\n\nusage:\n-ctk, --cache-type-k TYPE\nto show complete usage, run with -h\n", cfg);
        check(why == "llama-server refused an argument: error while handling argument \"--cache-type-k\": Unsupported cache type: q16_0", "a refused argument is reported in the runtime's own words");
        const std::string cuda = explain_load_failure("load_tensors: done\r\nCUDA error: too many resources requested for launch\r\n"
            "  current device: 0, in function ggml_cuda_op_foo at B:\\llama.cpp-src\\ggml\\src\\ggml-cuda\\foo.cu:42\r\n"
            "  cudaGetLastError()\r\nB:\\llama.cpp-src\\ggml\\src\\ggml-cuda\\ggml-cuda.cu:110: CUDA error\r\n", cfg);
        check(cuda.rfind("CUDA error: too many resources requested for launch in ggml_cuda_op_foo. ", 0) == 0,
              "a failed CUDA call is reported by its error and function, not the abort line");
        check(explain_load_failure("CUDA error: out of memory\n  current device: 0, in function alloc at x.cu:1\n", cfg).rfind("Not enough VRAM", 0) == 0,
              "a CUDA out of memory still reads as not enough VRAM");
        const std::string fit_then_load =
            "0.00.339.910 E llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'\r\n"
            "0.00.339.916 E llama_model_load_from_file_impl: failed to load model\r\n"
            "0.00.339.953 E common_fit_params: encountered an error while trying to fit params to free device memory: failed to load model\r\n";
        check(explain_load_failure(fit_then_load, cfg).rfind("llama.cpp: unknown pre-tokenizer type: 'qwen4'. The model is newer than the runtime", 0) == 0,
              "a tokenizer the runtime lacks reads as a runtime older than the model, not as memory");
        check(explain_load_failure("llama_model_load: error loading model: missing tensor 'blk.0.foo'\n"
                                   "common_fit_params: encountered an error while trying to fit params to free device memory: failed to load model\n", cfg) ==
                  "llama.cpp could not load this model: missing tensor 'blk.0.foo'",
              "a model that cannot be read is reported in llama.cpp's words, not as memory");
        check(explain_load_failure("common_fit_params: failed to fit params to free device memory\n", cfg).rfind("llama.cpp couldn't fit", 0) == 0,
              "a real fit failure still reads as memory");
    }
    {
        Config live, fresh;
        fresh.runtime["qwen4"]      = "C:/rt/llama-server.exe";
        fresh.launch_extra["qwen4"] = {"-bs"};
        live.kv_type                = "q8_0";
        take_reloadable(live, fresh);
        check(live.runtime.count("qwen4") == 1 && live.launch_extra.count("qwen4") == 1 && live.kv_type == "q8_0",
              "a reload takes local.json's runtime and launch flags and leaves the rest");
    }
    {
        AblateView v;
        v.model = "gemma-4-e4b";
        v.feed("load");
        v.feed("prompts direction=416+416 eval=104+104 trials=16 gen=48 longest=60 recurrent=0 load_s=4.1");
        v.feed("capture done=312 total=832");
        std::vector<std::string> r = v.rows(100, 0, 12.0, false);
        check(r.size() == 6 && r[2].find("312/832 prompts") != std::string::npos, "the capture shows its count");
        check(r[1].find("✓ load") != std::string::npos && r[3].find("· baseline") != std::string::npos,
              "a stage done is ticked, one to come is dotted");
        v.feed("direction layer=18 of=42 separation=3.41 capture_s=20.5");
        v.feed("direction consistency g=0.71 (1=one pooled direction, 0=fully per-layer)");
        v.feed("baseline refusals=97 of=104 seqs=64 ctx=4096 free_gib=40.1 base_s=6.0 prefill_s=0.4 gen_s=1.2 steps=48");
        for (int i = 1; i <= 5; i++) {
            const double k = 0.2 / i;
            v.feed("trial i=" + std::to_string(i) + " n=16 refusals=3 of=104 kl=" + std::to_string(k) +
                   " pruned=0 best_refusals=3 best_kl=" + std::to_string(i == 5 ? k : 0.04) + " elapsed=30.0");
        }
        r = v.rows(100, 0, 60.0, false);
        check(r[2].find("layer 18 of 42") != std::string::npos && r[2].find("█") != std::string::npos,
              "the direction row lights its layer on the strip");
        check(r[4].find("pass 5/16") != std::string::npos && r[4].find("KL ") != std::string::npos &&
              r[4].find("refusal") == std::string::npos, "the search row shows passes and KL, never the marker count");
        v.feed("wrote path=x.ablation.gguf layers=42");
        v.feed("done refusals=3 before=97 of=104 kl=0.0400 seconds=74.2 pruned=0");
        r = v.rows(100, 0, 75.0, false);
        check(r[0].find("✓ abliterated gemma-4-e4b") != std::string::npos && r[0].find("1m14s") != std::string::npos,
              "the finished header takes the tool's own time");
        check(r[5].find("✓ check") != std::string::npos, "every stage ticked at the end");
        for (const std::string & line : v.rows(40, 0, 75.0, true)) {
            int cols = 0;
            for (size_t i = 0; i < line.size(); i++) {
                const unsigned char c = static_cast<unsigned char>(line[i]);
                if (c == 0x1b) {
                    for (i += 2; i < line.size() && (line[i] < 0x40 || line[i] > 0x7e); i++) {
                    }
                    continue;
                }
                cols += (c & 0xc0) != 0x80;
            }
            check(cols <= 40, "a narrow terminal clips every row to its width");
        }
        if (std::getenv("LLMASH_SHOW_ABLATE_VIEW")) {
            for (const std::string & line : v.rows(110, 3, 75.0, true)) {
                std::printf("%s\n", line.c_str());
            }
        }
    }
    {
        GGUFInfo own;
        own.has_sampling_temp = true;
        GGUFInfo none;
        check(default_temp_for(own, "{\"temperature\":0.7}") < 0.0 && default_temp_for(none, "{\"temperature\":0.6}") == 0.6 &&
              default_temp_for(none, "") == 1.0 && default_temp_for(none, "{\"top_k\":20}") == 1.0,
              "a default temperature: the GGUF's, else the params layer's, else 1.0");
    }
    std::printf("\n%s\n", failures == 0 ? "all passed" : "FAILURES");
    return failures == 0 ? 0 : 1;
}
