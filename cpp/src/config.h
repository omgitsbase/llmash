#pragma once

#include <map>
#include <string>
#include <vector>

namespace llmash {

// local.json beside the program, with the environment winning over it.
struct Config {
    std::string root;        // the install directory
    std::string models_root; // OLLAMA_MODELS, or models_root in local.json
    std::string gguf_dir;    // LLMASH_GGUF, or gguf_dir; empty means <root>/gguf
    std::vector<std::string> extra_roots;
    // Model folders found on their own, read like extra_roots: other Ollama stores, LM Studio's folders, the
    // Hugging Face and llama.cpp caches, and a top-level folder named for models on any drive. `what` says which.
    struct FoundRoot {
        std::string dir;
        std::string what;
    };
    std::vector<FoundRoot>   found_roots;
    std::vector<std::string> ignore_roots; // local.json ignore_roots: found folders the user does not want read
    std::string llama_bin;   // llama-server.exe
    int         port         = 11434;
    int         public_port  = 11435;
    int         ctx          = 8192;
    int         ctx_cap      = 0;    // LLMASH_CTX or serve --ctx, when given: no request gets more
    int         parallel     = 1;
    std::string kv_type      = "f16";
    double      gpu_budget_gb = 0;  // what one process may hold on the card; 0 asks the OS
    std::string load_mode    = "dio";
    std::string keep_alive   = "15m";
    std::map<std::string, int> ctx_override; // local.json ctx_override, keys lowercased
    std::map<std::string, int> ctx_max;      // local.json ctx_max
    // local.json "fit": how a model's cache was chosen, by exact name
    struct FitEntry {
        int         ctx       = 0;
        std::string kv_type;
        bool        kv_on_gpu = true;
    };
    std::map<std::string, FitEntry> fit;
    std::map<std::string, std::vector<std::string>> launch_extra; // extra llama-server flags, by name fragment
    std::map<std::string, std::string> runtime;  // local.json runtime: another llama-server for models, by name fragment
    std::vector<std::string> no_mmproj;      // names whose projector is not loaded up front
    std::vector<std::string> pin;            // LLMASH_PIN, or local.json pin: never evicted
};

// Never throws: an unreadable file leaves the defaults.
Config load_config();

// The model folders other tools keep under `home` and at the top of each of `drives`, that are there and hold
// something, and are not already configured or ignored. load_config fills found_roots with the real ones.
std::vector<Config::FoundRoot> find_model_roots(const Config & cfg, const std::string & home,
                                                const std::vector<std::string> & drives);

// A forced context for a model whose name contains a ctx_override key, else 0.
int ctx_target(const Config & cfg, const std::string & name);
// "1m" -> 1048576, "512k" -> 524288, "4096" -> 4096; 0 when it is not a size.
int parse_ctx_size(const std::string & s);
// ctx_max lifts the trained context when its key matches and it is larger.
int ctx_ceiling(const Config & cfg, const std::string & name, int native);

// The launch_extra entries whose key appears in the model's name.
std::vector<std::string> launch_extra_for(const Config & cfg, const std::string & name);
// The llama-server named for this model in local.json, or empty for the runtime's own.
std::string runtime_for(const Config & cfg, const std::string & name);
bool mmproj_blocked(const Config & cfg, const std::string & name);
// The local.json settings a running server takes without a restart.
void take_reloadable(Config & into, const Config & fresh);
// When local.json last changed, so a running server notices a hand edit; 0 when there is none.
long long local_json_stamp(const std::string & root);

std::string exe_dir();

// The install directory, which is the folder above when the program was run
// from the `bin` copy the installer puts on PATH.
std::string install_root(const std::string & exe_directory);

std::string env_str(const char * name, const std::string & fallback = "");
int         env_int(const char * name, int fallback);

// Case-insensitive, which is what Windows means by the same folder.
bool same_dir(const std::string & a, const std::string & b);

} // namespace llmash
