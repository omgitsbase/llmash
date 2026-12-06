#include "config.h"
#include "platform.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace llmash {

double env_float_cfg(const char * name, double def);  // defined below, used by the loader

std::string env_str(const char * name, const std::string & fallback) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return fallback;
    }
    return v;
}

int env_int(const char * name, int fallback) {
    const std::string v = env_str(name);
    if (v.empty()) {
        return fallback;
    }
    try {
        return std::stoi(v);
    } catch (const std::exception &) {
        return fallback;
    }
}

// The variable as Windows has it saved now. A server the tray starts inherits
// the tray's environment, which predates a variable set after it launched.
std::string saved_env(const char * name) {
#ifdef _WIN32
    const std::wstring wname(name, name + std::strlen(name));
    for (const auto & [root, key] :
         {std::pair{HKEY_CURRENT_USER, L"Environment"},
          std::pair{HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment"}}) {
        wchar_t buf[4096];
        DWORD   size = sizeof(buf);
        if (RegGetValueW(root, key, wname.c_str(), RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ, nullptr, buf, &size) ==
                ERROR_SUCCESS &&
            buf[0] != L'\0') {
            return fs::path(buf).string();
        }
    }
#else
    (void)name;
#endif
    return "";
}

std::string exe_dir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0 || n == MAX_PATH) {
        return fs::current_path().string();
    }
    return fs::path(std::wstring(buf, n)).parent_path().string();
#else
    // /proc/self/exe resolves the symlink an install puts on PATH, so this is
    // the real install directory and not wherever the caller happened to be.
    std::error_code ec;
    const fs::path self = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && !self.empty()) {
        return self.parent_path().string();
    }
    return fs::current_path().string();
#endif
}

bool same_dir(const std::string & a, const std::string & b) {
    if (a.empty() || b.empty()) {
        return false;
    }
    std::error_code ec;
    std::string x = fs::weakly_canonical(fs::path(a), ec).string();
    if (ec) {
        x = a;
    }
    ec.clear();
    std::string y = fs::weakly_canonical(fs::path(b), ec).string();
    if (ec) {
        y = b;
    }
    const auto fold = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        while (!s.empty() && (s.back() == '\\' || s.back() == '/')) {
            s.pop_back();
        }
        return s;
    };
    return fold(x) == fold(y);
}

static json read_local(const std::string & root) {
    const fs::path p = fs::path(root) / "local.json";
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        return json::object();
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    // the installer used to write a byte-order mark, which the parser rejects
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }
    json j = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (j.is_discarded() || !j.is_object()) {
        return json::object();
    }
    return j;
}

static std::string j_str(const json & j, const char * key) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_string()) {
        return "";
    }
    return it->get<std::string>();
}

static std::vector<std::string> local_list(const json & j, const char * key) {
    std::vector<std::string> out;
    const auto               it = j.find(key);
    if (it != j.end() && it->is_array()) {
        for (const auto & e : *it) {
            if (e.is_string() && !e.get<std::string>().empty()) {
                out.push_back(e.get<std::string>());
            }
        }
    }
    return out;
}

static std::string lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// The roots of the fixed drives on Windows; on Linux the places a data drive is mounted.
static std::vector<std::string> fixed_drives() {
    std::vector<std::string> out;
#ifdef _WIN32
    const DWORD mask = GetLogicalDrives();
    for (int i = 0; i < 26; i++) {
        if ((mask & (1u << i)) == 0) {
            continue;
        }
        const std::string root = std::string(1, static_cast<char>('A' + i)) + ":\\";
        if (GetDriveTypeA(root.c_str()) == DRIVE_FIXED) {
            out.push_back(root);
        }
    }
#else
    std::error_code ec;
    out.push_back("/");
    for (const char * base : {"/mnt", "/media", "/srv", "/data"}) {
        for (auto it = fs::directory_iterator(base, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::directory_iterator(); it.increment(ec)) {
            if (it->is_directory(ec)) {
                out.push_back(it->path().string());
            }
        }
        ec.clear();
    }
#endif
    return out;
}

// LLAMA_BIN, local.json, the install's runtime folder, PATH.
std::string find_llama_bin(const std::string & root, const std::string & from_local) {
    const std::string env = env_str("LLAMA_BIN");
    if (!env.empty()) {
        return env;
    }
    if (!from_local.empty()) {
        return from_local;
    }
    std::vector<std::string> cands;
    for (const char * v : {"ProgramData", "LOCALAPPDATA"}) {
        const std::string base = env_str(v);
        if (!base.empty()) {
            cands.push_back((fs::path(base) / "llmash" / "runtime" / llama_server_exe()).string());
        }
    }
    cands.push_back((fs::path(root) / "runtime" / llama_server_exe()).string());
    cands.push_back((fs::path(root) / "llama.cpp" / llama_server_exe()).string());
    for (const std::string & c : cands) {
        std::error_code ec;
        if (fs::is_regular_file(c, ec)) {
            return c;
        }
    }
    // and finally whatever is on PATH
    const std::string exe  = llama_server_exe();
    const std::string path = env_str("PATH");
#ifdef _WIN32
    const char sep = ';';
#else
    const char sep = ':';
#endif
    size_t start = 0;
    while (start <= path.size()) {
        const size_t at  = path.find(sep, start);
        const std::string dir = path.substr(start, at == std::string::npos ? std::string::npos : at - start);
        if (!dir.empty()) {
            std::error_code ec;
            const fs::path cand = fs::path(dir) / exe;
            if (fs::is_regular_file(cand, ec)) {
                return cand.string();
            }
        }
        if (at == std::string::npos) {
            break;
        }
        start = at + 1;
    }
    return "";
}

std::string install_root(const std::string & exe_directory) {
    const fs::path  dir = exe_directory;
    std::error_code ec;
    std::string     name = dir.filename().string();
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (name == "bin" && fs::is_regular_file(dir.parent_path() / llmash_exe(), ec)) {
        return dir.parent_path().string();
    }
    return exe_directory;
}

Config load_config() {
    Config c;
    c.root = install_root(exe_dir());

    const json local = read_local(c.root);

    // OLLAMA_MODELS, or LLMASH_MODELS (the same setting under llmash's name, which the installers, the help and
    // `llmash models` all honour), from this process before what is saved
    c.models_root = env_str("OLLAMA_MODELS", env_str("LLMASH_MODELS"));
    if (c.models_root.empty()) {
        c.models_root = saved_env("OLLAMA_MODELS");
    }
    if (c.models_root.empty()) {
        c.models_root = saved_env("LLMASH_MODELS");
    }
    if (c.models_root.empty()) {
        c.models_root = j_str(local, "models_root");
    }
    c.gguf_dir    = env_str("LLMASH_GGUF", j_str(local, "gguf_dir"));
    c.llama_bin   = find_llama_bin(c.root, j_str(local, "llama_bin"));

    const auto it = local.find("extra_roots");
    if (it != local.end() && it->is_array()) {
        for (const auto & e : *it) {
            if (e.is_string()) {
                c.extra_roots.push_back(e.get<std::string>());
            }
        }
    }

    c.port        = env_int("LLMASH_PORT", 11434);
    c.public_port = env_int("LLMASH_PUBLIC_PORT", 11435);
    c.ctx         = env_int("LLMASH_CTX", 8192);
    c.ctx_cap     = env_str("LLMASH_CTX").empty() ? 0 : c.ctx;
    c.parallel    = env_int("LLMASH_PARALLEL", 1);
    c.kv_type     = env_str("LLMASH_KV", "auto");
    c.load_mode   = env_str("LLMASH_LOAD_MODE", "dio");
    c.keep_alive  = env_str("OLLAMA_KEEP_ALIVE", "15m");

    for (const char * key : {"ctx_override", "ctx_max"}) {
        const auto it = local.find(key);
        if (it == local.end() || !it->is_object()) {
            continue;
        }
        auto & dest = std::string(key) == "ctx_max" ? c.ctx_max : c.ctx_override;
        for (const auto & [k, v] : it->items()) {
            if (v.is_number()) {
                std::string low = k;
                std::transform(low.begin(), low.end(), low.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                dest[low] = v.get<int>();
            }
        }
    }

    if (const auto it = local.find("fit"); it != local.end() && it->is_object()) {
        for (const auto & [k, v] : it->items()) {
            if (!v.is_object()) {
                continue;
            }
            Config::FitEntry e;
            e.ctx = v.value("ctx", 0);
            if (v.contains("kv_type") && v["kv_type"].is_string()) {
                e.kv_type = v["kv_type"].get<std::string>();
            }
            e.kv_on_gpu = v.value("kv_offload", true);
            c.fit[k] = e;
        }
    }

    if (const auto it = local.find("launch_extra"); it != local.end() && it->is_object()) {
        for (const auto & [k, v] : it->items()) {
            std::vector<std::string> flags;
            if (v.is_array()) {
                for (const auto & e : v) {
                    if (e.is_string()) {
                        flags.push_back(e.get<std::string>());
                    }
                }
            }
            if (!flags.empty()) {
                std::string low = k;
                std::transform(low.begin(), low.end(), low.begin(),
                               [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                c.launch_extra[low] = flags;
            }
        }
    }
    if (const auto it = local.find("gpu_budget_gb"); it != local.end() && it->is_number()) {
        c.gpu_budget_gb = it->get<double>();
    }
    if (const double v = env_float_cfg("LLMASH_GPU_BUDGET_GB", 0); v > 0) {
        c.gpu_budget_gb = v;   // the environment wins over the file, as everywhere else
    }
    if (const auto it = local.find("runtime"); it != local.end() && it->is_object()) {
        for (const auto & [k, v] : it->items()) {
            if (!v.is_string() || v.get<std::string>().empty()) {
                continue;
            }
            std::string low = k;
            std::transform(low.begin(), low.end(), low.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            fs::path        p = v.get<std::string>();
            std::error_code ec;
            if (fs::is_directory(p, ec)) {
#ifdef _WIN32
                p /= "llama-server.exe";
#else
                p /= "llama-server";
#endif
            }
            c.runtime[low] = p.string();
        }
    }
    if (const auto it = local.find("no_mmproj"); it != local.end() && it->is_array()) {
        for (const auto & e : *it) {
            if (e.is_string()) {
                c.no_mmproj.push_back(e.get<std::string>());
            }
        }
    }

    const std::string pin_env = env_str("LLMASH_PIN");
    if (!pin_env.empty()) {
        size_t start = 0;
        while (start <= pin_env.size()) {
            const size_t comma = pin_env.find(',', start);
            std::string  one   = pin_env.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            while (!one.empty() && std::isspace(static_cast<unsigned char>(one.front()))) one.erase(one.begin());
            while (!one.empty() && std::isspace(static_cast<unsigned char>(one.back()))) one.pop_back();
            if (!one.empty()) {
                c.pin.push_back(one);
            }
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1;
        }
    } else if (const auto it = local.find("pin"); it != local.end() && it->is_array()) {
        for (const auto & e : *it) {
            if (e.is_string()) {
                c.pin.push_back(e.get<std::string>());
            }
        }
    }

    // a root that is not there falls back to an Ollama store that is
    std::error_code ec;
    if (c.models_root.empty() || !fs::is_directory(c.models_root, ec)) {
        const std::string home = env_str("USERPROFILE", env_str("HOME"));
        const std::string app  = env_str("LOCALAPPDATA");
        for (const std::string & d : {home.empty() ? "" : (fs::path(home) / ".ollama" / "models").string(),
                                      app.empty() ? "" : (fs::path(app) / "Ollama" / "models").string()}) {
            if (c.models_root.empty() || (!d.empty() && fs::is_directory(fs::path(d) / "manifests", ec))) {
                c.models_root = d;
                break;
            }
        }
    }

    for (const auto & e : local_list(local, "ignore_roots")) {
        c.ignore_roots.push_back(e);
    }
    c.found_roots = find_model_roots(c, env_str("USERPROFILE", env_str("HOME")), fixed_drives());
    return c;
}

namespace {

bool has_manifests(const fs::path & p) {
    std::error_code ec;
    return fs::is_directory(p / "manifests", ec);
}

// A .gguf within `depth` folders of p, looking at no more than a few hundred entries: a folder of models is
// shallow, and this runs on every start.
bool holds_gguf(const fs::path & p, int depth) {
    std::error_code       ec;
    std::vector<fs::path> level{p};
    int                   seen = 0;
    for (int d = 0; d <= depth && !level.empty(); d++) {
        std::vector<fs::path> next;
        for (const fs::path & dir : level) {
            for (auto it = fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
                 !ec && it != fs::directory_iterator(); it.increment(ec)) {
                if (++seen > 400) {
                    return false;
                }
                const std::string name = it->path().filename().string();
                if (it->is_directory(ec)) {
                    if (!name.empty() && name[0] != '.') {
                        next.push_back(it->path());
                    }
                } else if (name.size() > 5 && lower_ascii(name.substr(name.size() - 5)) == ".gguf") {
                    return true;
                }
            }
            ec.clear();
        }
        level = std::move(next);
    }
    return false;
}

// Folders named the way people name a folder of models.
bool model_folder_name(const std::string & name) {
    static const char * const names[] = {"gguf", "ggufs", "model", "models", "llm", "llms", "llm-models",
                                         "ai-models", "lmstudio", "lm-studio", "ollama", "ollama-models",
                                         "ollama-store"};
    const std::string low = lower_ascii(name);
    for (const char * n : names) {
        if (low == n) {
            return true;
        }
    }
    return false;
}

// LM Studio's index names where each model lives; the folders those sit in are its model folders.
std::vector<std::string> lmstudio_roots(const fs::path & home) {
    std::vector<std::string> out;
    std::ifstream            in(home / ".lmstudio" / ".internal" / "model-index-cache.json", std::ios::binary);
    if (!in) {
        return out;
    }
    const json idx = json::parse(in, nullptr, false);
    if (idx.is_discarded() || !idx.is_object()) {
        return out;
    }
    for (const auto & m : idx.value("models", json::array())) {
        const std::string abs = m.value("containingDirAbsolutePath", "");
        const std::string sub = m.value("containingDirSubpath", "");
        if (sub.empty() || abs.size() <= sub.size() || abs.compare(abs.size() - sub.size(), sub.size(), sub) != 0 ||
            abs.find("/resources/app/") != std::string::npos) {
            continue;
        }
        std::string root = abs.substr(0, abs.size() - sub.size());
        while (!root.empty() && (root.back() == '/' || root.back() == '\\')) {
            root.pop_back();
        }
        if (!root.empty() && std::none_of(out.begin(), out.end(), [&](const std::string & o) { return same_dir(o, root); })) {
            out.push_back(root);
        }
    }
    return out;
}

} // namespace

std::vector<Config::FoundRoot> find_model_roots(const Config & cfg, const std::string & home,
                                                const std::vector<std::string> & drives) {
    std::vector<Config::FoundRoot> out;
    std::error_code                ec;
    const auto                     taken = [&](const std::string & d) {
        for (const std::string & k : {cfg.models_root, cfg.gguf_dir}) {
            if (same_dir(k, d)) {
                return true;
            }
        }
        for (const auto & list : {cfg.extra_roots, cfg.ignore_roots}) {
            for (const std::string & e : list) {
                if (same_dir(e, d)) {
                    return true;
                }
            }
        }
        for (const auto & f : out) {
            if (same_dir(f.dir, d)) {
                return true;
            }
        }
        return false;
    };
    const auto add = [&](const fs::path & p, const char * what) {
        const std::string d = p.lexically_normal().string();
        if (!taken(d) && (has_manifests(p) || holds_gguf(p, 3))) {
            out.push_back({d, what});
        }
    };
    const fs::path h(home);
    const fs::path app(env_str("LOCALAPPDATA"));

    if (!home.empty()) {
        add(h / ".ollama" / "models", "Ollama");
    }
    if (!app.empty()) {
        add(app / "Ollama" / "models", "Ollama");
    }
    add("/usr/share/ollama/.ollama/models", "Ollama");
    add("/var/lib/llmash/models", "llmash");

    if (!home.empty()) {
        add(h / ".lmstudio" / "models", "LM Studio");
        add(h / ".cache" / "lm-studio" / "models", "LM Studio");
        for (const std::string & r : lmstudio_roots(h)) {
            add(r, "LM Studio");
        }
        const std::string hf_home = env_str("HF_HOME");
        add(env_str("HF_HUB_CACHE", hf_home.empty() ? (h / ".cache" / "huggingface" / "hub").string()
                                                    : (fs::path(hf_home) / "hub").string()),
            "Hugging Face cache");
        add(env_str("LLAMA_CACHE", (h / ".cache" / "llama.cpp").string()), "llama.cpp cache");
        if (!app.empty()) {
            add(app / "llama.cpp", "llama.cpp cache");
            add(app / "nomic.ai" / "GPT4All", "GPT4All");
        }
        add(h / ".local" / "share" / "nomic.ai" / "GPT4All", "GPT4All");
        add(h / "jan" / "models", "Jan");
        add(h / "jan" / "data" / "models", "Jan");
    }

    // the top of each drive, and the home folder: an Ollama store by its shape, or a folder named for models
    std::vector<std::string> tops(drives);
    if (!home.empty()) {
        tops.push_back(home);
    }
    for (const std::string & top : tops) {
        for (auto it = fs::directory_iterator(top, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::directory_iterator(); it.increment(ec)) {
            const std::string name = it->path().filename().string();
            if (name.empty() || name[0] == '.' || name[0] == '$' || !it->is_directory(ec)) {
                continue;
            }
            if (has_manifests(it->path())) {
                add(it->path(), "Ollama");
            } else if (model_folder_name(name)) {
                add(it->path(), "folder");
            }
        }
        ec.clear();
    }
    return out;
}


namespace {
int match_key(const std::map<std::string, int> & table, const std::string & name) {
    std::string low = name;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    for (const auto & [k, v] : table) {
        if (low.find(k) != std::string::npos) {
            return v;
        }
    }
    return 0;
}
} // namespace

int ctx_target(const Config & cfg, const std::string & name) { return match_key(cfg.ctx_override, name); }

int parse_ctx_size(const std::string & s) {
    size_t i = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        i++;
    }
    if (i == 0) {
        return 0;
    }
    long long   n    = std::atoll(s.substr(0, i).c_str());
    std::string unit = s.substr(i);
    std::transform(unit.begin(), unit.end(), unit.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (unit == "k") {
        n *= 1024;
    } else if (unit == "m") {
        n *= 1024 * 1024;
    } else if (!unit.empty()) {
        return 0;
    }
    return n > 0 && n < (1ll << 31) ? static_cast<int>(n) : 0;
}

int ctx_ceiling(const Config & cfg, const std::string & name, int native) {
    const int v = match_key(cfg.ctx_max, name);
    return v > native ? v : native;
}

double env_float_cfg(const char * name, double def) {
    const std::string v = env_str(name);
    if (v.empty()) {
        return def;
    }
    try {
        return std::stod(v);
    } catch (const std::exception &) {
        return def;
    }
}

std::vector<std::string> launch_extra_for(const Config & cfg, const std::string & name) {
    std::string low = name;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    std::vector<std::string> out;
    for (const auto & [k, flags] : cfg.launch_extra) {
        if (low.find(k) != std::string::npos) {
            out.insert(out.end(), flags.begin(), flags.end());
        }
    }
    return out;
}

std::string runtime_for(const Config & cfg, const std::string & name) {
    std::string low = name;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    for (const auto & [k, exe] : cfg.runtime) {
        if (low.find(k) != std::string::npos) {
            return exe;
        }
    }
    return "";
}

void take_reloadable(Config & into, const Config & fresh) {
    into.ctx_override = fresh.ctx_override;
    into.ctx_max      = fresh.ctx_max;
    into.fit          = fresh.fit;
    into.pin          = fresh.pin;
    into.launch_extra = fresh.launch_extra;
    into.runtime      = fresh.runtime;
    into.no_mmproj    = fresh.no_mmproj;
}

long long local_json_stamp(const std::string & root) {
    std::error_code ec;
    const auto      t = fs::last_write_time(fs::path(root) / "local.json", ec);
    return ec ? 0 : static_cast<long long>(t.time_since_epoch().count());
}

bool mmproj_blocked(const Config & cfg, const std::string & name) {
    std::string low = name;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    for (const std::string & k : cfg.no_mmproj) {
        std::string lk = k;
        std::transform(lk.begin(), lk.end(), lk.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (!lk.empty() && low.find(lk) != std::string::npos) {
            return true;
        }
    }
    return false;
}

} // namespace llmash
