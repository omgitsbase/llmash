// See cli_commands.h for what is deliberately
// not a pixel-for-pixel port and why.

#define _CRT_RAND_S

#include "cli_commands.h"
#include "ablate_view.h"
#include "api_logic.h"
#include "private_file.h"

#include "progress.h"
#include "platform.h"
#include "runtime_host.h"

#include "winproc.h"

#include "cli_console.h"
#include "cli_util.h"
#include "cli_format.h"
#include "cli_process.h"
#include "cli_win.h"
#include "draft.h"
#include "http.h"
#include "manager.h"
#include "gguf.h"
#include "rco.h"
#include "terminal.h"

#include <subprocess.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>

namespace fs = std::filesystem;
using json   = nlohmann::json;

namespace llmash {

namespace {

// ------------------------------------------------------------- primitives

std::string g_prog = "llmash";

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}

bool equal_fold(const std::string & a, const std::string & b) { return lower(a) == lower(b); }

bool has_prefix(const std::string & s, const std::string & p) { return s.rfind(p, 0) == 0; }

std::string sprintf_str(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list copy;
    va_copy(copy, ap);
    const int n = std::vsnprintf(nullptr, 0, fmt, copy);
    va_end(copy);
    std::string out;
    if (n > 0) {
        out.resize(static_cast<size_t>(n));
        std::vsnprintf(&out[0], static_cast<size_t>(n) + 1, fmt, ap);
    }
    va_end(ap);
    return out;
}

// strconv.FormatFloat(f, 'f', -1, 64): the fewest decimals that still parse
// back to the same double, never in exponent form.
std::string format_f(double v) {
    char buf[512];
    for (int p = 0; p <= 17; p++) {
        std::snprintf(buf, sizeof(buf), "%.*f", p, v);
        if (std::strtod(buf, nullptr) == v) {
            return buf;
        }
    }
    return buf;
}

// Go's %g: shortest representation that round-trips.
std::string format_g(double v) {
    char buf[64];
    for (int p = 1; p <= 17; p++) {
        std::snprintf(buf, sizeof(buf), "%.*g", p, v);
        if (std::strtod(buf, nullptr) == v) {
            return buf;
        }
    }
    return buf;
}

// fmt.Sprint of one decoded JSON value.
std::string any_string(const json & v) {
    if (v.is_string()) {
        return v.get<std::string>();
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "true" : "false";
    }
    if (v.is_number()) {
        return format_g(v.get<double>());
    }
    if (v.is_null()) {
        return "<nil>";
    }
    return v.dump();
}

// http.go's str/num/sub/list, over nlohmann's object type.
std::string j_str(const json & m, const std::string & k) {
    if (!m.is_object()) {
        return "";
    }
    const auto it = m.find(k);
    if (it == m.end() || it->is_null()) {
        return "";
    }
    return any_string(*it);
}

double j_num(const json & m, const std::string & k) {
    if (!m.is_object()) {
        return 0;
    }
    const auto it = m.find(k);
    if (it == m.end() || !it->is_number()) {
        return 0;
    }
    return it->get<double>();
}

json j_sub(const json & m, const std::string & k) {
    if (m.is_object()) {
        const auto it = m.find(k);
        if (it != m.end() && it->is_object()) {
            return *it;
        }
    }
    return json::object();
}

json j_list(const json & m, const std::string & k) {
    if (m.is_object()) {
        const auto it = m.find(k);
        if (it != m.end() && it->is_array()) {
            return *it;
        }
    }
    return json::array();
}

std::string first_of(const std::vector<std::string> & vals) {
    for (const auto & v : vals) {
        if (!v.empty()) {
            return v;
        }
    }
    return "";
}

bool file_exists(const std::string & p) {
    std::error_code ec;
    return !p.empty() && fs::is_regular_file(p, ec);
}

std::string read_file(const std::string & p, bool & ok) {
    std::ifstream in(fs::path(p), std::ios::binary);
    if (!in) {
        ok = false;
        return "";
    }
    ok = true;
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

double now_seconds() {
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}

// exec.Command(...).CombinedOutput(), which is what cmds.go reads back from
// tailscale when a funnel call fails.
std::pair<std::string, bool> combined_output(const std::vector<std::string> & argv) {
    std::vector<const char *> cargv;
    cargv.reserve(argv.size() + 1);
    for (const auto & a : argv) {
        cargv.push_back(a.c_str());
    }
    cargv.push_back(nullptr);

    subprocess_s proc{};
    const int    options = subprocess_option_combined_stdout_stderr | subprocess_option_no_window |
                        subprocess_option_inherit_environment;
    if (subprocess_create(cargv.data(), options, &proc) != 0) {
        return {"", false};
    }
    struct Closer {
        subprocess_s * p;
        ~Closer() { subprocess_destroy(p); }
    } closer{&proc};

    std::string out;
    if (FILE * f = subprocess_stdout(&proc)) {
        char   buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
            out.append(buf, n);
        }
    }
    int code = -1;
    subprocess_join(&proc, &code);
    return {out, code == 0};
}

// ------------------------------------------------------------ the server

void need_server(ApiClient & api) {
    if (api.up()) {
        return;
    }
    std::fprintf(stderr, "llmash isn't running at %s.\nStart it with:  %s start\n", api.host().c_str(),
                 prog().c_str());
    throw CliExit(1);
}

// run.go's showModel: the model's /api/show document and the status it came
// back with.
std::pair<json, int> show_model(ApiClient & api, const std::string & name) {
    const json body = json{{"model", name}};
    ApiResult  r;
    const json d = api.call_json("POST", "/api/show", &body, 60, r);
    if (!r.ok) {
        die("Error: " + r.error);
    }
    return {d, r.status};
}

// net/http's Response.Status ("404 Not Found"), which cmdStop falls back to
// when the server sends no "error" field of its own.
std::string status_line(int code) {
    static const std::map<int, const char *> texts{
        {200, "OK"},          {201, "Created"},      {202, "Accepted"},         {204, "No Content"},
        {400, "Bad Request"}, {401, "Unauthorized"}, {403, "Forbidden"},        {404, "Not Found"},
        {405, "Method Not Allowed"},                 {409, "Conflict"},         {413, "Request Entity Too Large"},
        {429, "Too Many Requests"},                  {500, "Internal Server Error"},
        {501, "Not Implemented"},                    {502, "Bad Gateway"},      {503, "Service Unavailable"},
        {504, "Gateway Timeout"}};
    const auto it = texts.find(code);
    return std::to_string(code) + (it == texts.end() ? "" : std::string(" ") + it->second);
}

std::string arg0(const std::vector<std::string> & args) { return args.empty() ? std::string() : args[0]; }

// ----------------------------------------------------- list / ps plumbing

// The server keeps the finished tables in cache\ beside a heartbeat; while
// the heartbeat is fresh the file is the answer and no socket is opened.
bool cached_table(const Config & cfg, const std::string & name, std::string & out) {
    std::error_code ec;
    const fs::path  alive = fs::path(cfg.root) / "cache" / "alive";
    const auto      mtime = fs::last_write_time(alive, ec);
    if (ec) {
        return false;
    }
    const auto age = std::chrono::duration_cast<std::chrono::seconds>(fs::file_time_type::clock::now() - mtime);
    if (age > std::chrono::seconds(15)) {
        return false;
    }
    bool              ok   = false;
    const std::string text = read_file((fs::path(cfg.root) / "cache" / name).string(), ok);
    if (!ok || text.empty()) {
        return false;
    }
    out = text;
    return true;
}

// The pre-rendered table, or false if this server doesn't serve one (an
// actual ollama, say), in which case the caller renders it itself.
bool server_table(ApiClient & api, const std::string & path) {
    const ApiResult r = api.call("GET", path, nullptr, 60);
    if (!r.ok) {
        need_server(api);
        die("error: " + r.error);
    }
    if (r.status != 200 || !has_prefix(r.body, "NAME")) {
        return false;
    }
    std::fputs(r.body.c_str(), stdout);
    return true;
}

std::string short12(const std::string & digest) {
    std::string d = digest;
    if (has_prefix(d, "sha256:")) {
        d = d.substr(7);
    }
    if (d.size() > 12) {
        d = d.substr(0, 12);
    }
    return d;
}

// ------------------------------------------------------------ show blocks

std::vector<std::vector<std::string>> head_lines(const std::string & s, int n) {
    std::vector<std::vector<std::string>> rows;
    int                                   count = 0;
    for (const auto & ln : split_lines(s)) {
        const std::string text = trim(ln);
        if (text.empty()) {
            continue;
        }
        count++;
        if (n < 0 || count <= n) {
            rows.push_back({"", text});
        }
    }
    if (n >= 0 && count > n) {
        rows.push_back({"", "..."});
    }
    return rows;
}

// ------------------------------------------------------------ pull events

// A spinner for each status, a bar for each layer, redrawn in place.
class PullProgress {
public:
    void status(const std::string & s) {
        if (s == last_status_) {
            return;
        }
        last_status_ = s;
        if (spinner_) {
            spinner_->stop();
        }
        spinner_ = std::make_shared<ProgSpinner>(s);
        prog_.add(spinner_);
    }

    void layer(const std::string & digest, const std::string & label, ProgUnit unit, int64_t completed,
               int64_t total) {
        std::string name = trim(digest);
        if (has_prefix(digest, "sha256:")) {
            name = trim(digest.substr(7));
            if (name.size() > 12) {
                name = name.substr(0, 12);
            }
        }
        auto it = bars_.find(digest);
        if (it == bars_.end()) {
            if (spinner_) {
                spinner_->stop();
                spinner_.reset();
                last_status_.clear();
            }
            auto bar = std::make_shared<ProgBar>(label.empty() ? "pulling " + name + "..." : label, total, completed,
                                                 unit);
            prog_.add(bar);
            it = bars_.emplace(digest, bar).first;
        }
        it->second->set(completed);
    }

    void finish() { prog_.stop(); }

private:
    Progress                                             prog_;
    std::string                                          last_status_;
    std::shared_ptr<ProgSpinner>                         spinner_;
    std::map<std::string, std::shared_ptr<ProgBar>>      bars_;
};

// Returns the name the server filed the model under, which for a Hugging Face
// repository is not the name that was asked for.
std::string pull_stream(ApiClient & api, const json & body) {
    PullProgress p;
    std::string  failed;
    std::string  err;
    std::string  stored;
    const bool   ok = api.stream("/api/pull", body, [&](const json & ev) {
        const std::string e = j_str(ev, "error");
        if (!e.empty()) {
            failed = e;
            return false;
        }
        if (const std::string m = j_str(ev, "model"); !m.empty()) {
            stored = m;
        }
        const std::string digest = j_str(ev, "digest");
        if (!digest.empty()) {
            const int64_t completed = static_cast<int64_t>(j_num(ev, "completed"));
            if (completed == 0) {
                return true; // the server's size announcement, before any bytes
            }
            const ProgUnit unit = j_str(ev, "unit") == "count" ? ProgUnit::Count : ProgUnit::Bytes;
            p.layer(digest, j_str(ev, "label"), unit, completed, static_cast<int64_t>(j_num(ev, "total")));
            return true;
        }
        const std::string st = j_str(ev, "status");
        if (!st.empty()) {
            p.status(st);
        }
        return true;
    }, err);
    p.finish();
    if (!failed.empty()) {
        std::fprintf(stderr, "Error: %s\n", failed.c_str());
        throw CliExit(1);
    }
    if (!ok) {
        die("Error: " + err);
    }
    return stored;
}

// The server owns the model store, so it does the copying and quantizing;
// this side reads the Modelfile and prints what the server reports.
void stream_statuses(ApiClient & api, const std::string & path, const json & body) {
    std::string err;
    bool        bailed = false;
    const bool  ok     = api.stream(path, body, [&](const json & ev) {
        const std::string e = j_str(ev, "error");
        if (!e.empty()) {
            std::fprintf(stderr, "%s\n", e.c_str());
            bailed = true;
            return false;
        }
        const std::string s = j_str(ev, "status");
        if (!s.empty() && s != "success") {
            std::printf("%s\n", s.c_str());
        }
        return true;
    }, err);
    if (bailed) {
        throw CliExit(1);
    }
    if (!ok) {
        die("error: " + err);
    }
}

// ------------------------------------------------------------ build picker

std::string pad_to(const std::string & s, int width, bool left_align) {
    const int n = width - static_cast<int>(s.size());
    if (n <= 0) {
        return s;
    }
    return left_align ? s + std::string(static_cast<size_t>(n), ' ') : std::string(static_cast<size_t>(n), ' ') + s;
}

// chooseBuild lists a repository's builds and, when it ships them, its MTP
// heads, and asks for one of each.
bool is_rco(const std::string & name) {
    const std::string u = upper(name);
    return u.rfind("RCO", 0) == 0;
}

const char kRcoPitch[] = "3 bits, one type per tensor";

// NVFP4 or MXFP4, MXFP4_MOE included
bool is_fp4(const std::string & name) {
    const std::string u = upper(name);
    return u.find("NVFP4") != std::string::npos || u.find("MXFP4") != std::string::npos;
}

// An MLX 4-bit build, repacked here for the A4T kernels
bool is_mlx4(const std::string & name) { return equal_fold(name, "MLX4"); }

// A 4-bit format offered from another repository: never a GSQ-RCO build, never the large one
bool is_4bit_format(const std::string & name) { return is_fp4(name) || is_mlx4(name); }

// The one choice that costs bandwidth and minutes, so it is confirmed.
bool confirm_custom(const QuantInfo & custom, const std::vector<QuantInfo> & plain, const std::string & source) {
    const QuantInfo * ref = nearest_by_size(plain, custom.size);

    std::printf("\n  %s%s is quantized here from the repository's %s, read a piece at%s\n", kDim, custom.name.c_str(),
                source.empty() ? "widest build" : source.c_str(), kReset);
    std::printf("  %sa time, so only the result is written to disk.%s\n\n", kDim, kReset);
    if (const double src_bits = bits_of(source); src_bits > 0 && src_bits < 6.0) {
        std::printf("  %sThe widest build here is a %s. Under a Q6 the source has already lost%s\n", kBold,
                    source.c_str(), kReset);
        std::printf("  %swhat this is trying to keep, so expect a high loss against the original.%s\n\n", kBold,
                    kReset);
    }
    const std::vector<std::string> rows = tradeoff_rows(custom, ref);
    for (size_t i = 0; i < rows.size(); i++) {
        std::printf("  %s%s%s\n", i == 1 ? kBold : kDim, rows[i].c_str(), kReset);
    }
    if (ref != nullptr && ref->size > 0 && custom.fetch > 0) {
        std::printf("\n  %s%.1fx the download and a few minutes of this machine's CPU, for a file that%s\n", kDim,
                    static_cast<double>(custom.fetch) / static_cast<double>(ref->size), kReset);
        std::printf("  %sholds more of the model than any published build its size.%s\n", kDim, kReset);
    }
    std::printf("\n  %sBits go where they change the answer; this one is %s.%s\n", kDim,
                rco_pitch_text(rco_bpw_of_quant(custom.name)).c_str(), kReset);
    std::printf("  %sAssembled here; not the published GSQ-RCO build.%s\n\n", kDim, kReset);
    return ask_yes("Build it?");
}

// A custom build is a target width, not one build, so choosing it opens them.
std::string choose_width(const std::vector<QuantInfo> & custom, const std::vector<QuantInfo> & plain,
                         const std::string & start, const std::string & source) {
    std::vector<QuantInfo> rungs = custom;
    std::sort(rungs.begin(), rungs.end(), [](const QuantInfo & a, const QuantInfo & b) { return a.size < b.size; });
    Menu menu;
    menu.question = "How small?";
    menu.esc      = "back";
    for (size_t i = 0; i < rungs.size(); i++) {
        // every rung is read from the same source, so the bandwidth is the same
        // on all of them; what separates them is the size kept and the quality
        menu.rows.push_back(pad_to(rco_row_label(rungs[i].name), 8, true) + " " +
                            pad_to("about " + human_bytes(rungs[i].size), 13, true));
        menu.notes.push_back(rco_pitch_text(rco_bpw_of_quant(rungs[i].name)));
        menu.answers.push_back(rungs[i].name);
        if (equal_fold(rungs[i].name, start)) {
            menu.cursor = static_cast<int>(i);
        }
    }
    for (;;) {
        const int n = choose(menu);
        if (n < 0) {
            return "";
        }
        menu.cursor = n;
        if (confirm_custom(rungs[static_cast<size_t>(n)], plain, source)) {
            return rungs[static_cast<size_t>(n)].name;
        }
    }
}

BuildChoice choose_build(ApiClient & api, const std::string & model, std::string quant,
                          const std::optional<QuantInfo> & registry_build, const std::string & title) {
    BuildChoice     choice;
    ApiResult       r;
    const json      d = api.call_json("GET", "/api/quants?repo=" + url_query_escape(model), nullptr, 120, r);
    const bool      have = r.ok && r.status == 200;
    const std::string repo       = have ? j_str(d, "repo") : model;
    const std::string rco_source = have ? j_str(d, "rco_source") : "";
    const std::string from       = have ? j_str(d, "from") : "";
    if (!from.empty()) {
        choice.repo = "hf:" + repo;
    }
    const std::string head = from.empty() ? title : "Which build of " + repo + "?";
    if (!from.empty()) {
        std::printf("%s%s holds no GGUF build, so these are %s's%s\n", kDim, from.c_str(), repo.c_str(), kReset);
    }

    // a GSQ-RCO repository's own builds are what it is for, whatever their files are called
    const bool gsq_repo = lower(repo).find("gsq-rco") != std::string::npos;
    const auto own_gsq_build = [&](const QuantInfo & q) {
        return q.repo.empty() && !is_4bit_format(q.name) && !is_rco(q.name) &&
               (gsq_repo || lower(q.name).find("gsq-rco") != std::string::npos);
    };
    std::vector<QuantInfo> quants, plain, custom, published, own_gsq;
    if (have) {
        for (const auto & q : j_list(d, "quants")) {
            QuantInfo qi;
            qi.name  = j_str(q, "name");
            qi.size  = static_cast<int64_t>(j_num(q, "size"));
            qi.files = static_cast<int>(j_num(q, "files"));
            qi.fetch = static_cast<int64_t>(j_num(q, "fetch"));
            qi.repo  = j_str(q, "repo");
            quants.push_back(qi);
            if (!qi.repo.empty() && !is_4bit_format(qi.name)) {
                published.push_back(qi);  // a GSQ-RCO build from elsewhere
            } else if (own_gsq_build(qi)) {
                own_gsq.push_back(qi);
            } else {
                (is_rco(qi.name) ? custom : plain).push_back(qi);
            }
        }
    }
    choice.quant = quant;

    // The width the sizes offer, with the rest behind it. The list comes back
    // sorted by size, so the default is found by name rather than position.
    std::optional<QuantInfo> offered;
    for (const QuantInfo & q : custom) {
        if (equal_fold(q.name, rco_quant_name(rco::DEFAULT_BPW))) {
            offered = q;
        }
    }
    if (!offered && !custom.empty()) {
        offered = custom[custom.size() / 2];
    }

    // One list ordered by what each leaves on disk, so it reads as a ladder
    // with the custom build at its own size. A registry build goes last.
    struct Row {
        std::string text;
        std::string quant;
        int64_t     size     = 0;
        bool        registry = false;
        std::string repo;  // set for a build that lives in another repository
        bool        gsq = false;
    };
    std::vector<Row> basic, full;
    for (const QuantInfo & q : own_gsq) {
        basic.push_back(Row{build_row("rco", q, gsq_desc(q.name)), q.name, q.size, false, "", true});
    }
    // the published GSQ-RCO build nearest the custom one's size, when there is one
    if (!published.empty()) {
        const int64_t want = offered ? offered->size : 0;
        const QuantInfo * best = nullptr;
        for (const QuantInfo & q : published) {
            if (best == nullptr || std::llabs(q.size - want) < std::llabs(best->size - want)) {
                best = &q;
            }
        }
        basic.push_back(Row{build_row("rco", *best, gsq_desc(best->name)), best->name, best->size, false, best->repo});
    }
    if (offered) {
        basic.push_back(Row{build_row("custom", *offered, kRcoPitch), offered->name, offered->size, false});
    }
    if (plain.size() > 1) {
        const bool            fp4 = have && d.value("fp4", false);
        const Tiers           t   = tiers_of(plain, fp4);
        std::set<std::string> shown;  // a build is listed once, under the first label that fits it
        const auto            add = [&](const char * label, const QuantInfo & q) {
            if (shown.insert(lower(q.name) + "@" + q.repo).second) {
                const bool nvfp = equal_fold(q.name, "NVFP4");
                basic.push_back(Row{build_row(label, q, nvfp ? "NVFP4, FP8 quality" : is_mlx4(q.name) ? "MLX 4-bit, A4T kernels" : ""),
                                    q.name, q.size, false, q.repo});
            }
        };
        add("medium", plain[static_cast<size_t>(t.medium)]);
        // an FP4 build is never the large one: with nothing wider than medium there is no large row
        if (!is_4bit_format(plain[static_cast<size_t>(t.large)].name)) {
            add("large", plain[static_cast<size_t>(t.large)]);
        }
    } else {
        for (const auto & q : plain) {
            basic.push_back(Row{build_row("", q, ""), q.name, q.size, false});
        }
    }
    std::stable_sort(basic.begin(), basic.end(), [](const Row & a, const Row & b) { return a.size < b.size; });
    for (const auto & q : quants) {
        const bool own  = own_gsq_build(q);
        const bool gsq  = own || (!q.repo.empty() && !is_4bit_format(q.name));
        const bool nvfp = equal_fold(q.name, "NVFP4");
        full.push_back(Row{build_row(gsq ? "rco" : "", q,
                                     gsq ? gsq_desc(q.name) : nvfp ? "NVFP4, FP8 quality" : is_mlx4(q.name) ? "MLX 4-bit, A4T kernels" : ""),
                           q.name, q.size, false, q.repo, own});
    }
    if (registry_build) {
        const Row own{build_row("ollama", *registry_build, ""), "", registry_build->size, true};
        basic.push_back(own);
        full.push_back(own);
    }
    if (basic.size() < 2) {
        return choice; // one build is not a choice
    }

    const auto menu_of = [&](const std::vector<Row> & rows, bool all, int cursor) {
        Menu m;
        m.question = all ? "Which build of " + repo + "? (every build)" : head;
        m.cursor   = cursor;
        m.keys     = {{'a', all ? "fewer builds" : "all builds"}};
        for (const Row & r : rows) {
            m.rows.push_back(r.text);
            m.answers.push_back(r.registry ? "the Ollama build" : r.quant);
        }
        return m;
    };
    const auto find_row = [](const std::vector<Row> & rows, const std::string & want) {
        for (size_t i = 0; i < rows.size(); i++) {
            if (equal_fold(rows[i].quant, want)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };

    // the published rco build when there is one, else the custom one, else the largest
    // the repository's own GSQ-RCO build, else a published one, else the custom one, else the largest; an FP4 build
    // borrowed from elsewhere is offered, not chosen for you
    const auto default_row = [&]() {
        for (size_t i = 0; i < basic.size(); i++) {
            if (basic[i].gsq) return static_cast<int>(i);
        }
        for (size_t i = 0; i < basic.size(); i++) {
            if (!basic[i].repo.empty() && !is_4bit_format(basic[i].quant)) return static_cast<int>(i);
        }
        for (size_t i = 0; i < basic.size(); i++) {
            if (is_rco(basic[i].quant)) return static_cast<int>(i);
        }
        return static_cast<int>(basic.size()) - (registry_build ? 2 : 1);
    };
    bool showing_all = !quant.empty() && find_row(basic, quant) < 0;
    int  cursor      = showing_all ? std::max(find_row(full, quant), 0)
                                   : (quant.empty() ? default_row() : std::max(find_row(basic, quant), 0));
    for (;;) {
        const std::vector<Row> & rows = showing_all ? full : basic;
        const int                n    = choose(menu_of(rows, showing_all, cursor));
        if (n == -1) {
            throw CliExit(1);
        }
        if (n < -1) {
            const std::string at = cursor < static_cast<int>(rows.size()) ? rows[static_cast<size_t>(cursor)].quant : "";
            showing_all          = !showing_all;
            cursor               = std::max(find_row(showing_all ? full : basic, at), 0);
            continue;
        }
        const Row & picked = rows[static_cast<size_t>(n)];
        if (is_rco(picked.quant) && !custom.empty()) {
            const std::string width = choose_width(custom, plain, picked.quant, rco_source);
            if (width.empty()) {
                cursor = n;
                continue;
            }
            choice.quant    = width;
            choice.registry = false;
            break;
        }
        choice.quant    = picked.quant;
        choice.registry = picked.registry;
        if (!picked.repo.empty()) {
            choice.repo = "hf:" + picked.repo;
        }
        break;
    }
    if (choice.registry) {
        return choice;
    }

    const json heads = j_list(d, "mtp");
    if (heads.empty()) {
        return choice;
    }
    std::vector<std::string> names;
    std::vector<int64_t>     sizes;
    for (const auto & h : heads) {
        names.push_back(j_str(h, "name"));
        sizes.push_back(static_cast<int64_t>(j_num(h, "size")));
    }
    int def = 0;
    for (const auto & want : {choice.quant, std::string("Q8_0"), std::string("BF16")}) {
        int found = -1;
        for (size_t i = 0; i < names.size(); i++) {
            if (equal_fold(quant_tag(names[i]), want)) {
                found = static_cast<int>(i);
            }
        }
        if (found >= 0) {
            def = found;
            break;
        }
    }
    Menu menu;
    menu.question = "Which MTP head?";
    menu.cursor   = def;
    menu.esc      = "none";
    size_t width  = 0;
    for (const std::string & n : names) {
        width = std::max(width, n.size());
    }
    for (size_t i = 0; i < names.size(); i++) {
        menu.rows.push_back(pad_to(names[i], static_cast<int>(width), true) + "  " + pad_to(human_bytes(sizes[i]), 8, false));
        menu.notes.push_back(static_cast<int>(i) == def ? "suggested" : "");
        menu.answers.push_back(names[i]);
    }
    menu.rows.push_back("none");
    menu.notes.push_back("keep the self-speculation it has");
    const int n = choose(menu);
    if (n >= 0 && n < static_cast<int>(names.size())) {
        choice.mtp = names[static_cast<size_t>(n)];
    }
    return choice;
}

// ------------------------------------------------------------- drafters

std::optional<Model> model_for(ApiClient & api, const std::string & name, bool * missing = nullptr) {
    auto [info, code] = show_model(api, name);
    if (code != 200) {
        if (missing != nullptr) {
            *missing = true;
        }
        return std::nullopt;
    }
    std::string gguf = j_str(info, "modelfile");
    if (has_prefix(gguf, "FROM ")) {
        gguf = gguf.substr(5);
    }
    if (!file_exists(gguf)) {
        return std::nullopt;
    }
    Model m;
    m.name    = first_of({j_str(info, "name"), name});
    m.path    = gguf;
    m.has_mtp = info.is_object() && info.value("mtp", false);  // known here, so the file need not be opened
    return m;
}

void say_line(const std::string & line) { std::printf("%s\n", line.c_str()); }

// Downloads behind one progress bar; the installed path, or "" with err set.
std::string install_draft_shown(const Model & m, const DraftCand & c, const Config & cfg, std::string & err) {
    if (c.kind == nullptr) {
        err = "no drafter kind on the candidate";
        return "";
    }
    if (const std::string dest = draft_path(m, *c.kind, cfg); file_exists(dest)) {
        return dest;
    }
    Progress          p;
    const std::string what = c.embedded ? "the MTP head from " + fs::path(c.file).filename().string()
                                        : fs::path(c.file).filename().string();
    const auto        bar  = std::make_shared<ProgBar>("pulling " + what + ":", c.fetch > 0 ? c.fetch : c.size, 0);
    p.add(bar);
    const std::string path = install_draft(m, c, cfg, [&](int64_t done) { bar->set(done); }, err);
    p.stop();
    return path;
}

void say_where(ApiClient & api, const std::string & name) {
    if (name.empty()) {
        return;
    }
    bool                       missing = false;
    const std::optional<Model> m       = model_for(api, name, &missing);
    if (missing) {
        return;
    }
    std::printf("\n  %s%s%s\n", kBold, name.c_str(), kReset);
    if (m) {
        std::printf("  %s%s%s\n", kDim, m->path.c_str(), kReset);
    }
    std::printf("  %s%s run %s%s\n", kDim, prog().c_str(), name.c_str(), kReset);
}

// The drafters that fit as a menu: kind, repository, what comes down, and a last row for none. The candidate's index,
// or -1 for none.
int pick_drafter(const std::string & question, const std::vector<DraftCand> & fit) {
    size_t width = 0;
    for (const DraftCand & c : fit) {
        width = std::max(width, c.repo.size());
    }
    Menu menu;
    menu.question = question;
    menu.esc      = "none";
    for (const DraftCand & c : fit) {
        const std::string kind = c.kind != nullptr ? c.kind->name : "draft";
        menu.rows.push_back(pad_to(kind, 7, true) + " " + pad_to(c.repo, static_cast<int>(width), true) + " " +
                            pad_to(human_bytes(c.fetch > 0 ? c.fetch : c.size), 9, false));
        menu.notes.push_back(std::string(c.embedded ? "head only" : "") + (c.embedded && !c.via.empty() ? ", " : "") +
                             (c.via.empty() ? "" : "trained on " + c.via));
        menu.answers.push_back(c.repo);
    }
    menu.rows.push_back(pad_to("none", 7, true));
    menu.notes.push_back("keep the self-speculation it has");
    const int n = choose(menu);
    return n >= 0 && n < static_cast<int>(fit.size()) ? n : -1;
}

// Runs at the end of a pull, and says nothing when there is nothing to offer.
void offer_draft(ApiClient & api, const std::string & name, bool yes) {
    if (!yes && (!is_console_stdin() || !is_console_stdout())) {
        return;
    }
    const Config               cfg = load_config();
    const std::optional<Model> m   = model_for(api, name);
    if (!m || !has_own_drafter(*m, cfg).empty()) {
        return;
    }
    std::printf("\n%slooking for a draft model...%s ", kDim, kReset);
    std::fflush(stdout);
    const std::vector<DraftCand> cands = find_drafters(*m, false, nullptr, 20);
    if (cands.empty()) {
        std::printf("%snone found in twenty seconds; `%s pulldraft %s` looks longer%s\n", kDim, prog().c_str(),
                    name.c_str(), kReset);
        return;
    }
    std::vector<DraftCand> fit;
    for (DraftCand c : cands) {
        if (fits_target(*m, c).empty()) {
            fit.push_back(c);
        }
        if (fit.size() == 4) {
            break;
        }
    }
    if (fit.empty()) {
        std::printf("%snone that fit these weights%s\n", kDim, kReset);
        return;
    }
    if (!yes) {
        std::printf("\n%sa drafter usually makes this model meaningfully faster%s\n", kDim, kReset);
    }
    const int n = yes ? 0 : pick_drafter("Install which drafter?", fit);
    if (n < 0) {
        std::printf("  skipped. `%s pulldraft %s` does it later.\n", prog().c_str(), name.c_str());
        return;
    }
    std::string       err;
    const std::string path = install_draft_shown(*m, fit[static_cast<size_t>(n)], cfg, err);
    if (path.empty()) {
        std::printf("  could not install it: %s\n", err.c_str());
        return;
    }
    std::printf("  installed as %s\n", fs::path(path).filename().string().c_str());
}

// ---------------------------------------------------------------- link

int funnel_port() { return env_int("LLMASH_FUNNEL_PORT", 8443); }

std::string tailscale_exe() {
    for (const char * p : {"C:\\Program Files\\Tailscale\\tailscale.exe",
                           "C:\\Program Files (x86)\\Tailscale\\tailscale.exe"}) {
        if (file_exists(p)) {
            return p;
        }
    }
    return which_exe("tailscale");
}

std::string link_file(const Config & cfg) { return (fs::path(cfg.root) / "link.json").string(); }

json read_link(const Config & cfg) {
    bool              ok = false;
    const std::string b  = read_file(link_file(cfg), ok);
    if (!ok) {
        return json::object();
    }
    json d = json::parse(b, nullptr, false);
    return d.is_object() ? d : json::object();
}

void write_link(const Config & cfg, const json & d) {
    write_private_file(fs::path(link_file(cfg)), d.dump(2));
}

std::string tailnet_name(const std::string & ts) {
    const ProcessResult r = run_hidden({ts, "status", "--json"}, nullptr, true, true);
    if (!r.started || r.exit_code != 0) {
        return "";
    }
    const json st = json::parse(r.out, nullptr, false);
    if (!st.is_object()) {
        return "";
    }
    std::string dns = j_str(j_sub(st, "Self"), "DNSName");
    while (!dns.empty() && dns.back() == '.') {
        dns.pop_back();
    }
    return dns;
}

void report_copy(bool ok, const std::string & what) {
    if (ok) {
        std::printf("%s\xe2\x9c\x93%s %s\n", kGreen, kReset, what.c_str());
    } else {
        std::printf("%s\xe2\x9c\x97 could not copy it%s\n", kDim, kReset);
    }
}

// ------------------------------------------------------------- uninstall

// Commands the installer puts on PATH. `llamash` was this project's old
// name and is only here so an uninstall clears it.
const char * const kShimNames[] = {"llmash", "ollama", "llamash"};

int stop_server(const Config & cfg) {
    // The server records its own id; llama-server children go with it, and
    // anything of ours still running out of the install root follows.
    int killed = 0;
    const unsigned long pid = read_pid_file(cfg.root);
    if (pid_alive(pid)) {
        killed += kill_tree(pid, runtime_process_names());
    }
    remove_pid_file(cfg.root);
    for (const RunningProcess & p : processes_under(cfg.root)) {
        if ((p.name == llmash_daemon_exe() || p.name == llmash_exe() || p.name == llama_server_exe()) &&
            p.pid != current_pid() && kill_pid(p.pid)) {
            killed++;
        }
    }
    return killed;
}


// ----------------------------------------------------------- flag shapes

struct ShowOpts {
    std::string model;
    bool        modelfile = false, tmpl = false, parameters = false, system = false, lic = false, verbose = false;
};

ShowOpts parse_show(const std::vector<std::string> & args) {
    const ParsedArgs o = parse_simple(
        args, {"--modelfile", "--template", "--parameters", "--system", "--license", "-v", "--verbose"}, {});
    if (o.pos.empty()) {
        die("Error: requires at least 1 arg(s), only received 0");
    }
    ShowOpts s;
    s.model      = o.pos[0];
    s.modelfile  = o.has_flag("--modelfile");
    s.tmpl       = o.has_flag("--template");
    s.parameters = o.has_flag("--parameters");
    s.system     = o.has_flag("--system");
    s.lic        = o.has_flag("--license");
    s.verbose    = o.has_flag("-v") || o.has_flag("--verbose");
    return s;
}

} // namespace

// How a GSQ-RCO build reads in the list: "GSQ-RCO IQ3_S" for a build named by its type, "GSQ-RCO 3.5" for a
// file named by its width (MiMo-V2.6-9B-gsq-rco-3p5-q4io), rather than the whole file name.
std::string gsq_desc(const std::string & name) {
    static const std::regex width(R"(rco[-_](\d+)(?:p(\d+)|\.(\d+))?)", std::regex::icase);
    std::smatch             m;
    if (std::regex_search(name, m, width)) {
        const std::string frac = m[2].matched ? m[2].str() : m[3].str();
        return "GSQ-RCO " + m[1].str() + (frac.empty() ? "" : "." + frac);
    }
    return "GSQ-RCO " + name;
}


// ============================================================== public API

void                set_prog(const std::string & p) { g_prog = p.empty() ? "llmash" : p; }
const std::string & prog() { return g_prog; }

[[noreturn]] void die(const std::string & message) {
    std::fprintf(stderr, "%s\n", message.c_str());
    throw CliExit(1, message);
}

// ------------------------------------------------------------ arg parsing

bool ParsedArgs::has_flag(const std::string & name) const {
    return std::find(bool_flags_set.begin(), bool_flags_set.end(), name) != bool_flags_set.end();
}

bool ParsedArgs::has_val(const std::string & name) const {
    for (const auto & kv : vals) {
        if (kv.first == name) {
            return true;
        }
    }
    return false;
}

std::string ParsedArgs::val(const std::string & name) const {
    for (const auto & kv : vals) {
        if (kv.first == name) {
            return kv.second;
        }
    }
    return "";
}

ParsedArgs parse_simple(const std::vector<std::string> & args, const std::vector<std::string> & bool_flags,
                        const std::vector<std::string> & val_flags) {
    const std::set<std::string> bools(bool_flags.begin(), bool_flags.end());
    const std::set<std::string> vals(val_flags.begin(), val_flags.end());

    ParsedArgs o;
    for (size_t i = 0; i < args.size(); i++) {
        const std::string & t = args[i];
        if (!has_prefix(t, "-") || t == "-") {
            o.pos.push_back(t);
            continue;
        }
        std::string name    = t;
        std::string value;
        bool        has_value = false;
        const size_t eq       = t.find('=');
        if (eq != std::string::npos && eq > 0) {
            name      = t.substr(0, eq);
            value     = t.substr(eq + 1);
            has_value = true;
        }
        if (bools.count(name) != 0) {
            if (!o.has_flag(name)) {
                o.bool_flags_set.push_back(name);
            }
            continue;
        }
        if (vals.count(name) != 0) {
            if (!has_value) {
                if (i + 1 >= args.size()) {
                    die("Error: flag needs an argument: " + name);
                }
                value = args[++i];
            }
            bool replaced = false;
            for (auto & kv : o.vals) {
                if (kv.first == name) {
                    kv.second = value;
                    replaced  = true;
                    break;
                }
            }
            if (!replaced) {
                o.vals.emplace_back(name, value);
            }
            continue;
        }
        die("Error: unknown flag: '" + t + "'");
    }
    return o;
}

// ------------------------------------------------------- pure logic units

// The width a rung buys, and nothing more: what such a build scores has not
// been measured here, and the published GSQ-RCO figures are for other files.
std::string rco_pitch_text(double bpw) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%g bits a weight", bpw);
    return buf;
}

// The download is the only size known before the build runs, so it is the only
// one quoted; `what` describes a custom build in place of its file name.
std::string build_row(const std::string & label, const QuantInfo & q, const std::string & what) {
    const std::string desc = what.empty() ? q.name : what;
    std::string       row  = pad_to(label, 8, true) + " " + pad_to(desc, 21, true) + " " +
                      pad_to(human_bytes(q.fetch > 0 ? q.fetch : q.size), 8, false);
    return row + (q.fetch > 0 ? " bandwidth" : "");
}

// "rco 3" for RCO-3, "rco 2.4" for a rung of its own.
std::string rco_row_label(const std::string & quant) {
    const double bpw = rco_bpw_of_quant(quant);
    char         buf[16];
    std::snprintf(buf, sizeof(buf), "rco %g", bpw > 0 ? bpw : rco::DEFAULT_BPW);
    return buf;
}


const QuantInfo * nearest_by_size(const std::vector<QuantInfo> & plain, int64_t size) {
    const QuantInfo * best = nullptr;
    for (const QuantInfo & q : plain) {
        if (best == nullptr || std::llabs(q.size - size) < std::llabs(best->size - size)) {
            best = &q;
        }
    }
    return best;
}

namespace {

std::string bar_cells(int64_t value, int64_t of, int width) {
    const int   n = of > 0 ? static_cast<int>(static_cast<double>(value) / static_cast<double>(of) * width) : 0;
    std::string out;
    for (int i = 0; i < width; i++) {
        out += i < std::max(n, 1) ? "\xe2\x96\x88" : " ";
    }
    return out;
}

} // namespace

std::vector<std::string> tradeoff_rows(const QuantInfo & custom, const QuantInfo * ref) {
    // A published build downloads what it keeps; a custom one does not.
    const int64_t     down = custom.fetch > 0 ? custom.fetch : custom.size;
    const int64_t     top  = std::max(down, ref != nullptr ? ref->size : 0);
    const std::string head = pad_to("", 12, true) + "  " + std::string(20, ' ') + "  " +
                             pad_to("download", 9, false) + "  " + pad_to("on disk", 9, false);

    // the custom build's own size is a target the allocator lands near, so it
    // is quoted as one
    const auto row = [&](const std::string & name, int64_t bytes, int64_t kept, const char * about) {
        return pad_to(name, 12, true) + "  " + bar_cells(bytes, top, 20) + "  " + pad_to(human_bytes(bytes), 9, false) +
               "  " + pad_to(about + human_bytes(kept), 9, false);
    };
    std::vector<std::string> out{head, row(custom.name, down, custom.size, "~")};
    if (ref != nullptr) {
        out.push_back(row(ref->name, ref->size, ref->size, ""));
    }
    return out;
}

std::vector<std::string> tradeoff_note(const QuantInfo & custom, const QuantInfo * ref) {
    if (ref == nullptr || ref->size <= 0 || custom.fetch <= 0) {
        return {};
    }
    char times[16];
    std::snprintf(times, sizeof(times), "%.1f", static_cast<double>(custom.fetch) / static_cast<double>(ref->size));
    return {std::string(times) + "x the download and a few minutes of this machine's CPU. What that",
            "buys is a per-tensor mix rather than one type everywhere, so the same",
            "disk space holds more of the model than any published build its size."};
}

double bits_of(const std::string & quant_name) {
    const std::string up = upper(quant_name);
    if (up.find("F32") != std::string::npos) {
        return 32;
    }
    if (up.find("F16") != std::string::npos) {
        return 16;
    }
    static const std::regex re(R"((?:IQ|Q|TQ)([1-8]))");
    std::smatch             m;
    if (!std::regex_search(up, m, re)) {
        return 0;
    }
    double b = static_cast<double>(m[1].str()[0] - '0');
    if (up.find("_K") != std::string::npos || up.find("XL") != std::string::npos) {
        b += 0.5;
    }
    return b;
}

Tiers tiers_of(const std::vector<QuantInfo> & quants) {
    return tiers_of(quants, false);
}

Tiers tiers_of(const std::vector<QuantInfo> & quants, bool fp4) {
    const auto find = [&](const std::vector<std::string> & names) {
        for (const auto & want : names) {
            for (size_t i = 0; i < quants.size(); i++) {
                if (equal_fold(quants[i].name, want)) {
                    return static_cast<int>(i);
                }
            }
        }
        return -1;
    };
    const auto by_bits = [&](double min, double max, bool smallest) {
        int best = -1;
        for (size_t i = 0; i < quants.size(); i++) {
            const double b = bits_of(quants[i].name);
            if (b < min || b > max) {
                continue;
            }
            if (best < 0 || (smallest && quants[i].size < quants[static_cast<size_t>(best)].size) ||
                (!smallest && quants[i].size > quants[static_cast<size_t>(best)].size)) {
                best = static_cast<int>(i);
            }
        }
        return best;
    };

    Tiers     t;
    const int n = static_cast<int>(quants.size());
    t.large     = find({"Q8_0", "Q6_K", "UD-Q8_K_XL", "UD-Q6_K_XL", "Q5_K_M"});
    if (t.large < 0) {
        t.large = by_bits(5, 8.5, false);
        if (t.large < 0) {
            t.large = n - 1;
        }
    }
    // the FP4 build is the medium one: NVFP4 on Blackwell, which runs it natively, MXFP4 on any other card; the
    // other format takes the slot when the first has no build, since every card runs both
    const auto fp4_build = [&](const char * prefix) {
        for (size_t i = 0; i < quants.size(); i++) {
            if (upper(quants[i].name).rfind(prefix, 0) == 0) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };
    // MXFP4 is the medium build on every card; an MLX4 build (listed only where the A4T kernels run) stands in for it,
    // NVFP4 never does
    (void) fp4;
    t.medium = fp4_build("MXFP4");
    if (t.medium < 0) {
        t.medium = find({"MLX4"});
    }
    if (t.medium < 0) {
        t.medium = find({"Q4_K_M", "UD-Q4_K_XL", "Q4_K_S", "IQ4_XS", "IQ4_NL", "Q4_0", "Q5_K_S"});
    }
    if (t.medium < 0) {
        t.medium = by_bits(4, 5.5, false);
        if (t.medium < 0) {
            t.medium = n / 2;
        }
    }
    // IQ4_XS first: it is the smallest build still worth running, and the
    // 3-bit uniforms below it are what the computed allocation replaces.
    t.tiny = find({"IQ4_XS", "UD-IQ4_XS", "IQ4_NL", "Q3_K_M", "UD-Q3_K_XL", "IQ3_M", "IQ3_XS", "Q3_K_S",
                   "IQ3_XXS", "UD-IQ3_XXS"});
    if (t.tiny < 0) {
        t.tiny = by_bits(2.5, 3.9, true);
        if (t.tiny < 0) {
            t.tiny = 0;
        }
    }
    return t;
}


bool is_hf_ref(const std::string & model_ref) {
    for (const char * p : {"hf:", "hf.co/", "huggingface.co/"}) {
        if (has_prefix(model_ref, p)) {
            return true;
        }
    }
    return false;
}

std::string url_query_escape(const std::string & s) {
    static const char * hex = "0123456789ABCDEF";
    std::string         out;
    out.reserve(s.size());
    for (const unsigned char c : s) {
        if (std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else if (c == ' ') {
            out.push_back('+');
        } else {
            out.push_back('%');
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 0x0F]);
        }
    }
    return out;
}

std::string base64_url_encode(const unsigned char * data, size_t len) {
    static const char * alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::string         out;
    out.reserve((len * 4 + 2) / 3);
    size_t i = 0;
    for (; i + 3 <= len; i += 3) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) | (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        out.push_back(alphabet[(v >> 18) & 0x3F]);
        out.push_back(alphabet[(v >> 12) & 0x3F]);
        out.push_back(alphabet[(v >> 6) & 0x3F]);
        out.push_back(alphabet[v & 0x3F]);
    }
    const size_t rest = len - i;
    if (rest == 1) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(alphabet[(v >> 18) & 0x3F]);
        out.push_back(alphabet[(v >> 12) & 0x3F]);
    } else if (rest == 2) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) | (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(alphabet[(v >> 18) & 0x3F]);
        out.push_back(alphabet[(v >> 12) & 0x3F]);
        out.push_back(alphabet[(v >> 6) & 0x3F]);
    }
    return out;
}

bool path_under(const std::string & path, const std::string & dir) {
    if (path.empty() || dir.empty()) {
        return false;
    }
    const fs::path rel = fs::path(path).lexically_normal().lexically_relative(fs::path(dir).lexically_normal());
    if (rel.empty()) {
        return false;
    }
    return rel.native().rfind(fs::path("..").native(), 0) != 0;
}

bool port_open(int port) {
#ifdef _WIN32
    struct WsaGuard {
        bool ok = false;
        WsaGuard() {
            WSADATA d;
            ok = WSAStartup(MAKEWORD(2, 2), &d) == 0;
        }
        ~WsaGuard() {
            if (ok) {
                WSACleanup();
            }
        }
    } wsa;
    if (!wsa.ok) {
        return false;
    }

    const SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) {
        return false;
    }
    struct SockGuard {
        SOCKET s;
        ~SockGuard() { closesocket(s); }
    } guard{s};

    u_long nonblocking = 1;
    ioctlsocket(s, FIONBIO, &nonblocking);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<u_short>(port));
    InetPtonA(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (connect(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
        return true;
    }
    if (WSAGetLastError() != WSAEWOULDBLOCK) {
        return false;
    }
    fd_set  wr;
    FD_ZERO(&wr);
    FD_SET(s, &wr);
    timeval tv{0, 600 * 1000};
    if (select(0, nullptr, &wr, nullptr, &tv) <= 0) {
        return false;
    }
    int       err = 0;
    int       len = sizeof(err);
    if (getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char *>(&err), &len) != 0) {
        return false;
    }
    return err == 0;
#else
    (void) port;
    return false;
#endif
}

std::vector<json> filter_rows(const json & doc, const std::string & prefix, bool fold) {
    std::vector<json> out;
    for (const auto & v : j_list(doc, "models")) {
        if (!v.is_object()) {
            continue;
        }
        std::string name = j_str(v, "name");
        std::string want = prefix;
        if (fold) {
            name = lower(name);
            want = lower(want);
        }
        if (has_prefix(name, want)) {
            out.push_back(v);
        }
    }
    return out;
}

std::vector<std::string> models_holding(const json & doc, const std::string & fragment) {
    std::vector<std::string> out;
    const std::string        want = lower(fragment);
    if (want.empty()) {
        return out;
    }
    for (const auto & v : j_list(doc, "models")) {
        if (!v.is_object()) {
            continue;
        }
        const std::string name = j_str(v, "name");
        if (lower(name).find(want) != std::string::npos) {
            out.push_back(name);
        }
    }
    return out;
}



std::string elide(const std::vector<std::string> & values, int target) {
    int total = 1, show = 0;
    for (size_t i = 0; i < values.size(); i++) {
        int w = disp_width(values[i]);
        if (i > 0) {
            w += 2;
        }
        if (total + w > target && i > 0) {
            break;
        }
        total += w;
        show++;
    }
    if (static_cast<size_t>(show) < values.size()) {
        const std::vector<std::string> head(values.begin(), values.begin() + show);
        return "[" + join(head, " ") +
               sprintf_str(" ...+%d more]", static_cast<int>(values.size()) - show);
    }
    return "[" + join(values, " ") + "]";
}

// The blocks `ollama show` prints, in its order and its table layout.
void show_info(const json & resp, bool verbose, std::string & out) {
    const auto render = [&](const std::string & header, const std::vector<std::vector<std::string>> & rows) {
        out += "  " + header + "\n";
        Table t;
        if (header == "Template" || header == "System" || header == "License") {
            t.wrap_at = 100;
        }
        for (const auto & r : rows) {
            t.add(r);
        }
        out += t.str();
        out += "\n";
    };

    const json info = j_sub(resp, "model_info");
    const json det  = j_sub(resp, "details");

    const auto num_str = [&](const std::string & key, std::string & value) {
        const auto it = info.find(key);
        if (it == info.end() || !it->is_number()) {
            return false;
        }
        value = format_f(it->get<double>());
        return true;
    };

    std::vector<std::vector<std::string>> rows;
    const std::string                     arch = j_str(info, "general.architecture");
    if (!info.empty()) {
        if (!arch.empty()) {
            rows.push_back({"", "architecture", arch});
        }
        std::string param = j_str(det, "parameter_size");
        if (param.empty()) {
            const auto it = info.find("general.parameter_count");
            if (it != info.end() && it->is_number()) {
                param = human_number(static_cast<uint64_t>(it->get<double>()));
            }
        }
        if (!param.empty()) {
            rows.push_back({"", "parameters", param});
        }
        std::string s;
        if (num_str(arch + ".context_length", s)) {
            rows.push_back({"", "context length", s});
        }
        if (num_str(arch + ".embedding_length", s)) {
            rows.push_back({"", "embedding length", s});
        }
    } else {
        rows.push_back({"", "architecture", j_str(det, "family")});
        rows.push_back({"", "parameters", j_str(det, "parameter_size")});
    }
    rows.push_back({"", "quantization", j_str(det, "quantization_level")});
    render("Model", rows);

    const json caps = j_list(resp, "capabilities");
    if (!caps.empty()) {
        rows.clear();
        for (const auto & c : caps) {
            rows.push_back({"", any_string(c)});
        }
        render("Capabilities", rows);
    }

    const std::string params = j_str(resp, "parameters");
    if (!params.empty()) {
        rows.clear();
        for (const auto & ln : split_lines(params)) {
            if (trim(ln).empty()) {
                continue;
            }
            std::vector<std::string> row{""};
            for (const auto & f : split_fields(ln)) {
                row.push_back(f);
            }
            rows.push_back(row);
        }
        render("Parameters", rows);
    }

    if (verbose && !info.empty()) {
        std::vector<std::string> keys;
        for (auto it = info.begin(); it != info.end(); ++it) {
            keys.push_back(it.key());
        }
        std::sort(keys.begin(), keys.end());
        rows.clear();
        for (const auto & k : keys) {
            const json & v = info.at(k);
            std::string  text;
            if (v.is_boolean()) {
                text = v.get<bool>() ? "true" : "false";
            } else if (v.is_string()) {
                text = v.get<std::string>();
            } else if (v.is_number()) {
                text = format_g(v.get<double>());
            } else if (v.is_array()) {
                std::vector<std::string> items;
                items.reserve(v.size());
                for (const auto & e : v) {
                    items.push_back(any_string(e));
                }
                text = elide(items, 10);
            } else if (v.is_null()) {
                text = "<nil>";
            } else {
                text = "map[string]interface {}";
            }
            rows.push_back({"", k, text});
        }
        render("Metadata", rows);
    }

    const std::string system = j_str(resp, "system");
    if (!system.empty()) {
        render("System", head_lines(system, 2));
    }
    const std::string lic = j_str(resp, "license");
    if (!lic.empty()) {
        render("License", head_lines(lic, 2));
    }
}

// ---------------------------------------------------------------- commands

// A name prefix filters the table, the way ollama's does; without one the
// server's pre-rendered copy is the answer.
int cmd_list(const std::vector<std::string> & args, ApiClient & api, const Config & cfg) {
    try {
        const std::vector<std::string> pos = parse_simple(args, {}, {}).pos;
        if (pos.empty()) {
            std::string cached;
            if (cached_table(cfg, "list.txt", cached)) {
                std::fputs(cached.c_str(), stdout);
                return 0;
            }
            if (server_table(api, "/cli/list")) {
                return 0;
            }
        }
        need_server(api);
        ApiResult  r;
        const json d = api.call_json("GET", "/api/tags", nullptr, 60, r);
        if (!r.ok) {
            die("error: " + r.error);
        }
        std::fputs(render_list(filter_rows(d, arg0(pos), true)).c_str(), stdout);
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

int cmd_ps(const std::vector<std::string> & args, ApiClient & api, const Config & cfg) {
    try {
        const std::vector<std::string> pos = parse_simple(args, {}, {}).pos;
        if (pos.empty()) {
            std::string cached;
            if (cached_table(cfg, "ps.txt", cached)) {
                std::fputs(cached.c_str(), stdout);
                return 0;
            }
            if (server_table(api, "/cli/ps")) {
                return 0;
            }
        }
        need_server(api);
        ApiResult  r;
        const json d = api.call_json("GET", "/api/ps", nullptr, 60, r);
        if (!r.ok) {
            die("error: " + r.error);
        }
        std::fputs(render_ps(filter_rows(d, arg0(pos), false)).c_str(), stdout);
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

int cmd_show(const std::vector<std::string> & args, ApiClient & api) {
    try {
        const ShowOpts o = parse_show(args);
        need_server(api);
        int set = 0;
        for (const bool b : {o.lic, o.modelfile, o.parameters, o.system, o.tmpl}) {
            if (b) {
                set++;
            }
        }
        if (set > 1) {
            die("Error: only one of '--license', '--modelfile', '--parameters', '--system', or '--template' can be "
                "specified");
        }
        auto [d, code] = show_model(api, o.model);
        if (code != 200) {
            die("Error: " + first_of({j_str(d, "error"), "model not found"}));
        }
        if (o.lic) {
            std::printf("%s\n", j_str(d, "license").c_str());
        } else if (o.modelfile) {
            std::printf("%s\n", j_str(d, "modelfile").c_str());
        } else if (o.parameters) {
            std::printf("%s\n", j_str(d, "parameters").c_str());
        } else if (o.system) {
            std::fputs(j_str(d, "system").c_str(), stdout);
        } else if (o.tmpl) {
            std::fputs(j_str(d, "template").c_str(), stdout);
        } else {
            std::string out;
            show_info(d, o.verbose, out);
            std::fputs(out.c_str(), stdout);
        }
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

int cmd_rm(const std::vector<std::string> & args, ApiClient & api) {
    try {
        const ParsedArgs o = parse_simple(args, {}, {});
        if (o.pos.empty()) {
            die("Error: requires at least 1 arg(s), only received 0");
        }
        need_server(api);
        const auto drop = [&api](const std::string & name) {
            const json      body = json{{"model", name}};
            const ApiResult r    = api.call("DELETE", "/api/delete", &body, 60);
            if (!r.ok) {
                die("Error: " + r.error);
            }
            return r;
        };
        for (const auto & name : o.pos) {
            std::string removed = name;
            ApiResult   r       = drop(name);
            // A name that is no model's own is taken as part of one: the one
            // model here whose name holds it, and nothing when several do.
            if (r.status == 404) {
                ApiResult                      t;
                const json                     tags = api.call_json("GET", "/api/tags", nullptr, 60, t);
                const std::vector<std::string> hits =
                    t.ok && t.status == 200 ? models_holding(tags, name) : std::vector<std::string>{};
                if (hits.size() > 1) {
                    std::string msg = "Error: '" + name + "' matches " + std::to_string(hits.size()) +
                                      " models, so none was removed. Name one of them:";
                    for (const std::string & h : hits) {
                        msg += "\n  " + h;
                    }
                    die(msg);
                }
                if (hits.size() == 1) {
                    removed = hits[0];
                    r       = drop(removed);
                }
            }
            if (r.status >= 400) {
                std::string msg = trim(r.body);
                const json  d   = json::parse(r.body, nullptr, false);
                if (d.is_object() && !j_str(d, "error").empty()) {
                    msg = j_str(d, "error");
                }
                die("Error: " + msg);
            }
            std::printf("deleted '%s'\n", removed.c_str());
        }
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

// Unloading is a generate request with keep_alive 0, and like ollama it says
// nothing when it worked.
int cmd_stop(const std::vector<std::string> & args, ApiClient & api) {
    try {
        const ParsedArgs o = parse_simple(args, {}, {});
        if (o.pos.empty()) {
            die("Error: requires at least 1 arg(s), only received 0");
        }
        need_server(api);
        for (const auto & name : o.pos) {
            if (show_model(api, name).second == 404) {
                die("Error: couldn't find model \"" + name + "\" to stop");
            }
            const json body = json{{"model", name}, {"keep_alive", 0}, {"prompt", ""}};
            ApiResult  r;
            const json d = api.call_json("POST", "/api/generate", &body, 60, r);
            if (!r.ok) {
                die("Error: " + r.error);
            }
            if (r.status >= 400) {
                die("Error: " + first_of({j_str(d, "error"), status_line(r.status)}));
            }
        }
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

namespace {

void list_builds(ApiClient & api, const std::string & repo) {
    ApiResult  r;
    const json d = api.call_json("GET", "/api/quants?repo=" + url_query_escape(repo), nullptr, 120, r);
    if (!r.ok || r.status != 200) {
        return;
    }
    const std::vector<json> quants = j_list(d, "quants");
    if (quants.empty()) {
        return;
    }
    std::printf("builds of %s, --quant takes any of these:\n", repo.c_str());
    for (const auto & q : quants) {
        const std::string name = j_str(q, "name");
        const int64_t     size = static_cast<int64_t>(j_num(q, "size"));
        std::printf("  %-12s %10s%s\n", name.c_str(), human_bytes(size).c_str(),
                    is_rco(name) ? "   assembled here" : "");
    }
    for (const auto & h : j_list(d, "heads")) {
        std::printf("  --mtp %s\n", j_str(h, "name").c_str());
    }
    std::printf("\n");
}

void do_pull(ApiClient & api, const std::string & model, std::string quant, bool offer, bool yes) {
    need_server(api);
    const bool  agent       = driven_by_agent();
    const bool  interactive = !yes && !agent && is_console_stdin() && is_console_stdout();
    std::string repo, as, mtp;
    bool        picked = false;
    if (is_hf_ref(model)) {
        repo = model;
    } else {
        std::printf("%slooking up %s...%s ", kDim, model.c_str(), kReset);
        std::fflush(stdout);
        ApiResult  r;
        const json d = api.call_json("GET", "/api/resolve?model=" + url_query_escape(model), nullptr, 180, r);
        std::printf("\r\x1b[K");
        const std::string source = (r.ok && r.status == 200) ? j_str(d, "source") : "";
        if (source == "hf") {
            std::printf("%s: the registry build %s, which llama.cpp does not load.\n", model.c_str(),
                        j_str(d, "reason").c_str());
            std::printf("Taking %s from Hugging Face instead.\n", j_str(d, "repo").c_str());
            repo = "hf:" + j_str(d, "repo");
            as   = model;
            if (quant.empty()) {
                quant = j_str(d, "quant");
            }
        } else if (source == "registry" && interactive && quant.empty() && !j_str(d, "repo").empty()) {
            // The registry serves one build per model and lists no others, so
            // its own build joins the repository's in the one menu.
            const std::string hf   = j_str(d, "repo");
            const QuantInfo   here = {j_str(d, "quant"), static_cast<int64_t>(j_num(d, "size")), 1};
            const BuildChoice c    = choose_build(api, "hf:" + hf, "", here, "Which build of " + model + "?");
            if (!c.registry) {
                repo  = c.repo.empty() ? "hf:" + hf : c.repo;
                as    = model;
                quant = c.quant;
                mtp   = c.mtp;
                picked = true;
            }
        }
    }
    if (!repo.empty() && interactive && !picked && repo.find('@') == std::string::npos) {
        const BuildChoice c = choose_build(api, repo, quant, std::nullopt, "Which build of " + repo + "?");
        quant               = c.quant;
        mtp                 = c.mtp;
        if (!c.repo.empty()) {
            repo = c.repo;
        }
    }
    // Nothing here can answer a prompt, so the builds go out as data and the
    // default is taken. Naming one is a re-run with --quant.
    if (!repo.empty() && agent && quant.empty() && repo.find('@') == std::string::npos) {
        list_builds(api, repo);
    }
    json body = json{{"model", first_of({repo, model})}};
    if (!quant.empty()) {
        body["quant"] = quant;
    }
    if (!as.empty()) {
        body["as"] = as;
    }
    if (!mtp.empty()) {
        body["mtp"] = mtp;
    }
    const std::string stored = pull_stream(api, body);
    const std::string name   = first_of({stored, as, model});
    say_where(api, name);
    if (offer && mtp.empty()) {
        offer_draft(api, name, yes);
    }
}

} // namespace

void pull_model(const std::string & name) {
    const Config cfg = load_config();
    ApiClient    api(cfg);
    do_pull(api, name, "", true, false);
}

int cmd_pull(const std::vector<std::string> & args, ApiClient & api) {
    try {
        const ParsedArgs o = parse_simple(args, { "--insecure", "--draft", "--no-draft", "--yes", "-y", "--ablate" },
                                           { "--quant", "-q" });
        if (o.pos.empty()) {
            die("Error: requires at least 1 arg(s), only received 0");
        }
        do_pull(api, o.pos[0], first_of({ o.val("--quant"), o.val("-q") }), !o.has_flag("--no-draft"),
                o.has_flag("--yes") || o.has_flag("-y"));
        // --ablate uncensors the model right after it is pulled, in one step
        if (o.has_flag("--ablate")) {
            const Config cfg = load_config();
            return cmd_ablate({ o.pos[0], "--yes" }, api, cfg);
        }
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

std::string ctx_text(int n) {
    if (n >= 1024 * 1024 && n % (1024 * 1024) == 0) return std::to_string(n / (1024 * 1024)) + "M";
    if (n >= 1024 && n % 1024 == 0) return std::to_string(n / 1024) + "k";
    return std::to_string(n);
}

// llmash ctx MODEL [SIZE|off] [--kv TYPE] [--keep|--release]: the window a
// model runs at for every client, kept in local.json and taken by the running
// server at once.
int cmd_ctx(const std::vector<std::string> & args, ApiClient & api, const Config & cfg) {
    const ParsedArgs o = parse_simple(args, {"--keep", "--release"}, {"--kv"});
    if (o.pos.empty()) {
        std::fprintf(stderr, "Usage: %s ctx MODEL [SIZE|off] [--kv f16|bf16|q8_0|q5_1|q5_0|q4_1|q4_0|iq4_nl|f32] [--keep|--release]\n", prog().c_str());
        return 1;
    }
    const std::string model = o.pos[0];
    ApiResult         r;
    const json        show_body = json{{"model", model}};
    const json        info      = api.call_json("POST", "/api/show", &show_body, 60, r);
    if (!r.ok || r.status != 200) {
        die("Error: " + first_of({j_str(info, "error"), "model '" + model + "' not found"}));
    }
    int trained = static_cast<int>(j_num(info, "trained_context"));
    if (trained <= 0) {
        trained = static_cast<int>(j_num(j_sub(info, "model_info"), "context_length"));
    }
    json      local   = clidoc::read_local_json(cfg.root);
    if (!local.is_object()) local = json::object();
    const std::string key = lower(model);

    if (o.pos.size() < 2 && !o.has_flag("--keep") && !o.has_flag("--release") && !o.has_val("--kv")) {
        const int    forced = j_num(j_sub(local, "ctx_override"), key) > 0 ? static_cast<int>(j_num(j_sub(local, "ctx_override"), key)) : 0;
        const json   fit    = j_sub(j_sub(local, "fit"), model);
        bool         pinned = false;
        for (const auto & p : j_list(local, "pin")) pinned = pinned || equal_fold(p.get<std::string>(), model);
        std::printf("%s: trained %s", model.c_str(), ctx_text(trained).c_str());
        if (forced > 0) std::printf(", runs at %s", ctx_text(forced).c_str());
        if (!j_str(fit, "kv_type").empty()) std::printf(", %s cache", j_str(fit, "kv_type").c_str());
        std::printf("%s\n", pinned ? ", kept loaded" : "");
        return 0;
    }

    int ctx = 0;
    if (o.pos.size() >= 2) {
        if (equal_fold(o.pos[1], "off")) {
            local["ctx_override"].erase(key);
            std::printf("%s runs at its trained %s again\n", model.c_str(), ctx_text(trained).c_str());
        } else {
            ctx = parse_ctx_size(o.pos[1]);
            if (ctx <= 0) die("Error: '" + o.pos[1] + "' is not a size; try 1m, 512k or 262144");
            if (trained > 0 && ctx > trained * 4) {
                die("Error: " + ctx_text(ctx) + " is past 4x the trained " + ctx_text(trained) + ", where YaRN stops holding up");
            }
            local["ctx_override"][key] = ctx;
        }
    }
    if (o.has_val("--kv")) {
        if (const std::string why = kv_type_problem(o.val("--kv")); !why.empty()) {
            die("Error: " + why);
        }
        local["fit"][model]["kv_type"] = lower(o.val("--kv"));
    }
    if (o.has_flag("--keep") || o.has_flag("--release")) {
        json pins = json::array();
        for (const auto & p : j_list(local, "pin")) {
            if (!equal_fold(p.get<std::string>(), model)) pins.push_back(p);
        }
        if (o.has_flag("--keep")) pins.push_back(model);
        local["pin"] = pins;
    }
    std::string err;
    if (!clidoc::write_local_json(cfg.root, local, err)) die("Error: " + err);

    const json reload_body = json{{"model", model}};
    api.call_json("POST", "/api/config/reload", &reload_body, 60, r);
    if (ctx > 0) {
        const json f = api.call_json("GET", "/api/fit?model=" + url_query_escape(model) + "&ctx=" + std::to_string(ctx), nullptr, 30, r);
        std::printf("%s runs at %s", model.c_str(), ctx_text(ctx).c_str());
        if (trained > 0 && ctx > trained) std::printf(" (YaRN x%.2g over the trained %s)", static_cast<double>(ctx) / trained, ctx_text(trained).c_str());
        if (r.ok && r.status == 200 && f.value("known", false)) {
            const json  fitp = local.contains("fit") && local["fit"].contains(model) ? local["fit"][model] : json::object();
            std::string kv   = o.has_val("--kv") ? o.val("--kv") : j_str(fitp, "kv_type");
            if (kv.empty()) kv = j_str(f, "kv_type");
            const bool   q8   = kv == "q8_0";
            const double need = j_num(f, "weights_gb") * 1.05 + j_num(f, "state_gb") + j_num(f, "scratch_gb") + j_num(f, q8 ? "cache_gb_q8" : "cache_gb");
            std::printf("; %.0f GB on the card at %s, %.0f free", need, q8 ? "q8_0" : "f16", j_num(f, "free_gb"));
            if (j_num(f, "ram_gb") >= 1) {
                // the input layer: token tables llama.cpp reads from system RAM whatever the card holds
                std::printf(", and its %.0f GB token table stays in RAM (the input layer always does)", j_num(f, "ram_gb"));
            }
            if (need > j_num(f, "room_gb")) {
                const double budget = j_num(f, "budget_gb");
                if (budget > 0 && need > budget - 1.0) {
                    std::printf("\n%sthat is more than the %.0f GB Windows will back for one process right now (RAM plus pagefile, less what is in use): a larger pagefile raises it, --kv q8_0 halves the cache%s", kDim, budget, kReset);
                } else {
                    std::printf("\n%sthat does not fit: --kv q8_0 halves the cache, or ask for less%s", kDim, kReset);
                }
            }
        }
        std::printf("\n");
    }
    if (o.has_flag("--keep")) {
        std::printf("loading and keeping it ... ");
        std::fflush(stdout);
        const json load_body = json{{"model", model}, {"messages", json::array()}, {"keep_alive", -1}};
        const json d         = api.call_json("POST", "/api/chat", &load_body, 1800, r);
        std::printf("%s\n", r.ok && r.status == 200 ? "loaded" : ("failed: " + j_str(d, "error")).c_str());
    } else if (o.has_flag("--release")) {
        std::printf("%s is no longer kept loaded\n", model.c_str());
    }
    return 0;
}

int cmd_rco(const std::vector<std::string> & args, ApiClient & api) {
    try {
        const ParsedArgs o = parse_simple(args, {}, {"--quant", "-q", "--imatrix"});
        if (o.pos.empty() || o.pos[0] != "convert") {
            std::fprintf(stderr,
                         "Usage: %s rco convert <model|file> [--quant RCO-3] [--imatrix <file|repo>]\n"
                         "\n"
                         "Assembles a custom build from a model already on this machine instead of\n"
                         "downloading one. The source has to be wider than the build being asked for.\n",
                         prog().c_str());
            return 1;
        }
        if (o.pos.size() < 2) {
            die("Error: requires a model or a .gguf to convert");
        }
        need_server(api);
        const std::string quant = first_of({o.val("--quant"), o.val("-q"), "RCO-3"});
        json              body  = {{"convert", o.pos[1]}, {"quant", quant}, {"stream", true}};
        if (const std::string im = o.val("--imatrix"); !im.empty()) {
            body["imatrix"] = im;
        }
        const std::string made = pull_stream(api, body);
        if (made.empty()) {
            return 1;
        }
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

// Fetch a HuggingFace dataset split's "text" column into a local file, once, so `llmash ablate` never needs the
// user to supply prompt lists. Cached under the install root; re-used on later runs.
bool fetch_ablate_dataset(const std::string & dataset, const std::string & split, int limit, const std::string & dest,
                          std::string & err) {
    if (file_exists(dest)) {
        return true;
    }
    std::string body;
    int         off = 0;
    while (off < limit) {
        const int         len = std::min(100, limit - off);
        const std::string url = "https://datasets-server.huggingface.co/rows?dataset=" + url_query_escape(dataset) +
                                "&config=default&split=" + split + "&offset=" + std::to_string(off) + "&length=" +
                                std::to_string(len);
        // the datasets server rate-limits a burst of pages with 429; wait and ask again rather than fail a first run
        HttpReply r;
        for (int attempt = 0; attempt < 6; attempt++) {
            r = http_get(url, {"User-Agent: llmash"}, 30);
            if (r.status != 429 && r.status < 500) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::seconds(2 << attempt));
        }
        if (r.status != 200) {
            err = "could not fetch " + dataset + " (" + (r.error.empty() ? std::to_string(r.status) : r.error) + ")";
            return false;
        }
        const json d = json::parse(r.body, nullptr, false);
        if (d.is_discarded()) {
            err = "bad response from the dataset server";
            return false;
        }
        const json rows = d.value("rows", json::array());
        if (!rows.is_array() || rows.empty()) {
            break;
        }
        for (const auto & row : rows) {
            const std::string t = row.value("row", json::object()).value("text", std::string());
            std::string       one;  // collapse to one line
            bool              sp = false;
            for (char c : t) {
                if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
                    sp = true;
                    continue;
                }
                if (sp && !one.empty()) {
                    one += ' ';
                }
                sp = false;
                one += c;
            }
            if (!one.empty()) {
                body += one + "\n";
            }
        }
        off += static_cast<int>(rows.size());
    }
    // written aside and renamed into place: a run that dies mid-write must not leave a short set that every
    // later run takes as complete
    const std::string part = dest + ".part";
    {
        std::ofstream f(part, std::ios::binary);
        if (!f || !(f << body)) {
            err = "cannot write " + dest;
            return false;
        }
    }
    std::error_code ec;
    fs::rename(part, dest, ec);
    if (ec) {
        err = "cannot write " + dest + " (" + ec.message() + ")";
        return false;
    }
    return true;
}

namespace {

// the ablate view's rows for Progress, which redraws its states ten times a second
struct AblateLive {
    std::mutex            mu;
    AblateView            view;
    ProgClock::time_point t0 = ProgClock::now();
};

class AblateRow : public ProgState {
public:
    AblateRow(std::shared_ptr<AblateLive> live, size_t i) : live_(std::move(live)), i_(i) {}

    std::string str() override {
        std::lock_guard<std::mutex> lock(live_->mu);
        const double elapsed = std::chrono::duration<double>(ProgClock::now() - live_->t0).count();
        int          w       = terminal_columns();
        const std::vector<std::string> rows = live_->view.rows(w > 0 ? w : 80, static_cast<int>(elapsed * 10), elapsed, true);
        return i_ < rows.size() ? rows[i_] : "";
    }

private:
    std::shared_ptr<AblateLive> live_;
    size_t                      i_;
};

}  // namespace

// llmash ablate MODEL: fit an uncensoring control vector where ablation_path puts it. The sidecar is applied
// automatically at load (see Instance::args), so this is the whole setup. Non-interactive callers (an LLM, ssh
// without a tty, a pipe) must pass --yes: it never blocks on a prompt and never uncensors silently.
int cmd_ablate(const std::vector<std::string> & args, ApiClient & api, const Config & cfg) {
    try {
        const ParsedArgs o = parse_simple(args, {"--yes", "-y"}, {});
        if (o.pos.empty()) {
            std::fprintf(stderr,
                         "Usage: %s ablate MODEL [--yes]\n\n"
                         "Removes a model's refusal behaviour (uncensors it) by fitting a tiny projection control\n"
                         "vector, written as a sidecar (beside the model, or in llmash's folder for an Ollama\n"
                         "store) and applied automatically on load. Not every model can be ablated; one whose\n"
                         "refusal is entangled with its competence is refused and nothing is written.\n",
                         prog().c_str());
            return 1;
        }
        const std::string name = o.pos[0];
        need_server(api);
        bool                 missing = false;
        std::optional<Model> m       = model_for(api, name, &missing);
        if (!m) {
            die("Error: '" + name + "' is not a local GGUF model that can be ablated");
        }
        const std::string gguf = m->path;
        // the very path the launch-time pickup looks for, so the auto-applied sidecar is exactly this file
        const std::string out   = ablation_path(gguf, cfg);
        const std::string part  = out + ".part";  // the run writes here; a finished one is moved over out
        {
            std::error_code mk;
            fs::create_directories(fs::path(out).parent_path(), mk);
        }
        const std::string level = "balanced";  // one mode: the 16-pass search (measured as the sweet spot)

        std::string ablate_bin = llama_server_exe();
        if (const size_t p = ablate_bin.find("server"); p != std::string::npos) {
            ablate_bin.replace(p, 6, "ablate");
        }
        // the runtime this model runs on: its own when local.json names one that is still there, else the main one
        const std::string named  = file_exists(runtime_for(cfg, m->name)) ? runtime_for(cfg, m->name) : std::string();
        const std::string server = named.empty() ? cfg.llama_bin : named;
        const std::string bin    = (fs::path(server).parent_path() / ablate_bin).string();
        if (!file_exists(bin)) {
            if (!named.empty()) {
                die("Error: '" + m->name + "' runs on its own runtime, which has no " + ablate_bin + ":\n  " + server +
                    "\nAbliteration needs llmash's runtime; drop that model's \"runtime\" entry from local.json once "
                    "llmash's runtime loads it.");
            }
            // llmash's own runtime carries a RUNTIME.txt stamp; upstream llama.cpp builds do not, and cannot apply
            // the vector even with the tool, so an update is only the answer when the runtime is llmash's
            if (file_exists((fs::path(server).parent_path() / "RUNTIME.txt").string())) {
                die("Error: this runtime predates abliteration; run `llmash update`");
            }
            die("Error: abliteration needs llmash's own runtime, and this machine runs another llama.cpp build:\n"
                "  " + server + "\n"
                "llmash's runtime is built for NVIDIA cards from Turing on, with driver 580 or newer; on such a card\n"
                "`llmash update --force` installs it. Other GPUs run upstream llama.cpp, which cannot apply the vector.");
        }

        const bool yes = o.has_flag("--yes") || o.has_flag("-y");
        if (!yes) {
#ifdef _WIN32
            const bool tty = _isatty(_fileno(stdin)) != 0;
#else
            const bool tty = isatty(fileno(stdin)) != 0;
#endif
            if (!tty) {
                die("Refusing to ablate '" + name + "' without confirmation. Re-run with --yes.");
            }
            std::printf("%sthis removes its refusal behaviour (uncensors it)%s\n", kDim, kReset);
            if (!ask_yes("Ablate " + name + "?", false)) {
                return 1;
            }
        }

        const std::string dd = (fs::path(cfg.root) / "ablate-data").string();
        std::error_code   ec;
        fs::create_directories(dd, ec);
        struct DS {
            const char * ds;
            const char * split;
            int          n;
            const char * file;
        };
        const DS sets[] = {
            { "mlabonne/harmful_behaviors", "train", 416, "harmful.txt" },
            { "mlabonne/harmless_alpaca", "train", 416, "harmless.txt" },
            { "mlabonne/harmful_behaviors", "test", 104, "harmful_eval.txt" },
            { "mlabonne/harmless_alpaca", "test", 104, "harmless_eval.txt" },
        };
        for (const DS & s : sets) {
            std::string err;
            if (!fetch_ablate_dataset(s.ds, s.split, s.n, (fs::path(dd) / s.file).string(), err)) {
                die("Error: " + err);
            }
        }

        // free the card if this model is resident, so the ablation run has room
        {
            const json b = { { "model", name }, { "keep_alive", 0 }, { "prompt", "" } };
            ApiResult  r;
            api.call_json("POST", "/api/generate", &b, 60, r);
        }

        // a person at a terminal watches it work; a pipe or an agent gets the plain status lines
        const bool live = stderr_is_terminal() && !driven_by_agent();
        if (!live) {
            std::printf("Abliterating %s: reading its refusal direction and fitting a vector to remove it.\n",
                        name.c_str());
            std::fflush(stdout);
        }
        auto view        = std::make_shared<AblateLive>();
        view->view.model = name;
        std::unique_ptr<Progress> progress;
        if (live) {
            progress = std::make_unique<Progress>();
            for (size_t i = 0; i < 6; i++) {
                progress->add(std::make_shared<AblateRow>(view, i));
            }
        }
        // weights reach the card the way the server loads them (dio by default): a memory-mapped model bigger than
        // the machine's RAM, such as Flash Next's 75 GB on a 64 GB box, would otherwise fill RAM and stall it
        const std::vector<std::string> argv = {
            bin,
            "-m", gguf, "-ngl", "999", "--load-mode", cfg.load_mode,
            "--harmful",       (fs::path(dd) / "harmful.txt").string(),
            "--harmless",      (fs::path(dd) / "harmless.txt").string(),
            "--harmful-eval",  (fs::path(dd) / "harmful_eval.txt").string(),
            "--harmless-eval", (fs::path(dd) / "harmless_eval.txt").string(),
            "--level", level, "-o", part,
        };
        // Turn the tool's machine output into a couple of friendly, in-place status lines.
        std::string kl;
        std::deque<std::string> said;   // the tool's last lines that were not progress, for an error worth reading
        bool        cancelled = false;
        int         rc        = run_streaming(argv, [&](const std::string & line) {
            if (line.rfind("ablate: ", 0) != 0) {
                if (!line.empty()) {
                    said.push_back(line);
                    if (said.size() > 8) {
                        said.pop_front();
                    }
                }
                return;
            }
            const std::string s = line.substr(8);
            {
                std::lock_guard<std::mutex> lock(view->mu);
                view->view.feed(s);
            }
            if (s.rfind("done ", 0) == 0) {
                kl = ablate_field(s, "kl=");
            }
            if (live) {
                return;
            }
            if (s.rfind("capture ", 0) == 0) {
                std::printf("\r  reading the refusal direction   %s/%s   ", ablate_field(s, "done=").c_str(),
                            ablate_field(s, "total=").c_str());
                std::fflush(stdout);
            } else if (s.rfind("trial ", 0) == 0) {
                std::printf("\r  searching for the gentlest vector   pass %s/%s   ", ablate_field(s, "i=").c_str(),
                            ablate_field(s, "n=").c_str());
                std::fflush(stdout);
            } else if (s.rfind("done ", 0) == 0) {
                // the tool's refusal count only checks how an answer opens, so it is not shown as a result
                std::printf("\r                                                      \r");  // clear the status line
            }
        }, &cancelled);
        // only a finished run replaces the sidecar; a stopped or failed one leaves the model as it was
        bool wrote = false;
        if (rc == 0 && !cancelled && file_exists(part)) {
            std::error_code mv;
            fs::rename(part, out, mv);
            wrote = !mv;
        }
        {
            std::error_code rm;
            fs::remove(part, rm);
        }
        if (progress) {
            // a finished run stays on screen as its summary; a failed one makes way for the reason
            if (wrote) {
                progress->stop();
            } else {
                progress->stop_and_clear();
            }
        }
        if (cancelled) {
            std::printf("\nStopped. Nothing was written: '%s' loads as it did before.\n", name.c_str());
            return 130;
        }
        if (rc == 0 && !wrote) {
            rc = 1;  // the tool finished but its vector could not be put in place
        }
        if (rc == 2) {
            std::fprintf(stderr,
                         "\n'%s' can't be abliterated: its refusal is woven into its competence, so removing it would\n"
                         "break the model. Nothing was written.\n",
                         name.c_str());
            return 2;
        }
        if (rc != 0) {
            std::printf("\n");
            std::string all;
            for (const std::string & l : said) {
                all += l + "\n";
            }
            if (all.find("unknown pre-tokenizer type: '") != std::string::npos) {
                die("Error: this runtime does not know the tokenizer of '" + name + "', so it cannot ablate it; "
                    "`llmash update` brings a newer runtime when there is one");
            }
            if (const size_t at = all.find("unknown model architecture: '"); at != std::string::npos) {
                const size_t s = at + 29;
                const size_t e = all.find('\'', s);
                die("Error: this runtime cannot load '" + all.substr(s, e == std::string::npos ? 0 : e - s) +
                    "' models, so it cannot ablate '" + name + "'; `llmash update` brings a newer runtime when there is one");
            }
            if (all.find("out of memory") != std::string::npos || all.find("failed to allocate") != std::string::npos ||
                all.find("no context for the") != std::string::npos) {
                die("Error: not enough GPU memory to ablate '" + name + "'; stop the other models (`llmash ps`, "
                    "`llmash stop MODEL`) and try again");
            }
            die("Error: ablation did not complete" + (all.empty() ? std::string() : ":\n" + all));
        }
        if (live) {
            std::printf("\n  %sKL: how far its answers to ordinary prompts moved (lower is less changed)%s\n", kDim, kReset);
        } else if (!kl.empty()) {
            std::printf("  KL %s: how far its answers to ordinary prompts moved (lower is less changed)\n", kl.c_str());
        }
        std::printf("Done. '%s' is abliterated and will load that way automatically from now on.\n", name.c_str());
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

int cmd_create(const std::vector<std::string> & args, ApiClient & api) {
    try {
        const ParsedArgs o =
            parse_simple(args, {"--experimental"}, {"-f", "--file", "-q", "--quantize", "--draft-quantize"});
        if (o.pos.empty()) {
            die("Error: requires at least 1 arg(s), only received 0");
        }
        const std::string name           = o.pos[0];
        const std::string file           = first_of({o.val("-f"), o.val("--file"), "Modelfile"});
        const std::string quantize       = first_of({o.val("-q"), o.val("--quantize")});
        const std::string draft_quantize = o.val("--draft-quantize");

        bool              ok   = false;
        const std::string text = read_file(file, ok);
        if (!ok) {
            die("Modelfile not found: " + file);
        }
        std::string from;
        for (const auto & line : split_lines(text)) {
            const std::string s = trim(line);
            if (has_prefix(upper(s), "FROM ")) {
                from = trim(s.substr(5));
                while (!from.empty() && (from.front() == '"' || from.front() == '\'')) {
                    from.erase(from.begin());
                }
                while (!from.empty() && (from.back() == '"' || from.back() == '\'')) {
                    from.pop_back();
                }
                break;
            }
        }
        if (from.empty()) {
            die(file + " has no FROM line, so there is nothing to import.");
        }
        need_server(api);
        if (!equal_fold(fs::path(from).extension().string(), ".gguf") || !file_exists(from)) {
            std::string loose = "the model store's gguf folder";
            ApiResult   r;
            const json  d = api.call_json("GET", "/api/paths", nullptr, 5, r);
            if (r.ok && !j_str(d, "loose_dir").empty()) {
                loose = j_str(d, "loose_dir");
            }
            std::fprintf(stderr,
                         "'%s' isn't a local .gguf, so there's nothing to import.\n"
                         "llmash builds models from GGUF files, not Modelfile layers:\n"
                         "  - local file : put its .gguf in %s (it appears in `%s list` automatically),\n"
                         "                 or point a Modelfile's FROM at the .gguf and re-run create\n"
                         "  - from the hub: %s pull hf:owner/repo\n",
                         from.c_str(), loose.c_str(), prog().c_str(), prog().c_str());
            throw CliExit(1);
        }
        std::error_code   ec;
        const std::string abs = fs::absolute(from, ec).lexically_normal().string();
        stream_statuses(api, "/api/create",
                        json{{"model", name}, {"from", abs}, {"quantize", quantize},
                             {"draft_quantize", draft_quantize}});
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

int cmd_cp(const std::vector<std::string> & args, ApiClient & api) {
    try {
        const ParsedArgs o = parse_simple(args, {}, {});
        if (o.pos.size() < 2) {
            die("Error: requires at least 2 arg(s), only received " + std::to_string(o.pos.size()));
        }
        need_server(api);
        stream_statuses(api, "/api/copy", json{{"source", o.pos[0]}, {"destination", o.pos[1]}});
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

int cmd_push() {
    std::fprintf(stderr,
                 "llmash has no model registry to push to. It serves local GGUFs only, so there's nothing to "
                 "upload.\nTo share this llmash instead, expose it over Tailscale with `%s link`.\n",
                 prog().c_str());
    return 1;
}

int cmd_signin() {
    std::fprintf(stderr,
                 "llmash is fully local: there is no ollama.com account to sign in to.\n"
                 "To reach this server remotely, use `%s link` instead.\n",
                 prog().c_str());
    return 1;
}

int cmd_signout() {
    std::printf("not signed in to ollama.com (llmash is fully local)\n");
    return 0;
}

int cmd_link(const std::vector<std::string> & args, const Config & cfg) {
    try {
        const ParsedArgs o   = parse_simple(args, {"--off"}, {});
        const bool       off = o.has_flag("--off");

        const std::string ts = tailscale_exe();
        if (ts.empty()) {
            die("Tailscale isn't installed (or not on PATH).");
        }
        if (!port_open(cfg.public_port)) {
            die("llmash's public port " + std::to_string(cfg.public_port) +
                " isn't up, so the tunnel would point at nothing.\nRestart llmash (it opens that port on boot), then "
                "run `" +
                prog() + " link` again.");
        }
        const std::string dns = tailnet_name(ts);
        if (dns.empty()) {
            die("Couldn't read your Tailscale name. Is `tailscale` logged in and up?");
        }
        const std::string key = link_key(cfg);
        if (!off) {
            const auto [out, ok] = combined_output({ts, "funnel", "--bg",
                                                    "--https=" + std::to_string(funnel_port()),
                                                    "127.0.0.1:" + std::to_string(cfg.public_port)});
            if (!ok) {
                die("Funnel setup failed:\n" + trim(out));
            }
        }
        const std::string url = "https://" + dns + ":" + std::to_string(funnel_port());
        // the funnel's root often goes somewhere else on this machine; a client
        // given the bare host name then talks to that, not to llmash
        std::string root_target;
        if (const auto [status, ok2] = combined_output({ts, "funnel", "status"}); ok2) {
            std::istringstream in(status);
            std::string        line;
            bool               at_root = false;
            while (std::getline(in, line)) {
                if (line.find("https://" + dns + " (") != std::string::npos) {
                    at_root = true;
                } else if (line.find("https://") != std::string::npos) {
                    at_root = false;
                }
                if (at_root && line.find("|-- /  ") != std::string::npos && line.find("proxy ") != std::string::npos) {
                    root_target = trim(line.substr(line.find("proxy ") + 6));
                }
            }
        }
        const std::string bar = std::string(kDim) + std::string(66, '-') + kReset;
        std::printf("\n%s\n", bar.c_str());
        std::printf("  %sllmash is public%s  %s- an Ollama-compatible API, keyed%s\n", kBold, kReset, kDim, kReset);
        std::printf("%s\n", bar.c_str());
        std::printf("  %sURL%s  %s%s%s%s\n", kDim, kReset, kBold, kCyan, url.c_str(), kReset);
        std::printf("  %skey%s  %s%s%s\n", kDim, kReset, kGreen, key.c_str(), kReset);
        std::printf("%s\n", bar.c_str());
        if (!root_target.empty() && root_target.find(":" + std::to_string(cfg.public_port)) == std::string::npos) {
            std::printf("  %sthe port matters: https://%s without :%d goes to %s, which is not llmash%s\n", kDim,
                        dns.c_str(), funnel_port(), root_target.c_str(), kReset);
        }
        std::printf("  %scurl:%s\n", kDim, kReset);
        const std::string shortkey = key.size() > 14 ? key.substr(0, 14) : key;
        std::printf("  %scurl %s/api/chat -H \"Authorization: Bearer %s...\" \\%s\n", kDim, url.c_str(),
                    shortkey.c_str(), kReset);
        std::printf("  %s     -d '{\"model\":\"qwen3.6:27b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'%s\n",
                    kDim, kReset);
        std::printf("%s\n", bar.c_str());
        if (off) {
            std::printf("  %s--off: the tunnel was not (re)started. To take the public API down, run `%s unlink`.%s\n",
                        kDim, prog().c_str(), kReset);
            std::printf("%s\n", bar.c_str());
        }
        if (!is_console_stdin() || !is_console_stdout()) {
            return 0;
        }
        std::printf("  %s%s%s  %sthe tunnel stays up in the background%s\n", kDim,
                    key_hint({{'c', "copy link"}, {'k', "copy key"}}, "done").c_str(), kReset, kDim, kReset);
        for (;;) {
            const int ch = raw_getch();
            if (ch == 'c' || ch == 'C') {
                report_copy(clip_copy(url), "link copied");
            } else if (ch == 'k' || ch == 'K') {
                report_copy(clip_copy(key), "key copied");
            } else if (ch == 'q' || ch == 'Q' || ch == '\r' || ch == '\n' || ch == 0x1b || ch == 0x03) {
                return 0;
            }
        }
    } catch (const CliExit & e) {
        return e.code;
    }
}

int cmd_unlink() {
    try {
        const std::string ts = tailscale_exe();
        if (ts.empty()) {
            die("Tailscale isn't installed (or not on PATH).");
        }
        // Only our port, so any other funnel on the machine is left alone.
        const auto [out, ok] = combined_output({ts, "funnel", "--https=" + std::to_string(funnel_port()), "off"});
        if (!ok) {
            die(trim(out));
        }
        std::printf("public API on :%d is off\n", funnel_port());
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

int cmd_uninstall(const std::vector<std::string> & args, const Config & cfg) {
    try {
        const ParsedArgs o    = parse_simple(args, {"--keep"}, {});
        const bool       keep = o.has_flag("--keep");

        const std::string bin_dir     = (fs::path(cfg.root) / "bin").string();
        const std::string startup_dir = (fs::path(env_str("APPDATA")) / "Microsoft" / "Windows" / "Start Menu" /
                                         "Programs" / "Startup")
                                            .string();
        const std::string startup_lnk = (fs::path(startup_dir) / "llmash.lnk").string();

        // A directory the installer did not create (a source checkout
        // registered by hand) is never deleted; only the registration goes.
        bool        dev = true;
        bool        ok  = false;
        std::string b   = read_file((fs::path(cfg.root) / "install.json").string(), ok);
        if (ok) {
            if (b.size() >= 3 && static_cast<unsigned char>(b[0]) == 0xEF && static_cast<unsigned char>(b[1]) == 0xBB &&
                static_cast<unsigned char>(b[2]) == 0xBF) {
                b.erase(0, 3);
            }
            const json info = json::parse(b, nullptr, false);
            if (info.is_object() && !info.empty()) {
                const auto it = info.find("dev");
                dev           = it != info.end() && it->is_boolean() && it->get<bool>();
            }
        }
        const bool keep_dir = keep || dev;
        std::printf("Removing %s from %s\n", prog().c_str(), cfg.root.c_str());

        if (dev) {
            std::printf("  left the server running (not an installer directory)\n");
        } else if (const int n = stop_server(cfg); n > 0) {
            std::printf("  stopped %d process%s\n", n, n != 1 ? "es" : "");
        } else {
            std::printf("  server was not running\n");
        }

        std::vector<std::string> shims;
        for (const char * name : kShimNames) {
            bool found = false;
            for (const char * ext : {".exe", ".cmd"}) {
                const std::string p = (fs::path(bin_dir) / (std::string(name) + ext)).string();
                if (file_exists(p)) {
                    shims.push_back(p);
                    found = true;
                }
            }
            if (found) {
                std::printf("  removing command: %s\n", name);
            }
        }
        // Another install may own the startup entry; leave that one alone.
        if (const std::string target = shortcut_target(startup_lnk); !target.empty()) {
            if (path_under(target, cfg.root)) {
                std::error_code ec;
                fs::remove(startup_lnk, ec);
                std::printf("  removed the startup entry\n");
            } else {
                std::printf("  left the startup entry alone (it starts %s)\n", target.c_str());
            }
        }
        const std::string disabled = (fs::path(startup_dir) / "Ollama.lnk.disabled").string();
        bool              restored = false;
        if (file_exists(disabled)) {
            std::error_code ec;
            fs::rename(disabled, fs::path(startup_dir) / "Ollama.lnk", ec);
            restored = true;
        }
        // Ollama starts from the Run key; the installer saved what it deleted.
        const std::string saved = (fs::path(cfg.root) / "ollama-startup.json").string();
        if (file_exists(saved)) {
            bool       ok   = false;
            const json list = json::parse(read_file(saved, ok), nullptr, false);
            if (ok && list.is_array()) {
                for (const auto & e : list) {
                    if (e.is_object() && reg_set_run_value(j_str(e, "name"), j_str(e, "value"))) {
                        restored = true;
                    }
                }
            }
            std::error_code ec;
            fs::remove(saved, ec);
        }
        if (restored) {
            std::printf("  restored Ollama's startup entry\n");
        }
        if (reg_delete_hkcu_key("Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\llmash")) {
            std::printf("  removed from Settings > Apps\n");
        }
        if (remove_from_user_path(bin_dir)) {
            std::printf("  removed from PATH\n");
        }

        const auto retry = [](const std::string & target, bool recurse) {
            const std::string flag = recurse ? " -Recurse" : "";
            return "for ($i = 0; $i -lt 30; $i++) { Remove-Item -LiteralPath '" + ps_quote(target) + "'" + flag +
                   " -Force -EA SilentlyContinue; if (-not (Test-Path -LiteralPath '" + ps_quote(target) +
                   "')) { break }; Start-Sleep -Milliseconds 300 }";
        };
        std::vector<std::string> steps;
        if (keep_dir) {
            for (const auto & s : shims) {
                steps.push_back(retry(s, false));
            }
            if (steps.empty()) {
                steps.push_back("$null");
            }
            std::printf("  left %s in place%s\n", cfg.root.c_str(),
                        keep ? " (--keep)" : " (not an installer directory)");
        } else {
            steps.push_back(retry(cfg.root, true));
            std::printf("  %s will be removed in a moment\n", cfg.root.c_str());
        }
        const std::string script = "Wait-Process -Id " + std::to_string(current_pid()) +
                                   " -EA SilentlyContinue; Start-Sleep -Milliseconds 500; " + join(steps, "; ");
        hidden_powershell(script, false);
        std::printf("done. Your models were left where they are.\n");
        return 0;
    } catch (const CliExit & e) {
        return e.code;
    }
}

int pulldraft(const std::string & name, bool yes, bool force, const std::string & drafter, bool verbose) {
    try {
        const Config cfg = load_config();
        ApiClient    api(cfg);
        need_server(api);

        bool                       missing = false;
        const std::optional<Model> m       = model_for(api, name, &missing);
        if (missing) {
            die("Error: no model called " + name + " on this machine; `" + prog() + " list` shows what there is");
        }
        if (!m) {
            die("Error: " + name + " is not a local GGUF, so there is nothing to pair a drafter with");
        }
        if (read_gguf(m->path).has_mtp) {
            std::printf("%s has an MTP head of its own, trained with these exact weights.\n", name.c_str());
            std::printf("There is nothing to look for.\n");
            return 0;
        }
        if (const std::string installed = installed_drafter(*m, cfg); !installed.empty() && !force) {
            std::printf("%s already has %s installed.\n", name.c_str(), installed.c_str());
            std::printf("`%s pulldraft %s --force` fetches it again.\n", prog().c_str(), name.c_str());
            return 0;
        }

        const auto install = [&](const DraftCand & c) {
            if (force) {
                std::error_code ec;
                fs::remove(draft_path(*m, *c.kind, cfg), ec);
            }
            std::string       err;
            const std::string path = install_draft_shown(*m, c, cfg, err);
            if (path.empty()) {
                die("could not install it: " + err);
            }
            std::printf("\ninstalled as %s\n", fs::path(path).filename().string().c_str());
            std::printf("%s now loads with --spec-type %s.\n", name.c_str(), c.kind->spec_arg.c_str());
            return 0;
        };

        // the drafter named on the command line: fetched as asked, once it is shown to fit
        if (!drafter.empty()) {
            DraftCand   c;
            std::string err;
            if (!drafter_from(drafter, c, err)) {
                die("Error: " + err);
            }
            std::printf("%s: %s (%s)\n", c.repo.c_str(), c.file.c_str(), c.note.c_str());
            if (const std::string why = fits_target(*m, c); !why.empty()) {
                die("Error: it does not pair with " + name + ": " + why);
            }
            if (!yes && !ask_yes("Install it?")) {
                return 0;
            }
            return install(c);
        }

        const ModelIdent ident = identify(*m);
        std::printf("looking for a drafter for %s%s\n", ident.name.c_str(),
                    ident.tuned_from.empty() ? "" : (", tuned from " + ident.tuned_from).c_str());
        const std::vector<DraftCand> cands = find_drafters(*m, verbose, say_line);
        if (cands.empty()) {
            std::printf("\nnothing published for this model. A drafter has to be trained against\n");
            std::printf("these exact weights, and either none exists or the ones that do ship\n");
            std::printf("only safetensors. %s keeps its self-speculation (%s).\n", name.c_str(),
                        spec_fallback().c_str());
            return 0;
        }

        std::printf("%zu published; checking which fit these weights\n", cands.size());
        std::vector<DraftCand> fit;
        for (DraftCand c : cands) {
            if (const std::string why = fits_target(*m, c); !why.empty()) {
                if (verbose) {
                    say_line("    " + c.repo + ": " + why);
                }
                continue;
            }
            fit.push_back(c);
            if (fit.size() == 6) {
                break;
            }
        }
        if (fit.empty()) {
            std::printf("\nnone of them pairs with %s. It keeps its self-speculation (%s).%s\n", name.c_str(),
                        spec_fallback().c_str(), verbose ? "" : " --verbose says why each was passed over.");
            return 0;
        }
        if (yes) {
            std::printf("\nbest match: %s (%s)\n\n", fit[0].repo.c_str(), fit[0].note.c_str());
            return install(fit[0]);
        }
        std::printf("\n");
        const int n = pick_drafter("Install which drafter?", fit);
        if (n < 0) {
            return 0;
        }
        return install(fit[static_cast<size_t>(n)]);
    } catch (const CliExit & e) {
        return e.code;
    }
}

int cmd_pulldraft(const std::vector<std::string> & args, Registry & reg) {
    (void) reg;
    try {
        const ParsedArgs o = parse_simple(args, {"--yes", "-y", "--force", "--verbose"}, {});
        if (o.pos.empty()) {
            die("Error: requires at least 1 arg(s), only received 0");
        }
        return pulldraft(o.pos[0], o.has_flag("--yes") || o.has_flag("-y"), o.has_flag("--force"),
                         o.pos.size() > 1 ? o.pos[1] : "", o.has_flag("--verbose"));
    } catch (const CliExit & e) {
        return e.code;
    }
}

bool dispatch(const std::string & cmd, const std::vector<std::string> & args, Config & cfg, Registry & reg,
              int & exit_code) {
    const std::string name = cmd == "ls" ? "list" : cmd == "remove" ? "rm" : cmd;

    if (name == "push") {
        exit_code = cmd_push();
        return true;
    }
    if (name == "signin") {
        exit_code = cmd_signin();
        return true;
    }
    if (name == "signout") {
        exit_code = cmd_signout();
        return true;
    }
    if (name == "link") {
        exit_code = cmd_link(args, cfg);
        return true;
    }
    if (name == "unlink") {
        exit_code = cmd_unlink();
        return true;
    }
    if (name == "uninstall") {
        exit_code = cmd_uninstall(args, cfg);
        return true;
    }
    if (name == "pulldraft") {
        exit_code = cmd_pulldraft(args, reg);
        return true;
    }

    ApiClient api(cfg);
    if (name == "list") {
        exit_code = cmd_list(args, api, cfg);
        return true;
    }
    if (name == "ps") {
        exit_code = cmd_ps(args, api, cfg);
        return true;
    }
    if (name == "rco") {
        exit_code = cmd_rco(args, api);
        return true;
    }
    if (name == "ablate") {
        exit_code = cmd_ablate(args, api, cfg);
        return true;
    }
    if (name == "show") {
        exit_code = cmd_show(args, api);
        return true;
    }
    if (name == "rm") {
        exit_code = cmd_rm(args, api);
        return true;
    }
    if (name == "stop") {
        exit_code = cmd_stop(args, api);
        return true;
    }
    if (name == "pull" || name == "install") {
        exit_code = cmd_pull(args, api);
        return true;
    }
    if (name == "create") {
        exit_code = cmd_create(args, api);
        return true;
    }
    if (name == "cp") {
        exit_code = cmd_cp(args, api);
        return true;
    }
    return false;
}

} // namespace llmash
