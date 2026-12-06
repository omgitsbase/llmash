#include "update.h"

#include "cli_util.h"
#include "cli_run.h"
#include "http.h"
#include "platform.h"
#include "pull.h"
#include "version.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace llmash {
namespace {

// A machine-wide lock so two updates cannot race each other.
class UpdateLock {
public:
    UpdateLock() {
#ifdef _WIN32
        h_ = CreateMutexW(nullptr, TRUE, L"Local\\llmash-update");
        if (h_ == nullptr) {
            held_ = true; // no mutex available: do not block the update
            return;
        }
        if (GetLastError() == ERROR_ALREADY_EXISTS) {
            held_ = WaitForSingleObject(h_, 2000) == WAIT_OBJECT_0;
        } else {
            held_ = true;
        }
#else
        fd_ = ::open("/tmp/llmash-update.lock", O_CREAT | O_RDWR, 0644);
        if (fd_ < 0) {
            held_ = true;
            return;
        }
        held_ = ::flock(fd_, LOCK_EX | LOCK_NB) == 0;
#endif
    }
    ~UpdateLock() {
#ifdef _WIN32
        if (h_ != nullptr) {
            if (held_) {
                ReleaseMutex(h_);
            }
            CloseHandle(h_);
        }
#else
        if (fd_ >= 0) {
            if (held_) {
                ::flock(fd_, LOCK_UN);
            }
            ::close(fd_);
        }
#endif
    }
    bool held() const { return held_; }

private:
#ifdef _WIN32
    HANDLE h_ = nullptr;
#else
    int fd_ = -1;
#endif
    bool held_ = false;
};

#ifdef _WIN32
std::wstring widen(const std::string & s) {
    if (s.empty()) {
        return L"";
    }
    const int    n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    w.resize(static_cast<size_t>(n - 1));
    return w;
}
#endif

const char * program_asset() {
#ifdef _WIN32
    return "llmash-win-x64.zip";
#else
    return "llmash-linux-x64.tar.gz";
#endif
}

bool has_asset(const clidoc::Release & rel, const std::string & name) {
    for (const auto & a : rel.assets) {
        if (a.first == name) {
            return true;
        }
    }
    return false;
}

const char * installer_name() {
#ifdef _WIN32
    return "install.ps1";
#else
    return "install.sh";
#endif
}

// Runs the installer that ships beside the program, on our console, and
// waits for it. The installer fetches the release itself.
int run_installer(const std::string & script, const std::string & root, const std::string & tag) {
    // the installer reads the same repo this install came from (a private channel), not the public one by default
    const std::string slug = clidoc::repo_slug();
#ifdef _WIN32
    SetEnvironmentVariableW(L"LLMASH_REPO", widen(slug).c_str());
#else
    setenv("LLMASH_REPO", slug.c_str(), 1);
#endif
#ifdef _WIN32
    std::wstring cmd = L"powershell -NoProfile -ExecutionPolicy RemoteSigned -File \"" + widen(script) +
                       L"\" -Dir \"" + widen(root) + L"\"";
    if (!tag.empty()) {
        cmd += L" -Tag \"" + widen(tag) + L"\"";
    }
    STARTUPINFOW        si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
#else
    // install.sh puts the program in <prefix>/lib/llmash, and its --user prefix is ~/.local
    const fs::path lib = fs::path(root).lexically_normal();
    if (lib.filename() != "llmash" || lib.parent_path().filename() != "lib") {
        std::printf("%s is not where install.sh puts llmash; run the installer yourself:\n\n"
                    "  curl -fsSL https://raw.githubusercontent.com/%s/main/install.sh | sh\n",
                    root.c_str(), clidoc::repo_slug().c_str());
        return 1;
    }
    std::string  prefix = lib.parent_path().parent_path().string();
    const char * home   = std::getenv("HOME");
    const bool   user   = home != nullptr && same_dir(prefix, (fs::path(home) / ".local").string());
    const pid_t  child  = ::fork();
    if (child < 0) {
        return -1;
    }
    if (child == 0) {
        std::vector<std::string> words = {"sh", script};
        if (user) {
            words.push_back("--user");
        } else {
            words.push_back("--dir");
            words.push_back(prefix);
        }
        if (!tag.empty()) {
            words.push_back("--tag");
            words.push_back(tag);
        }
        words.push_back("--yes");
        std::vector<char *> argv;
        for (std::string & w : words) {
            argv.push_back(w.data());
        }
        argv.push_back(nullptr);
        ::execvp("sh", argv.data());
        ::_exit(127);
    }
    int status = 0;
    if (::waitpid(child, &status, 0) < 0) {
        return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

int die(const std::string & message) {
    std::fprintf(stderr, "%s\n", message.c_str());
    return 1;
}

std::string find_installer(const Config & cfg) {
    std::error_code ec;
    const fs::path  root = fs::path(cfg.root);
    for (const fs::path & dir : {root, root.parent_path()}) {
        if (dir.empty()) {
            continue;
        }
        const fs::path p = dir / installer_name();
        if (fs::is_regular_file(p, ec)) {
            return p.string();
        }
    }
    return "";
}

// Failing that, fetch it from the release being installed. An install that
// cannot update itself is worse than one that downloads 30 KB to do it.
std::string fetch_installer(const clidoc::Release & rel, std::string & err) {
    std::string url;
    for (const auto & a : rel.assets) {
        if (a.first == installer_name()) {
            url = a.second;
            break;
        }
    }
    if (url.empty()) {
        return "";
    }
    std::error_code ec;
    const fs::path  dest = fs::temp_directory_path(ec) / (std::string("llmash-") + installer_name());
    if (url.rfind("https://api.github.com/", 0) == 0) {
        // a private channel's installer: by its API address with the login
        const clidoc::AssetReply r = clidoc::release_asset_get(url, clidoc::repo_slug(), 60);
        if (r.status != 200 || r.body.empty()) {
            err = "could not fetch " + std::string(installer_name()) + " (GitHub answered " + std::to_string(r.status) + ")";
            return "";
        }
        std::ofstream o(dest, std::ios::binary);
        o.write(r.body.data(), static_cast<std::streamsize>(r.body.size()));
        o.close();
        return o ? dest.string() : "";
    }
    if (!fetch_blob(url, dest.string(), 0, [](int64_t) {}, err)) {
        return "";
    }
    return fs::is_regular_file(dest, ec) ? dest.string() : "";
}

// The installer replaces a runtime whose stamp differs from the release's, so
// a stale runtime is reason to run it even when the program is current.
bool runtime_behind(const Config & cfg, const clidoc::Release & rel) {
    const auto trim = [](std::string s) {
        s.erase(0, s.find_first_not_of(" \t\r\n"));
        s.erase(s.find_last_not_of(" \t\r\n") + 1);
        return s;
    };
    if (cfg.llama_bin.empty()) {
        return false;
    }
    std::ifstream in(fs::path(cfg.llama_bin).parent_path() / "RUNTIME.txt");
    if (!in) {
        return false;
    }
    const std::string mine = trim(std::string(std::istreambuf_iterator<char>(in), {}));
    // a Linux runtime may be another build than the Windows one, with a stamp of its own
#ifdef _WIN32
    const char * names[] = {"RUNTIME.txt"};
#else
    const char * names[] = {"RUNTIME-linux.txt", "RUNTIME.txt"};
#endif
    for (const char * name : names) {
        for (const auto & a : rel.assets) {
            if (a.first == name) {
                const clidoc::AssetReply r = clidoc::release_asset_get(a.second, clidoc::repo_slug(), 15);
                return r.status == 200 && !trim(r.body).empty() && trim(r.body) != mine;
            }
        }
    }
    return false;
}

} // namespace

int cmd_update(const std::vector<std::string> & args, const Config & cfg) {
    bool force = false, stable = false;
    for (const std::string & a : args) {
        force  = force || a == "--force";
        stable = stable || a == "--stable";
    }
    const std::string prog = clidoc::prog_name();

    UpdateLock lock;
    if (!lock.held()) {
        return die("another " + prog + " update is already running on this machine");
    }

    std::error_code ec;
    if (fs::is_regular_file(fs::path(cfg.root) / "build.py", ec)) {
        std::printf("this is a source checkout at %s, not an install.\nUpdate it with:  python build.py --here\n",
                    cfg.root.c_str());
        return 1;
    }

    clidoc::Release rel;
    std::string     err;
    if (!clidoc::latest_release(clidoc::repo_slug(), rel, err)) {
        return die("could not reach GitHub: " + err);
    }
    std::string there = clidoc::release_version(rel.tag);
    const bool  stale = runtime_behind(cfg, rel);
    std::string tag;
    // CI builds every push to main into the `edge` prerelease; a release is cut when the runtime changes
    clidoc::Release edge;
    if (!stable && clidoc::release_by_tag(clidoc::repo_slug(), "edge", edge, err) && !edge.draft &&
        has_asset(edge, program_asset()) && !clidoc::version_less(edge.name, there)) {
        rel   = edge;
        there = edge.name;
        tag   = "edge";
    }
    const std::string here = version_string(cfg);
    std::printf("installed %s, %s has %s%s\n", here.c_str(), clidoc::repo_slug().c_str(), there.c_str(),
                tag.empty() ? "" : " from the latest push");
    // an edge build of the release's number is that release plus what came after
    const bool current = tag.empty() ? !clidoc::version_less(here, there) : here == there;
    if (current && !force && !stale) {
        std::printf("already up to date\n");
        return 0;
    }
    if (current && stale) {
        std::printf("the runtime is older than the release's; refreshing it\n");
    }

    // the release's own installer, so what runs matches what it installs;
    // the copy beside the program is the fallback when GitHub will not serve it
    std::string fetch_err;
    std::string script = fetch_installer(rel, fetch_err);
    if (script.empty()) {
        script = find_installer(cfg);
    }
    if (script.empty()) {
        if (!fetch_err.empty()) {
            std::printf("the installer did not download: %s\n", fetch_err.c_str());
        }
#ifdef _WIN32
        std::printf("could not get the installer; run this instead:\n\n"
                    "  irm https://raw.githubusercontent.com/%s/main/install.ps1 | iex\n",
                    clidoc::repo_slug().c_str());
#else
        std::printf("could not get the installer; run this instead:\n\n"
                    "  curl -fsSL https://raw.githubusercontent.com/%s/main/install.sh | sh\n",
                    clidoc::repo_slug().c_str());
#endif
        return 1;
    }

    // the install is where this program lives; the script's own folder only
    // says so when the script came from beside the program
    const std::string target = fs::path(script).parent_path().string();
    const std::string where  = fs::is_regular_file(fs::path(cfg.root) / "llmash.exe", ec) ? cfg.root
                               : fs::is_regular_file(fs::path(target) / "llmash.exe", ec) ? target
                                                                                          : cfg.root;
    std::printf("updating %s to %s\n\n", where.c_str(), there.c_str());
    std::fflush(stdout);
    const int code = run_installer(script, where, tag);
    if (code != 0) {
        return die("the installer stopped: exit " + std::to_string(code));
    }
    return 0;
}

} // namespace llmash
