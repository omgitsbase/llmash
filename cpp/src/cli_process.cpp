#include "cli_process.h"

#include <subprocess.h>

#include <atomic>
#include <cstdio>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#else
#    include <signal.h>
#endif

namespace llmash {

namespace {

class ScopedProcess {
public:
    ~ScopedProcess() {
        if (created_) {
            subprocess_destroy(&proc_);
        }
    }

    bool create(const std::vector<std::string> & argv, int options) {
        std::vector<const char *> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto & a : argv) {
            cargv.push_back(a.c_str());
        }
        cargv.push_back(nullptr);
        created_ = subprocess_create(cargv.data(), options, &proc_) == 0;
        return created_;
    }

    subprocess_s * get() { return &proc_; }

private:
    subprocess_s proc_{};
    bool         created_ = false;
};

// The run a Ctrl+C stops. The child has no console of its own (no window), so the key never reaches it, and
// before this it ran on after llmash quit and finished its work anyway.
std::atomic<subprocess_s *> g_child{nullptr};
std::atomic<bool>           g_interrupted{false};

#ifdef _WIN32
BOOL WINAPI on_ctrl(DWORD type) {
    if (type != CTRL_C_EVENT && type != CTRL_BREAK_EVENT) {
        return FALSE;
    }
    g_interrupted = true;
    if (subprocess_s * p = g_child.load()) {
        TerminateProcess(static_cast<HANDLE>(p->hProcess), 1);
    }
    return TRUE;  // llmash stays up to clean after the run
}
#else
void on_sigint(int) {
    g_interrupted = true;
    if (subprocess_s * p = g_child.load()) {
        kill(p->child, SIGKILL);
    }
}
#endif

} // namespace

ProcessResult run_hidden(const std::vector<std::string> & argv, const std::string * stdin_data, bool capture_stdout,
                          bool wait) {
    ProcessResult  result;
    ScopedProcess  proc;
    const int      options = subprocess_option_no_window | subprocess_option_inherit_environment;
    if (!proc.create(argv, options)) {
        return result;
    }
    result.started = true;

    if (stdin_data != nullptr) {
        FILE * in = subprocess_stdin(proc.get());
        if (in != nullptr) {
            std::fwrite(stdin_data->data(), 1, stdin_data->size(), in);
            std::fflush(in);
        }
    }

    if (!wait) {
        return result;
    }

    if (capture_stdout) {
        FILE * out = subprocess_stdout(proc.get());
        if (out != nullptr) {
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof(buf), out)) > 0) {
                result.out.append(buf, n);
            }
        }
    }

    subprocess_join(proc.get(), &result.exit_code);
    return result;
}

int run_streaming(const std::vector<std::string> & argv, const std::function<void(const std::string &)> & on_line,
                  bool * interrupted) {
    ScopedProcess proc;
    const int     options = subprocess_option_no_window | subprocess_option_inherit_environment |
                        subprocess_option_combined_stdout_stderr;
    if (!proc.create(argv, options)) {
        return -1;
    }
#ifdef _WIN32
    // the child dies with llmash however llmash ends (a closed window, a crash), never left running on the card
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job != nullptr) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
        lim.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &lim, sizeof(lim)) ||
            !AssignProcessToJobObject(job, static_cast<HANDLE>(proc.get()->hProcess))) {
            CloseHandle(job);
            job = nullptr;
        }
    }
#else
    struct sigaction old_sa {};
#endif
    if (interrupted != nullptr) {
        g_interrupted = false;
        g_child       = proc.get();
#ifdef _WIN32
        SetConsoleCtrlHandler(on_ctrl, TRUE);
#else
        struct sigaction sa {};
        sa.sa_handler = on_sigint;
        sa.sa_flags   = SA_RESTART;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGINT, &sa, &old_sa);
#endif
    }
    FILE * out = subprocess_stdout(proc.get());
    if (out != nullptr) {
        // fgets hands each line over as it arrives; fread waited for a whole 4 KB, so progress came in bursts
        std::string line;
        char        buf[4096];
        while (std::fgets(buf, sizeof(buf), out) != nullptr) {
            line += buf;
            if (line.empty() || line.back() != '\n') {
                continue;  // longer than the buffer: the rest comes with the next read
            }
            line.pop_back();
            while (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (on_line) {
                on_line(line);
            }
            line.clear();
        }
        if (!line.empty() && on_line) {
            on_line(line);
        }
    }
    int code = -1;
    subprocess_join(proc.get(), &code);
    if (interrupted != nullptr) {
#ifdef _WIN32
        SetConsoleCtrlHandler(on_ctrl, FALSE);
#else
        sigaction(SIGINT, &old_sa, nullptr);
#endif
        g_child      = nullptr;
        *interrupted = g_interrupted.load();
    }
#ifdef _WIN32
    if (job != nullptr) {
        CloseHandle(job);
    }
#endif
    return code;
}

} // namespace llmash
