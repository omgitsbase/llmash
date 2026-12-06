#include "pull.h"

#include "classify.h"
#include "manager.h"

#include "gguf.h"
#include "gguf_io.h"
#include "log.h"
#include "mlx4.h"
#include "rco.h"

#ifdef _WIN32
#include <windows.h>
#include <winhttp.h>
#else
#include <curl/curl.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <regex>
#include <sstream>
#include <future>
#include <thread>

// TLS without a vendored SSL library: Windows already has one.
#ifdef _WIN32
#pragma comment(lib, "winhttp.lib")
#endif

namespace fs = std::filesystem;
using json   = nlohmann::json;

namespace llmash {

namespace {

const char * const OLLAMA_REGISTRY = "registry.ollama.ai";
const char * const HF_BASE         = "https://huggingface.co";
const char * const HUB_API         = "https://huggingface.co/api";

const std::vector<std::pair<std::string, std::pair<std::string, std::string>>> & hf_replacements() {
    static const std::vector<std::pair<std::string, std::pair<std::string, std::string>>> m = {
        {"gemma4:e4b", {"unsloth/gemma-4-E4B-it-GGUF", "Q4_K_M"}},
        {"gemma4:26b", {"unsloth/gemma-4-26B-A4B-it-GGUF", "Q4_K_M"}},
        {"gemma4:31b", {"unsloth/gemma-4-31B-it-GGUF", "Q4_K_M"}},
        {"Qwen3.6:27B", {"unsloth/Qwen3.6-27B-GGUF", "Q4_K_M"}},
        {"qwen3.5:35b", {"unsloth/Qwen3.5-35B-A3B-GGUF", "Q4_K_M"}},
        {"glm-4.7-flash:latest", {"lmstudio-community/GLM-4.7-Flash-GGUF", "Q4_K_M"}},
        {"gpt-oss:120b", {"lmstudio-community/gpt-oss-120b-GGUF", "MXFP4"}},
    };
    return m;
}

const std::vector<std::string> & hf_prefixes() {
    static const std::vector<std::string> p = {"hf:", "hf.co/", "huggingface.co/"};
    return p;
}

// ------------------------------------------------------------- small utils

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.rfind(prefix, 0) == 0;
}

bool contains(const std::string & hay, const std::string & needle) {
    return hay.find(needle) != std::string::npos;
}

bool equal_fold(const std::string & a, const std::string & b) { return lower(a) == lower(b); }

std::string base_name(const std::string & p) { return fs::path(p).filename().string(); }

std::string stem_of(const std::string & p) { return fs::path(p).stem().string(); }

const std::regex & shard_suffix_re() {
    static const std::regex re(R"(-\d+-of-\d+$)");
    return re;
}

std::string strip_shard(const std::string & stem) {
    return std::regex_replace(stem, shard_suffix_re(), "");
}

std::string short12(const std::string & digest) {
    std::string d = digest;
    if (starts_with(d, "sha256:")) {
        d = d.substr(7);
    }
    return d.size() > 12 ? d.substr(0, 12) : d;
}

json error_obj(const std::string & msg) { return json{{"error", msg}}; }

std::string first_non_empty(const std::string & a, const std::string & b) { return a.empty() ? b : a; }

std::string j_str(const json & j, const char * key) {
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) {
        return "";
    }
    if (it->is_string()) {
        return it->get<std::string>();
    }
    return it->dump();
}

int64_t j_int(const json & j, const char * key) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number()) {
        return 0;
    }
    return it->get<int64_t>();
}

// The token a gated repository needs: HF_TOKEN, or what `hf auth login` stored.
const std::string & hf_token() {
    static const std::string token = [] {
        for (const char * v : {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"}) {
            if (const std::string t = env_str(v); !t.empty()) {
                return t;
            }
        }
        const std::string hf_home = env_str("HF_HOME");
        const std::string home    = env_str("USERPROFILE", env_str("HOME"));
        for (const fs::path p : {fs::path(hf_home) / "token", fs::path(home) / ".cache" / "huggingface" / "token"}) {
            std::ifstream in(p, std::ios::binary);
            std::string   t;
            if (!hf_home.empty() || p.string().find(".cache") != std::string::npos) {
                if (in && std::getline(in, t)) {
                    while (!t.empty() && (t.back() == '\r' || t.back() == '\n' || t.back() == ' ')) {
                        t.pop_back();
                    }
                    if (!t.empty()) {
                        return t;
                    }
                }
            }
        }
        return std::string();
    }();
    return token;
}

std::string url_host(const std::string & url) {
    const size_t at = url.find("://");
    if (at == std::string::npos) {
        return "";
    }
    const size_t end = url.find_first_of("/:?", at + 3);
    return url.substr(at + 3, end == std::string::npos ? std::string::npos : end - at - 3);
}

// The token goes to the hub and nowhere else: a download is answered with a redirect to a signed CDN URL, which
// refuses a request that also carries the token.
thread_local bool g_without_token = false;
bool token_for(const std::string & url) { return !g_without_token && url_host(url) == "huggingface.co" && !hf_token().empty(); }

#ifdef _WIN32

std::wstring widen(const std::string & s) {
    if (s.empty()) {
        return std::wstring();
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], n);
    return w;
}

class Handle {
public:
    Handle() = default;
    explicit Handle(HINTERNET h) : h_(h) {}
    ~Handle() { reset(); }
    Handle(const Handle &)             = delete;
    Handle & operator=(const Handle &) = delete;
    Handle(Handle && o) noexcept : h_(o.h_) { o.h_ = nullptr; }
    Handle & operator=(Handle && o) noexcept {
        if (this != &o) {
            reset(o.h_);
            o.h_ = nullptr;
        }
        return *this;
    }
    void      reset(HINTERNET h = nullptr) {
        if (h_ != nullptr && h_ != h) {
            WinHttpCloseHandle(h_);
        }
        h_ = h;
    }
    HINTERNET get() const { return h_; }
    explicit  operator bool() const { return h_ != nullptr; }

private:
    HINTERNET h_ = nullptr;
};

// One in-flight response. Every handle it owns is closed by its destructor,
// on the error paths too.
struct Stream {
    Handle  request;
    int     status         = 0;
    int64_t content_length = -1;

    bool read_chunk(char * buf, size_t cap, size_t & got) {
        DWORD n = 0;
        got     = 0;
        if (WinHttpReadData(request.get(), buf, static_cast<DWORD>(cap), &n) == FALSE) {
            return false;
        }
        got = n;
        return true;
    }
};

struct ThreadConn {
    Handle       session;
    Handle       connect;
    std::wstring host;
    int          port    = 0;
    int          timeout = -1;
};

ThreadConn & thread_conn() {
    static thread_local ThreadConn c;
    return c;
}

std::string winhttp_error(const char * what) {
    const DWORD e = GetLastError();
    char        buf[160];
    std::snprintf(buf, sizeof(buf), "%s failed (WinHTTP error %lu)", what, static_cast<unsigned long>(e));
    return buf;
}

bool open_stream(const std::string & url, const std::string & method, const std::string & range,
                 const std::vector<std::string> & headers, Stream & st, std::string & err, int timeout_s = 0) {
    const std::wstring wurl = widen(url);

    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    std::wstring   host(256, L'\0'), path(8192, L'\0'), extra(4096, L'\0');
    uc.lpszHostName     = &host[0];
    uc.dwHostNameLength = static_cast<DWORD>(host.size() - 1);
    uc.lpszUrlPath      = &path[0];
    uc.dwUrlPathLength  = static_cast<DWORD>(path.size() - 1);
    uc.lpszExtraInfo    = &extra[0];
    uc.dwExtraInfoLength = static_cast<DWORD>(extra.size() - 1);
    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        err = "could not parse the URL " + url;
        return false;
    }
    const std::wstring host_s(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring       target(uc.lpszUrlPath, uc.dwUrlPathLength);
    target.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);

    ThreadConn & tc = thread_conn();
    if (!tc.session) {
        tc.session.reset(WinHttpOpen(L"llmash", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                     WINHTTP_NO_PROXY_BYPASS, 0));
        if (!tc.session) {
            tc.session.reset(WinHttpOpen(L"llmash", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME,
                                         WINHTTP_NO_PROXY_BYPASS, 0));
        }
        if (!tc.session) {
            err = winhttp_error("WinHttpOpen");
            return false;
        }
        tc.timeout = -1;
    }
    if (tc.timeout != timeout_s) {
        const int ms = timeout_s > 0 ? timeout_s * 1000 : 0;
        if (ms > 0) {
            WinHttpSetTimeouts(tc.session.get(), ms, ms, ms, ms);
        } else {
            WinHttpSetTimeouts(tc.session.get(), 30000, 30000, 60000, 120000);
        }
        tc.timeout = timeout_s;
    }

    if (!tc.connect || tc.host != host_s || tc.port != static_cast<int>(uc.nPort)) {
        tc.connect.reset(WinHttpConnect(tc.session.get(), host_s.c_str(), uc.nPort, 0));
        if (!tc.connect) {
            err = winhttp_error("WinHttpConnect");
            return false;
        }
        tc.host = host_s;
        tc.port = static_cast<int>(uc.nPort);
    }

    const DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    st.request.reset(WinHttpOpenRequest(tc.connect.get(), widen(method).c_str(), target.c_str(), nullptr,
                                        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags));
    if (!st.request) {
        err = winhttp_error("WinHttpOpenRequest");
        return false;
    }

    const bool  with_token = token_for(url);
    std::string extra_headers;
    if (with_token) {
        extra_headers += "Authorization: Bearer " + hf_token() + "\r\n";
        DWORD off = WINHTTP_DISABLE_REDIRECTS;
        WinHttpSetOption(st.request.get(), WINHTTP_OPTION_DISABLE_FEATURE, &off, sizeof(off));
    }
    for (const auto & h : headers) {
        extra_headers += h + "\r\n";
    }
    if (!range.empty()) {
        extra_headers += "Range: " + range + "\r\n";
    }
    if (!extra_headers.empty()) {
        const std::wstring w = widen(extra_headers);
        WinHttpAddRequestHeaders(st.request.get(), w.c_str(), static_cast<DWORD>(w.size()),
                                 WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    }

    if (!WinHttpSendRequest(st.request.get(), WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) {
        err = winhttp_error("WinHttpSendRequest");
        return false;
    }
    if (!WinHttpReceiveResponse(st.request.get(), nullptr)) {
        err = winhttp_error("WinHttpReceiveResponse");
        return false;
    }

    DWORD code = 0, len = sizeof(code);
    if (WinHttpQueryHeaders(st.request.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &code, &len, WINHTTP_NO_HEADER_INDEX)) {
        st.status = static_cast<int>(code);
    }
    if (with_token && code == 401) {
        // the token was refused: a public repository is still readable without it
        g_without_token = true;
        const bool ok   = open_stream(url, method, range, headers, st, err, timeout_s);
        g_without_token = false;
        return ok;
    }
    if (with_token && (code == 301 || code == 302 || code == 303 || code == 307 || code == 308)) {
        static thread_local int hops = 0;
        wchar_t                 loc[4096] = {};
        DWORD                   ll        = sizeof(loc);
        if (hops < 5 && WinHttpQueryHeaders(st.request.get(), WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, loc, &ll,
                                            WINHTTP_NO_HEADER_INDEX)) {
            const int   n = WideCharToMultiByte(CP_UTF8, 0, loc, -1, nullptr, 0, nullptr, nullptr);
            std::string next(static_cast<size_t>(n > 0 ? n - 1 : 0), '\0');
            if (n > 1) {
                WideCharToMultiByte(CP_UTF8, 0, loc, -1, &next[0], n, nullptr, nullptr);
            }
            if (starts_with(next, "/")) {
                next = "https://huggingface.co" + next;
            }
            hops++;
            const bool ok = open_stream(next, method, range, headers, st, err, timeout_s);
            hops--;
            return ok;
        }
    }

    wchar_t clen[64] = {};
    DWORD   clen_len = sizeof(clen);
    if (WinHttpQueryHeaders(st.request.get(), WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_HEADER_NAME_BY_INDEX, clen,
                            &clen_len, WINHTTP_NO_HEADER_INDEX)) {
        st.content_length = static_cast<int64_t>(_wcstoi64(clen, nullptr, 10));
    }
    return true;
}

#else

// ---------------------------------------------------------------- libcurl

CURLM * thread_multi() {
    static thread_local CURLM * m = curl_multi_init();
    return m;
}

CURL * thread_easy() {
    static thread_local CURL * e = curl_easy_init();
    return e;
}

struct Stream {
    CURLM *      multi = nullptr;
    CURL *       easy  = nullptr;
    curl_slist * hdrs  = nullptr;
    bool         owns  = true;
    std::string  pending;
    bool         done           = false;
    int          status         = 0;
    int64_t      content_length = -1;

    Stream() = default;
    ~Stream() {
        if (multi != nullptr && easy != nullptr) {
            curl_multi_remove_handle(multi, easy);
        }
        if (owns && easy != nullptr) {
            curl_easy_cleanup(easy);
        }
        if (owns && multi != nullptr) {
            curl_multi_cleanup(multi);
        }
        if (hdrs != nullptr) {
            curl_slist_free_all(hdrs);
        }
    }
    Stream(const Stream &)             = delete;
    Stream & operator=(const Stream &) = delete;

    bool read_chunk(char * buf, size_t cap, size_t & got) {
        got = 0;
        while (pending.empty() && !done) {
            int running = 0;
            if (curl_multi_perform(multi, &running) != CURLM_OK) {
                return false;
            }
            if (running == 0) {
                done = true;
                break;
            }
            if (pending.empty()) {
                curl_multi_poll(multi, nullptr, 0, 200, nullptr);
            }
        }
        const size_t n = std::min(cap, pending.size());
        std::memcpy(buf, pending.data(), n);
        pending.erase(0, n);
        got = n;
        return true;
    }
};

size_t curl_sink(char * data, size_t size, size_t nmemb, void * user) {
    const size_t n = size * nmemb;
    static_cast<Stream *>(user)->pending.append(data, n);
    return n;
}

bool open_stream(const std::string & url, const std::string & method, const std::string & range,
                 const std::vector<std::string> & headers, Stream & st, std::string & err, int timeout_s = 0) {
    // The handles are kept per thread and reset between requests, so libcurl
    // reuses the connection instead of opening one per range.
    st.multi = thread_multi();
    st.easy  = thread_easy();
    st.owns  = false;
    if (st.multi == nullptr || st.easy == nullptr) {
        err = "could not start a request";
        return false;
    }
    curl_easy_reset(st.easy);
    curl_easy_setopt(st.easy, CURLOPT_URL, url.c_str());
    curl_easy_setopt(st.easy, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(st.easy, CURLOPT_WRITEFUNCTION, curl_sink);
    curl_easy_setopt(st.easy, CURLOPT_WRITEDATA, &st);
    curl_easy_setopt(st.easy, CURLOPT_USERAGENT, "llmash");
    curl_easy_setopt(st.easy, CURLOPT_ACCEPT_ENCODING, "");
    curl_easy_setopt(st.easy, CURLOPT_CONNECTTIMEOUT, static_cast<long>(timeout_s > 0 ? timeout_s : 30));
    if (method == "HEAD") {
        curl_easy_setopt(st.easy, CURLOPT_NOBODY, 1L);
    } else if (method != "GET") {
        curl_easy_setopt(st.easy, CURLOPT_CUSTOMREQUEST, method.c_str());
    }
    if (!range.empty()) {
        const std::string bytes = starts_with(range, "bytes=") ? range.substr(6) : range;
        curl_easy_setopt(st.easy, CURLOPT_RANGE, bytes.c_str());
    }
    if (token_for(url)) {
        curl_easy_setopt(st.easy, CURLOPT_XOAUTH2_BEARER, hf_token().c_str());
        curl_easy_setopt(st.easy, CURLOPT_HTTPAUTH, static_cast<long>(CURLAUTH_BEARER));
    }
    for (const std::string & h : headers) {
        st.hdrs = curl_slist_append(st.hdrs, h.c_str());
    }
    if (st.hdrs != nullptr) {
        curl_easy_setopt(st.easy, CURLOPT_HTTPHEADER, st.hdrs);
    }
    if (curl_multi_add_handle(st.multi, st.easy) != CURLM_OK) {
        err = "could not start a request";
        return false;
    }

    // Perform until the response line has arrived, which is when the status
    // code becomes readable. A redirect's code is not the answer while curl is
    // still following it: GitHub serves every release asset through a 302.
    for (;;) {
        int running = 0;
        if (curl_multi_perform(st.multi, &running) != CURLM_OK) {
            err = "the request failed";
            return false;
        }
        long code = 0;
        curl_easy_getinfo(st.easy, CURLINFO_RESPONSE_CODE, &code);
        if (code >= 300 && code < 400 && running != 0) {
            st.pending.clear();
            curl_multi_poll(st.multi, nullptr, 0, 200, nullptr);
            continue;
        }
        if (code != 0) {
            st.status = static_cast<int>(code);
            break;
        }
        if (running == 0) {
            st.done = true;
            int      left = 0;
            CURLMsg * m   = curl_multi_info_read(st.multi, &left);
            err = (m != nullptr && m->data.result != CURLE_OK) ? curl_easy_strerror(m->data.result)
                                                               : "the request failed";
            return false;
        }
        curl_multi_poll(st.multi, nullptr, 0, 200, nullptr);
    }
    if (st.status == 401 && token_for(url)) {
        // the token was refused: a public repository is still readable without it
        curl_multi_remove_handle(st.multi, st.easy);
        st.pending.clear();
        g_without_token = true;
        const bool ok   = open_stream(url, method, range, headers, st, err, timeout_s);
        g_without_token = false;
        return ok;
    }
    curl_off_t len = -1;
    if (curl_easy_getinfo(st.easy, CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &len) == CURLE_OK && len >= 0) {
        st.content_length = static_cast<int64_t>(len);
    }
    return true;
}

#endif

// ------------------------------------------------- GGUF header, from a URL

// pull.go's own quantisation table.
std::string gguf_file_type(int64_t ft) {
    switch (ft) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 7:  return "Q8_0";
        case 8:  return "Q5_0";
        case 9:  return "Q5_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";
        case 22: return "IQ3_XS";
        case 23: return "IQ3_XXS";
        case 24: return "IQ1_S";
        case 25: return "IQ4_NL";
        case 26: return "IQ3_S";
        case 27: return "IQ3_M";
        case 28: return "IQ2_S";
        case 29: return "IQ2_M";
        case 30: return "IQ4_XS";
        case 31: return "IQ1_M";
        case 32: return "BF16";
        case 38: return "MXFP4";
        default: return "";
    }
}

// Only what unloadableBuild/quantOfFileType/hfEquivalent ask of a header;
// ggufMetaFrom's full any-typed map has no other caller here.
struct HeaderMeta {
    std::string              arch;
    std::string              size_label;
    int64_t                  file_type = -1;
    int64_t                  embd      = 0; // <arch>.embedding_length
    std::vector<std::string> keys;
};

HeaderMeta read_header_meta(std::istream & in) {
    HeaderMeta m;
    char       magic[4] = {};
    if (!in.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        return m;
    }
    GGUFReader g(in);
    g.u32(); // version
    g.u64(); // tensor count
    const uint64_t n_kv = g.u64();
    if (g.bad()) {
        return m;
    }
    for (uint64_t i = 0; i < n_kv && !g.bad(); i++) {
        const std::string key  = g.str();
        const uint32_t    type = g.u32();
        if (g.bad()) {
            break;
        }
        if (key == "general.architecture" && type == GGUF_STRING) {
            const std::string v = g.str();
            if (g.bad()) break;
            m.arch = v;
        } else if (key == "general.size_label" && type == GGUF_STRING) {
            const std::string v = g.str();
            if (g.bad()) break;
            m.size_label = v;
        } else if (key == "general.file_type") {
            int64_t v = 0;
            if (g.read_int(type, v) && !g.bad()) {
                m.file_type = v;
            }
            if (g.bad()) break;
        } else if (ends_with(key, ".embedding_length")) {
            int64_t v = 0;
            if (g.read_int(type, v) && !g.bad()) {
                m.embd = v;
            }
            if (g.bad()) break;
        } else {
            g.skip_value(type);
            if (g.bad()) break;
        }
        m.keys.push_back(key);
    }
    return m;
}

// The first few MB of a remote GGUF: every key that precedes the tokenizer,
// which is what tells one build from another.
HeaderMeta probe_gguf_header(const std::string & url) {
    const HttpResult r = http_request(url, "GET", "bytes=0-4194303");
    if (!r.error.empty() || (r.status != 200 && r.status != 206)) {
        return HeaderMeta{};
    }
    std::istringstream in(r.body, std::ios::binary);
    return read_header_meta(in);
}

// What makes a registry build unreadable for llama.cpp, or "" for a plain
// text-model GGUF.
std::string unloadable_build(const HeaderMeta & m) {
    if (m.arch.empty()) {
        return "";
    }
    if (m.arch == "mllama") {
        return "is packaged for Ollama's own runtime";
    }
    const std::string vp = m.arch + ".vision.", ap = m.arch + ".audio.";
    bool              vision = false, audio = false;
    for (const auto & k : m.keys) {
        if (starts_with(k, vp)) vision = true;
        if (starts_with(k, ap)) audio = true;
    }
    if (vision && audio) return "bundles its vision and audio encoders into the one file";
    if (vision) return "bundles its vision encoder into the one file";
    if (audio) return "bundles its audio encoder into the one file";
    return "";
}

std::string quant_of_file_type(const HeaderMeta & m) {
    const std::string q = m.file_type >= 0 ? gguf_file_type(m.file_type) : std::string();
    return q.empty() ? "Q4_K_M" : q;
}

// -------------------------------------------------------------- hub client

// draft.go's hubGet: no account, no token, and a limited body.
bool hub_get(const std::string & url, json & out, std::string & err) {
    const HttpResult r = http_request(url, "GET", "", {"User-Agent: llmash", "Accept: application/json"});
    if (!r.error.empty()) {
        err = r.error;
        return false;
    }
    if (r.status == 429) {
        err = "Hugging Face is rate limiting this address; try again in a minute";
        return false;
    }
    if (r.status != 200) {
        err = "hub answered " + std::to_string(r.status);
        return false;
    }
    out = json::parse(r.body, nullptr, false);
    if (out.is_discarded()) {
        err = "hub answered with something that is not JSON";
        return false;
    }
    return true;
}

std::string url_query_escape(const std::string & s) {
    static const char * hex = "0123456789ABCDEF";
    std::string         out;
    for (const unsigned char c : s) {
        if (std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.' || c == '~') {
            out += static_cast<char>(c);
        } else if (c == ' ') {
            out += '+';
        } else {
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 0xF];
        }
    }
    return out;
}

// ------------------------------------------------------------ block maps

int64_t block_count(int64_t total) {
    const int64_t n = (total + dl_block() - 1) / dl_block();
    return n < 1 ? 1 : n;
}

std::vector<unsigned char> load_block_map(const std::string & idx_path, int64_t nblocks) {
    std::vector<unsigned char> have(static_cast<size_t>(nblocks), 0);
    std::ifstream              in(idx_path, std::ios::binary);
    if (!in) {
        return have;
    }
    const std::string b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (static_cast<int64_t>(b.size()) == nblocks) {
        std::memcpy(have.data(), b.data(), b.size());
    }
    return have;
}

bool save_block_map(const std::string & idx_path, const std::vector<unsigned char> & have) {
    std::ofstream out(idx_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char *>(have.data()), static_cast<std::streamsize>(have.size()));
    return out.good();
}

struct BlockPlan {
    std::vector<int64_t> todo;
    int64_t              done = 0;
};

BlockPlan plan_blocks(const std::vector<unsigned char> & have, int64_t total) {
    BlockPlan p;
    for (int64_t i = 0; i < static_cast<int64_t>(have.size()); i++) {
        if (have[static_cast<size_t>(i)] == 1) {
            p.done += dl_block();
        } else {
            p.todo.push_back(i);
        }
    }
    if (p.done > total) {
        p.done = total;
    }
    return p;
}

// A .part left by an older single-stream download has no block map, so the
// whole blocks it already holds are marked before the streams start.
bool seed_block_map(const std::string & tmp, int64_t total, int64_t & prefix) {
    prefix = 0;
    const std::string idx = tmp + ".idx";
    std::error_code   ec;
    if (!fs::is_regular_file(tmp, ec) || fs::is_regular_file(idx, ec)) {
        return false;
    }
    const uintmax_t sz = fs::file_size(tmp, ec);
    if (ec) {
        return false;
    }
    prefix = static_cast<int64_t>(sz);
    const int64_t              n = block_count(total);
    std::vector<unsigned char> have(static_cast<size_t>(n), 0);
    for (int64_t i = 0; i < prefix / dl_block() && i < n; i++) {
        have[static_cast<size_t>(i)] = 1;
    }
    save_block_map(idx, have);
    return true;
}

// ------------------------------------------------------------- aliases

bool write_alias(const Config & cfg, const std::string & file, const std::string & name, std::string & err) {
    const fs::path  dir = loose_dir(cfg);
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path path = dir / "aliases.json";

    json data = json::object();
    {
        std::ifstream in(path, std::ios::binary);
        if (in) {
            json parsed = json::parse(in, nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) {
                data = std::move(parsed);
            }
        }
    }
    data[file] = name;

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "could not open " + path.string();
        return false;
    }
    out << data.dump(2);
    if (!out.good()) {
        err = "could not write " + path.string();
        return false;
    }
    return true;
}

} // namespace

// ============================================================== transport

HttpResult http_request(const std::string & url, const std::string & method, const std::string & range,
                        const std::vector<std::string> & headers, int timeout_s) {
    HttpResult out;
    Stream     st;
    if (!open_stream(url, method, range, headers, st, out.error, timeout_s)) {
        return out;
    }
    out.status         = st.status;
    out.content_length = st.content_length;

    std::vector<char> buf(64 * 1024);
    size_t            got = 0;
    // Beyond this a caller wanted a file, and those go through fetch_blob.
    const size_t cap = 64u * 1024u * 1024u;
    while (st.read_chunk(buf.data(), buf.size(), got) && got > 0) {
        out.body.append(buf.data(), got);
        if (out.body.size() >= cap) {
            break;
        }
    }
    return out;
}

// ============================================================ GGUFReader

uint32_t GGUFReader::u32() {
    uint32_t v = 0;
    if (!in_.read(reinterpret_cast<char *>(&v), 4)) {
        bad_ = true;
        return 0;
    }
    return v;
}

uint64_t GGUFReader::u64() {
    uint64_t v = 0;
    if (!in_.read(reinterpret_cast<char *>(&v), 8)) {
        bad_ = true;
        return 0;
    }
    return v;
}

std::string GGUFReader::str() {
    const uint64_t n = u64();
    if (bad_ || n > (64ull << 20)) {
        bad_ = true;
        return "";
    }
    std::string s(static_cast<size_t>(n), '\0');
    if (n != 0 && !in_.read(&s[0], static_cast<std::streamsize>(n))) {
        bad_ = true;
        return "";
    }
    return s;
}

void GGUFReader::skip(int64_t n) {
    if (n < 0) {
        bad_ = true;
        return;
    }
    in_.seekg(n, std::ios::cur);
    if (!in_) {
        bad_ = true;
    }
}

void GGUFReader::skip_value(uint32_t type) {
    switch (type) {
        case GGUF_U8:
        case GGUF_I8:
        case GGUF_BOOL: skip(1); return;
        case GGUF_U16:
        case GGUF_I16: skip(2); return;
        case GGUF_U32:
        case GGUF_I32:
        case GGUF_F32: skip(4); return;
        case GGUF_U64:
        case GGUF_I64:
        case GGUF_F64: skip(8); return;
        case GGUF_STRING: str(); return;
        case GGUF_ARRAY: break;
        default: bad_ = true; return;
    }
    const uint32_t et = u32();
    const uint64_t n  = u64();
    if (bad_) {
        return;
    }
    // The skip has to be exact: land one byte off and every key after the
    // array is read from the middle of it.
    switch (et) {
        case GGUF_U8:
        case GGUF_I8:
        case GGUF_BOOL: skip(static_cast<int64_t>(n)); return;
        case GGUF_U16:
        case GGUF_I16: skip(static_cast<int64_t>(n) * 2); return;
        case GGUF_U32:
        case GGUF_I32:
        case GGUF_F32: skip(static_cast<int64_t>(n) * 4); return;
        case GGUF_U64:
        case GGUF_I64:
        case GGUF_F64: skip(static_cast<int64_t>(n) * 8); return;
        case GGUF_STRING:
            for (uint64_t i = 0; i < n && !bad_; i++) {
                const uint64_t ln = u64();
                if (bad_) return;
                skip(static_cast<int64_t>(ln));
            }
            return;
        default:
            for (uint64_t i = 0; i < n && !bad_; i++) {
                skip_value(et);
            }
            return;
    }
}

bool GGUFReader::read_int(uint32_t type, int64_t & out) {
    switch (type) {
        case GGUF_U8: {
            uint8_t v = 0;
            if (!in_.read(reinterpret_cast<char *>(&v), 1)) { bad_ = true; return false; }
            out = v;
            return true;
        }
        case GGUF_I8: {
            int8_t v = 0;
            if (!in_.read(reinterpret_cast<char *>(&v), 1)) { bad_ = true; return false; }
            out = v;
            return true;
        }
        case GGUF_U16: {
            uint16_t v = 0;
            if (!in_.read(reinterpret_cast<char *>(&v), 2)) { bad_ = true; return false; }
            out = v;
            return true;
        }
        case GGUF_I16: {
            int16_t v = 0;
            if (!in_.read(reinterpret_cast<char *>(&v), 2)) { bad_ = true; return false; }
            out = v;
            return true;
        }
        case GGUF_U32: out = static_cast<int64_t>(u32()); return !bad_;
        case GGUF_I32: out = static_cast<int32_t>(u32()); return !bad_;
        case GGUF_U64:
        case GGUF_I64: out = static_cast<int64_t>(u64()); return !bad_;
        default: skip_value(type); return false;
    }
}

// ========================================================= draft-file names

const std::vector<DraftKind> & draft_kinds() {
    static const std::vector<DraftKind> kinds = {
        // a DSpark drafter is the default where one is published, then a DFlash tree, then a model's MTP head
        {"mtp", "draft-mtp", 50, {}},
        {"eagle3", "draft-eagle3", 40, {"eagle3", "eagle-3", "eagle_3"}},
        {"dspark", "draft-dspark", 70, {"dspark", "d-spark"}},
        {"dflash", "draft-dflash", 60, {"dflash", "d-flash"}},
        {"draft", "draft-simple", 10, {"draft", "speculator", "speculative"}},
    };
    return kinds;
}

const DraftKind * kind_of(const std::string & text) {
    const std::string low  = lower(text);
    std::string       base = low;
    const size_t      i    = base.find_last_of("/\\");
    if (i != std::string::npos) {
        base = base.substr(i + 1);
    }
    const auto & kinds = draft_kinds();
    // an MTP head is published next to its model as mtp-<model>.gguf; the
    // word alone also names models that carry a head of their own
    if (starts_with(base, "mtp-") || starts_with(base, "mtp_") || contains(base, ".mtp.")) {
        return &kinds[0];
    }
    for (size_t k = 0; k < kinds.size(); k++) {
        for (const auto & w : kinds[k].words) {
            if (contains(low, w)) {
                return &kinds[k];
            }
        }
    }
    return nullptr;
}

// ============================================================== HF listing

std::string quant_tag(const std::string & name) {
    static const std::regex re(
        R"((?:^|[-_.])((?:UD-)?(?:IQ|Q|TQ|PQ|PTQ)[1-8](?:_[0-9A-Z]+)*|BF16|F16|F32|MXFP4(?:_MOE)?|NVFP4)(?:[-_.]|$))",
        std::regex::icase);
    const std::string base = name.substr(name.find_last_of("/\\") + 1);  // a repo may keep each build in a folder
    std::smatch       m;
    if (!std::regex_search(base, m, re)) {
        return "";
    }
    return upper(m[1].str());
}

// the tag with the part of the stem that tells two builds of it apart: an all-capitals word of up to three letters
// before it (AD-, UD-) and whatever follows it (-Q2)
static std::string distinguished(const std::string & stem, const std::string & tag) {
    static const std::regex re(
        R"((?:^|[-_.])((?:UD-)?(?:IQ|Q|TQ|PQ|PTQ)[1-8](?:_[0-9A-Z]+)*|BF16|F16|F32|MXFP4(?:_MOE)?|NVFP4)(?:[-_.]|$))",
        std::regex::icase);
    std::smatch m;
    if (!std::regex_search(stem, m, re)) {
        return tag;
    }
    const size_t pos = static_cast<size_t>(m.position(1));
    const size_t end = pos + static_cast<size_t>(m.length(1));
    std::string  prefix;
    if (pos >= 2 && (stem[pos - 1] == '-' || stem[pos - 1] == '_' || stem[pos - 1] == '.')) {
        size_t s = pos - 1;
        while (s > 0 && stem[s - 1] != '-' && stem[s - 1] != '_' && stem[s - 1] != '.') {
            s--;
        }
        const std::string word = stem.substr(s, pos - 1 - s);
        const bool caps = !word.empty() && word.size() <= 3 &&
                          std::all_of(word.begin(), word.end(), [](unsigned char c) { return c >= 'A' && c <= 'Z'; });
        if (caps) {
            prefix = word + "-";
        }
    }
    return upper(prefix + tag + stem.substr(end));
}

std::vector<std::string> build_names(const std::vector<HfFile> & files) {
    std::vector<std::string>                     tag(files.size()), stem(files.size()), out(files.size());
    std::map<std::string, std::set<std::string>> stems_of;
    for (size_t i = 0; i < files.size(); i++) {
        tag[i]           = quant_tag(files[i].name);
        std::string base = files[i].name.substr(files[i].name.find_last_of("/\\") + 1);
        if (ends_with(lower(base), ".gguf")) {
            base.resize(base.size() - 5);
        }
        stem[i] = strip_shard(base);
        if (!tag[i].empty()) {
            stems_of[tag[i]].insert(lower(stem[i]));
        }
    }
    for (size_t i = 0; i < files.size(); i++) {
        if (!tag[i].empty()) {
            out[i] = stems_of[tag[i]].size() == 1 ? tag[i] : distinguished(stem[i], tag[i]);
        }
    }
    // two different files still under one name: the stem past what the whole group shares
    for (const auto & [t, stems] : stems_of) {
        if (stems.size() < 2) {
            continue;
        }
        std::map<std::string, std::set<std::string>> stems_by_name;
        for (size_t i = 0; i < files.size(); i++) {
            if (tag[i] == t) {
                stems_by_name[out[i]].insert(lower(stem[i]));
            }
        }
        const bool clash = std::any_of(stems_by_name.begin(), stems_by_name.end(), [](const auto & kv) { return kv.second.size() > 1; });
        if (!clash) {
            continue;
        }
        const std::string & first  = *stems.begin();
        size_t              common = first.size();
        for (const std::string & s : stems) {
            size_t k = 0;
            while (k < common && k < s.size() && s[k] == first[k]) {
                k++;
            }
            common = k;
        }
        for (size_t i = 0; i < files.size(); i++) {
            if (tag[i] != t) {
                continue;
            }
            std::string n = stem[i].substr((std::min)(common, stem[i].size()));
            while (!n.empty() && (n[0] == '-' || n[0] == '_' || n[0] == '.')) {
                n.erase(0, 1);
            }
            out[i] = upper(n.empty() ? stem[i] : n);
        }
    }
    return out;
}

std::string hf_download_url(const std::string & repo, const std::string & file) {
    return std::string(HF_BASE) + "/" + repo + "/resolve/main/" + file;
}

bool is_imatrix_file(const HfFile & f) {
    const std::string low = lower(f.name);
    if (!contains(low, "imatrix")) {
        return false;
    }
    if (!ends_with(low, ".gguf") || quant_tag(f.name).empty()) {
        return true;
    }
    return f.size > 0 && f.size < (64ll << 20);
}

namespace {

// The GGUF entries of /api/models/<repo>?blobs=true, and the extensions of
// everything else, which is what a repo holding no GGUF is named by. False
// only for a body that is not the JSON object the API documents.
bool parse_hf_siblings(const std::string & body, std::vector<HfFile> & out, std::set<std::string> * others = nullptr) {
    const json d = json::parse(body, nullptr, false);
    if (d.is_discarded() || !d.is_object()) {
        return false;
    }
    const auto it = d.find("siblings");
    if (it == d.end() || !it->is_array()) {
        return true;
    }
    for (const auto & f : *it) {
        if (!f.is_object()) {
            continue;
        }
        HfFile h;
        h.name = j_str(f, "rfilename");
        h.size = j_int(f, "size");
        // The importance file is the other thing worth listing, and it has no
        // one extension: .imatrix, a GGUF, or unsloth's imatrix_unsloth.dat.
        const std::string low = lower(h.name);
        if (ends_with(low, ".gguf") || contains(low, "imatrix")) {
            out.push_back(std::move(h));
        } else if (others != nullptr) {
            const size_t dot = low.rfind('.');
            if (dot != std::string::npos && dot + 1 < low.size()) {
                others->insert(low.substr(dot + 1));
            }
        }
    }
    return true;
}

} // namespace

std::string hf_pipeline_tag(const std::string & repo) {
    const HttpResult r = http_request(std::string(HF_BASE) + "/api/models/" + repo, "GET", "", {}, 5);
    if (r.status != 200) {
        return "";
    }
    const json d = json::parse(r.body, nullptr, false);
    return d.is_object() && d.contains("pipeline_tag") && d["pipeline_tag"].is_string() ? d["pipeline_tag"].get<std::string>() : "";
}

std::vector<std::string> hf_repo_files(const std::string & repo) {
    std::vector<std::string> out;
    const HttpResult         r = http_request(std::string(HF_BASE) + "/api/models/" + repo, "GET", "", {}, 20);
    if (r.status != 200) {
        return out;
    }
    const json d = json::parse(r.body, nullptr, false);
    if (!d.is_object()) {
        return out;
    }
    for (const auto & s : d.value("siblings", json::array())) {
        if (s.is_object() && s.contains("rfilename") && s["rfilename"].is_string()) {
            out.push_back(s["rfilename"].get<std::string>());
        }
    }
    return out;
}

std::string hf_base_model(const std::string & repo, std::string * relation) {
    static std::mutex                                                     mu;
    static std::map<std::string, std::pair<std::string, std::string>> known;  // repo -> base, relation
    {
        std::lock_guard<std::mutex> lock(mu);
        if (const auto it = known.find(repo); it != known.end()) {
            if (relation != nullptr) {
                *relation = it->second.second;
            }
            return it->second.first;
        }
    }
    HttpResult r;
    for (int attempt = 0; attempt < 2; attempt++) {
        r = http_request(std::string(HF_BASE) + "/api/models/" + repo, "GET", "", {}, 20);
        if (r.status == 200 || r.status == 401 || r.status == 404) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    std::string base, rel;
    if (r.status == 200) {
        const json d = json::parse(r.body, nullptr, false);
        if (d.is_object() && d.contains("cardData") && d["cardData"].is_object()) {
            rel          = d["cardData"].value("base_model_relation", std::string());
            const json b = d["cardData"].value("base_model", json());
            if (b.is_string()) {
                base = b.get<std::string>();
            } else if (b.is_array() && !b.empty() && b[0].is_string()) {
                base = b[0].get<std::string>();
            }
        }
    }
    if (r.status == 200 || r.status == 401 || r.status == 404) {
        std::lock_guard<std::mutex> lock(mu);
        known[repo] = {base, rel};
    }
    if (relation != nullptr) {
        *relation = rel;
    }
    return base;
}

std::string hf_find_repo_by_file(const std::string & filename, int64_t size) {
    // the name without its width: the hub searches repository names, and those carry the model's name
    static const std::regex width(R"([-_.](i?q\d[a-z0-9_]*|f16|f32|bf16|ud[-_].*|nvfp4.*|mxfp4.*|rco[-_.].*)$)", std::regex::icase);
    const std::string stem  = fs::path(filename).stem().string();
    const std::string query = std::regex_replace(stem, width, "");
    if (query.size() < 3) {
        return "";
    }
    std::string escaped;
    for (const unsigned char c : query) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.') {
            escaped += static_cast<char>(c);
        } else {
            char buf[4];
            std::snprintf(buf, sizeof(buf), "%%%02X", c);
            escaped += buf;
        }
    }
    const HttpResult r = http_request(std::string(HF_BASE) + "/api/models?search=" + escaped + "&filter=gguf&limit=20&full=true",
                                      "GET", "", {}, 10);
    if (r.status != 200) {
        return "";
    }
    const json d = json::parse(r.body, nullptr, false);
    if (!d.is_array()) {
        return "";
    }
    std::vector<std::string> holders;
    for (const auto & m : d) {
        if (!m.is_object() || !m.contains("id") || !m["id"].is_string()) {
            continue;
        }
        for (const auto & s : m.value("siblings", json::array())) {
            const std::string rf = s.is_object() ? s.value("rfilename", "") : "";
            if (equal_fold(fs::path(rf).filename().string(), filename)) {
                holders.push_back(m["id"].get<std::string>());
                break;
            }
        }
    }
    if (holders.size() == 1) {
        return holders.front();
    }
    for (size_t i = 0; i < holders.size() && i < 4; i++) {
        for (const HfFile & f : hf_files(holders[i])) {
            if (equal_fold(fs::path(f.name).filename().string(), filename) && f.size == size) {
                return holders[i];
            }
        }
    }
    return "";
}

SourceRecord read_source(const std::string & dir, const std::string & file) {
    SourceRecord  s;
    std::ifstream in(fs::path(dir) / "sources.json", std::ios::binary);
    if (!in) {
        return s;
    }
    const json j = json::parse(in, nullptr, false);
    if (!j.is_object() || !j.contains(file) || !j[file].is_object()) {
        return s;
    }
    const json & e = j[file];
    s.repo         = e.value("repo", "");
    s.from         = e.value("from", "");
    s.pipeline_tag = e.value("pipeline_tag", "");
    s.checked      = e.value("checked", false);
    return s;
}

bool write_source(const std::string & dir, const std::string & file, const SourceRecord & s) {
    const fs::path path = fs::path(dir) / "sources.json";
    json           data = json::object();
    {
        std::ifstream in(path, std::ios::binary);
        if (in) {
            json parsed = json::parse(in, nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) {
                data = std::move(parsed);
            }
        }
    }
    data[file] = json{{"repo", s.repo}, {"from", s.from}, {"pipeline_tag", s.pipeline_tag}, {"checked", s.checked}};
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out << data.dump(2) << "\n";
    return out.good();
}

std::vector<HfFile> hf_files(const std::string & repo, std::string * err, std::set<std::string> * others) {
    if (err != nullptr) {
        err->clear();
    }
    const HttpResult r = http_request(std::string(HF_BASE) + "/api/models/" + repo + "?blobs=true");
    if (!r.error.empty()) {
        if (err != nullptr) *err = r.error;
        return {};
    }
    if (r.status != 200) {
        return {};
    }
    std::vector<HfFile> out;
    if (!parse_hf_siblings(r.body, out, others)) {
        if (err != nullptr) *err = "the Hugging Face API answered with something that is not JSON";
        return {};
    }
    return out;
}

namespace {

// The model a repo's name says it holds, lower-cased and without the words for
// the format it is kept in, so another repo's name can be held against it.
std::string model_name_of(const std::string & repo) {
    std::string name = lower(repo.substr(repo.find('/') + 1));
    for (const char * drop : {"-mlx", "-exl3", "-exl2", "-awq", "-gptq", "-4bit", "-8bit", "-bf16", "-fp8", "-i1-gguf",
                              "-gguf", "-gsq-rco"}) {
        for (size_t at = name.find(drop); at != std::string::npos; at = name.find(drop)) {
            name.erase(at, std::strlen(drop));
        }
    }
    if (ends_with(name, "-hf")) {
        name.resize(name.size() - 3);  // meta-llama's -hf repos, which no GGUF of them is named after
    }
    return name;
}

// The repos a hub entry's card names as its base: cardData's base_model, and
// the base_model:<repo> and base_model:<relation>:<repo> tags the hub makes of it.
std::vector<std::string> base_models_of(const HubModel & m) {
    std::vector<std::string> out;
    const auto add = [&out](const std::string & b) {
        const auto same = [&b](const std::string & o) { return equal_fold(o, b); };
        if (!b.empty() && std::none_of(out.begin(), out.end(), same)) {
            out.push_back(b);
        }
    };
    for (const std::string & b : m.base_models) {
        add(b);
    }
    for (const std::string & t : m.tags) {
        if (starts_with(t, "base_model:")) {
            const std::string b = t.substr(std::strlen("base_model:"));
            add(b.substr(b.find(':') + 1));  // a repo id holds no colon, a relation is followed by one
        }
    }
    return out;
}

// Whether a hub entry is a GGUF of `repo`'s model itself rather than of a
// fine-tune, merge or abliteration of it. Its name has to be the model's own
// with nothing added but what GGUF repos are named with: "-GGUF", mradermacher's
// "-i1", a GSQ-RCO build's marker, one build's quant as GGUF-my-repo names its
// repos, and bartowski's "<org>_" in front. A card that names a base has to
// name this repo or one of the same name, as unsloth/Qwen3-8B's GGUF names
// Qwen/Qwen3-8B; a derivative's names the derivative.
bool converts(const HubModel & hit, const std::string & repo) {
    const std::string want = model_name_of(repo);
    if (want.empty()) {
        return false;
    }
    std::vector<std::string> orgs{lower(repo.substr(0, repo.find('/')))};
    const std::vector<std::string> bases = base_models_of(hit);
    bool                           named = bases.empty();
    for (const std::string & b : bases) {
        if (equal_fold(b, repo) || model_name_of(b) == want) {
            named = true;
            orgs.push_back(lower(b.substr(0, b.find('/'))));
        }
    }
    if (!named) {
        return false;
    }
    std::string name = lower(hit.id.substr(hit.id.find('/') + 1));
    bool        gguf = false;
    for (const char * suffix : {"-gguf", "_gguf", ".gguf"}) {
        if (ends_with(name, suffix)) {
            name.resize(name.size() - std::strlen(suffix));
            gguf = true;
            break;
        }
    }
    if (!gguf) {
        return false;  // "-GGUF-MLX", "-GGUF-<someone>": a word after it is a word added
    }
    const auto is_want = [&](const std::string & n) {
        return n == want ||
               std::any_of(orgs.begin(), orgs.end(), [&](const std::string & o) { return n == o + "_" + want; });
    };
    static const std::regex quant_end(
        R"([-_.]((?:ud-)?(?:iq|q|tq)[1-8](?:_[0-9a-z]+)*|bf16|f16|f32|mxfp4(?:_moe)?|nvfp4)$)");
    // the naming words come off the end one at a time, in any order, and the
    // name is tried after each in case the model's own name ends in one
    for (;;) {
        if (is_want(name)) {
            return true;
        }
        std::smatch m;
        if (std::regex_search(name, m, quant_end)) {
            name.resize(static_cast<size_t>(m.position(0)));
            continue;
        }
        bool cut = false;
        for (const char * word : {"-i1", "-imatrix", "-imat", "-gsq-rco", "-mtp"}) {
            if (ends_with(name, word)) {
                name.resize(name.size() - std::strlen(word));
                cut = true;
                break;
            }
        }
        if (!cut) {
            return false;
        }
    }
}

} // namespace

bool gguf_of_model(const HubModel & hit, const std::string & model) { return converts(hit, "x/" + model); }

// Repos carrying a GGUF of `repo`'s model itself, for one that carries none, in
// the hub's order. The query is the repo's own name with the format words taken
// off it. The GGUFs of other models the search turns up, fine-tunes, merges and
// abliterations of it or the model it came from, go into `lookalikes`: they are
// named when nothing else is found, never taken in its place.
std::vector<std::string> gguf_repos_for(const std::string & repo, int want, std::vector<std::string> * lookalikes) {
    std::string name = repo.substr(repo.find('/') + 1);
    for (const char * drop : {"-mlx", "-MLX", "-exl3", "-EXL3", "-exl2", "-AWQ", "-awq", "-GPTQ", "-gptq", "-4bit",
                              "-8bit", "-bf16", "-BF16", "-fp8", "-FP8"}) {
        for (size_t at = name.find(drop); at != std::string::npos; at = name.find(drop)) {
            name.erase(at, std::strlen(drop));
        }
    }
    // A fine-tune's full name matches nothing, so the query gives up words from
    // the end until some GGUF turns up. A shorter name only finds other models,
    // which are there to be named.
    std::vector<std::string> parts;
    for (size_t at = 0; at < name.size();) {
        const size_t dash = name.find('-', at);
        parts.push_back(name.substr(at, dash == std::string::npos ? dash : dash - at));
        at = dash == std::string::npos ? name.size() : dash + 1;
    }
    std::vector<std::string> out;
    bool                     found = false;
    for (size_t keep = parts.size(); keep >= 1 && !found; keep--) {
        std::string q;
        for (size_t i = 0; i < keep; i++) {
            q += (i ? "-" : "") + parts[i];
        }
        for (const HubModel & m : hub_search(q + " GGUF", 30)) {
            if (!contains(lower(m.id), "gguf") || equal_fold(m.id, repo)) {
                continue;
            }
            found = true;
            if (converts(m, repo)) {
                if (static_cast<int>(out.size()) < want) {
                    out.push_back(m.id);
                }
            } else if (lookalikes != nullptr && static_cast<int>(lookalikes->size()) < want) {
                lookalikes->push_back(m.id);
            }
        }
    }
    return out;
}

namespace {
std::vector<HfFile> pick_rco_source(const std::vector<HfFile> & files, double bpw);
}

std::vector<QuantInfo> gsq_rco_quants(const std::string & repo) {
    std::vector<QuantInfo> out;
    std::string            base = repo.substr(repo.find('/') + 1);
    for (const char * drop : {"-i1-GGUF", "-GGUF", "-gguf", "-GSQ-RCO"}) {
        if (const size_t at = base.find(drop); at != std::string::npos) {
            base.erase(at, std::strlen(drop));
        }
    }
    std::string found;
    for (const HubModel & m : hub_search(base + " GSQ-RCO", 10)) {
        const std::string low = lower(m.id);
        if (low.find("gsq-rco") == std::string::npos || low.find("gguf") == std::string::npos ||
            equal_fold(m.id, repo) || !converts(m, repo)) {
            continue;  // a Heretic or Uncensored GSQ-RCO build is another model's
        }
        if (found.empty() || starts_with(low, "ista-daslab/")) {
            found = m.id;
        }
    }
    if (found.empty()) {
        return out;
    }
    std::string err;
    for (QuantInfo q : quants_of(hf_files(found, &err))) {
        if (err.empty()) {
            q.repo = found;
            out.push_back(q);
        }
    }
    return out;
}

// bartowski names a repo "<org>_<model>": Qwen_Qwen3.6-35B-A3B
std::string without_org(const std::string & name) {
    const size_t u = name.find('_');
    return u != std::string::npos && u < name.find('.') && u < name.find('-') ? name.substr(u + 1) : name;
}

// Whether a GGUF repo's card says it was quantized from `repo`'s model, or from a quantization of it such as
// NVIDIA's own NVFP4 checkpoint. A fine-tune is quantized from the fine-tune, so it never counts.
bool quantized_from(const HubModel & m, const std::string & repo) {
    if (std::find(m.tags.begin(), m.tags.end(), "gguf") == m.tags.end()) {
        return false;
    }
    const std::string want = without_org(model_name_of(repo));
    for (const std::string & t : m.tags) {
        static const std::string pre = "base_model:quantized:";
        if (!starts_with(t, pre)) {
            continue;
        }
        std::string b = lower(t.substr(pre.size()));
        for (const char * fp4 : {"-nvfp4", "-mxfp4"}) {
            if (ends_with(b, fp4)) {
                b.resize(b.size() - std::strlen(fp4));
            }
        }
        if (equal_fold(b, repo) || without_org(model_name_of(b)) == want) {
            return true;
        }
    }
    return false;
}

// A model's name as its files and other repositories spell it: letters and digits alone, so Cold-Fusion is
// ColdFusion, and without the -MTP a build of it drops.
std::string name_key(const std::string & name) {
    std::string s = lower(name);
    if (ends_with(s, "-mtp")) {
        s.resize(s.size() - 4);
    }
    std::string out;
    for (const unsigned char c : s) {
        if (std::isalnum(c)) {
            out += static_cast<char>(c);
        }
    }
    return out;
}

// A build in `fmt` (NVFP4 or MXFP4) of the same model from another repository, for when the repo asked for holds
// none: the same exact-model check as a GSQ-RCO build, or a card that says it was quantized from the model with
// files named after it, the most downloaded repository first.
std::vector<QuantInfo> fp4_quants(const std::string & repo, const std::string & fmt) {
    std::string base = without_org(repo.substr(repo.find('/') + 1));
    for (const char * drop : {"-i1-GGUF", "-GGUF", "-gguf"}) {
        if (const size_t at = base.find(drop); at != std::string::npos) {
            base.erase(at, std::strlen(drop));
        }
    }
    const std::string     f = lower(fmt);
    std::set<std::string> seen;
    // the builds a hub entry holds in `fmt` of this model, or none
    const auto builds_in = [&](const HubModel & m) {
        std::vector<QuantInfo> out;
        const std::string      low = lower(m.id);
        if (low.find(f) == std::string::npos || equal_fold(m.id, repo) || !seen.insert(low).second) {
            return out;
        }
        const bool named = low.find("gguf") != std::string::npos && converts(m, repo);
        if (!named && !quantized_from(m, repo)) {
            return out;
        }
        std::string         err;
        std::vector<HfFile> files = hf_files(m.id, &err);
        // A card naming the very GGUF repository asked for is a requantization of it, whatever its files are called.
        // An original model is named by every build of it, a parts layout llama.cpp can't load among them, so a
        // build of one has its files named for the model.
        const auto bases = base_models_of(m);
        const bool exact = contains(lower(repo), "gguf") &&
                           std::any_of(bases.begin(), bases.end(),
                                       [&](const std::string & b) { return equal_fold(b, repo); });
        if (!named && !exact) {
            // a set of files named for their parts rather than the model is a layout llama.cpp doesn't load
            const std::string want = name_key(without_org(model_name_of(repo)));
            files.erase(std::remove_if(files.begin(), files.end(),
                                       [&](const HfFile & h) { return !contains(name_key(h.name), want); }),
                        files.end());
        }
        for (QuantInfo q : quants_of(files)) {
            if (err.empty() && contains(lower(q.name), f)) {
                q.repo = m.id;
                out.push_back(q);
            }
        }
        return out;
    };
    // The hub matches each word of a query inside a name, so the name in words also finds Cold-Fusion as ColdFusion.
    // It is asked only when the name as written finds nothing, since it matches more of the model's relatives.
    std::string words = base;
    std::replace_if(words.begin(), words.end(), [](char c) { return c == '-' || c == '_'; }, ' ');
    std::vector<std::string> queries{base + " " + fmt};
    if (words != base) {
        queries.push_back(words + " " + fmt);
    }
    for (const std::string & query : queries) {
        for (const HubModel & m : hub_search(query, 30)) {
            if (std::vector<QuantInfo> out = builds_in(m); !out.empty()) {
                return out;
            }
        }
    }
    return {};
}

// The model a repo holds, whatever quant, GGUF or MTP marks its name carries.
std::string held_model_key(const std::string & repo) {
    static const std::regex quant_end(
        R"([-_.]((?:ud-)?(?:iq|q|tq)[1-8](?:_[0-9a-z]+)*|bf16|f16|f32|mxfp4(?:_moe)?|nvfp4)$)");
    std::string name = without_org(model_name_of(repo));
    for (std::smatch m; std::regex_search(name, m, quant_end);) {
        name.resize(static_cast<size_t>(m.position(0)));
    }
    return name_key(name);
}

// fp4_quants for the repo's model, then for the model its card says it quantizes, when the repo is named for that
// model: a GSQ-RCO or GGUF repo holds the model's own weights. Many fine-tunes' cards name the original model as
// what they quantize, and their names are their own, so they keep to their own builds.
std::vector<QuantInfo> fp4_builds(const std::string & repo, const std::string & fmt) {
    std::vector<QuantInfo> out = fp4_quants(repo, fmt);
    HubModel               info;
    if (!out.empty() || !hub_info(repo, info)) {
        return out;
    }
    static const std::string pre = "base_model:quantized:";
    const std::string        own = held_model_key(repo);
    for (const std::string & t : info.tags) {
        if (starts_with(t, pre) && !equal_fold(t.substr(pre.size()), repo) && held_model_key(t.substr(pre.size())) == own) {
            out = fp4_quants(t.substr(pre.size()), fmt);
            if (!out.empty()) {
                break;
            }
        }
    }
    return out;
}

// The repo itself when it carries a GGUF build, otherwise the best-placed
// repo on the hub carrying a GGUF of that same model, otherwise empty. A GGUF
// of a fine-tune, merge or abliteration of it is never taken: those come back
// in `lookalikes`, to be named. `files` comes back holding the chosen repo's
// listing.
std::string resolve_gguf_repo(const std::string & repo, const std::string & quant, double bpw,
                              std::vector<HfFile> & files, std::set<std::string> & others, std::string & err,
                              std::vector<std::string> * lookalikes = nullptr) {
    const auto usable = [&](const std::vector<HfFile> & fs) {
        return bpw > 0 ? !pick_rco_source(fs, bpw).empty() : !quants_of(fs).empty();
    };
    files = hf_files(repo, &err, &others);
    if (!err.empty() || usable(files)) {
        return err.empty() ? repo : "";
    }
    // the mirror carrying the build asked for (the widest source, for a custom
    // build), then the fullest one, then the hub's own order
    struct Cand {
        std::string         id;
        std::vector<HfFile> files;
        int                 score = 0;
    };
    std::vector<Cand> cands;
    for (const std::string & alt : gguf_repos_for(repo, 8, lookalikes)) {
        std::string           aerr;
        std::set<std::string> aothers;
        std::vector<HfFile>   afiles = hf_files(alt, &aerr, &aothers);
        if (!aerr.empty() || !usable(afiles)) {
            continue;
        }
        int score = static_cast<int>(quants_of(afiles).size());
        if (bpw > 0) {
            score += static_cast<int>(bits_of_quant(quant_tag(pick_rco_source(afiles, bpw).front().name)) * 100);
        } else if (!quant.empty() && equal_fold(quant_tag(pick_gguf(afiles, quant).front().name), quant)) {
            score += 1000;
        }
        cands.push_back({alt, std::move(afiles), score});
    }
    std::stable_sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.score > b.score; });
    if (!cands.empty()) {
        files = std::move(cands.front().files);
        return cands.front().id;
    }
    // a repo with GGUFs of its own, just none that fit, gets the precise error
    return quants_of(files).empty() ? "" : repo;
}

std::string other_formats_text(const std::set<std::string> & exts) {
    // the extensions worth naming, and what a reader calls them
    static const std::vector<std::pair<const char *, const char *>> kKnown{
        {"safetensors", "safetensors"}, {"npz", "MLX"},  {"bin", "PyTorch"},
        {"pt", "PyTorch"},              {"pth", "PyTorch"}, {"onnx", "ONNX"},
    };
    std::vector<std::string> names;
    for (const auto & [ext, name] : kKnown) {
        if (exts.count(ext) != 0 && std::find(names.begin(), names.end(), name) == names.end()) {
            names.emplace_back(name);
        }
    }
    if (names.empty()) {
        return "";
    }
    std::string out = names[0];
    for (size_t i = 1; i + 1 < names.size(); i++) {
        out += ", " + names[i];
    }
    if (names.size() > 1) {
        out += " and " + names.back();
    }
    return out;
}

bool build_offered(const std::vector<HfFile> & files, const std::string & quant) {
    const std::vector<HfFile> want = pick_gguf(files, quant);
    if (!want.empty() && (equal_fold(quant_tag(want.front().name), quant) || equal_fold(build_names(want).front(), quant))) {
        return true;
    }
    const std::vector<QuantInfo> builds = quants_of(files);
    return std::any_of(builds.begin(), builds.end(), [&](const QuantInfo & b) { return equal_fold(b.name, quant); });
}

std::vector<HfFile> pick_gguf(const std::vector<HfFile> & files, const std::string & quant) {
    std::vector<HfFile> builds;
    for (const auto & f : files) {
        const std::string low = lower(f.name);
        if (ends_with(low, ".gguf") && !contains(low, "mmproj") && kind_of(f.name) == nullptr && !is_imatrix_file(f)) {
            builds.push_back(f);
        }
    }
    // the build listed under exactly this name: its file, or its shards in order
    if (!quant.empty()) {
        const std::vector<std::string> names = build_names(builds);
        std::vector<HfFile>            exact;
        for (size_t i = 0; i < builds.size(); i++) {
            if (equal_fold(names[i], quant)) {
                exact.push_back(builds[i]);
            }
        }
        if (!exact.empty()) {
            std::sort(exact.begin(), exact.end(), [](const HfFile & a, const HfFile & b) { return a.name < b.name; });
            return exact;
        }
    }
    const std::string   q = lower(quant);
    std::vector<HfFile> cand;
    for (const auto & f : builds) {
        if (equal_fold(quant_tag(f.name), quant) || (!q.empty() && contains(lower(f.name), q))) {
            cand.push_back(f);
        }
    }
    if (cand.empty()) {
        // the nearest build to the one asked for; a full-precision file is
        // the last resort, never the fallback
        for (const char * nearest : {"Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_XS", "Q5_K_M", "Q6_K", "Q8_0", "Q4_1", "Q5_K_S",
                                  "Q3_K_M"}) {
            for (const auto & f : builds) {
                if (equal_fold(quant_tag(f.name), nearest)) {
                    cand.push_back(f);
                }
            }
            if (!cand.empty()) {
                break;
            }
        }
    }
    if (cand.empty()) {
        cand = builds;
        const bool untagged = std::all_of(builds.begin(), builds.end(), [](const HfFile & f) { return quant_tag(f.name).empty(); });
        if (untagged && builds.size() > 1) {
            // nothing says which is which, so the middle one by size stands in for the medium build
            std::sort(cand.begin(), cand.end(), [](const HfFile & a, const HfFile & b) { return a.size < b.size; });
            return {cand[cand.size() / 2]};
        }
    }
    std::vector<HfFile> shards;
    for (const auto & f : cand) {
        if (contains(f.name, "-of-")) {
            shards.push_back(f);
        }
    }
    if (!shards.empty()) {
        std::sort(shards.begin(), shards.end(), [](const HfFile & a, const HfFile & b) { return a.name < b.name; });
        return shards;
    }
    if (cand.empty()) {
        return {};
    }
    std::sort(cand.begin(), cand.end(), [](const HfFile & a, const HfFile & b) { return a.size < b.size; });
    return {cand.front()};
}

std::optional<HfFile> pick_mmproj(const std::vector<HfFile> & files) {
    std::vector<HfFile> mm;
    for (const auto & f : files) {
        if (contains(lower(f.name), "mmproj")) {
            mm.push_back(f);
        }
    }
    if (mm.empty()) {
        return std::nullopt;
    }
    const auto smallest = [](std::vector<HfFile> xs) {
        std::sort(xs.begin(), xs.end(), [](const HfFile & a, const HfFile & b) { return a.size < b.size; });
        return xs.front();
    };
    for (const char * want : {"-f16", "f16", "-bf16", "bf16"}) {
        std::vector<HfFile> hit;
        for (const auto & f : mm) {
            if (contains(lower(f.name), want)) {
                hit.push_back(f);
            }
        }
        if (!hit.empty()) {
            return smallest(hit);
        }
    }
    return smallest(mm);
}

double bits_of_quant(const std::string & quant) {
    const std::string up = upper(quant);
    if (up == "F32" || up == "FP32") {
        return 32;
    }
    if (up == "F16" || up == "BF16" || up == "FP16") {
        return 16;
    }
    if (const double g = rco_bpw_of_quant(quant); g > 0) {
        return g;
    }
    static const std::regex re(R"((?:^|[^0-9])([1-8])(?:_|$|[A-Za-z]))");
    std::smatch             m;
    if (!std::regex_search(up, m, re)) {
        return 0;
    }
    return (m[1].str()[0] - '0') + (contains(up, "_K") || contains(up, "XL") ? 0.5 : 0.0);
}

std::vector<QuantInfo> quants_of(const std::vector<HfFile> & files) {
    std::vector<QuantInfo> out; // insertion order, then a stable sort by size
    std::vector<HfFile>    tagless;
    std::vector<HfFile>    builds;
    for (const auto & f : files) {
        const std::string low = lower(f.name);
        if (!ends_with(low, ".gguf") || contains(low, "mmproj") || is_imatrix_file(f) || kind_of(f.name) != nullptr) {
            continue; // a projector, a draft head or an imatrix is not a build
        }
        builds.push_back(f);
    }
    const std::vector<std::string> names = build_names(builds);
    for (size_t i = 0; i < builds.size(); i++) {
        const HfFile &    f = builds[i];
        const std::string q = names[i];
        if (q.empty()) {
            tagless.push_back(f);
            continue;
        }
        auto it = std::find_if(out.begin(), out.end(), [&](const QuantInfo & qi) { return qi.name == q; });
        if (it == out.end()) {
            out.push_back(QuantInfo{q, 0, 0});
            it = out.end() - 1;
        }
        it->size += f.size;
        it->files++;
    }
    // Balanced, Compact, Mini: what a build is called once the name every build shares is taken off
    if (!tagless.empty()) {
        std::vector<std::string> stems;
        for (const HfFile & f : tagless) {
            const std::string base = f.name.substr(f.name.find_last_of("/\\") + 1);
            stems.push_back(base.substr(0, base.size() - 5));
        }
        size_t common = tagless.size() > 1 ? stems[0].size() : 0;
        for (const std::string & s : stems) {
            size_t i = 0;
            while (i < common && i < s.size() && std::tolower(static_cast<unsigned char>(s[i])) ==
                                                     std::tolower(static_cast<unsigned char>(stems[0][i]))) {
                i++;
            }
            common = i;
        }
        for (size_t k = 0; k < tagless.size(); k++) {
            std::string name = stems[k].substr(common);
            while (!name.empty() && (name[0] == '-' || name[0] == '_' || name[0] == '.')) {
                name.erase(0, 1);
            }
            if (name.empty()) {
                name = stems[k];
            }
            out.push_back(QuantInfo{name, tagless[k].size, 1});
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const QuantInfo & a, const QuantInfo & b) { return a.size < b.size; });
    return out;
}

// =============================================================== hub search

std::vector<HubModel> hub_search(const std::string & query, int limit) {
    const std::string url = std::string(HUB_API) + "/models?search=" + url_query_escape(query) +
                            "&limit=" + std::to_string(limit) + "&sort=downloads&direction=-1";
    json        doc;
    std::string err;
    if (!hub_get(url, doc, err) || !doc.is_array()) {
        return {};
    }
    std::vector<HubModel> out;
    for (const auto & e : doc) {
        if (!e.is_object()) {
            continue;
        }
        HubModel m;
        m.id        = j_str(e, "id");
        m.downloads = static_cast<int>(j_int(e, "downloads"));
        const auto tags = e.find("tags");
        if (tags != e.end() && tags->is_array()) {
            for (const auto & t : *tags) {
                if (t.is_string()) {
                    m.tags.push_back(t.get<std::string>());
                }
            }
        }
        const auto card = e.find("cardData");
        if (card != e.end() && card->is_object()) {
            const auto bm = card->find("base_model");
            if (bm != card->end()) {
                if (bm->is_string()) {
                    m.base_models.push_back(bm->get<std::string>());
                } else if (bm->is_array()) {
                    for (const auto & b : *bm) {
                        m.base_models.push_back(b.is_string() ? b.get<std::string>() : b.dump());
                    }
                }
            }
        }
        out.push_back(std::move(m));
    }
    return out;
}

bool hub_info(const std::string & repo, HubModel & out) {
    json        doc;
    std::string err;
    if (!hub_get(std::string(HUB_API) + "/models/" + repo, doc, err) || !doc.is_object()) {
        return false;
    }
    out    = HubModel{};
    out.id = j_str(doc, "id");
    out.downloads = static_cast<int>(j_int(doc, "downloads"));
    const auto tags = doc.find("tags");
    if (tags != doc.end() && tags->is_array()) {
        for (const auto & t : *tags) {
            if (t.is_string()) {
                out.tags.push_back(t.get<std::string>());
            }
        }
    }
    const auto card = doc.find("cardData");
    if (card != doc.end() && card->is_object()) {
        const auto bm = card->find("base_model");
        if (bm != card->end()) {
            if (bm->is_string()) {
                out.base_models.push_back(bm->get<std::string>());
            } else if (bm->is_array()) {
                for (const auto & b : *bm) {
                    out.base_models.push_back(b.is_string() ? b.get<std::string>() : b.dump());
                }
            }
        }
    }
    return true;
}

std::vector<HubFile> hub_files(const std::string & repo) {
    json        doc;
    std::string err;
    if (!hub_get(std::string(HUB_API) + "/models/" + repo + "/tree/main?recursive=true", doc, err) ||
        !doc.is_array()) {
        return {};
    }
    std::vector<HubFile> out;
    for (const auto & e : doc) {
        if (!e.is_object()) {
            continue;
        }
        HubFile f;
        f.path = j_str(e, "path");
        f.type = j_str(e, "type");
        f.size = j_int(e, "size");
        out.push_back(std::move(f));
    }
    return out;
}

// =============================================================== downloading

int dl_streams() {
    static const int n = env_int("LLMASH_DL_STREAMS", 8);
    return n;
}

int64_t dl_block() {
    static const int64_t n = env_int("LLMASH_DL_BLOCK", 64 * 1024 * 1024);
    return n;
}

bool rate_limited(int status) { return status == 429 || status == 503; }

void back_off(int status, int attempt) {
    if (rate_limited(status)) {
        std::this_thread::sleep_for(std::chrono::seconds(3 + attempt * 7));
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(1500 * (attempt + 1)));
    }
}

bool already_have(const std::string & dest, int64_t total) {
    std::error_code ec;
    if (!fs::is_regular_file(dest, ec)) {
        return false;
    }
    const uintmax_t sz = fs::file_size(dest, ec);
    if (ec) {
        return false;
    }
    return total == 0 || static_cast<int64_t>(sz) == total;
}

bool fetch_blocks(const std::string & url, const std::string & tmp, int64_t total, const ProgressFn & progress,
                  std::string & err) {
    const int64_t     nblocks  = block_count(total);
    const std::string idx_path = tmp + ".idx";

    std::vector<unsigned char> have = load_block_map(idx_path, nblocks);

    std::error_code ec;
    if (!fs::exists(tmp, ec)) {
        std::ofstream create(tmp, std::ios::binary);
        if (!create) {
            err = "could not create " + tmp;
            return false;
        }
    }
    fs::resize_file(tmp, static_cast<uintmax_t>(total), ec);
    if (ec) {
        err = "could not size " + tmp + ": " + ec.message();
        return false;
    }

    const BlockPlan plan = plan_blocks(have, total);
    std::mutex      mu;
    std::string     first_err;
    size_t          next = 0;
    int64_t         done = plan.done;

    const auto take = [&](int64_t & block) {
        std::lock_guard<std::mutex> lk(mu);
        if (next >= plan.todo.size() || !first_err.empty()) {
            return false;
        }
        block = plan.todo[next++];
        return true;
    };

    int workers = dl_streams();
    if (static_cast<int64_t>(workers) > nblocks) {
        workers = static_cast<int>(nblocks);
    }
    if (workers < 1) {
        workers = 1;
    }

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers));
    for (int w = 0; w < workers; w++) {
        pool.emplace_back([&] {
            std::fstream fh(tmp, std::ios::binary | std::ios::in | std::ios::out);
            if (!fh) {
                std::lock_guard<std::mutex> lk(mu);
                if (first_err.empty()) {
                    first_err = "could not open " + tmp;
                }
                return;
            }
            std::vector<char> buf(1 << 20);
            int64_t           i = 0;
            while (take(i)) {
                const int64_t start = i * dl_block();
                int64_t       end   = start + dl_block();
                if (end > total) {
                    end = total;
                }
                std::string last_err;
                int         last_status = 0;
                for (int attempt = 0; attempt < 7; attempt++) {
                    last_err.clear();
                    last_status = 0;
                    char range[64];
                    std::snprintf(range, sizeof(range), "bytes=%lld-%lld", static_cast<long long>(start),
                                  static_cast<long long>(end - 1));
                    Stream stm;
                    if (!open_stream(url, "GET", range, {}, stm, last_err)) {
                        // last_err carries the reason
                    } else if (stm.status != 200 && stm.status != 206) {
                        last_status = stm.status;
                        last_err    = rate_limited(stm.status)
                                       ? "Hugging Face is rate-limiting this download (HTTP " +
                                             std::to_string(stm.status) + "); waiting"
                                       : "HTTP " + std::to_string(stm.status);
                    } else {
                        int64_t off = start;
                        size_t  got = 0;
                        bool    ok  = true;
                        while (true) {
                            if (!stm.read_chunk(buf.data(), buf.size(), got)) {
                                last_err = "the connection dropped";
                                ok       = false;
                                break;
                            }
                            if (got == 0) {
                                break;
                            }
                            fh.seekp(off, std::ios::beg);
                            fh.write(buf.data(), got);
                            if (!fh) {
                                last_err = "could not write to " + tmp;
                                ok       = false;
                                break;
                            }
                            off += got;
                            std::lock_guard<std::mutex> lk(mu);
                            done += got;
                            if (progress) {
                                progress(done);
                            }
                        }
                        if (ok) {
                            fh.flush();
                            break;
                        }
                    }
                    back_off(last_status, attempt);
                }
                if (!last_err.empty()) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (first_err.empty()) {
                        first_err = last_err;
                    }
                    return;
                }
                std::lock_guard<std::mutex> lk(mu);
                have[static_cast<size_t>(i)] = 1;
                save_block_map(idx_path, have);
            }
        });
    }
    for (auto & t : pool) {
        t.join();
    }
    if (!first_err.empty()) {
        err = first_err;
        return false;
    }
    fs::remove(idx_path, ec);
    return true;
}

bool fetch_ranges(const std::string & dest, const std::vector<RangeJob> & jobs, const ProgressFn & progress,
                  std::string & err) {
    // Split into blocks so several connections share the work, the way a
    // whole-file download does.
    struct Block {
        std::string url;
        int64_t     from = 0, bytes = 0, into = 0;
    };
    std::vector<Block> blocks;
    for (const RangeJob & j : jobs) {
        for (int64_t at = 0; at < j.bytes; at += dl_block()) {
            const int64_t n = (std::min)(dl_block(), j.bytes - at);
            blocks.push_back(Block{j.url, j.from + at, n, j.into + at});
        }
    }
    if (blocks.empty()) {
        return true;
    }

    std::mutex  mu;
    std::string first_err;
    size_t      next = 0;
    int64_t     done = 0;

    int workers = dl_streams();
    if (static_cast<size_t>(workers) > blocks.size()) {
        workers = static_cast<int>(blocks.size());
    }
    if (workers < 1) {
        workers = 1;
    }

    std::vector<std::thread> pool;
    for (int w = 0; w < workers; w++) {
        pool.emplace_back([&] {
            std::fstream fh(dest, std::ios::binary | std::ios::in | std::ios::out);
            if (!fh) {
                std::lock_guard<std::mutex> lk(mu);
                if (first_err.empty()) {
                    first_err = "could not open " + dest;
                }
                return;
            }
            std::vector<char> buf(1 << 20);
            for (;;) {
                Block b;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (next >= blocks.size() || !first_err.empty()) {
                        return;
                    }
                    b = blocks[next++];
                }
                std::string last_err;
                int         last_status = 0;
                for (int attempt = 0; attempt < 7; attempt++) {
                    last_err.clear();
                    last_status = 0;
                    char range[64];
                    std::snprintf(range, sizeof(range), "bytes=%lld-%lld", static_cast<long long>(b.from),
                                  static_cast<long long>(b.from + b.bytes - 1));
                    Stream stm;
                    if (!open_stream(b.url, "GET", range, {}, stm, last_err)) {
                        // last_err carries the reason
                    } else if (stm.status != 200 && stm.status != 206) {
                        last_status = stm.status;
                        last_err    = rate_limited(stm.status)
                                       ? "Hugging Face is rate-limiting this download (HTTP " +
                                             std::to_string(stm.status) + "); waiting"
                                       : "HTTP " + std::to_string(stm.status);
                    } else {
                        int64_t off  = b.into;
                        int64_t left = b.bytes;
                        size_t  got  = 0;
                        bool    ok   = true;
                        while (left > 0) {
                            if (!stm.read_chunk(buf.data(), (std::min)(buf.size(), static_cast<size_t>(left)), got)) {
                                last_err = "the connection dropped";
                                ok       = false;
                                break;
                            }
                            if (got == 0) {
                                break;
                            }
                            fh.seekp(off, std::ios::beg);
                            fh.write(buf.data(), static_cast<std::streamsize>(got));
                            if (!fh) {
                                last_err = "could not write to " + dest;
                                ok       = false;
                                break;
                            }
                            off += static_cast<int64_t>(got);
                            left -= static_cast<int64_t>(got);
                            std::lock_guard<std::mutex> lk(mu);
                            done += static_cast<int64_t>(got);
                            if (progress) {
                                progress(done);
                            }
                        }
                        if (ok && left == 0) {
                            fh.flush();
                            break;
                        }
                        if (ok) {
                            last_err = "the connection ended early";
                        }
                    }
                    back_off(last_status, attempt);
                }
                if (!last_err.empty()) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (first_err.empty()) {
                        first_err = last_err;
                    }
                    return;
                }
            }
        });
    }
    for (auto & t : pool) {
        t.join();
    }
    if (!first_err.empty()) {
        err = first_err;
        return false;
    }
    return true;
}

bool fetch_blob(const std::string & url, const std::string & tmp, int64_t total, const ProgressFn & progress,
                std::string & err) {
    if (total > 2 * dl_block()) {
        int  code = 0;
        bool probed = false;
        {
            Stream      probe;
            std::string perr;
            probed = open_stream(url, "GET", "bytes=0-0", {}, probe, perr);
            code   = probe.status;
        }
        if (probed && code == 206) {
            return fetch_blocks(url, tmp, total, progress, err);
        }
    }

    Stream st;
    if (!open_stream(url, "GET", "", {}, st, err)) {
        return false;
    }
    if (st.status != 200) {
        err = "HTTP " + std::to_string(st.status);
        return false;
    }
    std::ofstream fh(tmp, std::ios::binary | std::ios::trunc);
    if (!fh) {
        err = "could not create " + tmp;
        return false;
    }
    int64_t           done = 0;
    auto              last = std::chrono::steady_clock::now() - std::chrono::hours(1);
    std::vector<char> buf(1 << 20);
    size_t            got = 0;
    while (true) {
        if (!st.read_chunk(buf.data(), buf.size(), got)) {
            err = "the connection dropped";
            return false;
        }
        if (got == 0) {
            break;
        }
        fh.write(buf.data(), got);
        if (!fh) {
            err = "could not write to " + tmp;
            return false;
        }
        done += got;
        const auto now = std::chrono::steady_clock::now();
        if (now - last > std::chrono::milliseconds(200)) {
            last = now;
            if (progress) {
                progress(done);
            }
        }
    }
    fh.flush();
    if (!fh.good()) {
        err = "could not write to " + tmp;
        return false;
    }
    return true;
}

// ===================================================================== pulls


void set_alias(const Config & cfg, const std::string & file, const std::string & name) {
    std::string err;
    write_alias(cfg, file, name, err);
}

namespace {

int64_t block_bytes() { return (std::max<int64_t>)(1, env_int("LLMASH_RCO_BLOCK_MB", 48)) << 20; }

int64_t piece_bytes() { return (std::max<int64_t>)(1, env_int("LLMASH_RCO_PIECE_MB", 24)) << 20; }

std::string mmss(double seconds) {
    const int s = static_cast<int>(seconds);
    char      buf[32];
    std::snprintf(buf, sizeof(buf), "%d:%02d", s / 60, s % 60);
    return buf;
}

std::string pad_right(const std::string & s, size_t n) {
    return s.size() >= n ? s : s + std::string(n - s.size(), ' ');
}

const std::vector<std::string> & source_preference() {
    static const std::vector<std::string> pref = {"q6_k", "q8_0", "bf16", "f16", "q5_k_m"};
    return pref;
}

// How far above the target a source has to be. Q6_K carries 6.56 bits, so a
// three-bit build reads one where it would otherwise pull a 33% larger Q8_0.
constexpr double kSourceMargin = 2.0;

// The narrowest build in the repo that still sits clear of the target, and
// failing that the widest there is.
std::vector<HfFile> pick_rco_source(const std::vector<HfFile> & files, double bpw) {
    const auto shards_of = [&files](const std::string & want) {
        std::vector<HfFile> cand;
        for (const HfFile & f : files) {
            const std::string low = lower(f.name);
            if (contains(low, want) && !contains(low, "mmproj") && !is_imatrix_file(f) &&
                kind_of(f.name) == nullptr && ends_with(low, ".gguf")) {
                cand.push_back(f);
            }
        }
        std::vector<HfFile> shards;
        for (const HfFile & f : cand) {
            if (contains(f.name, "-of-")) {
                shards.push_back(f);
            }
        }
        if (!shards.empty()) {
            std::sort(shards.begin(), shards.end(),
                      [](const HfFile & a, const HfFile & b) { return a.name < b.name; });
            return shards;
        }
        std::sort(cand.begin(), cand.end(), [](const HfFile & a, const HfFile & b) { return a.size < b.size; });
        return cand.empty() ? cand : std::vector<HfFile>{cand.back()};
    };

    for (const std::string & want : source_preference()) {
        if (bits_of_quant(want) < bpw + kSourceMargin) {
            continue;
        }
        if (std::vector<HfFile> got = shards_of(want); !got.empty()) {
            return got;
        }
    }
    // Nothing clears the margin: take the widest there is.
    for (const std::string & want : source_preference()) {
        if (std::vector<HfFile> got = shards_of(want); !got.empty()) {
            return got;
        }
    }
    return {};
}

std::string find_imatrix(const std::vector<HfFile> & files) {
    for (const HfFile & f : files) {
        if (is_imatrix_file(f)) {
            return f.name;
        }
    }
    return "";
}

bool is_local_url(const std::string & url) { return url.rfind("file://", 0) == 0; }

std::string local_path_of(const std::string & url) { return url.substr(7); }

bool fetch_span(const std::string & url, int64_t from, int64_t bytes, char * out, const ProgressFn & progress,
                std::string & err, int64_t min_piece = 0) {
    if (is_local_url(url)) {
        std::ifstream in(local_path_of(url), std::ios::binary);
        if (!in) {
            err = "could not open " + local_path_of(url);
            return false;
        }
        in.seekg(from, std::ios::beg);
        in.read(out, bytes);
        if (in.gcount() != bytes) {
            err = local_path_of(url) + ": wanted " + std::to_string(bytes) + " bytes at " + std::to_string(from) +
                  ", got " + std::to_string(static_cast<int64_t>(in.gcount()));
            return false;
        }
        if (progress) {
            progress(bytes);
        }
        return true;
    }
    struct Block {
        int64_t from, bytes, into;
    };
    // Across every connection, but never into pieces smaller than the caller
    // asks for.
    std::vector<Block> blocks;
    const int64_t      step = (std::max)((std::max<int64_t>)(1ll << 20, min_piece),
                                    (bytes + dl_streams() - 1) / dl_streams());
    for (int64_t at = 0; at < bytes; at += step) {
        blocks.push_back(Block{from + at, (std::min)(step, bytes - at), at});
    }
    if (blocks.empty()) {
        return true;
    }

    std::mutex  mu;
    std::string first_err;
    size_t      next = 0;
    int64_t     done = 0;

    int workers = dl_streams();
    if (static_cast<size_t>(workers) > blocks.size()) {
        workers = static_cast<int>(blocks.size());
    }
    std::vector<std::thread> pool;
    for (int w = 0; w < (std::max)(workers, 1); w++) {
        pool.emplace_back([&] {
            for (;;) {
                Block b;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (next >= blocks.size() || !first_err.empty()) {
                        return;
                    }
                    b = blocks[next++];
                }
                std::string last;
                // A conversion reads for many minutes, so a refusal is worth
                // waiting out rather than failing the whole pull.
                for (int attempt = 0; attempt < 7; attempt++) {
                    char range[64];
                    std::snprintf(range, sizeof(range), "bytes=%lld-%lld", static_cast<long long>(b.from),
                                  static_cast<long long>(b.from + b.bytes - 1));
                    Stream stm;
                    last.clear();
                    if (!open_stream(url, "GET", range, {}, stm, last)) {
                        // last carries the reason
                    } else if (stm.status == 429 || stm.status == 503) {
                        last = "the server is rate limiting this address";
                        std::this_thread::sleep_for(std::chrono::seconds(3 + attempt * 7));
                    } else if (stm.status != 200 && stm.status != 206) {
                        last = "HTTP " + std::to_string(stm.status);
                    } else {
                        int64_t at  = 0;
                        size_t  got = 0;
                        bool    ok  = true;
                        while (at < b.bytes) {
                            if (!stm.read_chunk(out + b.into + at, static_cast<size_t>(b.bytes - at), got)) {
                                last = "the connection dropped";
                                ok   = false;
                                break;
                            }
                            if (got == 0) {
                                break;
                            }
                            at += static_cast<int64_t>(got);
                            std::lock_guard<std::mutex> lk(mu);
                            done += static_cast<int64_t>(got);
                            if (progress) {
                                progress(done);
                            }
                        }
                        if (ok && at == b.bytes) {
                            break;
                        }
                        if (ok) {
                            last = "the connection ended early";
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(800 * (attempt + 1)));
                }
                if (!last.empty()) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (first_err.empty()) {
                        first_err = last;
                    }
                    return;
                }
            }
        });
    }
    for (auto & t : pool) {
        t.join();
    }
    if (!first_err.empty()) {
        err = first_err;
        return false;
    }
    return true;
}

bool quantizable(const ggufio::TensorEntry & t, const rco::Ggml & g) {
    return t.dims.size() > 1 && t.dims[0] % 32 == 0 && t.rows() > 0 && g.quantized(static_cast<int>(t.type));
}

struct RowBlock {
    size_t  tensor = 0;
    int64_t from   = 0; // first row
    int64_t rows   = 0;
};

std::vector<RowBlock> plan_blocks(const ggufio::Layout & l, const rco::Ggml & g,
                                  const std::map<std::string, int> & chosen) {
    std::vector<RowBlock> out;
    for (size_t i = 0; i < l.tensors.size(); i++) {
        const ggufio::TensorEntry & t    = l.tensors[i];
        const int64_t               rows = t.dims.empty() ? 1 : t.rows();
        if (chosen.find(t.name) == chosen.end()) {
            out.push_back(RowBlock{i, 0, rows}); // copied through whole
            continue;
        }
        const int64_t src_row = static_cast<int64_t>(g.row_size(static_cast<int>(t.type), t.dims[0]));
        int64_t       step    = src_row > 0 ? block_bytes() / src_row : rows;
        step                  = (std::max<int64_t>)(1, (std::min)(step, rows));
        for (int64_t at = 0; at < rows; at += step) {
            out.push_back(RowBlock{i, at, (std::min)(step, rows - at)});
        }
    }
    return out;
}

} // namespace

bool hub_span(const std::string & url, int64_t from, int64_t bytes, char * out, std::string & err) {
    return fetch_span(url, from, bytes, out, nullptr, err, 0);
}

// The repository's own file, fetched into the cache once.
bool cache_file(const std::string & repo, const std::string & rel, const Config & cfg, std::string & path,
                std::string & err) {
    const fs::path  dir = fs::path(cfg.root) / "cache" / "rco";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path dest = dir / base_name(rel);
    if (fs::is_regular_file(dest, ec) && fs::file_size(dest, ec) > 0) {
        path = dest.string();
        return true;
    }
    const std::string url  = hf_download_url(repo, rel);
    const HttpResult  head = http_request(url, "HEAD");
    if (head.content_length > (8ll << 20)) {
        if (!fetch_blob(url, dest.string() + ".part", head.content_length, [](int64_t) {}, err)) {
            return false;
        }
        fs::rename(dest.string() + ".part", dest, ec);
        path = dest.string();
        return true;
    }
    const HttpResult r = http_request(url);
    if (!r.error.empty() || r.status != 200) {
        err = rel + " came back " + (r.error.empty() ? std::to_string(r.status) : r.error);
        return false;
    }
    std::ofstream out(dest, std::ios::binary | std::ios::trunc);
    out << r.body;
    if (!out) {
        err = "could not write " + dest.string();
        return false;
    }
    out.close();
    path = dest.string();
    return true;
}

// The front of a source, which is where the GGUF header lives.
bool read_head(const std::string & url, int64_t bytes, std::string & out, std::string & err) {
    if (is_local_url(url)) {
        std::ifstream in(local_path_of(url), std::ios::binary);
        if (!in) {
            err = "could not open " + local_path_of(url);
            return false;
        }
        out.assign(static_cast<size_t>(bytes), 0);
        in.read(&out[0], bytes);
        out.resize(static_cast<size_t>(in.gcount()));
        return !out.empty();
    }
    const HttpResult r = http_request(url, "GET", "bytes=0-" + std::to_string(bytes - 1));
    if (r.status != 200 && r.status != 206) {
        err = r.error.empty() ? "HTTP " + std::to_string(r.status) : r.error;
        return false;
    }
    out = r.body;
    return true;
}

std::string rco_quant_name(double bpw) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", bpw);
    std::string n = buf;
    while (n.find('.') != std::string::npos && (n.back() == '0' || n.back() == '.')) {
        const bool dot = n.back() == '.';
        n.pop_back();
        if (dot) {
            break;
        }
    }
    return "RCO-" + n;
}

double rco_bpw_of_quant(const std::string & quant) {
    static const std::regex re(R"(rco[-_]?([0-9]+(?:\.[0-9]+)?)?)", std::regex::icase);
    std::smatch             m;
    std::string             s = quant;
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (!std::regex_match(s, m, re)) {
        return 0.0;
    }
    if (!m[1].matched) {
        return rco::DEFAULT_BPW;
    }
    try {
        return std::stod(m[1].str());
    } catch (const std::exception &) {
        return 0.0;
    }
}

// Where a custom build reads its weights, one shard per entry.
struct RcoSource {
    std::vector<std::string> urls;    // http(s), or file:// for a local source
    std::vector<std::string> names;
    std::vector<int64_t>     sizes;
    std::string              imatrix; // a path here, or empty
    bool                     local = false;
};

std::string rco_build(const RcoSource & src, double bpw, const std::string & as, const Config & cfg,
                      Registry & reg, const Emit & emit) {
    const auto        t0       = std::chrono::steady_clock::now();
    const std::string dest_dir = loose_dir(cfg);
    std::error_code   ec;
    fs::create_directories(dest_dir, ec);

    constexpr int64_t kHeadBytes = 48 * 1024 * 1024;
    std::string       head0, perr;
    if (!read_head(src.urls.front(), kHeadBytes, head0, perr)) {
        emit(error_obj("could not read " + base_name(src.names.front()) + ": " + perr));
        return "";
    }
    ggufio::Layout layout = ggufio::layout_from(head0);
    if (!layout.error.empty()) {
        emit(error_obj(base_name(src.names.front()) + ": " + layout.error));
        return "";
    }
    for (size_t i = 1; i < src.urls.size(); i++) {
        std::string part, e2;
        if (!read_head(src.urls[i], kHeadBytes, part, e2)) {
            emit(error_obj("could not read " + base_name(src.names[i]) + ": " + e2));
            return "";
        }
        if (!ggufio::append_part(layout, part)) {
            emit(error_obj(base_name(src.names[i]) + ": " + layout.error));
            return "";
        }
    }

    rco::Ggml   ggml;
    std::string gerr;
    if (!ggml.load(cfg, gerr)) {
        emit(error_obj("a custom build is quantized by ggml, which is not in " +
                       fs::path(cfg.llama_bin).parent_path().string() + " (" + gerr +
                       "). Run `llmash update` to replace the runtime."));
        return "";
    }

    int64_t src_bytes = 0;
    for (const int64_t n : src.sizes) {
        src_bytes += n;
    }
    emit(json{{"status", ""}});
    emit(json{{"status", "  " + pad_right("source", 12) + base_name(src.names.front()) + "  " +
                             human_bytes(src_bytes) +
                             (src.names.size() > 1 ? ", " + std::to_string(src.names.size()) + " shards" : "")}});

    // The importance matrix: what the quantizer spends its bits on.
    rco::Imatrix imatrix;
    if (!src.imatrix.empty()) {
        std::string ierr;
        if (imatrix.load(src.imatrix, ierr)) {
            emit(json{{"status", "  " + pad_right("imatrix", 12) + base_name(src.imatrix) + "  " +
                                     std::to_string(imatrix.size()) + " tensors"}});
        }
    }
    if (imatrix.empty()) {
        emit(json{{"status", "  " + pad_right("imatrix", 12) +
                                 "none published for this model; the bits are placed unweighted"}});
    }
    // ggml aborts rather than returns when a low-bit type is handed a null
    // imatrix, so "unweighted" is spelled as ones.
    int64_t widest = 0;
    for (const ggufio::TensorEntry & t : layout.tensors) {
        widest = (std::max)(widest, t.dims.empty() ? 0 : t.dims[0]);
    }
    const std::vector<float> ones(static_cast<size_t>(widest), 1.0f);
    const auto weights = [&](const std::string & name, int64_t n_per, int64_t expert) {
        const float * w = imatrix.of(name, n_per, expert);
        return w != nullptr ? w : ones.data();
    };

    std::vector<size_t> work;
    std::vector<std::string> all_names;
    all_names.reserve(layout.tensors.size());
    for (size_t i = 0; i < layout.tensors.size(); i++) {
        all_names.push_back(layout.tensors[i].name);
        if (quantizable(layout.tensors[i], ggml)) {
            work.push_back(i);
        }
    }
    const std::string mtp_prefix = rco::mtp_block_prefix(all_names);
    if (!mtp_prefix.empty()) {
        const std::string block = mtp_prefix.substr(0, mtp_prefix.size() - (mtp_prefix.back() == '.' ? 1 : 0));
        emit(json{{"status", "  " + pad_right("mtp head", 12) + block + " stays wide, it drafts"}});
    }
    if (work.empty()) {
        emit(error_obj("nothing in this build can be requantized"));
        return "";
    }

    const int64_t          sample_weights = (std::max<int64_t>)(4096, env_int("LLMASH_RCO_SAMPLE", 128 * 1024));
    const std::vector<int> types          = rco::candidates_for(ggml, bpw);

    // One core stays out of it. The fetch threads need somewhere to run, and a
    // machine pinned at every core thermally throttles into being slower.
    const int hw       = (std::max)(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int nthread  = (std::max)(1, env_int("LLMASH_RCO_THREADS", (std::max)(1, hw - 1)));
    const int fetchers = (std::min)(nthread, 12);

    emit(json{{"status", "  " + pad_right("measuring", 12) + std::to_string(work.size()) + " tensors against " +
                             std::to_string(types.size()) + " types, on " + std::to_string(nthread) + " threads"}});

    std::vector<rco::Measured> measured(work.size());
    std::atomic<size_t>        next{0}, done{0};
    std::string                merr;
    std::mutex                 emu;
    {
        std::vector<std::thread> pool;
        for (int w = 0; w < fetchers; w++) {
            pool.emplace_back([&] {
                for (;;) {
                    const size_t k = next.fetch_add(1);
                    if (k >= work.size()) {
                        return;
                    }
                    const ggufio::TensorEntry & t    = layout.tensors[work[k]];
                    const int64_t               rows = t.rows();
                    const int64_t               want = (std::max<int64_t>)(
                        8, (std::min<int64_t>)(128, sample_weights / (std::max<int64_t>)(1, t.dims[0])));
                    const int64_t take  = (std::min)(rows, want);
                    const int64_t bytes = static_cast<int64_t>(ggml.row_size(
                                          static_cast<int>(t.type), t.dims[0])) * take;
                    std::string raw(static_cast<size_t>(bytes), '\0'), ferr2;
                    if (!fetch_span(src.urls[t.part], layout.file_offset(t), bytes,
                                    &raw[0], nullptr, ferr2)) {
                        std::lock_guard<std::mutex> lk(emu);
                        if (merr.empty()) {
                            merr = ferr2;
                        }
                        return;
                    }
                    std::vector<float> f(static_cast<size_t>(take * t.dims[0]));
                    ggml.dequantize(static_cast<int>(t.type), raw.data(), f.data(), take * t.dims[0]);
                    rco::Measured m;
                    m.name       = t.name;
                    m.elements   = t.dims[0] * rows;
                    m.floor_bits = rco::floor_bits(t.name, mtp_prefix);
                    const double have = rco::bits_of_type(ggml, static_cast<int>(t.type));
                    std::vector<int> mine;
                    for (const int ty : rco::candidates_for_row(ggml, types, t.dims[0])) {
                        const double bits = rco::bits_of_type(ggml, ty);
                        if (bits >= m.floor_bits && (have <= 0 || bits <= have)) {
                            mine.push_back(ty);
                        }
                    }
                    m.costs    = rco::measure(ggml, f.data(), take, t.dims[0], mine.empty() ? types : mine,
                                              weights(t.name, t.dims[0], 0), take, 1);
                    for (rco::Cost & c : m.costs) {
                        c.bytes = static_cast<int64_t>(ggml.row_size(c.type, t.dims[0])) * rows;
                    }
                    measured[k] = std::move(m);
                    const size_t n = done.fetch_add(1) + 1;
                    std::lock_guard<std::mutex> lk(emu);
                    emit(json{{"status", "measuring"},
                              {"digest", "plan"},
                              {"label", "choosing bit widths"},
                              {"unit", "count"},
                              {"total", static_cast<int64_t>(work.size())},
                              {"completed", static_cast<int64_t>(n)}});
                }
            });
        }
        for (auto & t : pool) {
            t.join();
        }
    }
    if (!merr.empty()) {
        emit(error_obj(merr));
        return "";
    }
    const auto t_planned = std::chrono::steady_clock::now();

    int64_t budget = 0;
    for (const rco::Measured & m : measured) {
        budget += static_cast<int64_t>(std::llround(static_cast<double>(m.elements) * bpw / 8.0));
    }
    const std::map<std::string, int> chosen = rco::allocate(measured, budget);

    if (!env_str("LLMASH_RCO_DUMP").empty()) {
        for (const ggufio::TensorEntry & t : layout.tensors) {
            const auto it = chosen.find(t.name);
            if (it != chosen.end()) {
                log_line(t.name + " -> " + ggml.name(it->second));
            }
        }
    }
    {
        std::map<std::string, int> hist;
        for (const auto & [name, type] : chosen) {
            hist[ggml.name(type)]++;
        }
        std::vector<std::pair<std::string, int>> top(hist.begin(), hist.end());
        std::sort(top.begin(), top.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
        std::string shown;
        for (size_t i = 0; i < top.size() && i < 6; i++) {
            shown += (i ? "  " : "") + top[i].first + " x" + std::to_string(top[i].second);
        }
        emit(json{{"status", "  " + pad_right("chose", 12) + shown}});
        emit(json{{"status", ""}});
    }

    std::string stem = strip_shard(stem_of(src.names.front()));
    for (const std::string & q : source_preference()) {
        const std::string up = upper(q);
        const size_t      at = lower(stem).find(lower("-" + up));
        if (at != std::string::npos) {
            stem.erase(at, up.size() + 1);
            break;
        }
    }
    if (const std::string l = lower(stem); l.size() > 3 && (l.compare(l.size() - 3, 3, ".i1") == 0 || l.compare(l.size() - 3, 3, "-i1") == 0)) {
        stem.erase(stem.size() - 3);  // mradermacher's imatrix marker
    }
    const std::string dest = (fs::path(dest_dir) / (stem + "-" + rco_quant_name(bpw) + ".gguf")).string();
    const std::string tmp  = dest + ".part";

    char bpw_text[16];
    std::snprintf(bpw_text, sizeof(bpw_text), "%.3g", bpw);
    const std::string build_label = std::string("building at ") + bpw_text + " bits";

    std::string       herr;
    const int64_t     head = ggufio::write_header(tmp, layout, herr);
    if (head < 0) {
        emit(error_obj(herr));
        return "";
    }
    std::fstream out(tmp, std::ios::binary | std::ios::in | std::ios::out);
    if (!out) {
        emit(error_obj("could not open " + tmp));
        return "";
    }

    int64_t expected = head;
    for (const ggufio::TensorEntry & t : layout.tensors) {
        const auto    it = chosen.find(t.name);
        const int     ty = it == chosen.end() ? static_cast<int>(t.type) : it->second;
        const int64_t n  = static_cast<int64_t>(ggml.row_size(ty, t.dims.empty() ? 1 : t.dims[0])) *
                          (t.dims.empty() ? 1 : t.rows());
        expected += (n + layout.align - 1) / layout.align * layout.align;
    }

    const std::vector<RowBlock>    blocks = plan_blocks(layout, ggml, chosen);
    const int                      depth  = (std::max)(2, env_int("LLMASH_RCO_AHEAD", 5));
    std::vector<std::string>       buf(static_cast<size_t>(depth));
    std::vector<std::future<bool>> job(static_cast<size_t>(depth));
    std::vector<std::string>       job_err(static_cast<size_t>(depth));

    const auto block_bytes = [&](const RowBlock & b) {
        const ggufio::TensorEntry & t = layout.tensors[b.tensor];
        return t.dims.empty() ? t.bytes
                              : static_cast<int64_t>(ggml.row_size(static_cast<int>(t.type), t.dims[0])) * b.rows;
    };
    const auto block_from = [&](const RowBlock & b) {
        const ggufio::TensorEntry & t = layout.tensors[b.tensor];
        return layout.file_offset(t) +
               (t.dims.empty() ? 0
                               : static_cast<int64_t>(ggml.row_size(static_cast<int>(t.type), t.dims[0])) * b.from);
    };
    const auto start_fetch = [&](size_t i, size_t slot) {
        buf[slot].assign(static_cast<size_t>(block_bytes(blocks[i])), '\0');
        return std::async(std::launch::async, [&, i, slot] {
            return fetch_span(src.urls[layout.tensors[blocks[i].tensor].part],
                              block_from(blocks[i]), block_bytes(blocks[i]), &buf[slot][0], nullptr, job_err[slot],
                              piece_bytes());
        });
    };

    std::vector<float>         fbuf;
    std::vector<unsigned char> qbuf;
    int64_t                    written = head;
    int64_t                    fetched = 0;
    std::map<size_t, int64_t>  tensor_at; // where each tensor's data begins

    for (size_t k = 0; k < static_cast<size_t>(depth) && k < blocks.size(); k++) {
        job[k] = start_fetch(k, k);
    }
    double wait_sec = 0, deq_sec = 0, quant_sec = 0, write_sec = 0;

    for (size_t i = 0; i < blocks.size(); i++) {
        const size_t     slot = i % static_cast<size_t>(depth);
        const RowBlock & b    = blocks[i];
        const auto       w0   = std::chrono::steady_clock::now();
        if (!job[slot].get()) {
            emit(error_obj(job_err[slot]));
            return "";
        }
        wait_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
        std::string & data = buf[slot];
        fetched += static_cast<int64_t>(data.size());

        const ggufio::TensorEntry & t = layout.tensors[b.tensor];
        if (tensor_at.find(b.tensor) == tensor_at.end()) {
            tensor_at[b.tensor] = written;
        }
        const auto it = chosen.find(t.name);
        out.seekp(written, std::ios::beg);
        if (it == chosen.end() || it->second == static_cast<int>(t.type)) {
            out.write(data.data(), static_cast<std::streamsize>(data.size()));
            written += static_cast<int64_t>(data.size());
        } else {
            const int     ty      = it->second;
            const int64_t n_per   = t.dims[0];
            const size_t  src_row = ggml.row_size(static_cast<int>(t.type), n_per);
            const size_t  dst_row = ggml.row_size(ty, n_per);
            qbuf.assign(dst_row * static_cast<size_t>(b.rows) + 64, 0);

            const int64_t per_expert = (std::max<int64_t>)(1, t.rows() / (std::max<int64_t>)(t.experts(), 1));
            // Per tensor, not per build: the GPU carries some of the types and
            // leaves the rest, and the ones it leaves still want the pool.
            const bool on_gpu = ggml.is_gpu(ty, n_per, weights(t.name, n_per, 0) != nullptr);
            // Four bytes a weight, and only the CPU path ever reads it.
            if (!on_gpu) {
                fbuf.resize(static_cast<size_t>(b.rows * n_per));
            }
            struct Run {
                int64_t from, rows, expert;
            };
            std::vector<Run> runs;
            for (int64_t at = 0; at < b.rows;) {
                const int64_t abs  = b.from + at;
                const int64_t e    = abs / per_expert;
                const int64_t left = (std::min)(b.rows - at, per_expert - abs % per_expert);
                const int64_t step = on_gpu ? left : (std::max<int64_t>)(1, (left + nthread - 1) / nthread);
                for (int64_t k = 0; k < left; k += step) {
                    runs.push_back(Run{at + k, (std::min)(step, left - k), e});
                }
                at += left;
            }
            std::atomic<size_t>      nr{0};
            std::vector<std::thread> pool;
            const auto t_stage = std::chrono::steady_clock::now();
            // Sending the source as it stands is a quarter of the bus traffic
            // of sending its expansion, and leaves the cores out of it.
            bool done_on_device = false;
            if (on_gpu) {
                done_on_device = true;
                for (const Run & r : runs) {
                    if (ggml.requantize(static_cast<int>(t.type), data.data() + src_row * static_cast<size_t>(r.from),
                                        ty, qbuf.data() + dst_row * static_cast<size_t>(r.from), r.rows, n_per,
                                        weights(t.name, n_per, r.expert)) == 0) {
                        done_on_device = false;
                        break;
                    }
                }
                if (done_on_device) {
                    quant_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stage).count();
                }
            }
            if (done_on_device) {
                // nothing left to do for this block
            } else if (on_gpu) {
                fbuf.resize(static_cast<size_t>(b.rows * n_per));
                // Expanding still belongs to the cores, in slices of its own,
                // and only then does the whole run go over at once.
                const int64_t slice = (std::max<int64_t>)(1, (b.rows + nthread - 1) / nthread);
                for (int w = 0; w < nthread; w++) {
                    pool.emplace_back([&, w] {
                        const int64_t from = w * slice;
                        const int64_t rows = from >= b.rows ? 0 : (std::min)(slice, b.rows - from);
                        if (rows > 0) {
                            ggml.dequantize(static_cast<int>(t.type),
                                            data.data() + src_row * static_cast<size_t>(from),
                                            fbuf.data() + from * n_per, rows * n_per);
                        }
                    });
                }
                for (auto & p : pool) {
                    p.join();
                }
                const auto t_deq = std::chrono::steady_clock::now();
                deq_sec += std::chrono::duration<double>(t_deq - t_stage).count();
                for (const Run & r : runs) {
                    ggml.quantize(ty, fbuf.data() + r.from * n_per,
                                  qbuf.data() + dst_row * static_cast<size_t>(r.from), r.rows, n_per,
                                  weights(t.name, n_per, r.expert));
                }
                quant_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_deq).count();
            } else {
                for (int w = 0; w < nthread; w++) {
                    pool.emplace_back([&] {
                        for (;;) {
                            const size_t k = nr.fetch_add(1);
                            if (k >= runs.size()) {
                                return;
                            }
                            const Run & r = runs[k];
                            // Expanded here, not in one pass first: that pass
                            // ran on one core, and these rows stay in cache.
                            ggml.dequantize(static_cast<int>(t.type),
                                            data.data() + src_row * static_cast<size_t>(r.from),
                                            fbuf.data() + r.from * n_per, r.rows * n_per);
                            ggml.quantize(ty, fbuf.data() + r.from * n_per,
                                          qbuf.data() + dst_row * static_cast<size_t>(r.from), r.rows, n_per,
                                          weights(t.name, n_per, r.expert));
                        }
                    });
                }
                for (auto & p : pool) {
                    p.join();
                }
                quant_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stage).count();
            }
            const auto    t_write = std::chrono::steady_clock::now();
            const int64_t qbytes  = static_cast<int64_t>(ggml.row_size(ty, n_per)) * b.rows;
            out.write(reinterpret_cast<const char *>(qbuf.data()), qbytes);
            written += qbytes;
            write_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_write).count();
        }
        if (!out) {
            emit(error_obj("could not write " + tmp));
            return "";
        }
        data.clear();
        data.shrink_to_fit();
        if (i + static_cast<size_t>(depth) < blocks.size()) {
            job[slot] = start_fetch(i + static_cast<size_t>(depth), slot);
        }

        // The last block of a tensor closes it: pad to alignment and record
        // where it began.
        const bool last = i + 1 == blocks.size() || blocks[i + 1].tensor != b.tensor;
        if (last) {
            const int64_t at  = tensor_at[b.tensor];
            const int64_t pad = (written - at + layout.align - 1) / layout.align * layout.align - (written - at);
            if (pad > 0) {
                out.write(std::string(static_cast<size_t>(pad), '\0').data(), pad);
                written += pad;
            }
            ggufio::patch_entry(out, layout, b.tensor,
                                it == chosen.end() ? t.type : static_cast<uint32_t>(it->second), at - head);
        }
        emit(json{{"status", "quantizing"},
                  {"digest", "build"},
                  {"label", build_label},
                  {"total", expected},
                  {"completed", (std::min)(written, expected)}});
    }
    out.close();

    for (int attempt = 0; attempt < 20; attempt++) {
        ec.clear();
        fs::rename(tmp, dest, ec);
        if (!ec) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    if (ec) {
        emit(error_obj("built " + base_name(tmp) + " but could not rename it to " + base_name(dest) + ": " +
                       ec.message()));
        return "";
    }
    const int64_t out_bytes = static_cast<int64_t>(fs::file_size(dest, ec));
    if (ec || out_bytes <= 0) {
        emit(error_obj("wrote " + dest + " but could not read its size back: " + ec.message()));
        return "";
    }
    int64_t       params    = 0;
    for (const ggufio::TensorEntry & t : layout.tensors) {
        if (quantizable(t, ggml)) {
            params += t.dims[0] * t.rows();
        }
    }
    char achieved[32];
    std::snprintf(achieved, sizeof(achieved), "%.2f",
                  params > 0 ? static_cast<double>(out_bytes) * 8 / static_cast<double>(params) : 0.0);

    emit(json{{"status", ""}});
    emit(json{{"status", "  " + pad_right("built", 12) + dest}});
    emit(json{{"status", "  " + pad_right("", 12) + human_bytes(out_bytes) + " at " + achieved +
                             " bpw, down from " + human_bytes(src_bytes)}});
    const double plan_sec  = std::chrono::duration<double>(t_planned - t0).count();
    const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    emit(json{{"status", "  " + pad_right("", 12) + "took " + mmss(total_sec) + ": " + mmss(plan_sec) +
                             " choosing bit widths, " + mmss(wait_sec) +
                             (src.local ? " waiting on the disk, " : " waiting on the download, ") +
                             mmss((std::max)(0.0, total_sec - plan_sec - wait_sec)) + " quantizing"}});
    emit(json{{"status", "  " + pad_right("", 12) + "of which " + mmss(deq_sec) + " expanding the source, " +
                             mmss(quant_sec) + " quantizing, " + mmss(write_sec) + " writing"}});
    emit(json{{"status", "  " + pad_right("", 12) + human_bytes(fetched) + " read at " +
                             human_bytes(static_cast<int64_t>(total_sec > 0 ? static_cast<double>(fetched) / total_sec
                                                                            : 0)) +
                             "/s" + (src.local ? "" : "; the source was never written to disk")}});
    emit(json{{"status", ""}});

    reg.invalidate();
    if (as.empty()) {
        emit(json{{"status", loose_name(dest) + " ready, " + human_bytes(out_bytes)}});
    }
    return dest;
}

// A string value out of a header entry: key, type tag, then the value.
std::string kv_string(const ggufio::Layout & l, const std::string & key) {
    for (const ggufio::KvEntry & e : l.kv) {
        if (e.key != key || e.raw.size() < 8) {
            continue;
        }
        uint64_t klen = 0;
        std::memcpy(&klen, e.raw.data(), 8);
        size_t at = 8 + static_cast<size_t>(klen);
        if (at + 4 + 8 > e.raw.size()) {
            return "";
        }
        uint32_t type = 0;
        std::memcpy(&type, e.raw.data() + at, 4);
        if (type != 8) { // GGUF_TYPE_STRING
            return "";
        }
        at += 4;
        uint64_t vlen = 0;
        std::memcpy(&vlen, e.raw.data() + at, 8);
        at += 8;
        if (at + static_cast<size_t>(vlen) > e.raw.size()) {
            return "";
        }
        return e.raw.substr(at, static_cast<size_t>(vlen));
    }
    return "";
}

// The repo a build came from: general.repo_url gives the org, and the first
// segment of quantize.imatrix.file gives the repository.
std::string source_repo_of(const ggufio::Layout & l) {
    const std::string org  = kv_string(l, "general.repo_url");
    const std::string imat = kv_string(l, "quantize.imatrix.file");
    if (org.empty() || imat.empty()) {
        return "";
    }
    const size_t slash = imat.find('/');
    if (slash == std::string::npos) {
        return "";
    }
    const size_t last = org.find_last_of('/');
    if (last == std::string::npos || last + 1 >= org.size()) {
        return "";
    }
    return org.substr(last + 1) + "/" + imat.substr(0, slash);
}

std::string rco_convert(const std::string & path, double bpw, const std::string & imatrix_from, const Config & cfg,
                        Registry & reg, const Emit & emit) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        emit(error_obj(path + " is not a file"));
        return "";
    }

    RcoSource src;
    src.local = true;
    src.urls.push_back("file://" + path);
    src.names.push_back(base_name(path));
    src.sizes.push_back(static_cast<int64_t>(fs::file_size(path, ec)));

    const auto   bits_text = [](double b) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%.3g", b);
        return std::string(buf);
    };
    const double have = bits_of_quant(quant_tag(base_name(path)));
    if (have > 0 && have < bpw + kSourceMargin) {
        emit(error_obj(base_name(path) + " carries about " + bits_text(have) + " bits a weight; a " +
                       bits_text(bpw) + "-bit build wants at least " + bits_text(bpw + kSourceMargin) +
                       " to quantize from. Pull a wider build of it instead."));
        return "";
    }
    if (have > 0 && have < 6.0) {
        emit(json{{"status", "warning: " + quant_tag(base_name(path)) +
                                 " is under a Q6, so this reads a build that has already lost some of the "
                                 "model; expect a high loss against the original"}});
    }

    std::string head, herr;
    if (!read_head(src.urls.front(), 48 * 1024 * 1024, head, herr)) {
        emit(error_obj("could not read " + base_name(path) + ": " + herr));
        return "";
    }
    const ggufio::Layout probe = ggufio::layout_from(head);
    if (!probe.error.empty()) {
        emit(error_obj(base_name(path) + ": " + probe.error));
        return "";
    }

    const std::string from = imatrix_from.empty() ? source_repo_of(probe) : imatrix_from;
    if (!from.empty() && fs::is_regular_file(from, ec)) {
        src.imatrix = from;
    } else if (!from.empty()) {
        emit(json{{"status", "looking up " + from + " on Hugging Face"}});
        std::string               ferr;
        const std::vector<HfFile> files = hf_files(from, &ferr);
        if (const std::string in_repo = find_imatrix(files); !in_repo.empty()) {
            std::string cerr;
            cache_file(from, in_repo, cfg, src.imatrix, cerr);
        }
    }
    if (src.imatrix.empty()) {
        emit(error_obj(base_name(path) + " names no imatrix and none was given. The bits would be placed "
                                         "unweighted, which measures every tensor alike and gives back a "
                                         "uniform build. Pass one with --imatrix <file or repo>."));
        return "";
    }
    return rco_build(src, bpw, "", cfg, reg, emit);
}

std::string rco_pull(const std::string & repo, double bpw, const std::string & as, const Config & cfg,
                     Registry & reg, const Emit & emit) {
    emit(json{{"status", "looking up " + repo + " on Hugging Face"}});
    std::string               ferr;
    std::set<std::string>     others;
    const std::vector<HfFile> files = hf_files(repo, &ferr, &others);
    if (files.empty()) {
        const std::string has = other_formats_text(others);
        emit(error_obj(!ferr.empty()          ? ferr
                       : has.empty()          ? repo + " holds no GGUF build"
                                              : repo + " holds no GGUF build, only " + has +
                                           ". A custom build is quantized from a GGUF, so there is nothing to read."));
        return "";
    }
    const std::vector<HfFile> want = pick_rco_source(files, bpw);
    if (want.empty()) {
        emit(error_obj("no build in " + repo + " wide enough to quantize from"));
        return "";
    }
    // Under a Q6 the source has already lost what this is trying to keep, so
    // the result is a requantization of a small build, not of the model.
    if (const double src_bits = bits_of_quant(quant_tag(want.front().name)); src_bits > 0 && src_bits < 6.0) {
        emit(json{{"status", "warning: quantizing from " + quant_tag(want.front().name) +
                                 ", under a Q6; expect a high loss against the original"}});
    }

    RcoSource src;
    for (const HfFile & f : want) {
        src.urls.push_back(hf_download_url(repo, f.name));
        src.names.push_back(f.name);
        src.sizes.push_back(f.size);
    }
    if (const std::string in_repo = find_imatrix(files); !in_repo.empty()) {
        std::string cerr;
        cache_file(repo, in_repo, cfg, src.imatrix, cerr);
    }
    return rco_build(src, bpw, as, cfg, reg, emit);
}

// ================================================================ MLX4 builds

// The runtime here reads A4T, and every card can run its kernels.
bool mlx4_runtime(const Config & cfg) {
    static std::mutex  mu;
    static std::string seen_bin;
    static bool        seen = false;
    std::lock_guard<std::mutex> lk(mu);
    if (cfg.llama_bin != seen_bin) {
        seen_bin = cfg.llama_bin;
        rco::Ggml   g;
        std::string err;
        seen = g.load(cfg, err) && g.has_type(static_cast<int>(mlx4::kTypeA4T), "a4t") && gpus_all_ampere();
    }
    return seen;
}

bool mlx4_config(const std::string & repo, json & out, std::string & err) {
    const HttpResult r = http_request(hf_download_url(repo, "config.json"));
    if (!r.error.empty() || r.status != 200) {
        err = repo + "/config.json came back " + (r.error.empty() ? std::to_string(r.status) : r.error);
        return false;
    }
    out = json::parse(r.body, nullptr, false);
    if (!out.is_object()) {
        err = repo + "/config.json is not JSON";
        return false;
    }
    return true;
}

// The model a repo quantizes, by its card, or the repo itself.
std::string mlx4_base_of(const std::string & repo) {
    HubModel info;
    if (hub_info(repo, info)) {
        static const std::string pre = "base_model:quantized:";
        for (const std::string & t : info.tags) {
            if (starts_with(t, pre)) {
                return t.substr(pre.size());
            }
        }
    }
    return repo;
}

// An MLX 4-bit build of the model `repo` holds or quantizes: the most downloaded one whose every layer is 4-bit in
// groups of 64, the layout A4T takes as it is. Its size is the build's, the embedding expanded to bf16.
std::vector<QuantInfo> mlx4_builds(const std::string & repo) {
    std::vector<std::string> models{repo};
    if (const std::string b = mlx4_base_of(repo); !equal_fold(b, repo)) {
        models.push_back(b);
    }
    for (const std::string & model : models) {
        json        doc;
        std::string err;
        if (!hub_get(std::string(HUB_API) + "/models?filter=" + url_query_escape("base_model:quantized:" + model) +
                         "&filter=mlx&sort=downloads&direction=-1&limit=30",
                     doc, err) ||
            !doc.is_array()) {
            continue;
        }
        for (const auto & m : doc) {
            const std::string id = j_str(m, "id");
            if (!contains(lower(id), "4bit") && !contains(lower(id), "4-bit")) {
                continue;
            }
            json c;
            if (!mlx4_config(id, c, err) || !mlx4::check_config(c).empty()) {
                continue;
            }
            int64_t bytes = 0;
            for (const HubFile & f : hub_files(id)) {
                const std::string name = lower(f.path);
                if (starts_with(name, "model") && ends_with(name, ".safetensors") && name.find('/') == std::string::npos) {
                    bytes += f.size;
                }
            }
            if (bytes <= 0) {
                continue;
            }
            const json &  t = c.contains("text_config") ? c["text_config"] : c;
            const int64_t v = t.value("vocab_size", 0), h = t.value("hidden_size", 0);
            return {QuantInfo{"MLX4", bytes + v * h * 2 - v * h / 2 - v * h / 16, 1, bytes, id}};
        }
    }
    return {};
}

// The build of `repo` (an MLX 4-bit build, or a model one is found for), its metadata from a GGUF of the same model
// in `gguf_repo`. The finished file's path, or "".
std::string mlx4_pull(const std::string & repo, const std::string & gguf_repo, const std::vector<HfFile> & gguf_files,
                      const Config & cfg, const Emit & emit) {
    std::string mlx = repo, err;
    json        config;
    if (!mlx4_config(repo, config, err) || !mlx4::check_config(config).empty()) {
        emit(json{{"status", "looking for an MLX 4-bit build of " + repo}});
        const std::vector<QuantInfo> found = mlx4_builds(repo);
        if (found.empty()) {
            emit(error_obj("no MLX 4-bit build of " + repo + " on the hub repacks: it wants every layer 4-bit in "
                           "groups of 64"));
            return "";
        }
        mlx = found.front().repo;
        if (!mlx4_config(mlx, config, err)) {
            emit(error_obj(err));
            return "";
        }
    }
    std::vector<HfFile> ref_files = pick_rco_source(gguf_files, rco::DEFAULT_BPW);
    if (ref_files.empty()) {
        ref_files = pick_gguf(gguf_files, "Q8_0");
    }
    if (ref_files.empty()) {
        emit(error_obj(gguf_repo + " holds no GGUF to take the metadata from"));
        return "";
    }

    mlx4::Source src;
    src.config = config;
    std::vector<std::string> shards;
    if (const HttpResult r = http_request(hf_download_url(mlx, "model.safetensors.index.json")); r.status == 200) {
        const json idx = json::parse(r.body, nullptr, false);
        std::set<std::string> names;
        if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
            for (const auto & e : idx["weight_map"].items()) {
                if (e.value().is_string()) {
                    names.insert(e.value().get<std::string>());
                }
            }
        }
        shards.assign(names.begin(), names.end());
    } else {
        shards = {"model.safetensors"};
    }
    std::vector<std::string> shard_urls;
    int64_t                  mlx_bytes = 0;
    for (size_t i = 0; i < shards.size(); i++) {
        const std::string url = hf_download_url(mlx, shards[i]);
        std::string       head;
        if (!read_head(url, 8, head, err)) {
            emit(error_obj("could not read " + shards[i] + ": " + err));
            return "";
        }
        const int64_t n = mlx4::st_header_bytes(head);
        if (n < 0 || !read_head(url, 8 + n, head, err) || !mlx4::st_parse(head, static_cast<int>(i), src.tensors, err)) {
            emit(error_obj(shards[i] + ": " + (err.empty() ? std::string("not a safetensors file") : err)));
            return "";
        }
        shard_urls.push_back(url);
    }
    for (const auto & e : src.tensors) {
        mlx_bytes += e.second.bytes;
    }

    std::vector<std::string> ref_urls;
    for (size_t i = 0; i < ref_files.size(); i++) {
        ref_urls.push_back(hf_download_url(gguf_repo, ref_files[i].name));
        std::string head;
        if (!read_head(ref_urls.back(), 48ll << 20, head, err)) {
            emit(error_obj("could not read " + base_name(ref_files[i].name) + ": " + err));
            return "";
        }
        if (i == 0) {
            src.ref = ggufio::layout_from(head);
        } else {
            ggufio::append_part(src.ref, head);
        }
        if (!src.ref.error.empty()) {
            emit(error_obj(base_name(ref_files[i].name) + ": " + src.ref.error));
            return "";
        }
    }

    // named for the model, as the GGUF builds of it are
    std::string model = mlx4_base_of(mlx);
    model             = model.substr(model.find('/') + 1);
    if (equal_fold(model, mlx.substr(mlx.find('/') + 1))) {
        for (const char * drop : {"-MLX-4bit", "-mlx-4bit", "-4bit", "-4Bit", "-MLX", "-mlx"}) {
            if (const size_t at = model.find(drop); at != std::string::npos) {
                model.erase(at, std::strlen(drop));
            }
        }
    }
    src.name = model + " MLX4";
    {
        ggufio::Layout          probe;
        std::vector<mlx4::Job> jobs;
        if (const std::string why = mlx4::plan(src, probe, jobs); !why.empty()) {
            emit(error_obj(mlx + " does not repack: " + why));
            return "";
        }
    }

    const std::string dest_dir = loose_dir(cfg);
    std::error_code   ec;
    fs::create_directories(dest_dir, ec);
    const std::string dest = (fs::path(dest_dir) / (model + "-MLX4.gguf")).string();
    if (fs::is_regular_file(dest, ec)) {
        emit(json{{"status", "already have " + base_name(dest)}});
        return dest;
    }
    const std::string tmp = dest + ".part";

    emit(json{{"status", ""}});
    emit(json{{"status", "  " + pad_right("source", 12) + mlx + "  " + human_bytes(mlx_bytes) +
                             (shards.size() > 1 ? ", " + std::to_string(shards.size()) + " shards" : "")}});
    emit(json{{"status", "  " + pad_right("metadata", 12) + gguf_repo + "/" + base_name(ref_files.front().name)}});

    rco::Ggml   ggml;
    std::string gerr;
    if (!ggml.load(cfg, gerr)) {
        emit(error_obj("the build is checked against the GGUF with ggml, which did not load: " + gerr));
        return "";
    }
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
        emit(error_obj("could not create " + tmp));
        return "";
    }
    const auto        t0    = std::chrono::steady_clock::now();
    const std::string label = base_name(dest);
    const auto read = [&](int which, int64_t from, int64_t bytes, char * into, std::string & e) {
        const std::string & url = which >= 0 ? shard_urls[static_cast<size_t>(which)]
                                             : ref_urls[static_cast<size_t>(-1 - which)];
        return fetch_span(url, from, bytes, into, nullptr, e, piece_bytes());
    };
    const auto write = [&](int, const char * p, int64_t n, std::string & e) {
        out.write(p, static_cast<std::streamsize>(n));
        if (!out) {
            e = "could not write " + tmp;
            return false;
        }
        return true;
    };
    const auto progress = [&](int64_t done, int64_t total) {
        emit(json{{"status", "repacking"}, {"digest", "build"}, {"label", label}, {"total", total}, {"completed", done}});
    };
    std::string berr;
    const bool  ok = mlx4::build(src, read, write, progress, &ggml, berr);
    out.close();
    if (!ok) {
        fs::remove(tmp, ec);
        emit(error_obj(berr));
        return "";
    }
    for (int attempt = 0; attempt < 20; attempt++) {
        ec.clear();
        fs::rename(tmp, dest, ec);
        if (!ec) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    if (ec) {
        emit(error_obj("built " + base_name(tmp) + " but could not rename it: " + ec.message()));
        return "";
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    emit(json{{"status", ""}});
    emit(json{{"status", "  " + pad_right("built", 12) + dest}});
    emit(json{{"status", "  " + pad_right("", 12) + human_bytes(static_cast<int64_t>(fs::file_size(dest, ec))) +
                             " in " + mmss(sec) + ", the MLX build's weights as they are"}});
    return dest;
}

std::string hf_pull(const std::string & repo, const std::string & quant, const std::string & as, const Config & cfg,
                    Registry & reg, const Emit & emit) {
    if (const double bpw = rco_bpw_of_quant(quant); bpw > 0) {
        return rco_pull(repo, bpw, as, cfg, reg, emit);
    }
    const std::string dest_dir = loose_dir(cfg);
    std::error_code   ec;
    fs::create_directories(dest_dir, ec);

    emit(json{{"status", "looking up " + repo + " on Hugging Face"}});
    std::string               err;
    std::set<std::string>     others;
    const std::vector<HfFile> files = hf_files(repo, &err, &others);
    if (!err.empty()) {
        emit(error_obj(err));
        return "";
    }
    // nothing asked for by name: the usual 4-bit build, or the nearest thing the repo has, without comment
    const std::vector<HfFile> want = pick_gguf(files, quant.empty() ? "Q4_K_M" : quant);
    if (want.empty()) {
        const std::string has = other_formats_text(others);
        emit(error_obj(repo + " holds no GGUF build" + (has.empty() ? "" : ", only " + has) +
                       ", and llama.cpp loads GGUF."));
        return "";
    }
    // pick_gguf answers with the nearest build when the one asked for is not
    // there, which is silent unless it says so
    if (const std::string got = quant_tag(want.front().name);
        !quant.empty() && !equal_fold(got, quant) && !got.empty() && !build_offered(files, quant)) {
        emit(json{{"status", "no " + quant + " in " + repo + ", taking " + got}});
    }

    struct Job {
        HfFile      f;
        std::string save_as;
    };
    std::vector<Job> jobs;
    for (const auto & f : want) {
        jobs.push_back(Job{f, base_name(f.name)});
    }
    if (const std::optional<HfFile> proj = pick_mmproj(files)) {
        const std::string stem = strip_shard(stem_of(want.front().name));
        jobs.push_back(Job{*proj, stem + ".mmproj.gguf"});
    }

    for (const auto & j : jobs) {
        int64_t           total = j.f.size;
        const std::string dest  = (fs::path(dest_dir) / j.save_as).string();
        if (already_have(dest, total)) {
            emit(json{{"status", "already have " + j.save_as}, {"total", total}, {"completed", total}});
            continue;
        }
        const std::string tmp = dest + ".part";
        const std::string url = std::string(HF_BASE) + "/" + repo + "/resolve/main/" + j.f.name;
        if (total == 0) {
            const HttpResult h = http_request(url, "HEAD");
            if (h.content_length > 0) {
                total = h.content_length;
            }
        }
        if (total == 0) {
            emit(error_obj("could not determine the size of " + j.f.name));
            return "";
        }
        const std::string idx_path = tmp + ".idx";
        int64_t           prefix   = 0;
        if (seed_block_map(tmp, total, prefix)) {
            char gb[32];
            std::snprintf(gb, sizeof(gb), "%.1f", static_cast<double>(prefix) / static_cast<double>(1ll << 30));
            emit(json{{"status", "resuming " + j.save_as + " from " + gb + " GB"}});
        }

        std::atomic<int64_t> seen{0};
        std::atomic<bool>    finished{false};
        std::string          derr;
        bool                 ok = false;
        std::thread          worker([&] {
            ok = fetch_blocks(url, tmp, total, [&](int64_t n) { seen.store(n); }, derr);
            finished.store(true);
        });
        while (true) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            if (finished.load()) {
                break;
            }
            int64_t n = seen.load();
            if (n > total) {
                n = total;
            }
            emit(json{{"status", "pulling " + j.save_as},
                      {"digest", j.save_as},
                      {"total", total},
                      {"completed", n}});
        }
        worker.join();
        if (!ok) {
            fs::remove(tmp, ec);
            fs::remove(idx_path, ec);
            emit(error_obj(derr));
            return "";
        }
        // the name goes on before the file is visible, or a list rendered in
        // between shows the file's own name
        if (!as.empty() && j.f.name == want.front().name) {
            set_alias(cfg, j.save_as, as);
        }
        fs::rename(tmp, dest, ec);
        emit(json{{"status", "pulling " + j.save_as},
                  {"digest", j.save_as},
                  {"total", total},
                  {"completed", total}});
    }

    reg.invalidate();
    const std::string first = (fs::path(dest_dir) / base_name(want.front().name)).string();
    if (read_gguf(first).arch.empty()) {
        emit(error_obj(base_name(first) + " does not read as a model"));
        return "";
    }
    int64_t pulled = 0;
    for (const auto & j : jobs) {
        const uintmax_t sz = fs::file_size(fs::path(dest_dir) / j.save_as, ec);
        if (!ec) {
            pulled += static_cast<int64_t>(sz);
        }
    }
    if (as.empty()) {
        emit(json{{"status", loose_name(first) + " ready, " + human_bytes(pulled)}});
    }
    return first;
}

bool finish_hf(const std::string & repo, const std::string & from, const std::string & first, const std::string & as,
               const std::string & mtp, const Config & cfg, Registry & reg, const Emit & emit) {
    std::error_code ec;
    if (!as.empty()) {
        std::string err;
        if (!write_alias(cfg, base_name(first), as, err)) {
            emit(error_obj("could not record the name: " + err));
            return false;
        }
    }
    // a file of the repo saved beside the build as its sidecar <stem><suffix>; empty, or what went wrong
    const auto fetch_sidecar = [&](const std::string & file, const char * suffix) -> std::string {
        const std::string dest = (fs::path(first).parent_path() / (strip_shard(stem_of(first)) + suffix)).string();
        if (fs::is_regular_file(dest, ec)) {
            return "";
        }
        const std::string url   = std::string(HF_BASE) + "/" + repo + "/resolve/main/" + file;
        const HttpResult  head  = http_request(url, "HEAD");
        const int64_t     total = head.content_length > 0 ? head.content_length : 0;
        if (total == 0) {
            return "could not determine the size of " + file;
        }
        const std::string tmp = dest + ".part";
        fs::remove(tmp, ec);
        fs::remove(tmp + ".idx", ec);
        std::string derr;
        const bool  ok = fetch_blocks(url, tmp, total,
                                      [&](int64_t n) {
                                         emit(json{{"status", "pulling " + file},
                                                   {"digest", file},
                                                   {"total", total},
                                                   {"completed", n}});
                                     },
                                      derr);
        fs::remove(tmp + ".idx", ec);
        if (!ok) {
            fs::remove(tmp, ec);
            return file + ": " + derr;
        }
        fs::rename(tmp, dest, ec);
        emit(json{{"status", "pulling " + file}, {"digest", file}, {"total", total}, {"completed", total}});
        return "";
    };
    if (!mtp.empty()) {
        if (const std::string err = fetch_sidecar(mtp, ".mtp.gguf"); !err.empty()) {
            emit(error_obj(err));
            return false;
        }
    }
    // A DSpark drafter published in the build's own repo comes with it: it is the default drafter, and a search by
    // the model's name does not find it there. With several, the one naming this build. LLMASH_PULL_DSPARK=0 skips it.
    if (env_int("LLMASH_PULL_DSPARK", 1) != 0) {
        std::string               lerr;
        const std::vector<HfFile> listing = hf_files(repo, &lerr, nullptr);
        const std::string         stem    = lower(strip_shard(stem_of(first)));
        std::string               pick;
        for (const HfFile & f : listing) {
            const DraftKind * k = kind_of(f.name);
            if (k == nullptr || k->name != "dspark" || !ends_with(lower(f.name), ".gguf")) {
                continue;
            }
            if (pick.empty() || contains(lower(f.name), stem)) {
                pick = f.name;
            }
        }
        if (!pick.empty()) {
            if (const std::string err = fetch_sidecar(pick, ".dspark.gguf"); !err.empty()) {
                emit(json{{"status", "the DSpark drafter was not fetched (" + err + "); llmash pulldraft tries again"}});
            }
        }
    }
    // What the hub says the model is for: a classifier gets the pieces that read its answers.
    {
        const std::string origin = from.empty() ? repo : from;
        std::string       tag    = hf_pipeline_tag(origin);
        if (tag != "text-classification" && origin != repo) {
            if (const std::string t = hf_pipeline_tag(repo); t == "text-classification" || tag.empty()) {
                tag = t;
            }
        }
        SourceRecord src;
        src.repo         = repo;
        src.from         = origin;
        src.pipeline_tag = tag;
        src.checked      = true;
        write_source(fs::path(first).parent_path().string(), base_name(first), src);
        if (!tag.empty()) {
            install_classifier(repo, origin, first, tag, emit);
        }
    }
    reg.invalidate();
    // Filed under a name derived from the file, which the caller cannot guess.
    if (as.empty()) {
        emit(json{{"model", loose_name(first)}});
    } else {
        emit(json{{"status", as + " ready"}, {"model", as}});
    }
    return true;
}

// ========================================================== registry pulls

std::string RegistryManifest::name() const {
    std::string n = repo + ":" + tag;
    if (host == OLLAMA_REGISTRY && starts_with(n, "library/")) {
        n = n.substr(std::strlen("library/"));
    }
    return n;
}

std::string RegistryManifest::base() const { return "https://" + host + "/v2/" + repo; }

std::string RegistryManifest::manifest_path(const Config & cfg) const {
    fs::path p = fs::path(cfg.models_root) / "manifests" / host;
    size_t   i = 0;
    while (i < repo.size()) {
        const size_t j = repo.find('/', i);
        p /= repo.substr(i, j == std::string::npos ? std::string::npos : j - i);
        if (j == std::string::npos) {
            break;
        }
        i = j + 1;
    }
    p /= tag;
    return p.string();
}

void split_ref(const std::string & ref, std::string & host, std::string & repo, std::string & tag) {
    host              = OLLAMA_REGISTRY;
    const size_t colon = ref.find(':');
    std::string  name  = colon == std::string::npos ? ref : ref.substr(0, colon);
    tag                = colon == std::string::npos ? "" : ref.substr(colon + 1);
    if (tag.empty()) {
        tag = "latest";
    }
    std::vector<std::string> parts;
    size_t                   i = 0;
    while (true) {
        const size_t j = name.find('/', i);
        parts.push_back(name.substr(i, j == std::string::npos ? std::string::npos : j - i));
        if (j == std::string::npos) {
            break;
        }
        i = j + 1;
    }
    if (parts.size() == 1) {
        repo = "library/" + parts[0];
    } else if (parts.size() == 2) {
        repo = name;
    } else {
        host = parts[0];
        repo.clear();
        for (size_t k = 1; k < parts.size(); k++) {
            if (k > 1) {
                repo += "/";
            }
            repo += parts[k];
        }
    }
}

bool fetch_manifest(const std::string & ref, RegistryManifest & out, std::string & err) {
    split_ref(ref, out.host, out.repo, out.tag);
    const HttpResult r = http_request(out.base() + "/manifests/" + out.tag, "GET", "",
                                      {"Accept: application/vnd.docker.distribution.manifest.v2+json"});
    if (!r.error.empty()) {
        err = r.error;
        return false;
    }
    out.raw = r.body;
    if (r.status != 200) {
        err = "manifest " + std::to_string(r.status) + " for " + ref;
        return false;
    }
    const json j = json::parse(out.raw, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        err = "bad manifest for " + ref;
        return false;
    }
    const auto layers = j.find("layers");
    if (layers != j.end() && layers->is_array()) {
        for (const auto & l : *layers) {
            if (!l.is_object()) {
                continue;
            }
            RegistryLayer rl;
            rl.media_type = j_str(l, "mediaType");
            rl.digest     = j_str(l, "digest");
            rl.size       = j_int(l, "size");
            out.layers.push_back(std::move(rl));
        }
    }
    const auto cfg_layer = j.find("config");
    if (cfg_layer != j.end() && cfg_layer->is_object()) {
        RegistryLayer rl;
        rl.media_type    = j_str(*cfg_layer, "mediaType");
        rl.digest        = j_str(*cfg_layer, "digest");
        rl.size          = j_int(*cfg_layer, "size");
        out.config_layer = rl;
    }
    return true;
}

std::string blob_path(const Config & cfg, const std::string & digest) {
    std::string name = digest;
    std::replace(name.begin(), name.end(), ':', '-');
    std::error_code ec;
    const fs::path  p = fs::path(cfg.models_root) / "blobs" / name;
    if (fs::is_regular_file(p, ec)) {
        return p.string();
    }
    for (const auto & e : cfg.extra_roots) {
        const fs::path q = fs::path(e) / "blobs" / name;
        if (fs::is_regular_file(q, ec)) {
            return q.string();
        }
    }
    return p.string();
}

namespace {

// Every manifest file this install reads, the root store's copy of a name
// winning over an extra store's, matching Registry.manifestFiles.
std::vector<std::string> manifest_files(const Config & cfg) {
    std::vector<std::string> roots{cfg.models_root};
    roots.insert(roots.end(), cfg.extra_roots.begin(), cfg.extra_roots.end());

    std::vector<std::string> out, seen;
    std::error_code          ec;
    for (const auto & root : roots) {
        const fs::path dir = fs::path(root) / "manifests";
        if (!fs::is_directory(dir, ec)) {
            continue;
        }
        for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
             it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) {
                ec.clear();
                continue;
            }
            if (!it->is_regular_file(ec)) {
                continue;
            }
            const std::string rel = lower(fs::relative(it->path(), dir, ec).generic_string());
            if (ec || std::find(seen.begin(), seen.end(), rel) != seen.end()) {
                ec.clear();
                continue;
            }
            seen.push_back(rel);
            out.push_back(it->path().string());
        }
    }
    return out;
}

std::vector<std::string> manifest_digests(const std::string & path, bool & ok) {
    ok = false;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return {};
    }
    const json j = json::parse(in, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return {};
    }
    ok = true;
    std::vector<std::string> out;
    const auto               layers = j.find("layers");
    if (layers != j.end() && layers->is_array()) {
        for (const auto & l : *layers) {
            if (l.is_object()) {
                out.push_back(j_str(l, "digest"));
            }
        }
    }
    const auto conf = j.find("config");
    if (conf != j.end() && conf->is_object()) {
        out.push_back(j_str(*conf, "digest"));
    }
    return out;
}

} // namespace

bool hub_head(const std::string & url, int64_t bytes, std::string & out, std::string & err) {
    return read_head(url, bytes, out, err);
}

void remove_manifest_model(const Config & cfg, Registry & reg, const std::string & manifest_path) {
    bool                           ok    = false;
    const std::vector<std::string> gone  = manifest_digests(manifest_path, ok);
    if (!ok) {
        return;
    }
    std::error_code ec;
    const fs::path  target = fs::path(manifest_path).lexically_normal();

    std::vector<std::string> used;
    for (const auto & other : manifest_files(cfg)) {
        if (fs::path(other).lexically_normal() == target) {
            continue;
        }
        bool other_ok = false;
        for (const auto & d : manifest_digests(other, other_ok)) {
            used.push_back(d);
        }
    }
    fs::remove(manifest_path, ec);
    for (const auto & d : gone) {
        if (std::find(used.begin(), used.end(), d) == used.end()) {
            fs::remove(blob_path(cfg, d), ec);
        }
    }
    reg.invalidate();
}

namespace {

const std::regex & size_tag_junk_re() {
    static const std::regex re(R"(^(i?q\d|f16|bf16|f32|fp16|mxfp4|instruct|it|chat|text|latest))",
                               std::regex::icase);
    return re;
}

std::string normalise_id(const std::string & s) {
    std::string out;
    for (const char c : lower(s)) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            out += c;
        }
    }
    return out;
}

// The Hugging Face GGUF repository carrying the same model as a registry
// reference: same family, same size, from a quantiser whose files load.
std::string hf_equivalent(const std::string & repo, const std::string & tag, const HeaderMeta & meta,
                          const std::string & quant) {
    std::string  family = repo;
    const size_t slash  = family.find_last_of('/');
    if (slash != std::string::npos) {
        family = family.substr(slash + 1);
    }

    std::vector<std::string> size_parts;
    size_t                   i = 0;
    while (i <= tag.size()) {
        const size_t      j    = tag.find('-', i);
        const std::string part = tag.substr(i, j == std::string::npos ? std::string::npos : j - i);
        if (!part.empty() && !std::regex_search(part, size_tag_junk_re())) {
            size_parts.push_back(part);
        }
        if (j == std::string::npos) {
            break;
        }
        i = j + 1;
    }
    std::string joined;
    for (const auto & p : size_parts) {
        joined += p;
    }
    std::string size = normalise_id(joined);
    if (size.empty()) {
        size = normalise_id(meta.size_label);
    }
    if (size.empty()) {
        return ""; // a bare family name matches every size the family comes in
    }

    static const std::regex family_digits(R"(([a-zA-Z])(\d))");
    const std::string       spaced = std::regex_replace(family, family_digits, "$1-$2");
    std::string             size_text;
    for (size_t k = 0; k < size_parts.size(); k++) {
        if (k > 0) {
            size_text += "-";
        }
        size_text += size_parts[k];
    }
    const std::vector<std::string> queries{family + " " + size_text, spaced + " " + size_text, spaced};
    const std::vector<std::pair<std::string, int>> org_rank{
        {"ggml-org", 5}, {"unsloth", 4}, {"bartowski", 3}, {"lmstudio-community", 2}};
    const char * markers[] = {"abliterat", "uncensored", "heretic", "distill",
                              "merge",     "roleplay",   "mobile",  "caption"};

    struct Scored {
        std::string id;
        int         score;
    };
    std::vector<std::string> seen;
    std::vector<Scored>      cands;
    const std::string        want_family = normalise_id(family);
    for (const auto & q : queries) {
        for (const auto & hit : hub_search(q, 40)) {
            if (std::find(seen.begin(), seen.end(), hit.id) != seen.end() || !contains(hit.id, "/")) {
                continue;
            }
            seen.push_back(hit.id);
            const std::string low = lower(hit.id);
            const std::string n   = normalise_id(hit.id);
            if (!contains(low, "gguf") || !contains(n, want_family) || !contains(n, size)) {
                continue;
            }
            bool foreign = false;
            for (const char * m : markers) {
                if (contains(low, m)) {
                    foreign = true;
                }
            }
            if (foreign) {
                continue;
            }
            const std::string org = low.substr(0, low.find('/'));
            int               score = 0;
            for (const auto & r : org_rank) {
                if (r.first == org) {
                    score = r.second * 100;
                }
            }
            if (contains(low, "-it") || contains(low, "instruct")) {
                score += 30;
            }
            if (contains(low, "qat")) {
                score -= 20;
            }
            score += static_cast<int>(std::log10(static_cast<double>(hit.downloads) + 1.0)) * 3;
            cands.push_back(Scored{hit.id, score});
        }
    }
    if (cands.empty()) {
        return "";
    }
    std::stable_sort(cands.begin(), cands.end(), [](const Scored & a, const Scored & b) { return a.score > b.score; });

    // among the well-ranked, the one that has the build asked for
    for (size_t k = 0; k < cands.size() && k < 4; k++) {
        std::string err;
        const auto  files = hf_files(cands[k].id, &err);
        if (!err.empty()) {
            continue;
        }
        for (const auto & f : files) {
            if (equal_fold(quant_tag(f.name), quant) && kind_of(f.name) == nullptr &&
                !contains(lower(f.name), "mmproj")) {
                return cands[k].id;
            }
        }
    }
    return cands.front().id;
}

} // namespace

RegistryBuild inspect_registry_build(const RegistryManifest & m) {
    RegistryBuild b;
    for (const auto & layer : m.layers) {
        if (!ends_with(layer.media_type, ".model")) {
            continue;
        }
        const HeaderMeta meta = probe_gguf_header(m.base() + "/blobs/" + layer.digest);
        b.unloadable          = unloadable_build(meta);
        b.size                = layer.size;
        b.quant               = quant_of_file_type(meta);
        b.hf_repo = hf_equivalent(m.repo, m.tag, meta, b.quant);
        return b;
    }
    return b;
}

namespace {

std::string registry_form(const std::string & ref) {
    if (contains(ref, ":") || contains(ref, "/")) {
        return "";
    }
    static const std::regex tail(R"(^(.+)-([A-Za-z]?\d+(?:\.\d+)?[bBmM])$)");
    std::smatch             m;
    if (!std::regex_match(ref, m, tail)) {
        return "";
    }
    std::string head = m[1].str();
    head.erase(std::remove(head.begin(), head.end(), '-'), head.end());
    return head.empty() ? "" : lower(head) + ":" + lower(m[2].str());
}

} // namespace

void registry_pull(const std::string & ref, const Config & cfg, Registry & reg, const Emit & emit) {
    std::string host, repo, tag;
    split_ref(ref, host, repo, tag);
    emit(json{{"status", "looking up " + repo + " on " + host}});

    RegistryManifest manifest;
    std::string      err;
    if (!fetch_manifest(ref, manifest, err)) {
        const std::string alt = registry_form(ref);
        std::string       aerr;
        if (alt.empty() || !fetch_manifest(alt, manifest, aerr)) {
            emit(error_obj(err + (alt.empty() ? "" : ", and none for " + alt)));
            return;
        }
        emit(json{{"status", "no " + ref + " on " + host + "; it is called " + alt + " there"}});
    }
    const std::string name    = manifest.name();
    const std::string base    = manifest.base();
    const std::string mf_path = manifest.manifest_path(cfg);

    const RegistryBuild b = inspect_registry_build(manifest);
    if (!b.unloadable.empty()) {
        emit(json{{"status", "the registry build of " + name + " " + b.unloadable + ", which llama.cpp does not load"}});
        if (b.hf_repo.empty()) {
            emit(error_obj("no Hugging Face build of " + name +
                           " was found to take instead; pull one directly with `llmash pull hf:<org>/<repo>`"));
            return;
        }
        emit(json{{"status", "taking " + b.hf_repo + " from Hugging Face instead, as " + name}});
        const std::string first = hf_pull(b.hf_repo, b.quant, name, cfg, reg, emit);
        if (first.empty()) {
            return;
        }
        remove_manifest_model(cfg, reg, mf_path);
        finish_hf(b.hf_repo, "", first, name, "", cfg, reg, emit);
        return;
    }

    std::vector<RegistryLayer> layers = manifest.layers;
    if (manifest.config_layer) {
        layers.push_back(*manifest.config_layer);
    }
    std::error_code ec;
    for (const auto & layer : layers) {
        const int64_t     total = layer.size;
        const std::string dest  = blob_path(cfg, layer.digest);
        const std::string shrt  = short12(layer.digest);
        if (fs::is_regular_file(dest, ec) && static_cast<int64_t>(fs::file_size(dest, ec)) == total) {
            emit(json{{"status", "pulling " + shrt},
                      {"digest", layer.digest},
                      {"total", total},
                      {"completed", total}});
            continue;
        }
        fs::create_directories(fs::path(dest).parent_path(), ec);
        const std::string tmp = dest + ".partial";
        const std::string url = base + "/blobs/" + layer.digest;
        std::string       ferr;
        const bool        ok = fetch_blob(url, tmp, total,
                                          [&](int64_t done) {
                                       emit(json{{"status", "pulling " + shrt},
                                                 {"digest", layer.digest},
                                                 {"total", total},
                                                 {"completed", done}});
                                   },
                                          ferr);
        if (!ok) {
            fs::remove(tmp, ec);
            emit(error_obj(shrt + ": " + ferr));
            return;
        }
        fs::rename(tmp, dest, ec);
        emit(json{{"status", "pulling " + shrt}, {"digest", layer.digest}, {"total", total}, {"completed", total}});
    }
    fs::create_directories(fs::path(mf_path).parent_path(), ec);
    {
        std::ofstream out(mf_path, std::ios::binary | std::ios::trunc);
        out << manifest.raw;
    }
    reg.invalidate();
    int64_t pulled = 0;
    for (const auto & l : manifest.layers) {
        pulled += l.size;
    }
    emit(json{{"status", name + " ready, " + human_bytes(pulled)}, {"model", name}});
}

// ======================================================== the API handlers

void run_pull(const json & body, const Config & cfg, Registry & reg, const Emit & emit) {
    const std::string ref   = first_non_empty(j_str(body, "model"), j_str(body, "name"));
    const std::string quant = j_str(body, "quant");
    const std::string as    = j_str(body, "as");
    const std::string mtp   = j_str(body, "mtp");

    // A build made from a file already here rather than one downloaded.
    if (const std::string from = j_str(body, "convert"); !from.empty()) {
        const double bpw = rco_bpw_of_quant(quant.empty() ? std::string("RCO-3") : quant);
        if (bpw <= 0) {
            emit(error_obj("convert wants a custom width, like RCO-3; got '" + quant + "'"));
            return;
        }
        std::string     path = from;
        std::error_code ec;
        if (!fs::is_regular_file(path, ec)) {
            const std::optional<Model> m = reg.find(from);
            if (!m) {
                emit(error_obj("no model called " + from + ", and no file at that path"));
                return;
            }
            if (m->incomplete) {
                emit(error_obj(from + " is a download that did not finish"));
                return;
            }
            path = m->path;
        }
        const std::string made = rco_convert(path, bpw, j_str(body, "imatrix"), cfg, reg, emit);
        if (!made.empty()) {
            emit(json{{"status", "success"}, {"model", loose_name(made)}});
        }
        return;
    }

    for (const auto & p : hf_prefixes()) {
        if (!starts_with(ref, p)) {
            continue;
        }
        const std::string spec = ref.substr(p.size());
        const size_t      at   = spec.find('@');
        const std::string repo = at == std::string::npos ? spec : spec.substr(0, at);
        std::string       q    = at == std::string::npos ? "" : spec.substr(at + 1);
        if (!quant.empty()) {
            q = quant;
        }
        // an MLX 4-bit build repacked for the A4T kernels, its metadata from a GGUF of the same model
        if (equal_fold(q, "MLX4")) {
            if (!mlx4_runtime(cfg)) {
                emit(error_obj("an MLX4 build runs on the A4T kernels, which this runtime lacks or no card here runs "
                               "(they want NVIDIA from Ampere on)"));
                return;
            }
            std::vector<HfFile>   files;
            std::set<std::string> others;
            std::string           rerr;
            emit(json{{"status", "looking up " + repo + " on Hugging Face"}});
            const std::string used = resolve_gguf_repo(repo, "", 0, files, others, rerr);
            if (used.empty()) {
                emit(error_obj(rerr.empty() ? "no GGUF of " + repo + " on the hub to take the metadata from" : rerr));
                return;
            }
            const std::string first = mlx4_pull(repo, used, files, cfg, emit);
            if (!first.empty()) {
                if (!as.empty()) {
                    RegistryManifest m;
                    std::string      err;
                    if (fetch_manifest(as, m, err)) {
                        remove_manifest_model(cfg, reg, m.manifest_path(cfg));
                    }
                }
                finish_hf(used, repo, first, as, mtp, cfg, reg, emit);
            }
            return;
        }
        // A published GSQ-RCO build of this model is listed by the picker under
        // this repo's name. --quant has to reach it the same way choosing the
        // row does, or it lands on a mirror that has no such build.
        std::string from = repo;
        if (!quant.empty() && rco_bpw_of_quant(q) <= 0) {
            for (const QuantInfo & g : gsq_rco_quants(repo)) {
                if (equal_fold(g.name, q) && !g.repo.empty()) {
                    from = g.repo;
                    emit(json{{"status", q + " comes from " + g.repo}});
                    break;
                }
            }
        }
        // a repo with no GGUF is answered by one of the same model that has one
        std::vector<HfFile>      files;
        std::set<std::string>    others;
        std::string              rerr;
        std::vector<std::string> lookalikes;
        emit(json{{"status", "looking up " + from + " on Hugging Face"}});
        const std::string used = resolve_gguf_repo(from, q, rco_bpw_of_quant(q), files, others, rerr, &lookalikes);
        if (used.empty()) {
            if (!rerr.empty()) {
                emit(error_obj(rerr));
                return;
            }
            const std::string has = other_formats_text(others);
            std::string       msg = repo + " holds no GGUF build" + (has.empty() ? "" : ", only " + has) +
                              ", and no GGUF of that exact model turned up on the hub.";
            // what the search did find is a different model, and is only named
            if (!lookalikes.empty()) {
                msg += " The nearest are GGUFs of different models (fine-tunes, merges, abliterations, or the model it "
                       "came from), so none was taken in its place:";
                for (const std::string & l : lookalikes) {
                    msg += "\n  hf:" + l;
                }
            }
            emit(error_obj(msg));
            return;
        }
        if (used != from) {
            emit(json{{"status", from + " holds no GGUF build, taking " + used}});
        }
        // A width asked for by name is a requirement, not a preference: taking
        // the nearest one instead has meant a tens-of-gigabytes download of a
        // build nobody asked for, and with --yes nothing stops to say so.
        if (!quant.empty() && rco_bpw_of_quant(q) <= 0) {
            if (!pick_gguf(files, q).empty() && !build_offered(files, q)) {
                std::string has;
                for (const QuantInfo & o : quants_of(files)) {
                    has += (has.empty() ? "" : ", ") + o.name;
                }
                emit(error_obj("no " + q + " in " + used + ". It has " + (has.empty() ? "no GGUF build" : has) +
                               ". Ask for one of those, or leave --quant off to choose from the list."));
                return;
            }
        }
        const std::string first = hf_pull(used, q, as, cfg, reg, emit);
        if (!first.empty()) {
            if (!as.empty()) {
                RegistryManifest m;
                std::string      err;
                if (fetch_manifest(as, m, err)) {
                    remove_manifest_model(cfg, reg, m.manifest_path(cfg));
                }
            }
            finish_hf(used, from, first, as, mtp, cfg, reg, emit);
        }
        return;
    }

    const auto from_ollama_it = body.find("from_ollama");
    const bool from_ollama =
        from_ollama_it != body.end() && from_ollama_it->is_boolean() && from_ollama_it->get<bool>();
    for (const auto & rep : hf_replacements()) {
        if (rep.first == ref && !from_ollama) {
            const std::string first =
                hf_pull(rep.second.first, first_non_empty(quant, rep.second.second), as, cfg, reg, emit);
            if (!first.empty()) {
                finish_hf(rep.second.first, "", first, as, mtp, cfg, reg, emit);
            }
            return;
        }
    }
    registry_pull(ref, cfg, reg, emit);
}

json api_resolve(const std::string & ref, const Config & cfg) {
    (void) cfg;
    for (const auto & p : hf_prefixes()) {
        if (starts_with(ref, p)) {
            const std::string spec = ref.substr(p.size());
            const size_t      at   = spec.find('@');
            return json{{"source", "hf"}, {"repo", at == std::string::npos ? spec : spec.substr(0, at)}};
        }
    }
    RegistryManifest m;
    std::string      err;
    if (!fetch_manifest(ref, m, err)) {
        return error_obj(err);
    }
    const RegistryBuild b = inspect_registry_build(m);
    if (b.unloadable.empty()) {
        return json{{"source", "registry"}, {"quant", b.quant}, {"size", b.size}, {"repo", b.hf_repo}};
    }
    if (b.hf_repo.empty()) {
        return error_obj("the registry build of " + m.name() + " " + b.unloadable +
                         ", which llama.cpp does not load, and no Hugging Face build was found to take instead");
    }
    return json{{"source", "hf"}, {"repo", b.hf_repo}, {"reason", b.unloadable}, {"quant", b.quant}};
}

json api_quants(const std::string & repo_arg) {
    std::string repo = repo_arg;
    while (!repo.empty() && (repo.front() == ' ' || repo.front() == '\t')) repo.erase(repo.begin());
    while (!repo.empty() && (repo.back() == ' ' || repo.back() == '\t')) repo.pop_back();
    for (const auto & p : hf_prefixes()) {
        if (starts_with(repo, p)) {
            repo = repo.substr(p.size());
        }
    }
    const size_t at = repo.find('@');
    if (at != std::string::npos) {
        repo = repo.substr(0, at);
    }

    std::string           err, from;
    std::vector<HfFile>   files;
    std::set<std::string> others;
    if (const std::string used = resolve_gguf_repo(repo, "", 0, files, others, err); !err.empty()) {
        return error_obj(err);
    } else if (!used.empty() && used != repo) {
        from = repo;
        repo = used;
    }
    std::vector<QuantInfo> quants = quants_of(files);

    // A published GSQ-RCO build of the same model, when the hub has one: the
    // real thing, offered ahead of anything assembled here. Looked for quietly.
    for (const QuantInfo & q : gsq_rco_quants(from.empty() ? repo : from)) {
        quants.push_back(q);
    }

    // Assembled here rather than downloaded, so it is offered whenever an
    // allocation exists for this architecture.
    std::string arch, rco_source;
    if (const std::vector<HfFile> src = pick_rco_source(files, rco::DEFAULT_BPW); !src.empty()) {
        rco_source = quant_tag(src.front().name);
        const HttpResult p = http_request(hf_download_url(repo, src.front().name), "GET", "bytes=0-4194303");
        std::istringstream in(p.body, std::ios::binary);
        const HeaderMeta   meta = read_header_meta(in);
        arch                    = meta.arch;
        int64_t src_bytes = 0;
        for (const HfFile & f : src) {
            src_bytes += f.size;
        }
        // Sized off the build it is made from, whose width is known.
        const double ref = bits_of_quant(quant_tag(src.front().name));
        // the ladder is fixed and holds DEFAULT_BPW, which is only the rung the
        // picker starts on
        for (const double b : {3.0, 2.75, 2.4}) {
            const int64_t size = ref > 0 ? static_cast<int64_t>(static_cast<double>(src_bytes) * b / ref) : 0;
            quants.push_back(QuantInfo{rco_quant_name(b), size, 1, src_bytes});
        }
    }

    std::vector<QuantInfo> heads;
    for (const auto & f : files) {
        const DraftKind * k = kind_of(f.name);
        if (k != nullptr && k->name == "mtp" && ends_with(lower(f.name), ".gguf")) {
            heads.push_back(QuantInfo{f.name, f.size, 1});
        }
    }
    std::stable_sort(heads.begin(), heads.end(),
                     [](const QuantInfo & a, const QuantInfo & b) { return a.size < b.size; });

    const auto to_json = [](const std::vector<QuantInfo> & v) {
        json arr = json::array();
        for (const auto & q : v) {
            arr.push_back(json{{"name", q.name}, {"size", q.size}, {"files", q.files}, {"fetch", q.fetch}, {"repo", q.repo}});
        }
        return arr;
    };
    std::stable_sort(quants.begin(), quants.end(),
                     [](const QuantInfo & a, const QuantInfo & b) { return a.size < b.size; });
    return json{{"repo", repo},
                {"from", from},
                {"arch", arch},
                {"quants", to_json(quants)},
                {"rco_source", rco_source},
                {"mtp", to_json(heads)},
                {"vision", pick_mmproj(files).has_value()}};
}

// -------------------------------------------------------------- httplib

void handle_pull(const httplib::Request & req, httplib::Response & res, Config & cfg, Registry & reg,
                 std::function<void()> done) {
    json body = json::parse(req.body, nullptr, false);
    if (body.is_discarded() || !body.is_object()) {
        body = json::object();
    }
    res.status = 200;
    res.set_chunked_content_provider("application/x-ndjson",
                                     [body, &cfg, &reg, done](size_t, httplib::DataSink & sink) {
        run_pull(body, cfg, reg, [&sink](const json & ev) {
            const std::string line = ev.dump() + "\n";
            sink.write(line.data(), line.size());
        });
        if (done) {
            done();
        }
        sink.done();
        return true;
    });
}

bool all_blackwell(const std::string & compute_caps) {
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
            // the architecture the runtime's FP4 kernels are compiled for: sm_120 up to, not including, Rubin
            const double cc = std::stod(line);
            if (cc < 12.0 || cc >= 13.0) {
                return false;
            }
        } catch (const std::exception &) {
            return false;
        }
        n++;
    }
    return n > 0;
}

// the llmash runtime's build number, from the RUNTIME.txt beside llama-server; 0 for any other runtime
static int runtime_build(const Config & cfg) {
    std::ifstream     in(fs::path(cfg.llama_bin).parent_path() / "RUNTIME.txt");
    const std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t      i = s.find("build ");
    return i == std::string::npos ? 0 : std::atoi(s.c_str() + i + 6);
}

void handle_quants(const httplib::Request & req, httplib::Response & res, Config & cfg, Registry & reg) {
    (void) reg;
    json out = api_quants(req.get_param_value("repo"));
    // the picker offers an MXFP4 build as the medium one on every card; a repo holding none borrows one of the same
    // model. NVFP4 is listed where a repo has it, never as the medium one
    if (!out.contains("error")) {
        const bool fp4 = gpus_all_blackwell() && runtime_build(cfg) >= 143;
        out["fp4"]     = fp4;
        const std::string want  = "mxfp4";
        const std::string other = "nvfp4";
        const auto        has   = [&out](const std::string & f) {
            for (const auto & q : out["quants"]) {
                if (contains(lower(q.value("name", "")), f)) {
                    return true;
                }
            }
            return false;
        };
        if (!has(want)) {
            const std::string      model = out.value("from", "").empty() ? out.value("repo", "") : out.value("from", "");
            std::vector<QuantInfo> found = fp4_builds(model, upper(want));
            for (const QuantInfo & q : found) {
                out["quants"].push_back(
                    json{{"name", q.name}, {"size", q.size}, {"files", q.files}, {"fetch", q.fetch}, {"repo", q.repo}});
            }
        }
        // on a runtime with the A4T kernels an MLX 4-bit build of the model comes first, the same weights as the
        // MLX build repacked here
        if (mlx4_runtime(cfg)) {
            const std::string model = out.value("from", "").empty() ? out.value("repo", "") : out.value("from", "");
            for (const QuantInfo & q : mlx4_builds(model)) {
                out["quants"].push_back(
                    json{{"name", q.name}, {"size", q.size}, {"files", q.files}, {"fetch", q.fetch}, {"repo", q.repo}});
            }
        }
        // a repo whose own builds are all FP4 keeps them: a pull with nothing to choose takes one of its own
        bool own_other = false;
        for (const auto & q : out["quants"]) {
            own_other = own_other || (q.value("repo", "").empty() && !contains(lower(q.value("name", "")), "fp4"));
        }
        if (has(want) && own_other) {
            json kept = json::array();
            for (const auto & q : out["quants"]) {
                if (!contains(lower(q.value("name", "")), other)) {
                    kept.push_back(q);
                }
            }
            out["quants"] = kept;
        }
    }
    res.status     = out.contains("error") ? 502 : 200;
    res.set_content(out.dump(), "application/json");
}

void handle_resolve(const httplib::Request & req, httplib::Response & res, Config & cfg, Registry & reg) {
    (void) reg;
    std::string ref = req.get_param_value("model");
    while (!ref.empty() && (ref.front() == ' ' || ref.front() == '\t')) ref.erase(ref.begin());
    while (!ref.empty() && (ref.back() == ' ' || ref.back() == '\t')) ref.pop_back();
    const json out = api_resolve(ref, cfg);
    res.status     = out.contains("error") ? 404 : 200;
    res.set_content(out.dump(), "application/json");
}

} // namespace llmash
