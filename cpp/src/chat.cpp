#include "chat.h"

#include "chat_stream.h"
#include "classify.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace llmash {

using json = nlohmann::json;
using namespace llmash::chatstream;

namespace {

// ------------------------------------------------------------------ knobs

const char * const kNudgeText = "The user is likely tired of waiting for an answer. ";

const char * const kSamplingKeys[] = {"temperature",      "temp",          "top_k",         "top_p",
                                      "min_p",            "typical_p",     "top_a",         "presence_penalty",
                                      "frequency_penalty", "repeat_penalty", "repeat_last_n", "tfs_z",
                                      "mirostat",         "mirostat_tau",  "mirostat_eta"};

double env_float(const char * name, double def) {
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

std::vector<std::string> csv(const std::string & s) {
    std::vector<std::string> out;
    size_t                   at = 0;
    while (at <= s.size()) {
        const size_t comma = s.find(',', at);
        std::string  x     = s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        while (!x.empty() && std::isspace(static_cast<unsigned char>(x.front()))) {
            x.erase(x.begin());
        }
        while (!x.empty() && std::isspace(static_cast<unsigned char>(x.back()))) {
            x.pop_back();
        }
        if (!x.empty()) {
            out.push_back(lower(x));
        }
        if (comma == std::string::npos) {
            break;
        }
        at = comma + 1;
    }
    return out;
}

// The four local.json tables chat.go reads that Config does not carry, read
// once from the same file config.cpp reads.
struct Knobs {
    std::vector<std::string> think_off;
    json                     sampling = json::object();
    int                      think_budget  = 32000;
    double                   nudge_after_s = 15;
    int                      lowlat_predict = 8;
    int                      v1_ctx         = 32768;
    bool                     verbose        = false;
};

const Knobs & knobs(const Config & cfg) {
    static std::once_flag once;
    static Knobs          k;
    std::call_once(once, [&] {
        k.think_off      = csv(env_str("LLMASH_THINK_OFF", "gemma4,gemma-4"));
        k.think_budget   = env_int("LLMASH_THINK_BUDGET", 32000);
        k.nudge_after_s  = env_float("LLMASH_NUDGE_S", 15);
        k.lowlat_predict = env_int("LLMASH_LOWLAT_PREDICT", 8);
        k.v1_ctx         = env_int("LLMASH_V1_CTX", 32768);
        k.verbose        = env_str("LLMASH_VERBOSE") == "1";

        std::ifstream in(cfg.root + "\\local.json", std::ios::binary);
        if (!in) {
            return;
        }
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
            static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF) {
            text.erase(0, 3);
        }
        const json local = json::parse(text, nullptr, false);
        if (local.is_discarded() || !local.is_object()) {
            return;
        }
        const json samp = jsub(local, "sampling");
        for (auto it = samp.begin(); it != samp.end(); ++it) {
            if (it.value().is_object()) {
                k.sampling[lower(it.key())] = it.value();
            }
        }
    });
    return k;
}

// matchKey(): the first table entry whose key is a substring of the name.
json sampling_override(const Knobs & k, const std::string & name) {
    const std::string low = lower(name);
    for (auto it = k.sampling.begin(); it != k.sampling.end(); ++it) {
        if (low.find(it.key()) != std::string::npos) {
            return it.value();
        }
    }
    return json::object();
}

// options.kv_type and options.kv_offload: how the client wants the cache.
LoadPrefs load_prefs(const json & opts) {
    LoadPrefs p;
    if (opts.is_object()) {
        if (opts.contains("kv_type") && opts["kv_type"].is_string()) {
            p.kv_type = opts["kv_type"].get<std::string>();
        }
        if (opts.contains("kv_offload") && opts["kv_offload"].is_boolean()) {
            p.kv_on_gpu = opts["kv_offload"].get<bool>();
        }
    }
    return p;
}

std::mutex g_log_mu;

void log_chat(const std::string & s) {
    std::lock_guard<std::mutex> lock(g_log_mu);
    std::fprintf(stderr, "[llmash] %s\n", s.c_str());
}

// ------------------------------------------------------------- responses

void write_json(httplib::Response & res, int code, const json & v) {
    res.status = code;
    res.set_content(v.dump() + "\n", "application/json");
}

json openai_error(const std::string & msg, const std::string & type, const std::string & code) {
    json e       = json::object();
    e["message"] = msg;
    e["type"]    = type;
    if (!code.empty()) {
        e["code"] = code;
    }
    json out    = json::object();
    out["error"] = e;
    return out;
}

// Manager::get() reports the two sentinel failures manager.go returns as
// errModelNotFound / errModelMissing by their text.
// what a Manager::get failure means to the caller, and the status it gets
std::string load_error_text(const std::string & name, const std::string & err, int & code, bool & not_found) {
    code      = 503;
    not_found = false;
    std::string msg = "Could not load '" + name + "'. " + err;
    if (err == "model not found") {
        code      = 404;
        msg       = "model '" + name + "' not found";
        not_found = true;
    } else if (err == "missing from disk") {
        code = 404;
        msg  = "'" + name + "' is missing from disk.";
    } else if (err.rfind(kNoProjector, 0) == 0) {
        code = 400;  // a 5xx is retried, and this turn fails the same way every time
        msg  = err.substr(kNoProjector.size()) + ".";
    }
    return msg;
}

void load_error(httplib::Response & res, const std::string & name, const std::string & err, bool openai) {
    int               code;
    bool              not_found;
    const std::string msg = load_error_text(name, err, code, not_found);
    if (openai) {
        write_json(res, code, openai_error(msg, code < 500 ? "invalid_request_error" : "server_error",
                                           not_found ? "model_not_found" : ""));
        return;
    }
    write_json(res, code, error_obj(msg));
}

bool read_body(const httplib::Request & req, json & out) {
    out = json::object();
    std::string b = req.body;
    while (!b.empty() && std::isspace(static_cast<unsigned char>(b.front()))) {
        b.erase(b.begin());
    }
    while (!b.empty() && std::isspace(static_cast<unsigned char>(b.back()))) {
        b.pop_back();
    }
    if (b.empty()) {
        return true;
    }
    json d = json::parse(b, nullptr, false);
    if (d.is_discarded() || !d.is_object()) {
        return false;
    }
    out = d;
    return true;
}

// ---------------------------------------------------------------- upstream

struct Upstream {
    bool        sent   = false; // the request itself completed or was stopped on purpose
    int         status = 0;
    std::string detail;         // the first 400 bytes of a non-200 body
    std::string error;          // transport failure
    bool        client_left = false; // the caller hung up, so the runtime's request was cut
};

httplib::Client backend_client(int port) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(10, 0);
    cli.set_write_timeout(120, 0);
    cli.set_read_timeout(3600, 0); // a long generation is not a dead socket
    return cli;
}

// Whether the client that asked has hung up (httplib's Request::is_connection_closed).
using ClientGone = std::function<bool()>;

// A client that times out and retries leaves its first request behind, and nothing on this side notices while that
// request waits in the runtime's queue or a whole answer is still being made: the runtime kept generating for
// nobody, and the retry waited behind it. The watch shuts the runtime's socket as soon as the client is gone, which
// makes the runtime cancel the task.
struct ClientWatch {
    ClientWatch(httplib::Client & cli, const ClientGone & gone) {
        if (!gone) {
            return;
        }
        t = std::thread([&cli, gone, this] {
            std::unique_lock<std::mutex> lk(mu);
            while (!done) {
                if (cv.wait_for(lk, std::chrono::milliseconds(250), [this] { return done; })) {
                    return;
                }
                lk.unlock();
                if (gone()) {
                    left = true;
                    cli.stop();
                    return;
                }
                lk.lock();
            }
        });
    }
    ~ClientWatch() {
        {
            std::lock_guard<std::mutex> lk(mu);
            done = true;
        }
        cv.notify_all();
        if (t.joinable()) {
            t.join();
        }
    }
    std::atomic<bool>       left{false};

private:
    std::mutex              mu;
    std::condition_variable cv;
    bool                    done = false;
    std::thread             t;
};

std::string transport_error(httplib::Error e) {
    return "httplib::Error: " + httplib::to_string(e);
}

// A reply that ran to its token limit is kept beside the model's log with the request that made it: a tool call
// the grammar never let end, or a drafter guessing nothing for ten minutes, shows in what the model wrote.
void save_runaway(Instance * inst, const json & payload, const std::string & reply, const char * kind = "runaway") {
    if (inst == nullptr || inst->logfile.size() < 5) {
        return;
    }
    std::string base = inst->logfile.substr(0, inst->logfile.size() - 4);
    const std::string path = base + "-" + kind + "-" + std::to_string(static_cast<long long>(now_seconds())) + ".json";
    json rec       = json::object();
    rec["model"]   = inst->model.name;
    rec["request"] = payload;
    rec["reply"]   = reply;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (out) {
        out << rec.dump(1);
        log_line(inst->model.name + (std::string(kind) == "dropped" ? ": the client dropped a reply; the request and what was written are in "
                                                                     : ": a reply ran to its token limit; the request and reply are in ") + path);
    }
}

bool hit_token_limit(const std::string & reply) {
    return reply.find("\"stop_reason\":\"max_tokens\"") != std::string::npos ||
           reply.find("\"finish_reason\":\"length\"") != std::string::npos;
}

// A child that exited mid-answer arrives here as a transport error. Name it,
// and save the request that killed it beside the model's log.
std::string upstream_failure(Instance * inst, const std::string & err, const json & payload) {
    if (inst == nullptr || inst->alive()) {
        return err;
    }
    std::string base = inst->logfile;
    if (base.size() > 4 && base.compare(base.size() - 4, 4, ".log") == 0) {
        base.erase(base.size() - 4);
    }
    std::string saved;
    if (!base.empty()) {
        const std::string path =
            base + "-crash-" + std::to_string(static_cast<long long>(now_seconds())) + ".json";
        json rec        = json::object();
        rec["model"]    = inst->model.name;
        rec["log_tail"] = inst->tail_log(8192);
        rec["request"]  = payload;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (out) {
            out << rec.dump(1);
            saved = path;
        }
    }
    std::string msg = "llama-server for " + inst->model.name + " exited while answering (" + err +
                      "); it is started again on the next request. Its log: " + inst->logfile;
    if (!saved.empty()) {
        msg += "; the request that hit it: " + saved;
    }
    return msg;
}

// POST json and hand every decoded SSE event to on_event, which returns false
// to stop reading. sseLines()'s job, plus the status check around it.
Upstream post_sse(int port, const std::string & path, const json & payload,
                  const std::function<bool(const json &)> & on_event, const ClientGone & gone) {
    Upstream    up;
    std::string buf;
    bool        ok_status = true;
    bool        stopped   = false;

    httplib::Request req;
    req.method = "POST";
    req.path   = path;
    req.body   = payload.dump();
    req.set_header("Content-Type", "application/json");
    req.response_handler = [&](const httplib::Response & r) {
        up.status = r.status;
        ok_status = r.status == 200;
        return true;
    };
    req.content_receiver = [&](const char * data, size_t n, size_t, size_t) {
        if (!ok_status) {
            if (up.detail.size() < 400) {
                up.detail.append(data, (std::min)(n, size_t{400} - up.detail.size()));
            }
            return true;
        }
        buf.append(data, n);
        size_t nl;
        while ((nl = buf.find('\n')) != std::string::npos) {
            const std::string line = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            const SseLine sl = parse_sse_line(line);
            if (sl.kind == SseKind::Done) {
                stopped = true;
                return false;
            }
            if (sl.kind != SseKind::Data) {
                continue;
            }
            const json ev = json::parse(sl.data, nullptr, false);
            if (ev.is_discarded() || !ev.is_object()) {
                continue;
            }
            if (!on_event(ev)) {
                stopped = true;
                return false;
            }
        }
        return true;
    };

    httplib::Client   cli = backend_client(port);
    httplib::Response resp;
    httplib::Error    err = httplib::Error::Success;
    bool              ok;
    bool              left;
    {
        ClientWatch watch(cli, gone);
        ok   = cli.send(req, resp, err);
        left = watch.left;
    }
    if (left) {
        up.sent        = true;
        up.client_left = true;
        log_line("request dropped: the client left while the runtime was answering");
        return up;
    }
    up.sent = ok || stopped;
    if (!up.sent) {
        up.error = transport_error(err);
    }
    return up;
}

// The same call without the SSE parsing, for the /v1 byte relay.
Upstream post_raw(int port, const std::string & path, const json & payload,
                  const std::function<bool(const char *, size_t)> & on_data, const ClientGone & gone) {
    Upstream up;
    bool     ok_status = true;
    bool     stopped   = false;

    httplib::Request req;
    req.method = "POST";
    req.path   = path;
    req.body   = payload.dump();
    req.set_header("Content-Type", "application/json");
    req.response_handler = [&](const httplib::Response & r) {
        up.status = r.status;
        ok_status = r.status == 200;
        return true;
    };
    req.content_receiver = [&](const char * data, size_t n, size_t, size_t) {
        if (!ok_status) {
            if (up.detail.size() < 400) {
                up.detail.append(data, (std::min)(n, size_t{400} - up.detail.size()));
            }
            return true;
        }
        if (!on_data(data, n)) {
            stopped = true;
            return false;
        }
        return true;
    };

    httplib::Client   cli = backend_client(port);
    httplib::Response resp;
    httplib::Error    err = httplib::Error::Success;
    bool              ok;
    bool              left;
    {
        ClientWatch watch(cli, gone);
        ok   = cli.send(req, resp, err);
        left = watch.left;
    }
    if (left) {
        up.sent        = true;
        up.client_left = true;
        log_line("request dropped: the client left while the runtime was answering");
        return up;
    }
    up.sent = ok || stopped;
    if (!up.sent) {
        up.error = transport_error(err);
    }
    return up;
}

// Whole-body POST, for the two non-streaming calls.
Upstream post_json(int port, const std::string & path, const json & payload, std::string & body_out,
                   const ClientGone & gone) {
    Upstream        up;
    httplib::Client cli = backend_client(port);
    httplib::Result r;
    bool            left;
    {
        ClientWatch watch(cli, gone);
        r    = cli.Post(path, payload.dump(), "application/json");
        left = watch.left;
    }
    if (left) {
        up.client_left = true;
        up.error       = "the client left while the runtime was answering";
        log_line("request dropped: " + up.error);
        return up;
    }
    if (!r) {
        up.error = transport_error(r.error());
        return up;
    }
    up.sent   = true;
    up.status = r->status;
    body_out  = r->body;
    return up;
}

// ------------------------------------------------------------- chat core

using Emit   = std::function<void(const json &)>;
using Events = std::function<void(const Emit &)>;

// chatBody() up to the point where it would start streaming.
bool prepare_chat(json body, httplib::Response & res, Config & cfg, Manager & mgr, Registry & reg, Events & events,
                  bool & stream, const ClientGone & gone) {
    (void) reg;
    const Knobs &     k    = knobs(cfg);
    const std::string name = jstr(body, "model");
    json              messages = jlist(body, "messages");

    stream = true;
    if (const auto s = body.find("stream"); s != body.end() && s->is_boolean()) {
        stream = s->get<bool>();
    }
    json opts = jsub(body, "options");
    if (const json samp = sampling_override(k, name); !samp.empty()) {
        json clean = json::object();
        for (auto it = opts.begin(); it != opts.end(); ++it) {
            bool is_sampling = false;
            for (const char * sk : kSamplingKeys) {
                if (it.key() == sk) {
                    is_sampling = true;
                    break;
                }
            }
            if (!is_sampling) {
                clean[it.key()] = it.value();
            }
        }
        for (auto it = samp.begin(); it != samp.end(); ++it) {
            clean[it.key()] = it.value();
        }
        opts            = clean;
        body["options"] = opts;
    }

    // Go's `think, hasThink := body["think"]`: a present-but-null think is
    // the same as an absent one everywhere below.
    const bool has_think     = body.contains("think") && !body["think"].is_null();
    bool       think_is_bool = has_think && body["think"].is_boolean();
    bool       think_bool    = think_is_bool && body["think"].get<bool>();

    if (messages.empty() && keep_alive_is_zero(body)) {
        const bool freed = mgr.unload(name);
        json       out   = json::object();
        out["model"]     = name;
        out["done"]      = true;
        out["done_reason"] = freed ? "unload" : "not_loaded";
        write_json(res, 200, out);
        return false;
    }

    std::string  err;
    const json   ka   = body.contains("keep_alive") ? body["keep_alive"] : json();
    Instance *   inst = mgr.get(name, static_cast<int>(jnum(opts, "num_ctx")),
                                parse_keep_alive(ka, cfg.keep_alive), turn_has_media(body), err, load_prefs(opts));
    if (inst == nullptr) {
        load_error(res, name, err, false);
        return false;
    }
    // No messages asks for the model to be loaded and nothing more.
    if (messages.empty()) {
        json out           = json::object();
        out["model"]       = name;
        out["created_at"]  = iso_time(now_seconds());
        out["message"]     = json{{"role", "assistant"}, {"content", ""}};
        out["done"]        = true;
        out["done_reason"] = "load";
        write_json(res, 200, out);
        return false;
    }

    std::string       hoff;
    const std::string custom = jstr(opts, "handoff");
    if (!custom.empty() && !(think_is_bool && !think_bool)) {
        hoff         = "<think>\n" + custom;
        json m       = json::object();
        m["role"]    = "assistant";
        m["content"] = hoff;
        messages.push_back(m);
    }

    json payload              = json::object();
    payload["model"]          = name;
    payload["messages"]       = to_openai_messages(messages);
    payload["stream"]         = true;
    json so                   = json::object();
    so["include_usage"]       = true;
    payload["stream_options"] = so;
    payload["timings_per_token"] = true;
    payload["return_progress"]   = true;
    const json mapped = map_options(opts);
    for (const auto & it : mapped.items()) {
        payload[it.key()] = it.value();
    }
    if (const json tools = jlist(body, "tools"); !tools.empty()) {
        payload["tools"] = tools;
    }
    if (!has_think && name_matches_any(name, k.think_off)) {
        think_bool    = false;
        think_is_bool = true;
    }
    if (think_is_bool && !think_bool) {
        json ctk                       = json::object();
        ctk["enable_thinking"]         = false;
        payload["chat_template_kwargs"] = ctk;
    } else if (think_is_bool && think_bool && hoff.empty()) {
        json ctk                       = json::object();
        ctk["enable_thinking"]         = true;
        payload["chat_template_kwargs"] = ctk;
    }

    const std::string spec = lower(opts.contains("spec") ? go_sprint(opts["spec"]) : "<nil>");
    const auto        npv  = opts.find("num_predict");
    const bool        low_latency =
        spec != "on" && npv != opts.end() && to_float(*npv) > 0 &&
        static_cast<int>(to_float(*npv)) <= k.lowlat_predict;
    if (spec == "off" || low_latency) {
        payload["speculative.n_max"] = 0;
        payload["speculative.n_min"] = 0;
    }

    const int    port          = inst->port;
    const double nudge_after_s = k.nudge_after_s;
    const int    think_budget  = k.think_budget;

    const bool   verbose       = k.verbose;
    events = [payload, name, hoff, port, inst, nudge_after_s, think_budget, verbose, gone](const Emit & emit) {
        ChatStream st;
        st.model         = name;
        st.hoff          = hoff;
        st.prefill       = hoff;
        st.nudge_after_s = nudge_after_s;
        st.think_budget  = think_budget;
        st.verbose       = verbose;
        st.nudge_text    = kNudgeText;
        st.log           = &log_chat;

        json pay       = payload;
        json base_msgs = pay["messages"];
        if (!hoff.empty() && !base_msgs.empty()) {
            base_msgs.erase(base_msgs.end() - 1);
        }
        const double started = now_seconds();

        for (;;) {
            bool restart = false;
            st.begin_attempt();
            if (!hoff.empty()) {
                json msgs = base_msgs;
                json m    = json::object();
                m["role"]    = "assistant";
                m["content"] = st.prefill;
                msgs.push_back(m);
                pay["messages"] = msgs;
            }
            const Upstream up = post_sse(port, "/v1/chat/completions", pay, [&](const json & ev) {
                st.now      = now_seconds();
                const Step s = st.on_event(ev);
                if (!s.out.empty()) {
                    inst->touch();
                }
                for (const json & o : s.out) {
                    emit(o);
                }
                if (s.restart) {
                    restart = true;
                    return false;
                }
                return !s.stop;
            }, gone);
            if (up.client_left) {
                return;
            }
            if (!up.sent) {
                emit(error_obj(upstream_failure(inst, up.error, pay)));
                return;
            }
            if (up.status != 200) {
                emit(error_obj("llama-server " + std::to_string(up.status) + ": " + up.detail));
                return;
            }
            if (restart) {
                continue;
            }
            break;
        }
        st.now = now_seconds();
        for (const json & o : st.finalize(started)) {
            emit(o);
        }
    };
    return true;
}

// deliver(): ndjson out, or one folded object.
void deliver(httplib::Response & res, bool stream, const Events & events, int err_code,
             const std::function<json(json)> & shape) {
    if (stream) {
        res.status = 200;
        res.set_chunked_content_provider("application/x-ndjson", [events, shape](size_t, httplib::DataSink & sink) {
            bool ok = true;
            events([&](const json & ev) {
                if (!ok) {
                    return;
                }
                const std::string line = ndjson_line(shape ? shape(ev) : ev);
                if (!sink.write(line.data(), line.size())) {
                    ok = false;
                }
            });
            sink.done();
            return true;
        });
        return;
    }
    std::vector<json> collected;
    events([&](const json & ev) { collected.push_back(ev); });
    const Folded f = fold_events(collected);
    if (f.is_error) {
        write_json(res, err_code, error_obj(f.error));
        return;
    }
    write_json(res, 200, shape ? shape(f.body) : f.body);
}

// ------------------------------------------------------------- v1 proxy

void v1_proxy(const std::string & path, const httplib::Request & req, httplib::Response & res, Config & cfg,
              Manager & mgr, Registry & reg) {
    json body;
    if (!read_body(req, body)) {
        write_json(res, 400, openai_error("invalid JSON", "invalid_request_error", ""));
        return;
    }
    if (path == "/v1/chat/completions" && classify_chat(body, res, cfg, mgr, reg, "openai")) {
        return;
    }
    if (path.rfind("/v1/messages", 0) == 0) {
        anthropic_fold_system_messages(body);
        anthropic_tool_results_first(body);
        anthropic_default_thinking(body);
    }
    const Knobs &     k    = knobs(cfg);
    const std::string name = jstr(body, "model");
    if (!body.contains("chat_template_kwargs") && name_matches_any(name, k.think_off)) {
        json ctk                        = json::object();
        ctk["enable_thinking"]          = false;
        body["chat_template_kwargs"]    = ctk;
    }

    std::string err;
    const json  ka   = body.contains("keep_alive") ? body["keep_alive"] : json();
    const std::optional<Model> m     = reg.find(name);
    const int                  ctx   = m ? mgr.v1_ctx(*m) : k.v1_ctx;
    const double               keep  = parse_keep_alive(ka, cfg.keep_alive);
    const bool                 media = turn_has_media(body);
    const LoadPrefs            prefs = m ? mgr.v1_prefs(*m) : LoadPrefs{};
    const bool anthropic = path.rfind("/v1/messages", 0) == 0;

    const bool stream = body.contains("stream") && body["stream"].is_boolean() && body["stream"].get<bool>();
    // the content provider runs after this function returns, so it takes a copy of the connection check
    const ClientGone gone = req.is_connection_closed;
    if (stream) {
        // The stream opens at once and carries a ping every few seconds while the model loads and reads the prompt.
        // A client that hears nothing for a minute gives up on streaming: Claude Code then retried without it, and
        // in that mode dropped any reply that took over a few minutes.
        res.status = 200;
        res.set_chunked_content_provider("text/event-stream", [body, path, name, ctx, keep, media, prefs, anthropic,
                                                               gone, &mgr](size_t, httplib::DataSink & sink) {
            const std::string ping = anthropic ? "event: ping\ndata: {\"type\": \"ping\"}\n\n" : ": keepalive\n\n";
            const auto        fail = [&](const std::string & msg) {
                std::string frame;
                if (anthropic) {
                    json e = json::object();
                    e["type"]  = "error";
                    e["error"] = json{{"type", "api_error"}, {"message", msg}};
                    frame = "event: error\ndata: " + e.dump() + "\n\n";
                } else {
                    frame = sse_frame(openai_error(msg, "server_error", ""));
                }
                sink.write(frame.data(), frame.size());
            };

            // one thread talks to the runtime and queues what it sends; this one feeds the client and pings it
            std::mutex              mu;
            std::condition_variable cv;
            std::deque<std::string> queue;
            bool                    done        = false;
            bool                    client_gone = false;
            std::string             err;
            Instance *              inst = nullptr;
            Upstream                up;
            std::string             reply;  // the last 2 MB of the stream, for the record of a reply that ran away
            std::thread worker([&] {
                inst = mgr.get(name, ctx, keep, media, err, prefs);
                bool skip;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    skip = client_gone;
                }
                if (inst != nullptr && !skip) {
                    // llama-server answers with the GGUF path as the model id; the caller asked by name
                    const std::string real = json(inst->model.path).dump();
                    const std::string want = json(name).dump();
                    up = post_raw(inst->port, path, body, [&](const char * data, size_t n) {
                        inst->touch();
                        std::string chunk = rewrite_model(std::string(data, n), real, want);
                        reply.append(chunk);
                        if (reply.size() > (size_t{4} << 20)) {
                            reply.erase(0, reply.size() - (size_t{2} << 20));
                        }
                        std::lock_guard<std::mutex> lk(mu);
                        if (client_gone) {
                            return false;
                        }
                        queue.push_back(std::move(chunk));
                        cv.notify_all();
                        return true;
                    }, gone);
                }
                std::lock_guard<std::mutex> lk(mu);
                done = true;
                cv.notify_all();
            });
            for (;;) {
                std::unique_lock<std::mutex> lk(mu);
                if (!cv.wait_for(lk, std::chrono::seconds(5), [&] { return done || !queue.empty(); })) {
                    lk.unlock();
                    if (!sink.write(ping.data(), ping.size())) {
                        std::lock_guard<std::mutex> g(mu);
                        client_gone = true;
                    }
                    continue;
                }
                if (queue.empty()) {
                    break;  // done
                }
                std::string chunk = std::move(queue.front());
                queue.pop_front();
                lk.unlock();
                if (!sink.write(chunk.data(), chunk.size())) {
                    std::lock_guard<std::mutex> g(mu);
                    client_gone = true;
                }
            }
            worker.join();

            if (inst == nullptr) {
                int  code;
                bool not_found;
                fail(load_error_text(name, err, code, not_found));
                sink.done();
                return true;
            }
            if (up.client_left || client_gone) {
                // a reply the client gave up on is kept too: what it was writing is the question
                if (reply.size() > (size_t{64} << 10)) {
                    save_runaway(inst, body, reply, "dropped");
                }
                return false;
            }
            if (up.sent && up.status == 200 && hit_token_limit(reply)) {
                save_runaway(inst, body, reply);
            }
            if (!up.sent) {
                fail(upstream_failure(inst, up.error, body));
            } else if (up.status != 200) {
                fail("llama-server " + std::to_string(up.status) + ": " + up.detail);
            }
            sink.done();
            return true;
        });
        return;
    }

    Instance * inst = mgr.get(name, ctx, keep, media, err, prefs);
    if (inst == nullptr) {
        load_error(res, name, err, true);
        return;
    }
    const int port = inst->port;

    std::string    raw;
    const Upstream up = post_json(port, path, body, raw, gone);
    if (up.client_left) {
        // nothing of the reply reached this side, so the request alone is kept, for a replay
        save_runaway(inst, body, "", "dropped");
    }
    if (!up.sent) {
        write_json(res, 502, openai_error(up.error, "server_error", ""));
        return;
    }
    if (up.status == 200 && hit_token_limit(raw)) {
        save_runaway(inst, body, raw);
    }
    json d = json::parse(raw, nullptr, false);
    if (!d.is_discarded() && d.is_object()) {
        d["model"] = name;
        write_json(res, up.status, d);
        return;
    }
    res.status = up.status;
    res.set_content(raw, "application/json");
}

} // namespace

// ------------------------------------------------------------- handlers

void handle_chat(const httplib::Request & req, httplib::Response & res, Config & cfg, Manager & mgr, Registry & reg) {
    json body;
    if (!read_body(req, body)) {
        write_json(res, 400, error_obj("invalid JSON"));
        return;
    }
    if (!jlist(body, "messages").empty() && classify_chat(body, res, cfg, mgr, reg, "chat")) {
        return;
    }
    Events events;
    bool   stream = true;
    if (!prepare_chat(std::move(body), res, cfg, mgr, reg, events, stream, req.is_connection_closed)) {
        return;
    }
    deliver(res, stream, events, 500, nullptr);
}

void handle_generate(const httplib::Request & req, httplib::Response & res, Config & cfg, Manager & mgr,
                     Registry & reg) {
    json body;
    if (!read_body(req, body)) {
        write_json(res, 400, error_obj("invalid JSON"));
        return;
    }
    const std::string name = jstr(body, "model");
    if (keep_alive_is_zero(body) && jstr(body, "prompt").empty()) {
        const bool freed   = mgr.unload(name);
        json       out     = json::object();
        out["model"]       = name;
        out["response"]    = "";
        out["done"]        = true;
        out["done_reason"] = freed ? "unload" : "not_loaded";
        write_json(res, 200, out);
        return;
    }
    // An empty prompt asks for the model to be loaded and nothing more.
    if (jstr(body, "prompt").empty() && jlist(body, "images").empty()) {
        std::string err;
        const json  ka  = body.contains("keep_alive") ? body["keep_alive"] : json();
        const int   ctx = body.contains("options") && body["options"].is_object()
                              ? static_cast<int>(jnum(body["options"], "num_ctx"))
                              : 0;
        if (mgr.get(name, ctx, parse_keep_alive(ka, cfg.keep_alive), false, err,
                    load_prefs(body.contains("options") ? body["options"] : json::object())) == nullptr) {
            load_error(res, name, err, false);
            return;
        }
        json out           = json::object();
        out["model"]       = name;
        out["created_at"]  = iso_time(now_seconds());
        out["response"]    = "";
        out["done"]        = true;
        out["done_reason"] = "load";
        write_json(res, 200, out);
        return;
    }

    if (classify_chat(body, res, cfg, mgr, reg, "generate")) {
        return;
    }
    json msgs = json::array();
    if (const std::string sys = jstr(body, "system"); !sys.empty()) {
        json m       = json::object();
        m["role"]    = "system";
        m["content"] = sys;
        msgs.push_back(m);
    }
    json user       = json::object();
    user["role"]    = "user";
    user["content"] = jstr(body, "prompt");
    if (const json imgs = jlist(body, "images"); !imgs.empty()) {
        user["images"] = imgs;
    }
    msgs.push_back(user);

    json sub = body;
    sub["messages"] = msgs;
    sub.erase("prompt");

    Events events;
    bool   stream = true;
    if (!prepare_chat(std::move(sub), res, cfg, mgr, reg, events, stream, req.is_connection_closed)) {
        return;
    }
    deliver(res, stream, events, 500, [](json ev) { return chat_event_to_generate(std::move(ev)); });
}

void handle_embed(const httplib::Request & req, httplib::Response & res, Config & cfg, Manager & mgr, Registry & reg) {
    (void) reg;
    json body;
    read_body(req, body);
    const std::string name = jstr(body, "model");

    json inputs = json::array();
    if (const auto in = body.find("input"); in != body.end() && in->is_string()) {
        inputs.push_back(*in);
    } else if (in != body.end() && in->is_array()) {
        inputs = *in;
    } else {
        inputs.push_back(jstr(body, "prompt"));
    }

    std::string err;
    const json  ka   = body.contains("keep_alive") ? body["keep_alive"] : json();
    Instance *  inst = mgr.get(name, 0, parse_keep_alive(ka, cfg.keep_alive), turn_has_media(body), err);
    if (inst == nullptr) {
        load_error(res, name, err, false);
        return;
    }

    json payload     = json::object();
    payload["model"] = name;
    payload["input"] = inputs;

    std::string    raw;
    const Upstream up = post_json(inst->port, "/v1/embeddings", payload, raw, req.is_connection_closed);
    if (!up.sent) {
        write_json(res, 502, error_obj(up.error));
        return;
    }
    if (up.status != 200) {
        std::string s = raw;
        if (s.size() > 300) {
            s = s.substr(0, 300);
        }
        write_json(res, up.status, error_obj("embeddings failed (" + std::to_string(up.status) + "): " + s));
        return;
    }
    const json d    = json::parse(raw, nullptr, false);
    json       vecs = json::array();
    if (!d.is_discarded()) {
        for (const auto & row : jlist(d, "data")) {
            if (row.is_object() && row.contains("embedding")) {
                vecs.push_back(row["embedding"]);
            }
        }
    }
    json out         = json::object();
    out["model"]     = name;
    out["embeddings"] = vecs;
    out["embedding"] = vecs.empty() ? json::array() : vecs[0];
    write_json(res, 200, out);
}

void handle_v1_chat_completions(const httplib::Request & req, httplib::Response & res, Config & cfg, Manager & mgr,
                                Registry & reg) {
    v1_proxy("/v1/chat/completions", req, res, cfg, mgr, reg);
}

void handle_v1_completions(const httplib::Request & req, httplib::Response & res, Config & cfg, Manager & mgr,
                           Registry & reg) {
    v1_proxy("/v1/completions", req, res, cfg, mgr, reg);
}

void handle_v1_messages(const std::string & path, const httplib::Request & req, httplib::Response & res, Config & cfg,
                        Manager & mgr, Registry & reg) {
    v1_proxy(path, req, res, cfg, mgr, reg);
}

} // namespace llmash
