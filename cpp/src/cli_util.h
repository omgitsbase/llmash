#pragma once

// Small pieces shared by cmd_doctor.cpp and cmd_models.cpp: process launches
// with a timeout, the local server's HTTP API, local.json, and a couple of
// formatters.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace llmash {
namespace clidoc {

// ------------------------------------------------------------- formatting

// table.go's humanBytes: 1000-based, one decimal below 10 units.
std::string human_bytes(uint64_t b);

// table.go's humanTimeISO: an RFC3339(-nano) instant as "N units ago/from
// now", or zero_value for an empty or unparsable string.
std::string human_time_iso(const std::string & iso, const std::string & zero_value);

// -------------------------------------------------------- filesystem / PATH

bool        file_exists(const std::string & path);
bool        dir_exists(const std::string & path);

// win.go's which: exec.LookPath, PATHEXT included. "" when not found.
std::string which(const std::string & exe);

// GetDiskFreeSpaceExW's free bytes on the volume holding path, in GB (0 on
// any failure, matching doctor.go's freeDiskGB).
double free_disk_gb(const std::string & path);

double free_ram_gb();

// -------------------------------------------------------------- the server

// http.go's host: OLLAMA_HOST, defaulted to 127.0.0.1:11434 and normalized.
// LLMASH_PORT does not affect this, matching the Go original.
std::string server_host();

bool server_up();

// http.go's callJSON: only a transport failure or a non-JSON, non-empty body
// counts as an error.
bool call_json(const std::string & method, const std::string & path, const nlohmann::json * body,
               int timeout_s, nlohmann::json & out, std::string & err);

// -------------------------------------------------------------- local.json

// config.go's readLocal, as a generic object so a command that only changes
// one or two keys does not clobber the rest.
nlohmann::json read_local_json(const std::string & root);

// config.go's writeLocal: UTF-8, no BOM, indented, trailing newline.
bool write_local_json(const std::string & root, const nlohmann::json & j, std::string & err);

// ------------------------------------------------------- a timed subprocess

// doctor.go's run(): the command's combined output, trimmed, and whether it
// exited zero inside timeout_ms.
std::pair<std::string, bool> run_with_timeout(const std::string & exe, const std::vector<std::string> & args,
                                              int timeout_ms);

// ------------------------------------------------------- GitHub's releases

// LLMASH_REPO, else the repo the installer recorded (install.json beside the program), else the public one
std::string repo_slug();
// a GitHub token for a private channel (slug other than the public repo): LLMASH_GITHUB_TOKEN, GH_TOKEN, GITHUB_TOKEN, else
// `gh auth token`; empty for the public repo or when there is none
std::string github_token(const std::string & slug);
// a release asset's body by the address Release keeps: an API address (a private channel) with the login, then its
// redirect without it
struct AssetReply {
    int         status = 0;
    std::string body;
};
AssetReply release_asset_get(const std::string & url, const std::string & slug, int timeout_s);

struct Release {
    std::string tag;
    std::string name;
    bool        draft = false;
    std::vector<std::pair<std::string, std::string>> assets; // name, download url
};

// update.go's release.version(): the tag with a leading "v"/"." and any
// "-suffix" removed.
std::string release_version(const std::string & tag);

bool latest_release(const std::string & slug, Release & out, std::string & err);
// The release at a tag; `edge` is what CI builds from the latest push.
bool release_by_tag(const std::string & slug, const std::string & tag, Release & out, std::string & err);

// "0.4.19" from "0.4.19+331e038", and a numeric order over such numbers
std::string version_number(const std::string & v);
bool        version_less(const std::string & a, const std::string & b);

std::string prog_name();

} // namespace clidoc
} // namespace llmash
