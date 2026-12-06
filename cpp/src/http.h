#pragma once

#include <string>
#include <vector>

namespace llmash {

struct HttpReply {
    int         status = 0;
    std::string body;
    std::string error;
    std::string location;   // a redirect's target, when follow is off
};

// follow false: a redirect is answered as it is (status and location), not taken
HttpReply http_get(const std::string & url, const std::vector<std::string> & headers, int timeout_s, bool follow = true);

} // namespace llmash
