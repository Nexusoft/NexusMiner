#ifndef NEXUSMINER_NETWORK_TLS_CLIENT_OPTIONS_HPP
#define NEXUSMINER_NETWORK_TLS_CLIENT_OPTIONS_HPP

#include "network/tls/tls_context.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace nexusminer::network::tls {

struct ClientOptions {
    std::shared_ptr<TlsContext> context;
    std::string primary_name;
    std::string failover_address;
    std::string server_name_override;
    std::uint16_t port{0};
    bool mining_noise{false};
};

} // namespace nexusminer::network::tls

#endif
