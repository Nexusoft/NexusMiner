#ifndef NEXUSMINER_NETWORK_CREATE_COMPONENT_HPP
#define NEXUSMINER_NETWORK_CREATE_COMPONENT_HPP

#include "network/component.hpp"
#include "network/tls/client_options.hpp"
#include "asio/io_service.hpp"

#include <memory>

namespace nexusminer {
namespace network {

// Component factory

Component::Uptr create_component(std::shared_ptr<::asio::io_context> io_context,
                                tls::ClientOptions tls_options = {});

}
} 

#endif 
