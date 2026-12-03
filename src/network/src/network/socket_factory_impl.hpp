#ifndef NEXUSMINER_NETWORK_SOCKET_FACTORY_IMPL_HPP
#define NEXUSMINER_NETWORK_SOCKET_FACTORY_IMPL_HPP

#include <asio/io_service.hpp>
#include "network/socket_factory.hpp"
#include "network/tcp/socket_impl.hpp"
#include "network/tcp/protocol_description.hpp"

namespace nexusminer {
namespace network {

class Socket_factory_impl : public Socket_factory 
{
public:
    Socket_factory_impl(std::shared_ptr<::asio::io_context> io_context, tls::ClientOptions tls_options)
        : m_io_context{std::move(io_context)}, m_tls_options{std::move(tls_options)}
    {
    }

private:
    std::shared_ptr<asio::io_context> m_io_context;
    tls::ClientOptions m_tls_options;

    Socket::Sptr create_socket_impl(Endpoint local_endpoint) override
    {
        Socket::Sptr result{};
        if (local_endpoint.transport_protocol() == Transport_protocol::udp)
		{
			result = nullptr;
        }
        else if (local_endpoint.transport_protocol() == Transport_protocol::tcp)
		{
            result = std::make_shared<tcp::Socket_impl<tcp::Protocol_description>>(
                    m_io_context, std::move(local_endpoint), m_tls_options);
        }

        return result;
    }
};

} 
} 

#endif 