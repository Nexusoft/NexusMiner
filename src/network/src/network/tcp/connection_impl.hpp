#ifndef NEXUSMINER_NETWORK_TCP_CONNECTION_IMPL_HPP
#define NEXUSMINER_NETWORK_TCP_CONNECTION_IMPL_HPP

#include "asio/io_service.hpp"
#include "asio/write.hpp"
#include "network/connection.hpp"
#include "network/tls/client_options.hpp"
#include "network/tcp/protocol_description.hpp"
#include "LLP/llp_logging.hpp"
#include "protocol_lane.hpp"
#include <spdlog/spdlog.h>
#include <queue>
#include <memory>
#include <string_view>
#include <asio/ssl.hpp>
#include <asio/steady_timer.hpp>
#include <openssl/x509v3.h>
#ifdef NEXUSMINER_ENABLE_NOISE
#include <algorithm>
#include "asio/read.hpp"
#include "network/noise/mining_noise_client.hpp"
#endif

namespace nexusminer {
namespace network {
namespace tcp {

template<typename ProtocolDescriptionType>
class Connection_impl
    : public Connection
    , public std::enable_shared_from_this<Connection_impl<ProtocolDescriptionType>>
{
    // protocol specific types
    using Protocol_description = ProtocolDescriptionType;
    using Protocol_socket = typename Protocol_description::Socket;
    using Protocol_endpoint = typename Protocol_description::Endpoint;

public:
    Connection_impl(std::shared_ptr<::asio::io_context> io_context,
                    Endpoint remote_endpoint, Endpoint local_endpoint, Connection::Handler handler,
                    const tls::ClientOptions& tls_options = {}, std::string_view noise_peer_name = {});
    Connection_impl(std::shared_ptr<::asio::io_context> io_context,
                    std::shared_ptr<Protocol_socket> asio_socket, Endpoint remote_endpoint);
    ~Connection_impl() override;

    // no copies
    Connection_impl(const Connection_impl&) = delete;
    Connection_impl& operator=(const Connection_impl&) = delete;
    // no moves
    Connection_impl(Connection_impl&&) = delete;
    Connection_impl& operator=(Connection_impl&&) = delete;

    // Connection interface
    Endpoint const& remote_endpoint() const override { return m_remote_endpoint; }
    Endpoint const& local_endpoint() const override { return m_local_endpoint; }
    bool transmit(Shared_payload tx_buffer) override;
    void close() override;
    ProtocolLane get_protocol_lane() const override { return m_protocol_lane; }

    // interface towards socket
    Result::Code connect();
    void handle_accept(Connection::Handler connection_handler);

private:
    enum class EmptyReadAction { Closed, Rearm, Abort, DataAppeared };

    std::weak_ptr<Connection_impl<ProtocolDescriptionType>> get_weak_self();
    Result::Code initialise_socket();
    void transmit_trigger();
    void receive();
    void receive_tls();
    void start_tls_handshake();
#ifdef NEXUSMINER_ENABLE_NOISE
    void start_noise_handshake();
    void receive_noise();
    void read_noise_record(std::shared_ptr<noise::EncryptedPacketSizes::Prefix> prefix,
                           std::size_t prefix_bytes);
    void fail_noise(std::string detail, Result::Code code);
    std::unique_ptr<noise::MiningNoiseClient> m_noise;
    std::unique_ptr<asio::steady_timer> m_noise_record_timer;
    std::size_t m_noise_record_generation{0};
#endif
    EmptyReadAction classify_empty_read();
    void change(Result::Code code);
    void close_internal(Result::Code code);

    // Maximum TX queue depth. During burst blocks rapid transmit() calls can
    // outpace async_write completions; when full, drop the newest payload.
    static constexpr std::size_t MAX_TX_QUEUE_SIZE = 64;

    std::shared_ptr<::asio::io_context> m_io_context;
    std::shared_ptr<Protocol_socket> m_asio_socket;
    tls::ClientOptions m_tls_options;
    std::string m_noise_peer_name;
    std::shared_ptr<asio::ssl::stream<Protocol_socket&>> m_tls_stream;
    std::unique_ptr<asio::steady_timer> m_handshake_timer;
    bool m_secure_authenticated{false};
    Endpoint m_remote_endpoint;
    Endpoint m_local_endpoint;
    std::queue<Shared_payload> m_tx_queue;
    Connection::Handler m_connection_handler;
    std::shared_ptr<spdlog::logger> m_logger;
    ProtocolLane m_protocol_lane;
};


template<typename ProtocolDescriptionType>
inline Connection_impl<ProtocolDescriptionType>::Connection_impl(
    std::shared_ptr<::asio::io_context> io_context, Endpoint remote_endpoint,
    Endpoint local_endpoint, Connection::Handler handler, const tls::ClientOptions& tls_options,
    std::string_view noise_peer_name)
    : m_io_context{std::move(io_context)}
    , m_asio_socket{std::make_shared<Protocol_socket>(*m_io_context)}
    , m_tls_options{tls_options}
    , m_noise_peer_name{noise_peer_name}
    , m_remote_endpoint{std::move(remote_endpoint)}
    , m_local_endpoint{std::move(local_endpoint)}
    , m_tx_queue{}
    , m_connection_handler{std::move(handler)}
    , m_logger{spdlog::get("logger")}
    , m_protocol_lane{determine_lane_from_port(m_remote_endpoint.port())}
{
}

template<typename ProtocolDescriptionType>
inline Connection_impl<ProtocolDescriptionType>::Connection_impl(
    std::shared_ptr<::asio::io_context> io_context,
    std::shared_ptr<Protocol_socket> asio_socket, Endpoint remote_endpoint)
    : m_io_context{std::move(io_context)}
    , m_asio_socket{std::move(asio_socket)}
    , m_remote_endpoint{std::move(remote_endpoint)}
    , m_local_endpoint{}     // will be set later, this constructor is called in accept/listen case
    , m_tx_queue{}
	, m_connection_handler{} // will be set later, this constructor is called in accept/listen case
    , m_logger{spdlog::get("logger")}
    , m_protocol_lane{determine_lane_from_port(m_remote_endpoint.port())}
{
}

template<typename ProtocolDescriptionType>
inline Connection_impl<ProtocolDescriptionType>::~Connection_impl()
{
    ::asio::error_code error;
    if(m_asio_socket)
        m_asio_socket->close(error);
}

template<typename ProtocolDescriptionType>
inline std::weak_ptr<Connection_impl<ProtocolDescriptionType>>
Connection_impl<ProtocolDescriptionType>::get_weak_self()
{
    return this->shared_from_this();
}

template<typename ProtocolDescriptionType>
inline Result::Code
Connection_impl<ProtocolDescriptionType>::initialise_socket()
{
    asio::error_code error;
    this->m_asio_socket->open(get_endpoint_base<Protocol_endpoint>(m_local_endpoint).protocol(), error);
    if (error) 
	{
        return Result::error;
    }

    // Disable Nagle's algorithm — mining is latency-sensitive and LLP
    // packets are small.  Nagle can add up to 40ms per small packet.
    this->m_asio_socket->set_option(::asio::ip::tcp::no_delay(true), error);
    if (error && m_logger)
    {
        m_logger->warn("[LLP] Failed to set TCP_NODELAY: {}", error.message());
    }

    this->m_asio_socket->bind(get_endpoint_base<Protocol_endpoint>(m_local_endpoint), error);
    if (error)
	{
        m_asio_socket->close(error);
        return Result::error;
    }

    Protocol_description::update_port(m_asio_socket->local_endpoint(), m_local_endpoint);

    return Result::ok;
}


template<typename ProtocolDescriptionType>
inline Result::Code Connection_impl<ProtocolDescriptionType>::connect()
{
    if (initialise_socket() != Result::ok)
	{
        return Result::error;
    }
    if (m_tls_options.mining_noise && m_tls_options.context)
        return Result::error;
#ifndef NEXUSMINER_ENABLE_NOISE
    if (m_tls_options.mining_noise)
        return Result::error;
#endif

    std::weak_ptr<Connection_impl<ProtocolDescriptionType>> weak_self = this->shared_from_this();
    auto endpoint = get_endpoint_base<Protocol_endpoint>(m_remote_endpoint);
    if(m_tls_options.context && m_tls_options.port != 0)
        endpoint.port(m_tls_options.port);
    this->m_asio_socket->async_connect(endpoint,
                                       [weak_self](::asio::error_code const& error)
	{
		auto self = weak_self.lock();
		if (self && self->m_connection_handler)
		{
            if (!error) 
            {
                if(self->m_tls_options.context)
                    self->start_tls_handshake();
#ifdef NEXUSMINER_ENABLE_NOISE
                else if(self->m_tls_options.mining_noise)
                    self->start_noise_handshake();
#endif
                else
                    self->change(Result::Code::connection_ok);
            }
            else 
            {
                self->change(Result::Code::connection_declined);
            }
		}
	});

    return Result::ok;
}

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::start_tls_handshake()
{
    m_tls_stream = std::make_shared<asio::ssl::stream<Protocol_socket&>>(
        *m_asio_socket, m_tls_options.context->get_context());
    std::string address;
    m_remote_endpoint.address(address);
    asio::error_code failover_error;
    const auto failover_address = asio::ip::make_address(m_tls_options.failover_address, failover_error);
    const bool is_failover = !failover_error &&
        failover_address == get_endpoint_base<Protocol_endpoint>(m_remote_endpoint).address();
    const std::string name = !m_tls_options.server_name_override.empty()
        ? m_tls_options.server_name_override
        : (is_failover ? address : m_tls_options.primary_name);

    asio::error_code parse_error;
    asio::ip::make_address(name, parse_error);
    SSL* ssl = m_tls_stream->native_handle();
    X509_VERIFY_PARAM* param = SSL_get0_param(ssl);
    X509_VERIFY_PARAM_set_hostflags(param, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
    const bool is_ip = !parse_error;
    const bool valid_name = !name.empty() &&
        (is_ip ? X509_VERIFY_PARAM_set1_ip_asc(param, name.c_str()) == 1
               : X509_VERIFY_PARAM_set1_host(param, name.c_str(), name.size()) == 1 &&
                 SSL_set_tlsext_host_name(ssl, name.c_str()) == 1);
    if(!valid_name)
    {
        if(m_logger) m_logger->error("[TLS] Failed to configure server identity verification");
        change(Result::Code::connection_error);
        return;
    }

    m_handshake_timer = std::make_unique<asio::steady_timer>(*m_io_context);
    m_handshake_timer->expires_after(std::chrono::seconds(10));
    m_handshake_timer->async_wait([weak_self = get_weak_self()](const asio::error_code& error) {
        if(!error)
            if(auto self = weak_self.lock())
            {
                if(self->m_logger) self->m_logger->error("[TLS] Handshake timed out");
                self->change(Result::Code::connection_error);
            }
    });
    // Keep the stream and its referenced socket alive until each operation completes.
    m_tls_stream->async_handshake(asio::ssl::stream_base::client,
        [weak_self = get_weak_self(), stream = m_tls_stream, socket = m_asio_socket](const asio::error_code& error) {
            auto self = weak_self.lock();
            if(!self || !self->m_connection_handler) return;
            self->m_handshake_timer->cancel();
            if(error)
            {
                if(self->m_logger) self->m_logger->error("[TLS] Handshake or certificate verification failed: {}", error.message());
                self->change(Result::Code::connection_error);
                return;
            }
            self->m_secure_authenticated = true;
            self->change(Result::Code::connection_ok);
        });
}

#ifdef NEXUSMINER_ENABLE_NOISE
template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::fail_noise(std::string detail, Result::Code code)
{
    if (m_logger)
        m_logger->error("[Noise] {}", detail);
    close_internal(code);
}

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::start_noise_handshake()
{
    using Client = noise::MiningNoiseClient;
    m_noise = std::make_unique<Client>(m_protocol_lane == ProtocolLane::LEGACY ?
                                      Client::Lane::legacy : Client::Lane::stateless);
    auto hello = std::make_shared<Client::ClientHello>();
    if (const auto status = m_noise->start(*hello); status < 0)
    {
        fail_noise("Could not start handshake: " + std::to_string(status), Result::connection_error);
        return;
    }

    m_handshake_timer = std::make_unique<asio::steady_timer>(*m_io_context);
    m_handshake_timer->expires_after(std::chrono::seconds(5));
    m_handshake_timer->async_wait([weak = get_weak_self()](const asio::error_code& error) {
        if (!error)
            if (auto self = weak.lock(); self && self->m_connection_handler && !self->m_secure_authenticated)
                self->fail_noise("Handshake timed out", Result::connection_error);
    });

    asio::async_write(*m_asio_socket, asio::buffer(*hello),
        [weak = get_weak_self(), hello, socket = m_asio_socket](const asio::error_code& error, std::size_t) {
            const auto self = weak.lock();
            if (!self || !self->m_connection_handler)
                return;
            if (error)
            {
                self->fail_noise("Could not send client hello: " + error.message(), Result::connection_error);
                return;
            }
            auto reply = std::make_shared<Client::ServerHello>();
            asio::async_read(*socket, asio::buffer(*reply),
                [weak, reply, socket](const asio::error_code& read_error, std::size_t) {
                    const auto client = weak.lock();
                    if (!client || !client->m_connection_handler)
                        return;
                    if (read_error)
                    {
                        client->fail_noise("Could not read server hello: " + read_error.message(),
                                           Result::connection_error);
                        return;
                    }
                    Client::ServerKey key;
                    if (const auto status = client->m_noise->finish(*reply, key); status < 0)
                    {
                        client->fail_noise("Invalid server hello: " + std::to_string(status),
                                           Result::connection_error);
                        return;
                    }

                    const auto endpoint = get_endpoint_base<Protocol_endpoint>(client->m_remote_endpoint);
                    try
                    {
                        const auto pin = Client::endpoint_pin_file(
                            endpoint.address(), endpoint.port(), client->m_noise_peer_name);
                        const auto result = client->m_noise->verify_or_pin(pin);
                        if (result < 0)
                        {
                            client->fail_noise(result == NEXUS_NOISE_IDENTITY ? "Server key changed; refusing connection"
                                : "Could not verify or store server pin: " + std::to_string(result),
                                Result::connection_error);
                            return;
                        }
                        if (result == 1 && client->m_logger)
                            client->m_logger->warn("[Noise] First-use server key (not verified out of band): {}",
                                                   Client::key_hex(key));
                    }
                    catch (const std::exception& exception)
                    {
                        client->fail_noise(exception.what(), Result::connection_error);
                        return;
                    }
                    client->m_handshake_timer->cancel();
                    client->m_noise_record_timer = std::make_unique<asio::steady_timer>(*client->m_io_context);
                    client->m_secure_authenticated = true;
                    if (client->m_logger)
                        client->m_logger->info("[Noise] Mining transport established");
                    client->change(Result::connection_ok);
                });
        });
}

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::receive_noise()
{
    auto prefix = std::make_shared<noise::EncryptedPacketSizes::Prefix>();
    // Idle connections have no record deadline; start it only once a byte arrives.
    m_asio_socket->async_read_some(asio::buffer(*prefix),
        [weak = get_weak_self(), prefix, socket = m_asio_socket](const asio::error_code& error, std::size_t count) {
            auto self = weak.lock();
            if (!self || !self->m_connection_handler)
                return;
            if (error)
            {
                self->fail_noise("Could not read record length: " + error.message(), Result::connection_aborted);
                return;
            }
            self->read_noise_record(prefix, count);
        });
}

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::read_noise_record(
    std::shared_ptr<noise::EncryptedPacketSizes::Prefix> prefix, std::size_t prefix_bytes)
{
    const auto generation = ++m_noise_record_generation;
    m_noise_record_timer->expires_after(std::chrono::seconds(5));
    m_noise_record_timer->async_wait([weak = get_weak_self(), generation](const asio::error_code& error) {
        if (!error)
            if (auto self = weak.lock(); self && self->m_connection_handler &&
                self->m_noise_record_generation == generation)
                self->fail_noise("Encrypted record timed out", Result::connection_aborted);
    });

    const auto read_body =
        [weak = get_weak_self(), prefix, socket = m_asio_socket](const asio::error_code& error, std::size_t) {
            auto self = weak.lock();
            if (!self || !self->m_connection_handler)
                return;
            if (error)
            {
                self->fail_noise("Could not read record length: " + error.message(), Result::connection_aborted);
                return;
            }
            const auto size = noise::EncryptedPacketSizes::from_prefix(*prefix);
            if (size < 0)
            {
                self->fail_noise("Invalid encrypted record length", Result::connection_aborted);
                return;
            }
            auto record = std::make_shared<Payload>(static_cast<std::size_t>(size));
            std::copy(prefix->begin(), prefix->end(), record->begin());
            asio::async_read(*socket, asio::buffer(record->data() + prefix->size(), record->size() - prefix->size()),
                [weak, record, socket](const asio::error_code& read_error, std::size_t) {
                    auto client = weak.lock();
                    if (!client || !client->m_connection_handler)
                        return;
                    ++client->m_noise_record_generation;
                    client->m_noise_record_timer->cancel();
                    if (read_error)
                    {
                        client->fail_noise("Could not read encrypted record: " + read_error.message(),
                                           Result::connection_aborted);
                        return;
                    }
                    auto plain = std::make_shared<Payload>();
                    if (client->m_noise->open(*record, *plain) < 0)
                    {
                        client->fail_noise("Encrypted record authentication failed", Result::connection_aborted);
                        return;
                    }
                    try
                    {
                        client->m_connection_handler(Result::receive_ok, std::move(plain));
                    }
                    catch (const std::exception& exception)
                    {
                        client->fail_noise(exception.what(), Result::connection_closed);
                        return;
                    }
                    if (client->m_connection_handler)
                        client->receive_noise();
                });
        };
    if (prefix_bytes == prefix->size())
        read_body({}, 0);
    else
        asio::async_read(*m_asio_socket, asio::buffer(*prefix) + prefix_bytes, read_body);
}
#endif

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::receive_tls()
{
    auto buffer = std::make_shared<Payload>(16384);
    m_tls_stream->async_read_some(asio::buffer(*buffer),
        [weak_self = get_weak_self(), buffer, stream = m_tls_stream, socket = m_asio_socket](const asio::error_code& error, std::size_t count) mutable {
            auto self = weak_self.lock();
            if(!self || !self->m_connection_handler) return;
            if(error || count == 0)
            {
                if(self->m_logger && error != asio::error::operation_aborted)
                    self->m_logger->warn("[TLS] Receive failed: {}", error.message());
                self->change(Result::Code::connection_aborted);
                return;
            }
            buffer->resize(count);
            try
            {
                self->m_connection_handler(Result::receive_ok, std::move(buffer));
            }
            catch(const std::exception& ex)
            {
                if(self->m_logger) self->m_logger->error("[TLS] Receive handler failed: {}", ex.what());
                self->close_internal(Result::Code::connection_closed);
                return;
            }
            if(self->m_connection_handler) self->receive_tls();
        });
}

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::receive()
{
#ifdef NEXUSMINER_ENABLE_NOISE
    if (m_noise_record_timer)
        m_noise_record_timer->cancel();
    if (m_noise)
    {
        receive_noise();
        return;
    }
#endif
    if(m_tls_stream)
    {
        receive_tls();
        return;
    }
    m_asio_socket->async_receive(asio::null_buffers(), [weak_self = get_weak_self()](auto error, auto) 
	{        
        auto self = weak_self.lock();
        if (self && self->m_connection_handler) 
		{
            if (!error) 
            {
                // read length of received message;
                ::asio::error_code available_error;
                auto length = self->m_asio_socket->available(available_error);
                if (available_error)
                {
                    if (self->m_logger)
                    {
                        self->m_logger->error("[LLP RECV] available() failed: {}", available_error.message());
                    }
                    self->change(Result::Code::connection_aborted);
                    return;
                }
                if (length == 0)
                {
                    // null_buffers readiness with available()==0 is not proof of
                    // EOF. A spurious wakeup must re-arm; only a non-blocking
                    // peek that returns 0/eof/reset is a real interrupt.
                    switch (self->classify_empty_read())
                    {
                    case EmptyReadAction::Rearm:
                        self->receive();
                        return;
                    case EmptyReadAction::DataAppeared:
                        length = self->m_asio_socket->available(available_error);
                        if (available_error || length == 0)
                        {
                            self->receive();
                            return;
                        }
                        break;
                    case EmptyReadAction::Closed:
                        if (self->m_logger)
                        {
                            self->m_logger->warn("[LLP RECV] Connection closed by remote (EOF, no data available)");
                        }
                        self->change(Result::Code::connection_closed);
                        return;
                    case EmptyReadAction::Abort:
                        self->change(Result::Code::connection_aborted);
                        return;
                    }
                }

                Shared_payload receive_buffer = std::make_shared<std::vector<std::uint8_t>>(length);
                const auto bytes_read = self->m_asio_socket->receive(
                    asio::buffer(*receive_buffer, receive_buffer->size()), 0, error);
                if (!error && bytes_read > 0)
                {
                    // available() can over-report across a connection interrupt.
                    // Passing the unread tail would inject zero bytes into the
                    // RX accumulator and look like a malformed frame.
                    receive_buffer->resize(bytes_read);
                    // Log received LLP packets using lane-aware parsing
                    if (self->m_logger && receive_buffer && !receive_buffer->empty())
                    {
                        // Parse packet(s) from buffer using lane-aware framing
                        std::size_t offset = 0;
                        
                        while (offset < receive_buffer->size())
                        {
                            bool is_stateless = (self->m_protocol_lane == ProtocolLane::STATELESS);
                            std::size_t header_size = is_stateless ? 2 : 1;
                            
                            // Check if we have enough bytes for header
                            if (offset + header_size > receive_buffer->size()) break;
                            
                            // Parse header based on lane
                            uint16_t header = 0;
                            if (is_stateless) {
                                // 16-bit header, big-endian
                                header = (static_cast<uint16_t>((*receive_buffer)[offset]) << 8) |
                                        static_cast<uint16_t>((*receive_buffer)[offset + 1]);
                            } else {
                                // 8-bit header
                                header = (*receive_buffer)[offset];
                            }
                            
                            // Check if we have length field
                            std::uint32_t pkt_length = 0;
                            std::size_t length_offset = offset + header_size;
                            
                            if (length_offset + 4 <= receive_buffer->size())
                            {
                                // Parse length (4 bytes, big-endian)
                                pkt_length = ((*receive_buffer)[length_offset] << 24) + 
                                           ((*receive_buffer)[length_offset + 1] << 16) + 
                                           ((*receive_buffer)[length_offset + 2] << 8) + 
                                           (*receive_buffer)[length_offset + 3];

                                // Bounds-check: reject obviously oversized packets
                                // (max reasonable LLP payload is ~4 MB for block data)
                                static constexpr std::uint32_t MAX_LLP_PACKET_SIZE = 4u * 1024u * 1024u;
                                if (pkt_length > MAX_LLP_PACKET_SIZE)
                                {
                                    self->m_logger->warn("[LLP RECV] Oversized packet length {} (max {}), skipping parse",
                                        pkt_length, MAX_LLP_PACKET_SIZE);
                                    break;
                                }
                            }
                            
                            // Create data payload for hex preview
                            network::Shared_payload data_payload;
                            std::size_t data_offset = length_offset + 4;
                            if (pkt_length > 0 && data_offset < receive_buffer->size())
                            {
                                std::size_t data_end = std::min(data_offset + pkt_length, receive_buffer->size());
                                if (data_end > data_offset) {
                                    data_payload = std::make_shared<network::Payload>(
                                        receive_buffer->begin() + data_offset, 
                                        receive_buffer->begin() + data_end);
                                }
                            }
                            
                            // Log with appropriate format (debug level — payload hex
                            // can be noisy and may expose sensitive data at info).
                            std::string hex_preview = format_llp_payload_hex(data_payload, 16);
                            if (is_stateless) {
                                if (!hex_preview.empty()) {
                                    self->m_logger->debug("[LLP RECV] header=0x{:04x} {} length={} payload=[{}]", 
                                        header, get_llp_header_name(header), pkt_length, hex_preview);
                                } else {
                                    self->m_logger->debug("[LLP RECV] header=0x{:04x} {} length={}", 
                                        header, get_llp_header_name(header), pkt_length);
                                }
                            } else {
                                if (!hex_preview.empty()) {
                                    self->m_logger->debug("[LLP RECV] header=0x{:02x} {} length={} payload=[{}]", 
                                        static_cast<uint8_t>(header), get_llp_header_name(static_cast<uint8_t>(header)), 
                                        pkt_length, hex_preview);
                                } else {
                                    self->m_logger->debug("[LLP RECV] header=0x{:02x} {} length={}", 
                                        static_cast<uint8_t>(header), get_llp_header_name(static_cast<uint8_t>(header)), 
                                        pkt_length);
                                }
                            }
                            
                            // Move to next packet
                            if (pkt_length > 0 && data_offset + pkt_length <= receive_buffer->size())
                            {
                                offset = data_offset + pkt_length;
                            }
                            else if (pkt_length == 0 && length_offset + 4 <= receive_buffer->size())
                            {
                                // Header-only packet with length field = 0
                                offset = length_offset + 4;
                            }
                            else if (length_offset > receive_buffer->size())
                            {
                                // Header-only packet without length field
                                offset += header_size;
                            }
                            else
                            {
                                // Incomplete packet, stop logging
                                break;
                            }
                        }
                    }
                    
                    try
                    {
                        self->m_connection_handler(Result::receive_ok, std::move(receive_buffer));
                    }
                    catch (const std::exception& ex)
                    {
                        if (self->m_logger)
                        {
                            self->m_logger->error("[LLP RECV] Exception in connection handler: {} — closing connection", ex.what());
                        }
                        self->close_internal(Result::Code::connection_closed);
                        return;
                    }
                    catch (...)
                    {
                        if (self->m_logger)
                        {
                            self->m_logger->error("[LLP RECV] Unknown exception in connection handler — closing connection");
                        }
                        self->close_internal(Result::Code::connection_closed);
                        return;
                    }
                    self->receive();
                }
                else if (!error || error == ::asio::error::eof || error == ::asio::error::connection_reset)
                {
                    if (self->m_logger)
                    {
                        self->m_logger->warn("[LLP RECV] Connection closed by remote during read: {}",
                                             error ? error.message() : "short read returned 0");
                    }
                    self->change(Result::Code::connection_closed);
                }
                else if (error == ::asio::error::would_block || error == ::asio::error::try_again)
                {
                    self->receive();
                }
                else
                {
                    // established connection fails for any other reason
                    if (self->m_logger)
                    {
                        self->m_logger->error("[LLP RECV] Socket receive error: {}", error.message());
                    }
                    self->change(Result::Code::connection_aborted);
                }
            }
            else if ((error == ::asio::error::eof) || (error == ::asio::error::connection_reset))
            {
                // established connection closed by remote
                if (self->m_logger)
                {
                    self->m_logger->warn("[LLP RECV] Connection closed by remote: {}", error.message());
                }
                self->change(Result::Code::connection_closed);
            }
            else if (error == ::asio::error::operation_aborted)
            {
                // Deliberate socket close (e.g. shutdown); not a real error
                if (self->m_logger)
                {
                    self->m_logger->debug("[LLP RECV] Receive cancelled (operation_aborted)");
                }
                self->change(Result::Code::connection_aborted);
            }
            else
            {
                // established connection fails for any other reason
                if (self->m_logger)
                {
                    self->m_logger->error("[LLP RECV] Connection error: {}", error.message());
                }
                self->change(Result::Code::connection_aborted);
            }
        }
    });
}

template<typename ProtocolDescriptionType>
inline typename Connection_impl<ProtocolDescriptionType>::EmptyReadAction
Connection_impl<ProtocolDescriptionType>::classify_empty_read()
{
    if (!m_asio_socket)
    {
        return EmptyReadAction::Abort;
    }

    ::asio::error_code mode_error;
    const bool was_non_blocking = m_asio_socket->non_blocking();
    m_asio_socket->non_blocking(true, mode_error);
    if (mode_error)
    {
        return EmptyReadAction::Abort;
    }

    std::uint8_t peek_byte = 0;
    ::asio::error_code peek_error;
    const auto peeked = m_asio_socket->receive(
        ::asio::buffer(&peek_byte, 1),
        ::asio::socket_base::message_peek,
        peek_error);

    ::asio::error_code restore_error;
    m_asio_socket->non_blocking(was_non_blocking, restore_error);

    if (!peek_error && peeked > 0)
    {
        return EmptyReadAction::DataAppeared;
    }
    if (peek_error == ::asio::error::would_block || peek_error == ::asio::error::try_again)
    {
        return EmptyReadAction::Rearm;
    }
    if (!peek_error || peeked == 0 ||
        peek_error == ::asio::error::eof ||
        peek_error == ::asio::error::connection_reset)
    {
        return EmptyReadAction::Closed;
    }
    return EmptyReadAction::Abort;
}

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::change(Result::Code code)
{
    if (code == Result::Code::connection_ok) 
    {
        try
        {
            m_connection_handler(code, Shared_payload{});
        }
        catch (const std::exception& ex)
        {
            if (m_logger)
            {
                m_logger->error("[LLP] Exception in connection handler (change): {} — closing", ex.what());
            }
            close_internal(Result::Code::connection_closed);
            return;
        }
        catch (...)
        {
            if (m_logger)
            {
                m_logger->error("[LLP] Unknown exception in connection handler (change) — closing");
            }
            close_internal(Result::Code::connection_closed);
            return;
        }
        if(m_connection_handler)
            receive();
    }
    else 
    {
        close_internal(code);
    }
}

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::handle_accept(Connection::Handler connection_handler)
{
    assert(connection_handler);
    m_connection_handler = std::move(connection_handler);
    m_local_endpoint = Endpoint(m_asio_socket->local_endpoint());
    change(Result::Code::connection_ok);
}


template<typename ProtocolDescriptionType>
bool Connection_impl<ProtocolDescriptionType>::transmit(Shared_payload tx_buffer)
{
    // Early-return if connection handler is null (connection already closed/uninitialised)
    if (!m_connection_handler) 
    {
        if (m_logger)
        {
            m_logger->warn("[LLP SEND] Cannot transmit - connection handler is null (connection closed/uninitialised)");
        }
        return false;
    }

    // Early-return if socket is null
    if (!m_asio_socket)
    {
        if (m_logger)
        {
            m_logger->error("[LLP SEND] Cannot transmit - socket is null");
        }
        return false;
    }

    if ((m_tls_options.context || m_tls_options.mining_noise) && !m_secure_authenticated)
    {
        if (m_logger)
        {
            m_logger->warn("Cannot transmit before the secure mining handshake completes");
        }
        return false;
    }
    
    // Early-return if buffer is null or empty (no header/payload to send)
    if (!tx_buffer || tx_buffer->empty())
    {
        if (m_logger)
        {
            m_logger->error("[LLP SEND] Cannot transmit - payload is null or empty");
        }
        return false;
    }
    
    // TX queue overflow protection: during burst blocks rapid transmit() calls
    // can outpace async_write completions.  We cannot safely pop the front of
    // the queue because it is the in-flight payload whose async_write completion
    // handler will pop it; removing it here would cause the handler to pop the
    // NEXT payload instead, silently losing an unsent message.  Drop the newest
    // payload (this one) instead.
    if (m_tx_queue.size() >= MAX_TX_QUEUE_SIZE)
    {
        if (m_logger)
        {
            // Log the dropped payload size for shadow-ban diagnostics: if
            // recovery logic floods the queue, GET_ROUND/SUBMIT_BLOCK packets
            // are silently lost (PUSH is unaffected — uses node's TX queue).
            m_logger->error("[LLP SEND] TX QUEUE OVERFLOW ({}/{}) — DROPPING outgoing payload "
                "({} bytes). Recovery flooding may cause silent shadow ban!",
                m_tx_queue.size(), MAX_TX_QUEUE_SIZE,
                tx_buffer ? tx_buffer->size() : 0);
        }
        return false;
    }

    // Enqueue the payload and trigger transmission if queue was previously empty
    m_tx_queue.emplace(tx_buffer);

    if (m_tx_queue.size() == 1) 
    {
        transmit_trigger();
    }

    return static_cast<bool>(m_connection_handler);
}

template<typename ProtocolDescriptionType>
void Connection_impl<ProtocolDescriptionType>::transmit_trigger()
{
    // Check socket is non-null
    if (!m_asio_socket)
    {
        if (m_logger)
        {
            m_logger->error("[LLP SEND] transmit_trigger: socket is null");
        }
        // Drop the front of queue if any and return
        if (!m_tx_queue.empty())
        {
            m_tx_queue.pop();
        }
        return;
    }
    
    // Check queue is non-empty
    if (m_tx_queue.empty())
    {
        if (m_logger)
        {
            m_logger->warn("[LLP SEND] transmit_trigger: queue is empty");
        }
        return;
    }
    
    auto const payload = m_tx_queue.front();
    
    // Check payload is non-null and non-empty
    if (!payload || payload->empty())
    {
        if (m_logger)
        {
            m_logger->error("[LLP SEND] transmit_trigger: payload is null or empty, dropping from queue");
        }
        m_tx_queue.pop();
        // Recursively call if more queued payloads
        if (!m_tx_queue.empty())
        {
            transmit_trigger();
        }
        return;
    }
    
    // Log LLP packet send using lane-aware parsing
    if (m_logger)
    {
        bool is_stateless = (m_protocol_lane == ProtocolLane::STATELESS);
        std::size_t header_size = is_stateless ? 2 : 1;
        
        // Check if we have enough bytes for header
        if (payload->size() >= header_size)
        {
            // Parse header based on lane
            uint16_t header = 0;
            if (is_stateless) {
                // 16-bit header, big-endian
                header = (static_cast<uint16_t>((*payload)[0]) << 8) |
                        static_cast<uint16_t>((*payload)[1]);
            } else {
                // 8-bit header
                header = (*payload)[0];
            }
            
            // Check if we have length field
            std::uint32_t length = 0;
            std::size_t length_offset = header_size;
            
            if (payload->size() == header_size)
            {
                // Header-only packet
                if (is_stateless) {
                    m_logger->debug("[LLP SEND] header=0x{:04x} {} length=0 (header-only)", 
                        header, get_llp_header_name(header));
                } else {
                    m_logger->debug("[LLP SEND] header=0x{:02x} {} length=0 (header-only)", 
                        static_cast<uint8_t>(header), get_llp_header_name(static_cast<uint8_t>(header)));
                }
            }
            else if (payload->size() >= header_size + 4)
            {
                // Parse length (4 bytes, big-endian)
                length = (static_cast<std::uint32_t>((*payload)[length_offset]) << 24) |
                         (static_cast<std::uint32_t>((*payload)[length_offset + 1]) << 16) |
                         (static_cast<std::uint32_t>((*payload)[length_offset + 2]) << 8) |
                         static_cast<std::uint32_t>((*payload)[length_offset + 3]);
                
                // Create a shared pointer to the data portion for hex formatting
                network::Shared_payload data_payload;
                std::size_t data_offset = length_offset + 4;
                if (payload->size() > data_offset)
                {
                    std::size_t data_end = std::min(data_offset + length, payload->size());
                    if (data_end > data_offset)
                    {
                        data_payload = std::make_shared<network::Payload>(
                            payload->begin() + data_offset, 
                            payload->begin() + data_end);
                    }
                }
                
                std::string hex_preview = format_llp_payload_hex(data_payload, 16);
                if (is_stateless) {
                    if (!hex_preview.empty()) {
                        m_logger->debug("[LLP SEND] header=0x{:04x} {} length={} payload=[{}]", 
                            header, get_llp_header_name(header), length, hex_preview);
                    } else {
                        m_logger->debug("[LLP SEND] header=0x{:04x} {} length={}", 
                            header, get_llp_header_name(header), length);
                    }
                } else {
                    if (!hex_preview.empty()) {
                        m_logger->debug("[LLP SEND] header=0x{:02x} {} length={} payload=[{}]", 
                            static_cast<uint8_t>(header), get_llp_header_name(static_cast<uint8_t>(header)), 
                            length, hex_preview);
                    } else {
                        m_logger->debug("[LLP SEND] header=0x{:02x} {} length={}", 
                            static_cast<uint8_t>(header), get_llp_header_name(static_cast<uint8_t>(header)), 
                            length);
                    }
                }
            }
            else
            {
                // Malformed packet
                m_logger->error("[LLP SEND] Malformed LLP payload: size={} (expected {} for header-only or >={} for data packet)", 
                    payload->size(), header_size, header_size + 4);
            }
        }
    }
    
    auto wire = payload;
#ifdef NEXUSMINER_ENABLE_NOISE
    if (m_noise)
    {
        wire = std::make_shared<Payload>();
        Payload chunk;
        Payload record;
        for (auto begin = payload->begin(); begin != payload->end();)
        {
            const auto count = std::min<std::ptrdiff_t>(payload->end() - begin, noise::EncryptedPacketSizes::max_plaintext);
            chunk.assign(begin, begin + count);
            if (m_noise->seal(chunk, record) < 0)
            {
                fail_noise("Could not encrypt outgoing mining record", Result::connection_aborted);
                return;
            }
            wire->insert(wire->end(), record.begin(), record.end());
            begin += count;
        }
    }
#endif
    auto completion =
        // don't forget to keep the payload until transmission has been completed!!!
        [weak_self = get_weak_self(), wire, stream = m_tls_stream, socket = m_asio_socket](const ::asio::error_code& error, std::size_t /*bytes_transferred*/)
        {
            auto self = weak_self.lock();
            if (!self)
                return;

            // ── CRITICAL: check async_write error ──────────────────────────
            if (error)
            {
                if (error != ::asio::error::operation_aborted)
                {
                    if (self->m_logger)
                    {
                        self->m_logger->error("[LLP SEND] async_write failed: {} — draining TX queue ({} pending) and closing connection",
                            error.message(), self->m_tx_queue.size());
                    }
                }
                // Drain the entire queue — all pending payloads are stale once
                // the underlying socket has failed.
                while (!self->m_tx_queue.empty())
                    self->m_tx_queue.pop();

                self->close_internal(Result::Code::connection_aborted);
                return;
            }

            if (!self->m_connection_handler)
            {
                return;
            }

            // Safely pop from queue
            if (!self->m_tx_queue.empty())
            {
                self->m_tx_queue.pop();
            }
            
            // Tail-recurse if more queued payloads
            if (!self->m_tx_queue.empty()) 
            {
                self->transmit_trigger();
            }
        };
    if(m_tls_stream)
        ::asio::async_write(*m_tls_stream, ::asio::buffer(*wire), std::move(completion));
    else
        ::asio::async_write(*m_asio_socket, ::asio::buffer(*wire), std::move(completion));
}

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::close()
{
    close_internal(Result::Code::connection_closed);
}

template<typename ProtocolDescriptionType>
inline void Connection_impl<ProtocolDescriptionType>::close_internal(Result::Code code)
{
    if (m_connection_handler) 
    {
        m_secure_authenticated = false;
        if(m_handshake_timer)
            m_handshake_timer->cancel();
        if (m_asio_socket->is_open()) 
        {
            ::asio::error_code error;
            (void)m_asio_socket->shutdown(::asio::socket_base::shutdown_both, error);
            (void)m_asio_socket->close(error);
        }

        auto const connection_handler = std::move(m_connection_handler);
        m_connection_handler = nullptr;
#ifdef NEXUSMINER_ENABLE_NOISE
        if (m_noise)
        {
            m_noise.reset();
            while (!m_tx_queue.empty())
                m_tx_queue.pop();
        }
#endif
        connection_handler(code, Shared_payload{});
    }
}

}
}
}

#endif
