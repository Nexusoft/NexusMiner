#include "network/create_component.hpp"
#include "network/tls/client_options.hpp"
#include <asio/ssl.hpp>
#include <asio/read.hpp>
#include <asio/write.hpp>
#include <openssl/evp.h>
#include <openssl/x509v3.h>
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>

using namespace nexusminer;
using namespace nexusminer::network;

namespace {

void check(bool value, const char* message)
{
    if(!value) throw std::runtime_error(message);
}

struct Certificate {
    std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)> key{nullptr, EVP_PKEY_free};
    std::unique_ptr<X509, decltype(&X509_free)> cert{nullptr, X509_free};

    explicit Certificate(const char* common_name = "node.test")
    {
        std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)> ctx(
            EVP_PKEY_CTX_new_id(EVP_PKEY_EC, nullptr), EVP_PKEY_CTX_free);
        check(ctx && EVP_PKEY_keygen_init(ctx.get()) == 1, "keygen init");
        check(EVP_PKEY_CTX_set_ec_paramgen_curve_nid(ctx.get(), NID_X9_62_prime256v1) == 1, "curve");
        EVP_PKEY* generated = nullptr;
        check(EVP_PKEY_keygen(ctx.get(), &generated) == 1, "keygen");
        key.reset(generated);
        cert.reset(X509_new());
        check(cert != nullptr, "certificate allocation");
        check(X509_set_version(cert.get(), 2) == 1, "version");
        ASN1_INTEGER_set(X509_get_serialNumber(cert.get()), 1);
        X509_gmtime_adj(X509_getm_notBefore(cert.get()), -60);
        X509_gmtime_adj(X509_getm_notAfter(cert.get()), 3600);
        check(X509_set_pubkey(cert.get(), key.get()) == 1, "public key");
        std::unique_ptr<X509_NAME, decltype(&X509_NAME_free)> subject(X509_NAME_new(), X509_NAME_free);
        check(subject != nullptr, "subject allocation");
        check(X509_NAME_add_entry_by_txt(subject.get(), "CN", MBSTRING_ASC,
                                        reinterpret_cast<const unsigned char*>(common_name), -1, -1, 0) == 1,
              "subject");
        check(X509_set_subject_name(cert.get(), subject.get()) == 1, "set subject");
        check(X509_set_issuer_name(cert.get(), subject.get()) == 1, "issuer");
        std::unique_ptr<X509_EXTENSION, decltype(&X509_EXTENSION_free)> san(
            X509V3_EXT_conf_nid(nullptr, nullptr, NID_subject_alt_name,
                                const_cast<char*>("DNS:node.test,IP:127.0.0.1,IP:::1")), X509_EXTENSION_free);
        check(san && X509_add_ext(cert.get(), san.get(), -1) == 1, "SAN");
        check(X509_sign(cert.get(), key.get(), EVP_sha256()) > 0, "sign");
    }
};

void run_case(const Certificate& cert, bool trusted, const std::string& name, bool expect_success,
              int version = TLS1_3_VERSION, bool aes_only = false,
              const std::string& address = "127.0.0.1",
              const std::string& failover_address = "", const std::string& override_name = "",
              const Certificate* client_ca = nullptr, const Certificate* client_identity = nullptr)
{
    asio::io_context server_io;
    asio::ssl::context server_ctx(asio::ssl::context::tls_server);
    check(SSL_CTX_use_certificate(server_ctx.native_handle(), cert.cert.get()) == 1, "server certificate");
    check(SSL_CTX_use_PrivateKey(server_ctx.native_handle(), cert.key.get()) == 1, "server key");
    check(SSL_CTX_set_min_proto_version(server_ctx.native_handle(), version) == 1, "minimum version");
    check(SSL_CTX_set_max_proto_version(server_ctx.native_handle(), version) == 1, "maximum version");
    if(client_ca)
    {
        check(X509_STORE_add_cert(SSL_CTX_get_cert_store(server_ctx.native_handle()),
                                  client_ca->cert.get()) == 1, "client trust anchor");
        SSL_CTX_set_verify(server_ctx.native_handle(), SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, nullptr);
    }
    SSL_CTX_set_options(server_ctx.native_handle(), SSL_OP_CIPHER_SERVER_PREFERENCE);
    check(SSL_CTX_set_ciphersuites(server_ctx.native_handle(), aes_only
              ? "TLS_AES_128_GCM_SHA256"
              : "TLS_CHACHA20_POLY1305_SHA256:TLS_AES_128_GCM_SHA256") == 1, "TLS 1.3 ciphers");
    check(SSL_CTX_set_cipher_list(server_ctx.native_handle(), aes_only
              ? "ECDHE-ECDSA-AES128-GCM-SHA256"
              : "ECDHE-ECDSA-CHACHA20-POLY1305:ECDHE-ECDSA-AES128-GCM-SHA256") == 1, "TLS 1.2 ciphers");
    asio::ip::tcp::acceptor acceptor(server_io, {asio::ip::make_address(address), 0});
    const auto port = acceptor.local_endpoint().port();
    bool server_received = false;
    std::string negotiated_cipher;
    std::thread server([&] {
        asio::ssl::stream<asio::ip::tcp::socket> stream(server_io, server_ctx);
        asio::error_code error;
        acceptor.accept(stream.next_layer(), error);
        if(error) return;
        stream.handshake(asio::ssl::stream_base::server, error);
        if(error || !expect_success) return;
        negotiated_cipher = SSL_get_cipher_name(stream.native_handle());
        std::array<char, 4> request{};
        asio::read(stream, asio::buffer(request), error);
        if(error || request != std::array<char, 4>{'p', 'i', 'n', 'g'}) return;
        server_received = true;
        asio::write(stream, asio::buffer("po", 2), error);
        if(error) return;
        asio::write(stream, asio::buffer("ng", 2), error);
    });

    auto io = std::make_shared<asio::io_context>();
    tls::ClientOptions options;
    options.context = std::make_shared<tls::TlsContext>(tls::TlsContext::Mode::CLIENT);
    check(options.context->configure_client("", true), "client configuration");
    if(trusted)
        check(X509_STORE_add_cert(SSL_CTX_get_cert_store(options.context->get_context().native_handle()),
                                  cert.cert.get()) == 1, "trust anchor");
    if(client_identity)
    {
        auto* ctx = options.context->get_context().native_handle();
        check(SSL_CTX_use_certificate(ctx, client_identity->cert.get()) == 1, "client certificate");
        check(SSL_CTX_use_PrivateKey(ctx, client_identity->key.get()) == 1, "client key");
    }
    options.primary_name = name;
    options.failover_address = failover_address;
    options.server_name_override = override_name;
    options.port = port;
    auto component = create_component(io, options);
    auto socket = component->get_socket_factory()->create_socket(
        Endpoint(Transport_protocol::tcp, address, 0));
    bool connected = false;
    bool failed = false;
    bool rejected_after_failure = false;
    std::string received;
    Connection::Sptr connection;
    auto timeout = std::make_shared<asio::steady_timer>(*io, std::chrono::seconds(5));
    timeout->async_wait([&](const asio::error_code& error) {
        if(!error) { failed = true; if(connection) connection->close(); io->stop(); }
    });
    connection = socket->connect(Endpoint(Transport_protocol::tcp, address, 8323),
        [&](Result::Code result, Shared_payload&& payload) {
            if(result == Result::connection_ok) {
                connected = true;
                check(connection->get_protocol_lane() == ProtocolLane::LEGACY, "logical lane");
                check(connection->transmit(std::make_shared<Payload>(Payload{'p','i','n','g'})), "transmit");
            } else if(result == Result::receive_ok) {
                received.append(payload->begin(), payload->end());
                if(received.size() >= 4) {
                    timeout->cancel();
                    connection->close();
                }
            } else {
                if(!connected) {
                    failed = true;
                    rejected_after_failure = !connection->transmit(std::make_shared<Payload>(Payload{'x'}));
                }
                timeout->cancel();
            }
        });
    check(connection != nullptr, "connect start");
    io->run();
    server.join();
    check(expect_success ? connected && !failed && received == "pong" && server_received
                         : !connected && failed && rejected_after_failure,
          "TLS case failed");
    if(expect_success)
        check(negotiated_cipher == (version == TLS1_3_VERSION
              ? (aes_only ? "TLS_AES_128_GCM_SHA256" : "TLS_CHACHA20_POLY1305_SHA256")
              : (aes_only ? "ECDHE-ECDSA-AES128-GCM-SHA256" : "ECDHE-ECDSA-CHACHA20-POLY1305")),
              "unexpected negotiated cipher");
}

void run_early_transmit(const Certificate& cert, bool before_connect)
{
    auto io = std::make_shared<asio::io_context>();
    asio::ssl::context server_ctx(asio::ssl::context::tls_server);
    check(SSL_CTX_use_certificate(server_ctx.native_handle(), cert.cert.get()) == 1, "server certificate");
    check(SSL_CTX_use_PrivateKey(server_ctx.native_handle(), cert.key.get()) == 1, "server key");
    asio::ip::tcp::acceptor acceptor(*io, {asio::ip::make_address("127.0.0.1"), 0});
    auto stream = std::make_shared<asio::ssl::stream<asio::ip::tcp::socket>>(*io, server_ctx);

    tls::ClientOptions options;
    options.context = std::make_shared<tls::TlsContext>(tls::TlsContext::Mode::CLIENT);
    check(options.context->configure_client("", true), "client configuration");
    check(X509_STORE_add_cert(SSL_CTX_get_cert_store(options.context->get_context().native_handle()),
                              cert.cert.get()) == 1, "trust anchor");
    options.primary_name = "node.test";
    options.port = acceptor.local_endpoint().port();
    auto component = create_component(io, options);
    auto socket = component->get_socket_factory()->create_socket(
        Endpoint(Transport_protocol::tcp, "127.0.0.1", 0));
    auto early_payload = std::make_shared<Payload>(Payload{'e','a','r','l','y'});
    Connection::Sptr connection;
    bool early_rejected = false;
    bool connected = false;
    bool sent = false;
    bool received = false;
    bool timed_out = false;
    std::array<char, 4> request{};
    asio::steady_timer timeout(*io, std::chrono::seconds(5));
    timeout.async_wait([&](const asio::error_code& error) {
        if(!error) {
            timed_out = true;
            if(connection) connection->close();
            asio::error_code ignored;
            stream->next_layer().close(ignored);
        }
    });
    connection = socket->connect(Endpoint(Transport_protocol::tcp, "127.0.0.1", 8323),
        [&](Result::Code result, Shared_payload&&) {
            if(result == Result::connection_ok) {
                connected = true;
                sent = connection->transmit(std::make_shared<Payload>(Payload{'p','i','n','g'}));
            }
        });
    check(connection != nullptr, "connect start");
    if(before_connect)
        early_rejected = !connection->transmit(early_payload);

    acceptor.accept(stream->next_layer());
    stream->next_layer().async_wait(asio::ip::tcp::socket::wait_read, [&](const asio::error_code& error) {
        if(error) return;
        if(!before_connect)
            early_rejected = !connection->transmit(early_payload);
        stream->async_handshake(asio::ssl::stream_base::server, [&](const asio::error_code& handshake_error) {
            if(handshake_error) return;
            asio::async_read(*stream, asio::buffer(request), [&](const asio::error_code& read_error, std::size_t) {
                received = !read_error && request == std::array<char, 4>{'p','i','n','g'};
                timeout.cancel();
                connection->close();
                asio::error_code ignored;
                stream->next_layer().close(ignored);
            });
        });
    });
    io->run();
    check(early_rejected && connected && sent && received && !timed_out,
          before_connect ? "transmit before connect" : "transmit during TLS handshake");
    check(!connection->transmit(early_payload), "transmit after close");
}

void run_release_during_read(const Certificate& cert)
{
    asio::io_context server_io;
    asio::ssl::context server_ctx(asio::ssl::context::tls_server);
    check(SSL_CTX_use_certificate(server_ctx.native_handle(), cert.cert.get()) == 1, "server certificate");
    check(SSL_CTX_use_PrivateKey(server_ctx.native_handle(), cert.key.get()) == 1, "server key");
    asio::ip::tcp::acceptor acceptor(server_io, {asio::ip::make_address("127.0.0.1"), 0});
    std::thread server([&] {
        asio::ssl::stream<asio::ip::tcp::socket> stream(server_io, server_ctx);
        asio::error_code error;
        acceptor.accept(stream.next_layer(), error);
        if(error) return;
        stream.handshake(asio::ssl::stream_base::server, error);
        if(error) return;
        std::array<char, 1> data{};
        stream.read_some(asio::buffer(data), error);
    });

    auto io = std::make_shared<asio::io_context>();
    tls::ClientOptions options;
    options.context = std::make_shared<tls::TlsContext>(tls::TlsContext::Mode::CLIENT);
    check(options.context->configure_client("", true), "client configuration");
    check(X509_STORE_add_cert(SSL_CTX_get_cert_store(options.context->get_context().native_handle()),
                              cert.cert.get()) == 1, "trust anchor");
    options.primary_name = "node.test";
    options.port = acceptor.local_endpoint().port();
    auto component = create_component(io, options);
    auto socket = component->get_socket_factory()->create_socket(
        Endpoint(Transport_protocol::tcp, "127.0.0.1", 0));
    Connection::Sptr connection;
    bool connected = false;
    auto release = std::make_shared<asio::steady_timer>(*io);
    auto timeout = std::make_shared<asio::steady_timer>(*io, std::chrono::seconds(5));
    timeout->async_wait([&](const asio::error_code& error) {
        if(!error) { if(connection) connection->close(); io->stop(); }
    });
    connection = socket->connect(Endpoint(Transport_protocol::tcp, "127.0.0.1", 8323),
        [&](Result::Code result, Shared_payload&&) {
            if(result == Result::connection_ok) {
                connected = true;
                release->expires_after(std::chrono::milliseconds(20));
                release->async_wait([&](const asio::error_code& error) {
                    if(!error) { connection.reset(); timeout->cancel(); }
                });
            }
        });
    check(connection != nullptr, "connect start");
    io->run();
    server.join();
    check(connected && !connection, "release during TLS read");
}

} // namespace

int main()
{
    try {
        Certificate cert;
        run_case(cert, true, "node.test", true);
        run_case(cert, true, "node.test", true, TLS1_2_VERSION);
        run_case(cert, true, "node.test", true, TLS1_3_VERSION, true);
        run_case(cert, true, "node.test", true, TLS1_2_VERSION, true);
        run_case(cert, true, "127.0.0.1", true);
        run_case(cert, false, "node.test", false);
        run_case(cert, true, "wrong.test", false);
        run_case(cert, true, "wrong.test", true, TLS1_3_VERSION, false,
                 "::1", "0000:0000:0000:0000:0000:0000:0000:0001");
        run_case(cert, true, "wrong.test", false, TLS1_3_VERSION, false, "::1", "::2");
        run_case(cert, true, "node.test", true, TLS1_3_VERSION, false, "::1", "::2");
        run_case(cert, true, "wrong.test", true, TLS1_3_VERSION, false, "::1", "::1", "node.test");
        run_case(cert, true, "node.test", false, TLS1_3_VERSION, false, "::1", "::1", "wrong.test");
        Certificate client("miner.test");
        Certificate other("other-miner.test");
        run_case(cert, true, "node.test", true, TLS1_2_VERSION, false, "127.0.0.1", "", "", &client, &client);
        run_case(cert, true, "node.test", false, TLS1_2_VERSION, false, "127.0.0.1", "", "", &client);
        run_case(cert, true, "node.test", false, TLS1_2_VERSION, false, "127.0.0.1", "", "", &client, &other);
        run_early_transmit(cert, true);
        run_early_transmit(cert, false);
        run_release_during_read(cert);
        std::cout << "TLS connection tests passed\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
