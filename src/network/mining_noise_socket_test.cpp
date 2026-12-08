#include "network/create_component.hpp"
#include "network/noise/mining_noise_client.hpp"

#include <asio/read.hpp>
#include <asio/steady_timer.hpp>
#include <asio/write.hpp>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

using namespace nexusminer;
using namespace nexusminer::network;
using noise::EncryptedPacketSizes;
using noise::MiningNoiseClient;
using Tcp = asio::ip::tcp;

void check(bool value, const char* message)
{
    if (!value)
        throw std::runtime_error(message);
}

struct TestHome
{
    TestHome()
    {
        std::string pattern = (std::filesystem::temp_directory_path() / "miner-noise-XXXXXX").string();
        const auto created = ::mkdtemp(pattern.data());
        check(created != nullptr, "create private test directory");
        path = created;
        check(::setenv("HOME", created, 1) == 0, "set test home");
    }

    ~TestHome()
    {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }

    std::filesystem::path path;
};

struct Exchange
{
    explicit Exchange(const std::filesystem::path& home, std::size_t incomplete_bytes = 0, bool idle_first = false)
        : incomplete_bytes(incomplete_bytes), idle_first(idle_first)
    {
        NexusMiningNoiseIdentity* raw_identity = nullptr;
        const auto key_file = home / "server.key";
        check(nexus_mining_noise_identity_load(key_file.c_str(), &raw_identity) == 0, "load Noise identity");
        const std::unique_ptr<NexusMiningNoiseIdentity, decltype(&nexus_mining_noise_identity_free)> identity{
            raw_identity, nexus_mining_noise_identity_free};
        NexusMiningNoise* raw_responder = nullptr;
        check(nexus_mining_noise_server_from_identity(NEXUS_NOISE_STATELESS, identity.get(), &raw_responder) == 0,
              "start Noise server from loaded identity");
        responder.reset(raw_responder);

        payload = std::make_shared<Payload>(EncryptedPacketSizes::max_plaintext + 37, 0x7b);
        tail = std::make_shared<Payload>(Payload{0xff, 0x19, 0x38});
        wire.resize(payload->size() + tail->size() + 3 * EncryptedPacketSizes::overhead);
    }

    void start()
    {
        constexpr auto peer_name = "miner.example";
        acceptor.async_accept(peer, [&](const asio::error_code& error) {
            check(!error, "accept");
            asio::async_read(peer, asio::buffer(hello), [&](const asio::error_code& e, std::size_t) {
                check(!e, "read hello");
                check(nexus_mining_noise_server_hello(responder.get(), hello.data(), reply.data()) ==
                      static_cast<int>(reply.size()), "build reply");
                write_fragments(reply, 11, [&] { read_records(); });
            });
        });

        tls::ClientOptions options;
        options.mining_noise = true;
        auto component = create_component(io, options);
        auto socket = component->get_socket_factory()->create_socket(
            Endpoint(Transport_protocol::tcp, "127.0.0.1", 0));
        connection = socket->connect(
            Endpoint(Transport_protocol::tcp, "127.0.0.1", acceptor.local_endpoint().port()),
            [&](Result::Code code, Shared_payload&& data) {
                if (code == Result::connection_ok)
                {
                    connected = true;
                    check(connection->transmit(payload) && connection->transmit(tail), "queue transmissions");
                }
                else if (code == Result::receive_ok)
                    received.insert(received.end(), data->begin(), data->end());
                else
                {
                    check(code == Result::connection_aborted && connected, "invalid record must close connection");
                    rejected = !connection->transmit(tail);
                    timer.cancel();
                }
            }, peer_name);
        check(connection != nullptr && !connection->transmit(tail), "transmit before authentication");
        timer.expires_after(std::chrono::seconds(20));
        timer.async_wait([](const asio::error_code& error) { check(bool(error), "exchange timed out"); });
        io->run();
        check(rejected && received == Payload{1, 2, 3, 4, 5}, "deliver only authenticated records before error");
        const auto endpoint = acceptor.local_endpoint();
        check(std::filesystem::exists(MiningNoiseClient::endpoint_pin_file(
                  endpoint.address(), endpoint.port(), peer_name)), "socket pins the configured hostname");
    }

    template<typename Bytes, typename Next>
    void write_fragments(const Bytes& bytes, std::size_t split, Next next)
    {
        asio::async_write(peer, asio::buffer(bytes.data(), split),
            [this, &bytes, split, next](const asio::error_code& error, std::size_t) {
                check(!error, "write first fragment");
                delay.expires_after(std::chrono::milliseconds(30));
                delay.async_wait([this, &bytes, split, next](const asio::error_code& e) {
                    check(!e, "fragment delay");
                    asio::async_write(peer, asio::buffer(bytes.data() + split, bytes.size() - split),
                        [next](const asio::error_code& remaining, std::size_t) {
                            check(!remaining, "write second fragment");
                            next();
                        });
                });
            });
    }

    void read_records()
    {
        asio::async_read(peer, asio::buffer(wire), [&](const asio::error_code& error, std::size_t) {
            check(!error, "read client records");
            std::size_t offset = 0;
            Payload result;
            for (const auto size : {std::size_t{EncryptedPacketSizes::max_plaintext}, std::size_t{37}, tail->size()})
            {
                const auto record_size = size + EncryptedPacketSizes::overhead;
                Payload record(size);
                check(nexus_mining_noise_open(responder.get(), wire.data() + offset, record_size,
                                              record.data(), record.size()) == static_cast<int>(size),
                      "authenticate client records in order");
                result.insert(result.end(), record.begin(), record.end());
                offset += record_size;
            }
            Payload expected = *payload;
            expected.insert(expected.end(), tail->begin(), tail->end());
            check(result == expected, "reassemble client payloads");

            append_record({1, 2});
            append_record({3, 4, 5});
            const auto valid_size = response.size();
            append_record({6, 7});
            if (incomplete_bytes != 0)
                response.resize(valid_size + incomplete_bytes);
            else
                response.back() ^= 1;

            if (idle_first)
            {
                delay.expires_after(std::chrono::seconds(6));
                delay.async_wait([this](const asio::error_code& e) {
                    check(!e && !rejected, "idle connection must stay open");
                    write_fragments(response, 1, [] {});
                });
            }
            else
                write_fragments(response, 1, [] {});
        });
    }

    void append_record(const Payload& plain)
    {
        const auto offset = response.size();
        const auto size = plain.size() + EncryptedPacketSizes::overhead;
        response.resize(offset + size);
        check(nexus_mining_noise_seal(responder.get(), plain.data(), plain.size(),
                                      response.data() + offset, size) == static_cast<int>(size),
              "seal server record");
    }

    std::shared_ptr<asio::io_context> io = std::make_shared<asio::io_context>();
    Tcp::acceptor acceptor{*io, {asio::ip::address_v4::loopback(), 0}};
    Tcp::socket peer{*io};
    asio::steady_timer timer{*io}, delay{*io};
    std::unique_ptr<NexusMiningNoise, decltype(&nexus_mining_noise_free)> responder{nullptr, nexus_mining_noise_free};
    MiningNoiseClient::ClientHello hello;
    MiningNoiseClient::ServerHello reply;
    Connection::Sptr connection;
    Shared_payload payload, tail;
    Payload wire, response, received;
    std::size_t incomplete_bytes;
    bool idle_first;
    bool connected = false;
    bool rejected = false;
};

void check_pin_identities()
{
    const auto first = asio::ip::make_address("127.0.0.1");
    const auto second = asio::ip::make_address("127.0.0.2");
    const auto primary = MiningNoiseClient::endpoint_pin_file(first, 9323, "Miner.example");
    check(primary == MiningNoiseClient::endpoint_pin_file(second, 9323, "miner.example"),
          "configured hostname pin must survive DNS changes");
    check(primary != MiningNoiseClient::endpoint_pin_file(second, 9323, "127.0.0.2") &&
          primary != MiningNoiseClient::endpoint_pin_file(second, 9323, "standby.example") &&
          primary != MiningNoiseClient::endpoint_pin_file(first, 8323, "miner.example"),
          "failover and other ports must not reuse the primary pin");
    const auto v6 = asio::ip::make_address_v6("fe80::1");
    const auto scoped = asio::ip::address_v6(v6.to_bytes(), 1);
    const auto other_scope = asio::ip::address_v6(v6.to_bytes(), 2);
    const auto pin = MiningNoiseClient::endpoint_pin_file(scoped, 9323, scoped.to_string());
    check(std::filesystem::path(pin).filename() == "fe80::1%1-9323.pin" &&
          pin != MiningNoiseClient::endpoint_pin_file(other_scope, 9323),
          "IPv6 pins must use and distinguish numeric scope IDs");
}

} // namespace

int main()
{
    try
    {
        const TestHome home;
        check_pin_identities();
        Exchange(home.path).start();
        Exchange(home.path, 1, true).start();
        Exchange(home.path, EncryptedPacketSizes::Prefix{}.size() + 1).start();
    }
    catch (const std::exception& error)
    {
        std::cerr << "Mining Noise socket test: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
