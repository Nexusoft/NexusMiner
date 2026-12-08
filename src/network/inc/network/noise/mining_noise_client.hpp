#ifndef NEXUSMINER_NETWORK_NOISE_MINING_NOISE_CLIENT_HPP
#define NEXUSMINER_NETWORK_NOISE_MINING_NOISE_CLIENT_HPP

#include "nexus_mining_noise.h"
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace asio::ip { class address; }

namespace nexusminer::network::noise {

class EncryptedPacketSizes {
public:
    using Prefix = std::array<std::uint8_t, NEXUS_NOISE_PREFIX_BYTES>;
    static constexpr auto max_plaintext = NEXUS_NOISE_MAX_PLAINTEXT;
    static constexpr auto overhead = NEXUS_NOISE_PREFIX_BYTES + NEXUS_NOISE_TAG_BYTES;

    static int from_prefix(const Prefix& prefix)
    {
        return nexus_mining_noise_record_size(prefix.data());
    }
};

class MiningNoiseClient {
public:
    enum class Lane : std::uint8_t {
        legacy = NEXUS_NOISE_LEGACY,
        stateless = NEXUS_NOISE_STATELESS
    };
    using ClientHello = std::array<std::uint8_t, NEXUS_NOISE_CLIENT_HELLO_BYTES>;
    using ServerHello = std::array<std::uint8_t, NEXUS_NOISE_SERVER_HELLO_BYTES>;
    using ServerKey = std::array<std::uint8_t, NEXUS_NOISE_KEY_BYTES>;

    explicit MiningNoiseClient(Lane lane);
    int start(ClientHello& hello);
    int finish(const ServerHello& hello, ServerKey& key);
    int verify_or_pin(const std::string& pin_file, const ServerKey* required = nullptr);
    int seal(const std::vector<std::uint8_t>& data, std::vector<std::uint8_t>& record);
    int open(const std::vector<std::uint8_t>& record, std::vector<std::uint8_t>& data);
    static std::string endpoint_pin_file(const asio::ip::address& address, std::uint16_t port,
                                         std::string_view peer_name = {});
    static std::string key_hex(const ServerKey& key);

private:
    std::unique_ptr<NexusMiningNoise, decltype(&nexus_mining_noise_free)> m_session{
        nullptr, nexus_mining_noise_free};
    int m_error;
};

} // namespace nexusminer::network::noise
#endif
