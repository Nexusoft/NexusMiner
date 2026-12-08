#include "network/noise/mining_noise_client.hpp"

#include <asio/ip/address.hpp>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <openssl/sha.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace nexusminer::network::noise {

std::string MiningNoiseClient::endpoint_pin_file(const asio::ip::address& address, std::uint16_t port,
                                                 std::string_view peer_name)
{
    const char* home = std::getenv("HOME");
    if (!home || !std::filesystem::path(home).is_absolute())
        throw std::runtime_error("HOME must be an absolute path for mining Noise pins");
    const auto directory = std::filesystem::path(home) / ".nexusminer-noise";
    if (::mkdir(directory.c_str(), 0700) != 0 && errno != EEXIST)
        throw std::runtime_error("Cannot create the mining Noise pin directory");
    struct stat info{};
    if (::lstat(directory.c_str(), &info) != 0 || !S_ISDIR(info.st_mode) ||
        info.st_uid != ::geteuid() || (info.st_mode & 0077) != 0)
        throw std::runtime_error("Mining Noise pin directory must be private and user-owned");

    asio::error_code parse_error;
    if (!peer_name.empty())
        asio::ip::make_address(peer_name, parse_error);

    std::string identity;
    if (parse_error)
    {
        // Hash the case-insensitive name so even a maximum-length hostname fits in one filename.
        std::string hostname(peer_name);
        for (auto& c : hostname)
            if (c >= 'A' && c <= 'Z')
                c += 'a' - 'A';
        ServerKey digest;
        static_assert(SHA256_DIGEST_LENGTH == std::tuple_size_v<ServerKey>);
        if (!SHA256(reinterpret_cast<const unsigned char*>(hostname.data()), hostname.size(), digest.data()))
            throw std::runtime_error("Cannot hash the configured mining Noise hostname");
        identity = "dns-" + key_hex(digest);
    }
    else if (address.is_v6())
    {
        const auto v6 = address.to_v6();
        identity = asio::ip::address_v6(v6.to_bytes()).to_string();
        if (v6.scope_id() != 0)
            identity += "%" + std::to_string(v6.scope_id());
    }
    else
        identity = address.to_string();

    return (directory / (identity + "-" + std::to_string(port) + ".pin")).string();
}

} // namespace nexusminer::network::noise
