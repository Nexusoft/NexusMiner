#include "network/noise/mining_noise_client.hpp"

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace nexusminer::network::noise {

std::string MiningNoiseClient::endpoint_pin_file(const std::string& numeric_address, std::uint16_t port)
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
    if (numeric_address.find_first_not_of("0123456789abcdefABCDEF.:%") != std::string::npos ||
        numeric_address.empty())
        throw std::runtime_error("Invalid numeric mining Noise endpoint");
    return (directory / (numeric_address + "-" + std::to_string(port) + ".pin")).string();
}

std::string MiningNoiseClient::key_hex(const ServerKey& key)
{
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(key.size() * 2);
    for (const auto byte : key)
    {
        hex.push_back(digits[byte >> 4]);
        hex.push_back(digits[byte & 0x0f]);
    }
    return hex;
}

MiningNoiseClient::MiningNoiseClient(Lane lane)
{
    NexusMiningNoise* session = nullptr;
    m_error = nexus_mining_noise_client(static_cast<std::uint8_t>(lane), &session);
    m_session.reset(session);
    // Keep the null-session fallback negative if ownership is moved away.
    if (m_error == 0)
        m_error = NEXUS_NOISE_STATE;
}

int MiningNoiseClient::start(ClientHello& hello)
{
    return m_session ? nexus_mining_noise_client_hello(m_session.get(), hello.data()) : m_error;
}

int MiningNoiseClient::finish(const ServerHello& hello, ServerKey& key)
{
    return m_session ? nexus_mining_noise_client_finish(m_session.get(), hello.data(), key.data()) : m_error;
}

int MiningNoiseClient::verify_or_pin(const std::string& pin_file, const ServerKey* required)
{
    if (!m_session)
        return m_error;
    if (pin_file.find('\0') != std::string::npos)
        return NEXUS_NOISE_ARGUMENT;
    return nexus_mining_noise_client_pin(m_session.get(), pin_file.c_str(),
                                       required ? required->data() : nullptr);
}

int MiningNoiseClient::seal(const std::vector<std::uint8_t>& data, std::vector<std::uint8_t>& record)
{
    if (!m_session) {
        if (&data != &record)
            record.clear();
        return m_error;
    }
    if (&data == &record)
        return NEXUS_NOISE_ARGUMENT;
    record.clear();
    if (data.empty() || data.size() > EncryptedPacketSizes::max_plaintext)
        return NEXUS_NOISE_SIZE;
    record.resize(data.size() + EncryptedPacketSizes::overhead);
    const auto size = nexus_mining_noise_seal(m_session.get(), data.data(), data.size(),
                                             record.data(), record.size());
    if (size < 0)
        record.clear();
    return size;
}

int MiningNoiseClient::open(const std::vector<std::uint8_t>& record, std::vector<std::uint8_t>& data)
{
    if (!m_session) {
        if (&record != &data)
            data.clear();
        return m_error;
    }
    if (&record == &data)
        return NEXUS_NOISE_ARGUMENT;
    data.resize(EncryptedPacketSizes::max_plaintext);
    const std::uint8_t empty = 0;
    const auto size = nexus_mining_noise_open(m_session.get(), record.empty() ? &empty : record.data(),
                                             record.size(), data.data(), data.size());
    data.resize(size < 0 ? 0 : static_cast<std::size_t>(size));
    return size;
}

} // namespace nexusminer::network::noise
