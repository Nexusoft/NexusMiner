#include "network/noise/mining_noise_client.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <utility>

namespace {

using nexusminer::network::noise::EncryptedPacketSizes;
using nexusminer::network::noise::MiningNoiseClient;

void check(bool success, const char* expression)
{
    if (!success) {
        std::cerr << "Noise interoperability check failed: " << expression << '\n';
        std::exit(EXIT_FAILURE);
    }
}

#define CHECK(expression) check((expression), #expression)

using Session = std::unique_ptr<NexusMiningNoise, decltype(&nexus_mining_noise_free)>;
using Identity = std::unique_ptr<NexusMiningNoiseIdentity, decltype(&nexus_mining_noise_identity_free)>;

Identity load_identity(const char* path)
{
    NexusMiningNoiseIdentity* raw = nullptr;
    CHECK(nexus_mining_noise_identity_load(path, &raw) == 0);
    return Identity{raw, nexus_mining_noise_identity_free};
}

Session handshake(MiningNoiseClient& client, MiningNoiseClient::Lane lane,
                  const Identity& identity, MiningNoiseClient::ServerKey& key)
{
    NexusMiningNoise* raw = nullptr;
    CHECK(nexus_mining_noise_server_from_identity(static_cast<std::uint8_t>(lane), identity.get(), &raw) == 0);
    Session server{raw, nexus_mining_noise_free};
    MiningNoiseClient::ClientHello hello;
    MiningNoiseClient::ServerHello reply;
    CHECK(client.start(hello) == static_cast<int>(hello.size()));
    CHECK(nexus_mining_noise_server_hello(server.get(), hello.data(), reply.data()) ==
          static_cast<int>(reply.size()));
    CHECK(client.finish(reply, key) == static_cast<int>(key.size()));
    return server;
}

void check_missing_session(MiningNoiseClient& client, const std::string& pin_file, int error)
{
    MiningNoiseClient::ClientHello hello{};
    MiningNoiseClient::ServerHello reply{};
    MiningNoiseClient::ServerKey key{};
    CHECK(client.start(hello) == error);
    CHECK(client.finish(reply, key) == error);
    CHECK(client.verify_or_pin(pin_file) == error);
    const std::vector<std::uint8_t> input{1};
    std::vector<std::uint8_t> output{2};
    CHECK(client.seal(input, output) == error);
    CHECK(output.empty());
    output.push_back(2);
    CHECK(client.open(input, output) == error);
    CHECK(output.empty());
}

void run_lane(MiningNoiseClient::Lane lane, const std::filesystem::path& directory)
{
    std::filesystem::current_path(directory);
    auto identity = load_identity("node.key");
    const std::string pin_file = "node.pin";
    MiningNoiseClient::ServerKey expected_key;
    CHECK(nexus_mining_noise_identity_public_key(identity.get(), expected_key.data()) ==
          static_cast<int>(expected_key.size()));
    MiningNoiseClient client(lane);
    MiningNoiseClient::ServerKey key;
    auto server = handshake(client, lane, identity, key);
    CHECK(key == expected_key);

    const std::vector<std::uint8_t> genesis(32, 0x4e);
    const std::string rejected_pin = "rejected.pin";
    MiningNoiseClient rejected(lane);
    MiningNoiseClient::ServerKey received_key;
    auto rejected_server = handshake(rejected, lane, identity, received_key);
    CHECK(received_key == key);
    auto required_key = received_key;
    required_key[0] ^= 1;
    CHECK(rejected.verify_or_pin(rejected_pin, &required_key) == NEXUS_NOISE_IDENTITY);
    CHECK(!std::filesystem::exists(rejected_pin));
    std::vector<std::uint8_t> rejected_record{1};
    CHECK(rejected.seal(genesis, rejected_record) == NEXUS_NOISE_STATE);
    CHECK(rejected_record.empty());

    std::vector<std::uint8_t> record;
    CHECK(client.seal(genesis, record) == NEXUS_NOISE_STATE);
    CHECK(record.empty());
    CHECK(client.verify_or_pin(pin_file, &expected_key) == 1);
    CHECK(client.seal(genesis, record) == static_cast<int>(genesis.size()) + EncryptedPacketSizes::overhead);
    EncryptedPacketSizes::Prefix prefix;
    std::copy_n(record.begin(), prefix.size(), prefix.begin());
    CHECK(EncryptedPacketSizes::from_prefix(prefix) == static_cast<int>(record.size()));
    CHECK(EncryptedPacketSizes::from_prefix({0xff, 0xff}) == NEXUS_NOISE_SIZE);

    std::vector<std::uint8_t> plain(genesis.size());
    CHECK(nexus_mining_noise_open(server.get(), record.data(), record.size(),
                                  plain.data(), plain.size()) == static_cast<int>(genesis.size()));
    CHECK(plain == genesis);

    MiningNoiseClient other(lane);
    MiningNoiseClient::ServerKey other_key;
    CHECK(std::filesystem::remove("node.key"));
    auto other_server = handshake(other, lane, identity, other_key);
    CHECK(!std::filesystem::exists("node.key"));
    MiningNoiseClient transferable(lane);
    auto move_server = handshake(transferable, lane, identity, received_key);
    CHECK(received_key == key);
    CHECK(transferable.verify_or_pin(pin_file) == 0);
    identity.reset();
    CHECK(other_key == key);
    CHECK(other.verify_or_pin(pin_file) == 0);
    std::vector<std::uint8_t> other_record;
    CHECK(other.seal(genesis, other_record) == static_cast<int>(record.size()));
    CHECK(other_record != record);
    CHECK(nexus_mining_noise_open(other_server.get(), record.data(), record.size(),
                                  plain.data(), plain.size()) == NEXUS_NOISE_CRYPTO);

    const std::vector<std::uint8_t> packet(EncryptedPacketSizes::max_plaintext, 0x28);
    record.resize(packet.size() + EncryptedPacketSizes::overhead);
    CHECK(nexus_mining_noise_seal(server.get(), packet.data(), packet.size(),
                                  record.data(), record.size()) == static_cast<int>(record.size()));
    CHECK(client.open(record, plain) == static_cast<int>(packet.size()));
    CHECK(plain == packet);
    CHECK(client.open(record, plain) == NEXUS_NOISE_CRYPTO);
    CHECK(plain.empty());

    MiningNoiseClient replacement(lane);
    auto replacement_identity = load_identity("node.key");
    auto replacement_server = handshake(replacement, lane, replacement_identity, other_key);
    CHECK(other_key != key);
    CHECK(replacement.verify_or_pin(pin_file) == NEXUS_NOISE_IDENTITY);
    CHECK(replacement.seal(genesis, record) == NEXUS_NOISE_STATE);

    MiningNoiseClient moved(std::move(transferable));
    check_missing_session(transferable, pin_file, NEXUS_NOISE_STATE);
    CHECK(moved.seal(genesis, record) == static_cast<int>(genesis.size()) + EncryptedPacketSizes::overhead);
    plain.resize(genesis.size());
    CHECK(nexus_mining_noise_open(move_server.get(), record.data(), record.size(),
                                  plain.data(), plain.size()) == static_cast<int>(genesis.size()));
    CHECK(plain == genesis);

    MiningNoiseClient assigned(lane);
    assigned = std::move(moved);
    check_missing_session(moved, pin_file, NEXUS_NOISE_STATE);
    CHECK(assigned.seal(genesis, record) == static_cast<int>(genesis.size()) + EncryptedPacketSizes::overhead);
    CHECK(nexus_mining_noise_open(move_server.get(), record.data(), record.size(),
                                  plain.data(), plain.size()) == static_cast<int>(genesis.size()));
    CHECK(plain == genesis);
}

} // namespace

int main(int argc, char** argv)
{
    CHECK(argc == 2);
    const auto parent = std::filesystem::absolute(argv[1]);
    const auto legacy = parent / "legacy";
    const auto stateless = parent / "stateless";
    CHECK(std::filesystem::create_directory(legacy));
    CHECK(std::filesystem::create_directory(stateless));
    run_lane(MiningNoiseClient::Lane::legacy, legacy);
    run_lane(MiningNoiseClient::Lane::stateless, stateless);
    MiningNoiseClient invalid(static_cast<MiningNoiseClient::Lane>(0));
    check_missing_session(invalid, (parent / "invalid.pin").string(), NEXUS_NOISE_ARGUMENT);
}
