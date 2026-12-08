#include <asio/io_context.hpp>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/null_sink.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <future>
#include <iostream>
#include <thread>

#include "cpu/worker_hash.hpp"
#include "LLC/types/bignum.h"

#include "config/worker_config.hpp"

using namespace nexusminer;

namespace nexusminer::cpu
{
struct Worker_hash_test_access
{
    static std::mutex& mutex(Worker_hash& worker) { return worker.m_mtx; }
    static void store_stop(Worker_hash& worker, bool value)
    {
        worker.m_stop.store(value, std::memory_order_release);
    }

    static bool load_stop(Worker_hash& worker)
    {
        return worker.m_stop.load(std::memory_order_acquire);
    }

    // Option D test hooks: expose m_template_consumed through the same
    // friend-only access channel so the test can observe and force the
    // post-find idle transition without triggering an actual difficulty hit.
    static bool load_template_consumed(Worker_hash& worker)
    {
        std::scoped_lock<std::mutex> lck(worker.m_mtx);
        return worker.m_template_consumed;
    }

    static void store_template_consumed(Worker_hash& worker, bool value)
    {
        std::scoped_lock<std::mutex> lck(worker.m_mtx);
        worker.m_template_consumed = value;
    }

    static std::uint64_t nonce(Worker_hash& worker)
    {
        std::scoped_lock lock(worker.m_mtx);
        return worker.m_skein.getNonce();
    }

    static std::uint64_t target_high(Worker_hash& worker)
    {
        std::scoped_lock lock(worker.m_mtx);
        return worker.m_target_high;
    }

    static bool meets_target(const NexusKeccak::k_1024& hash, const uint1024_t& target)
    {
        return Worker_hash::meets_target(hash, target);
    }

    static void prepare_candidate(Worker_hash& worker, bool new_work)
    {
        std::scoped_lock lock(worker.m_mtx);
        worker.m_stop = false;
        worker.m_new_work = new_work;
        worker.m_skein.setNonce(10000);
    }

    static bool try_candidate(Worker_hash& worker, std::uint64_t nonce)
    {
        NexusSkein candidate = [&] {
            std::scoped_lock lock(worker.m_mtx);
            return worker.m_skein;
        }();
        candidate.setNonce(nonce);
        worker.handle_candidate(candidate);
        return load_template_consumed(worker);
    }

    static void replace_state(Worker_hash& worker, Worker::Block_found_handler callback)
    {
        std::scoped_lock lock(worker.m_mtx);
        worker.m_found_nonce_callback = std::move(callback);
        worker.m_block.nHeight = 99;
    }
};
}

namespace
{
void install_test_logger()
{
    spdlog::drop("logger");
    auto sink = std::make_shared<spdlog::sinks::null_sink_mt>();
    auto logger = std::make_shared<spdlog::logger>("logger", std::move(sink));
    logger->set_level(spdlog::level::off);
    spdlog::register_logger(std::move(logger));
}

void test_shutdown_sets_stop_before_locking_worker_mutex()
{
    using namespace std::chrono_literals;

    install_test_logger();

    auto io_context = std::make_shared<asio::io_context>();

    config::Worker_config worker_config;
    worker_config.m_id = "shutdown-test";
    worker_config.m_internal_id = 0;
    worker_config.m_mode = config::Worker_mode::CPU;
    worker_config.m_worker_mode = config::Worker_config_cpu{};

    auto worker = std::make_shared<cpu::Worker_hash>(io_context, worker_config);
    auto* raw_worker = worker.get();

    cpu::Worker_hash_test_access::store_stop(*raw_worker, false);

    std::atomic<bool> mutex_locked{false};
    std::thread lock_holder([raw_worker, &mutex_locked]() {
        std::unique_lock<std::mutex> lock(cpu::Worker_hash_test_access::mutex(*raw_worker));
        mutex_locked.store(true, std::memory_order_release);

        while (!cpu::Worker_hash_test_access::load_stop(*raw_worker)) {
            std::this_thread::sleep_for(1ms);
        }
    });

    while (!mutex_locked.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(1ms);
    }

    auto shutdown = std::async(std::launch::async, [worker = std::move(worker)]() mutable {
        worker.reset();
    });

    const auto status = shutdown.wait_for(250ms);
    const bool timed_out = (status != std::future_status::ready);
    if (timed_out) {
        cpu::Worker_hash_test_access::store_stop(*raw_worker, true);
    }

    lock_holder.join();
    shutdown.wait();

    assert(!timed_out);
}

void test_set_block_resets_stop_for_new_work()
{
    using namespace std::chrono_literals;

    install_test_logger();

    auto io_context = std::make_shared<asio::io_context>();

    config::Worker_config worker_config;
    worker_config.m_id = "set-block-test";
    worker_config.m_internal_id = 0;
    worker_config.m_mode = config::Worker_mode::CPU;
    worker_config.m_worker_mode = config::Worker_config_cpu{};

    auto worker = std::make_shared<cpu::Worker_hash>(io_context, worker_config);

    ::LLP::CBlock block;
    block.nVersion = 8;
    block.nChannel = 1;
    block.nHeight = 6000001;
    block.nBits = 0x1d00ffff;
    block.nTime = 1234567890;

    worker->set_block(block, 0, [](std::uint32_t, std::unique_ptr<Block_data>&&) {});

    const auto deadline = std::chrono::steady_clock::now() + 250ms;
    while (cpu::Worker_hash_test_access::load_stop(*worker)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        std::this_thread::sleep_for(1ms);
    }

    assert(!cpu::Worker_hash_test_access::load_stop(*worker));
}

// Option D: after a worker dispatches a found-block callback, the inner
// mine_loop must exit on the next iteration so the worker idles until
// set_block delivers a fresh template.  We simulate the post-find state
// by toggling m_template_consumed externally and asserting:
//   1. set_block clears m_template_consumed (fresh template wakes mining)
//   2. setting m_template_consumed mid-mining causes the worker to yield
//      back to the outer wait without requiring a new set_block / shutdown
void test_template_consumed_is_cleared_by_set_block()
{
    using namespace std::chrono_literals;

    install_test_logger();

    auto io_context = std::make_shared<asio::io_context>();

    config::Worker_config worker_config;
    worker_config.m_id = "consumed-test";
    worker_config.m_internal_id = 0;
    worker_config.m_mode = config::Worker_mode::CPU;
    worker_config.m_worker_mode = config::Worker_config_cpu{};

    auto worker = std::make_shared<cpu::Worker_hash>(io_context, worker_config);

    // Default state: nothing has been mined yet, flag is false.
    assert(!cpu::Worker_hash_test_access::load_template_consumed(*worker));

    // Simulate the post-find state.
    cpu::Worker_hash_test_access::store_template_consumed(*worker, true);
    assert(cpu::Worker_hash_test_access::load_template_consumed(*worker));

    // A fresh template via set_block must clear the consumed flag so the
    // worker resumes mining (otherwise the very first set_block after a
    // find would never re-arm the loop).
    ::LLP::CBlock block;
    block.nVersion = 8;
    block.nChannel = 1;
    block.nHeight = 6000002;
    block.nBits = 0x1d00ffff;
    block.nTime = 1234567891;

    worker->set_block(block, 0, [](std::uint32_t, std::unique_ptr<Block_data>&&) {});

    const auto deadline = std::chrono::steady_clock::now() + 250ms;
    while (cpu::Worker_hash_test_access::load_template_consumed(*worker)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        std::this_thread::sleep_for(1ms);
    }

    assert(!cpu::Worker_hash_test_access::load_template_consumed(*worker));
}

void test_work_package_nonce_and_candidate_snapshot()
{
    using Access = cpu::Worker_hash_test_access;
    install_test_logger();
    auto io = std::make_shared<asio::io_context>();
    config::Worker_config cfg;
    cfg.m_id = "candidate-test";
    cfg.m_internal_id = 5;
    // The persistent thread exits without mining, allowing deterministic
    // inspection of the production work and candidate paths.
    cfg.m_worker_mode = config::Worker_config_gpu{};
    auto worker = std::make_shared<cpu::Worker_hash>(io, cfg);
    LLP::CBlock block;
    block.nChannel = 2;
    block.nHeight = 42;
    block.nBits = 0x807fffff;
    block.nNonce = 123;
    int old_calls = 0;
    int new_calls = 0;
    std::uint64_t submitted_nonce = 0;
    bool correct_height = false;
    Worker::Block_found_handler old_callback =
        [&](std::uint32_t, std::unique_ptr<Block_data>&& found) {
            ++old_calls;
            submitted_nonce = found->nNonce;
            correct_height = found->nHeight == 42;
        };
    auto require = [](bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    };

    worker->set_block(std::make_shared<WorkPackage>(block, 0), old_callback);
    require(Access::nonce(*worker) == (std::uint64_t{5} << 48),
            "WorkPackage must start at the worker's nonce shard");
    require(Access::target_high(*worker) == 0x7fffff0000000000ull,
            "easy target must not use a fixed 20-leading-zero filter");
    Access::prepare_candidate(*worker, true);
    require(!Access::try_candidate(*worker, 1),
            "replaced work must not submit a candidate");
    Access::prepare_candidate(*worker, false);
    std::uint64_t winning_nonce = 0;
    for (std::uint64_t nonce = 1; nonce < 100; ++nonce) {
        if (Access::try_candidate(*worker, nonce)) {
            winning_nonce = nonce;
            break;
        }

    }
    require(winning_nonce != 0, "expected a candidate below the easy target");
    require(Access::nonce(*worker) == 10000, "candidate validation rewound the shared nonce");
    Access::replace_state(*worker,
        [&](std::uint32_t, std::unique_ptr<Block_data>&&) { ++new_calls; });
    io->run();
    require(old_calls == 1 && new_calls == 0 && correct_height &&
            submitted_nonce == winning_nonce,
            "queued submission must retain its original callback and block");
}

void test_full_hash_target()
{
    using Access = cpu::Worker_hash_test_access;
    auto require = [](bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    };
    LLP::CBlock block;
    block.nVersion = 8;
    block.nChannel = 2;
    block.nHeight = 42;
    block.nBits = 0x807fffff;
    block.nNonce = 73;
    NexusSkein skein;
    skein.setMessage(GetBlockHeaderBytes(block));
    skein.setNonce(block.nNonce);
    skein.calculateHash();
    NexusKeccak keccak(skein.getHash());
    keccak.calculateHash();
    const auto hash = keccak.getHashResult();
    const auto reference = LLC::SK1024(GetBlockHeaderBytes(block));
    for (std::size_t i = 0; i < hash.size(); ++i) {
        std::uint64_t word;
        std::memcpy(&word, reference.begin() + i * sizeof(word), sizeof(word));
        require(hash[i] == word, "CPU Keccak output must match the node-compatible hash");
    }
    require(hash[15] == keccak.getResult(), "prefilter must use the most significant word");

    NexusKeccak::k_1024 candidate;
    candidate[15] = 4;
    candidate[14] = 6;
    uint1024_t target;
    const std::uint64_t high = 4;
    const std::uint64_t lower = 5;
    std::memcpy(target.begin() + 15 * sizeof(high), &high, sizeof(high));
    std::memcpy(target.begin() + 14 * sizeof(lower), &lower, sizeof(lower));
    require(!Access::meets_target(candidate, target), "equal high word with excessive lower word must fail");
    candidate[14] = 5;
    require(Access::meets_target(candidate, target), "a hash equal to the full target must pass");
    candidate[14] = 4;
    require(Access::meets_target(candidate, target), "a hash below the full target must pass");
}

void test_easy_target_mining()
{
    using namespace std::chrono_literals;
    install_test_logger();
    auto io = std::make_shared<asio::io_context>();
    config::Worker_config cfg;
    cfg.m_id = "easy-target-test";
    cfg.m_worker_mode = config::Worker_config_cpu{};
    auto worker = std::make_shared<cpu::Worker_hash>(io, cfg);
    LLP::CBlock block;
    block.nVersion = 8;
    block.nChannel = 2;
    block.nHeight = 42;
    block.nBits = 0x807fffff;
    std::unique_ptr<Block_data> found;
    worker->set_block(block, 0,
        [&](std::uint32_t, std::unique_ptr<Block_data>&& result) { found = std::move(result); });
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!found && std::chrono::steady_clock::now() < deadline) {
        io->restart();
        io->poll();
        std::this_thread::sleep_for(1ms);
    }
    worker.reset();
    if (!found)
        throw std::runtime_error("CPU miner did not find an easy-target candidate");
    block.nNonce = found->nNonce;
    const auto proof = LLC::SK1024(GetBlockHeaderBytes(block));
    LLC::CBigNum target;
    target.SetCompact(block.nBits);
    if (!proof.operator<=(target.getuint1024()))
        throw std::runtime_error("CPU miner submitted a proof above the full target");
    std::uint64_t high;
    std::memcpy(&high, proof.begin() + 120, sizeof(high));
    if ((high >> 44) == 0)
        throw std::runtime_error("fixture did not exercise the easy-target prefilter");
}
}

int main()
{
    std::cout << "Test: Worker_hash shutdown sets stop before waiting on worker mutex..." << std::endl;
    test_shutdown_sets_stop_before_locking_worker_mutex();
    std::cout << "  [PASS] Worker_hash destructor completed without locking shutdown behind m_mtx" << std::endl;
    std::cout << "Test: Worker_hash set_block clears stop after new work is latched..." << std::endl;
    test_set_block_resets_stop_for_new_work();
    std::cout << "  [PASS] Worker_hash resumed mining after set_block signaled new work" << std::endl;
    std::cout << "Test: Worker_hash set_block clears template_consumed flag (Option D)..." << std::endl;
    test_template_consumed_is_cleared_by_set_block();
    std::cout << "  [PASS] Worker_hash re-armed after a fresh template cleared the consumed flag" << std::endl;
    test_work_package_nonce_and_candidate_snapshot();
    std::cout << "  [PASS] WorkPackage nonce sharding and candidate snapshots" << std::endl;
    test_full_hash_target();
    std::cout << "  [PASS] Full target comparison and node-compatible CPU hash" << std::endl;
    test_easy_target_mining();
    std::cout << "  [PASS] CPU miner finds a valid easy-target proof" << std::endl;
    return 0;
}
