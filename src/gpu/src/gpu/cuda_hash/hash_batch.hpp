#pragma once

#include <cstdint>
#include <limits>

namespace nexusminer::gpu
{

enum class Hash_candidate { valid, partial, mismatch };

inline Hash_candidate classify_hash(const std::uint64_t* hash, const std::uint64_t* target)
{
    if (hash[15] > target[15])
        return Hash_candidate::mismatch;
    if (hash[15] < target[15])
        return Hash_candidate::valid;
    for (int i = 14; i >= 0; --i)
    {
        if (hash[i] < target[i])
            return Hash_candidate::valid;
        if (hash[i] > target[i])
            return Hash_candidate::partial;
    }
    return Hash_candidate::valid;
}

// Search reports the earliest matching offset or UINT32_MAX when there is none.
// A high-word match can fail the full target, so search the remaining range.
template <typename Search, typename Verify>
bool process_hash_batch(std::uint64_t& nonce, std::uint64_t& hashes_done,
                        std::uint32_t throughput, std::uint32_t* mismatches,
                        Search search, Verify verify)
{
    const std::uint64_t first_nonce = nonce;
    std::uint32_t searched = 0;
    while (searched < throughput)
    {
        const auto offset = search(first_nonce + searched, throughput - searched);
        if (offset == std::numeric_limits<std::uint32_t>::max())
            break;
        const auto candidate_offset = searched + offset;
        nonce = first_nonce + candidate_offset;
        switch (verify())
        {
        case Hash_candidate::valid:
            hashes_done = static_cast<std::uint64_t>(candidate_offset) + 1;
            return true;
        case Hash_candidate::mismatch:
            nonce = first_nonce;
            hashes_done = 0;
            if (mismatches)
                ++*mismatches;
            return false;
        case Hash_candidate::partial:
            searched = candidate_offset + 1;
            break;
        }
    }
    nonce = first_nonce + throughput;
    hashes_done = throughput;
    return false;
}

}
