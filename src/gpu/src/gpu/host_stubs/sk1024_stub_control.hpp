#ifndef NEXUSMINER_GPU_HOST_STUBS_SK1024_STUB_CONTROL_HPP
#define NEXUSMINER_GPU_HOST_STUBS_SK1024_STUB_CONTROL_HPP

// Integration-test control interface for the cuda_sk1024_hash stub.

#include <LLC/types/uint1024.h>
#include <cstdint>

namespace nexusminer {
namespace gpu {

// Set to the 0-based call number that should return a winner.
// -1 (default) means the stub never returns a credited win.
extern int  stub_sk1024_win_on_call;

// If true AND the current call == stub_sk1024_win_on_call, the stub
// simulates a keccak (CPU-revalidation) mismatch instead of crediting
// a real winner.
extern bool stub_sk1024_keccak_mismatch;

// Reset all control variables and the call counter to their default
// (never-win / no-mismatch) state.  Call between subtests.
void stub_sk1024_reset();

struct Sk1024_uploads
{
    int block_count = 0;
    int target_count = 0;
    uint1024_t target{};
};

void stub_sk1024_pause_first_hashes(int count);
bool stub_sk1024_wait_for_paused_hash(int call);
// Release all gated calls up to and including this zero-based call number.
void stub_sk1024_release_hash(int call);
Sk1024_uploads stub_sk1024_uploads();
void stub_cuda_set_device_count(std::uint32_t count);

}  // namespace gpu
}  // namespace nexusminer

#endif  // NEXUSMINER_GPU_HOST_STUBS_SK1024_STUB_CONTROL_HPP
