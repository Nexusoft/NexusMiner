# Building NexusMiner

This guide covers building NexusMiner on all supported platforms.

## Prerequisites

### Ubuntu/Debian

```bash
# Required for all builds
sudo apt-get update
sudo apt-get install -y build-essential cmake git libssl-dev

# Required for Prime mining
sudo apt-get install -y libboost-all-dev libgmp-dev

# Required for CUDA (Nvidia GPU mining)
# Install CUDA Toolkit from https://developer.nvidia.com/cuda-downloads

# Required for AMD GPU Prime mining
# Install the ROCm/HIP development toolkit
```

### Windows

* **OpenSSL**: Download and run [OpenSSL installer](https://slproweb.com/products/Win32OpenSSL.html)
* **GMP or MPIR** (required for WITH_PRIME): Install GMP with vcpkg, or download and build [MPIR](http://www.mpir.org/). For MPIR, copy gmp*.lib and mpir.lib to NexusMiner/libs
* **Boost** (required for WITH_PRIME): Download from [Boost](https://www.boost.org/users/download/) and extract to `C:\boost`
* **Visual Studio** or **MinGW** with CMake

**Note:** The release workflow uses vcpkg's GMP with MSVC. NOMINMAX and _CRT_SECURE_NO_WARNINGS are set automatically by the build system.

## Clone and Checkout

```bash
git clone https://github.com/NamecoinGithub/NexusMiner.git
cd NexusMiner
```

This checks out the default `MINER` branch. To build a published version,
use its exact tag from the [releases page](https://github.com/NamecoinGithub/NexusMiner/releases),
for example `git switch --detach NexusMiner-1.5.2`.

## Build Options

The following CMake options control which features are built:

| Option | Default | Description |
|--------|---------|-------------|
| `WITH_PRIME` | OFF | Prime mining (requires Boost + GMP/MPIR) |
| `WITH_GPU_CUDA` | OFF | Nvidia GPU mining (requires CUDA Toolkit) |
| `WITH_GPU_AMD` | OFF | AMD GPU mining (requires HIP + ROCm) |
| `WITH_GPU_HOST_STUBS` | OFF | Host-side GPU tests without CUDA; not a mining build |
| `NEXUSMINER_STATIC_OPENSSL` | ON (OFF on macOS) | Link OpenSSL statically |

Explicitly requested CUDA or Prime support requires its build dependencies;
configuration fails rather than producing a binary without that support.

### Building GPU support without a GPU

A Linux build machine does not need a GPU or a loaded NVIDIA/AMD GPU driver
to compile GPU code. It does need the development toolkit for each backend
being built: CUDA Toolkit (including `nvcc`) for NVIDIA, or ROCm/HIP (including
the ROCm Clang compiler) for AMD. Install toolkit/development packages rather
than driver-bundling metapackages if the machine has no GPU.

On a GPU-less NVIDIA build host, specify an architecture at configure time so
CMake does not need to detect a GPU, for example
`-DCMAKE_CUDA_ARCHITECTURES=75`. The default CUDA architecture list is 61, 75,
80, 86, 89 and 90; the installed toolkit must support every selected target.
All CUDA targets, including the final device link, use the configured list.
AMD builds may likewise need an explicit target architecture supported by the installed ROCm compiler.
AMD Prime support remains experimental; AMD hash mining is not supported.

Compilation and host-only tests do **not** demonstrate GPU mining works. To
verify a Linux GPU release, run it on a machine with a supported GPU, a
compatible driver and runtime libraries, and test the intended mining channel
against a compatible node. Toolkit/driver compatibility and the recipient's GPU
architecture also matter. The `gpu-host-stubs` preset does not build real
GPU kernels and is not a GPU-mining release.

CUDA Hash supports one worker per device, with device indices 0 through 7.
Duplicate Hash workers on one device are rejected because the backend shares
device buffers and constants. The host-stub Hash integration test verifies
that rotating work does not overwrite constants during an active kernel or
credit stale results to replacement work.

## Build Commands

Run these commands from the repository root. Each variant uses a separate build directory.

### CPU Prime only
```bash
cmake -S . -B build/cpu-prime -DCMAKE_BUILD_TYPE=Release -DWITH_PRIME=ON
cmake --build build/cpu-prime --parallel --config Release
```

### Nvidia GPU + Prime
```bash
cmake -S . -B build/cuda-prime -DCMAKE_BUILD_TYPE=Release -DWITH_GPU_CUDA=ON -DWITH_PRIME=ON
cmake --build build/cuda-prime --parallel --config Release
```

### AMD GPU + Prime (experimental)
```bash
cmake -S . -B build/amd-prime -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_BUILD_TYPE=Release -DWITH_GPU_AMD=ON -DWITH_PRIME=ON
cmake --build build/amd-prime --parallel --config Release
```

### Hash channel only (no Prime, no GPU)
```bash
cmake -S . -B build/cpu-hash -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu-hash --parallel --config Release
```

## CMake Presets

Presets require CMake 3.25 or newer. Install Ninja for presets other than
`windows-msvc`. Use `cmake --preset <name>` to configure and
`cmake --build --preset <name>` to build.

### Available Presets

| Preset | Description |
|--------|-------------|
| `debug` | Debug build with compile commands export |
| `release` | Standard release build |
| `gpu-cuda` | Release with CUDA GPU support |
| `gpu-cuda-prime` | Release with CUDA GPU and PRIME support |
| `gpu-host-stubs` | Host-side GPU tests without a CUDA toolkit |
| `tsan` | Debug build with ThreadSanitizer |
| `windows-msvc` | Windows build with MSVC (Windows only) |
| `windows-mingw-cross` | Linux-hosted Windows cross build (MinGW-w64, PRIME enabled) |
| `macos` | macOS build with dynamic OpenSSL (macOS only) |
| `riscv` | RISC-V build targeting RVV, Zbkb, and Zbkc |

### RISC-V Build

On a native RISC-V system supporting RVV 1.0 and Zbkb/Zbkc:

```bash
cmake --preset riscv
cmake --build --preset riscv
```

The preset sets `-march=rv64gcv_zbkb_zbkc`; it does not select a cross-compiler
or enable Prime. See the [RISC-V build guide](docs/riscv/BUILD-RISCV.md) for
toolchain selection, QEMU, and scalar targets.

### Linux-hosted Windows Cross Build (MinGW-w64)

Install a MinGW-w64 cross toolchain and dependencies, then run:

```bash
cmake --preset windows-mingw-cross
cmake --build --preset windows-mingw-cross
```

To stage a portable ZIP bundle with configs and checksums:

```bash
./scripts/package-windows-prime-cpu-cross.sh
```

## AMD GPU Build Notes

Prime mining with Radeon RX6000 series GPUs is currently experimental on Linux. The [ROCm](https://rocm.docs.amd.com/en/latest/deploy/linux/index.html) toolkit is required. ROCm uses a special version of clang whose path must be passed to CMake:

```bash
cmake -S . -B build/amd-prime -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_BUILD_TYPE=Release -DWITH_GPU_AMD=ON -DWITH_PRIME=ON
cmake --build build/amd-prime --parallel
```

### Arch Linux

When using Arch Linux, you may need to explicitly specify OpenSSL paths:

```bash
cmake -S . -B build/amd-prime -DOPENSSL_ROOT_DIR=/usr \
      -DOPENSSL_SSL_LIBRARY=/usr/lib/libssl.so \
      -DOPENSSL_CRYPTO_LIBRARY=/usr/lib/libcrypto.so \
      -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_BUILD_TYPE=Release \
      -DWITH_GPU_AMD=On \
      -DWITH_PRIME=ON
```

## Requirements

* **CMake**: 3.21 or later (3.25 or later for presets)
* **C++20 compiler**
* **OpenSSL**: 1.1.1 or 3.0+ (auto-detected)
* **CUDA Toolkit** (optional, for Nvidia GPU mining)
* **ROCm/HIP** (optional, for AMD GPU mining)
* **Boost** (optional, required for Prime mining)
* **GMP** / **MPIR** (optional, required for Prime mining; toolchain-dependent on Windows)

## After Building

Follow the [mining setup guide](configs/README.md) to choose a CPU Prime or
NVIDIA Hash config, configure your node and keys, and start the miner. Keep
the `.config` extension: `miner.conf` is interpreted as JSON.

## Preparing release artifacts

Run **Release artifacts** from the repository's Actions tab, selecting the
branch or tag to build. The workflow also runs for relevant pull requests and
version tags. It uploads separate CPU Prime archives for Linux x86-64 and
ARM64, macOS ARM64 and x86-64, and Windows x86-64, and an NVIDIA CUDA
Prime/hash archive for Linux x86-64. Each artifact includes a SHA-256 checksum, configuration
examples, third-party notices, and the source commit. Prime builds also record
the primesieve revision, which is currently fetched from its `master` branch.
Artifacts are not automatically published as a GitHub release.

Run **NVIDIA hash release artifacts** for standalone channel 2 hash-only
archives for Linux and Windows x86-64 and an attempted Windows CUDA Prime
build. Hash-only builds disable Prime support, including CPU Prime. They can
be used with `configs/gpu-hash-solo.config` and require an NVIDIA GPU and
compatible driver.

Linux binaries are built on Ubuntu 24.04 and require compatible glibc,
libstdc++, and OpenSSL 3; Prime builds also require GMP. The NVIDIA builds use CUDA 12.8 and
targets architectures 61, 75, 80, 86, 89 and 90; it requires a compatible
NVIDIA GPU and driver. macOS CPU archives include the GMP dynamic library and
statically link OpenSSL.
Windows CPU archives include the vcpkg runtime DLLs and require the MSVC
runtime. Check the runner OS version and architecture before distributing
each archive.

Linux release builds include the experimental mining Noise pilot,
compiled against the pinned LLL-TAO revision recorded in each archive.
Noise is opt-in and requires a matching node; macOS and Windows builds do not
include it. See [configs/README.md](configs/README.md) for Noise and TLS setup.

The workflow builds kernels and runs host tests, but has no GPU hardware and
does not validate mining. Treat GPU builds as experimental until tested on
the intended hardware and node. AMD GPU and macOS GPU artifacts are
not produced by these workflows.
