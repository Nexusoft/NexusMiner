# Building NexusMiner for RISC-V

This guide covers cross-compiling NexusMiner for RISC-V targets and native
compilation on RISC-V hardware.

**See also:** [RISCV-OVERVIEW.md](RISCV-OVERVIEW.md) · [RISCV-DIAGRAMS.md](RISCV-DIAGRAMS.md) · [../../BUILD.md](../../BUILD.md)

---

## 1. Prerequisites

| Tool | Min version | Purpose |
|------|------------|---------|
| `riscv64-linux-gnu-gcc` / `g++` | 12 | C++20 cross-compiler |
| `cmake` | 3.25 | Build system (presets require 3.25+) |
| `qemu-riscv64-static` | 7.2 | Transparent cross-execution smoke-test |
| `binfmt_misc` kernel module | — | Enables transparent QEMU exec |
| OpenSSL (RISC-V sysroot) | 3.0+ | ChaCha20/Zbkb, TLS |
| Boost and GMP (RISC-V sysroot) | — | Required only when building with `WITH_PRIME=ON` |
---

## 2. Toolchain Installation

### Ubuntu / Debian

The automated cross-build uses Ubuntu 24.04. On that host, enable the `riscv64` foreign
architecture with `sudo dpkg --add-architecture riscv64`, restrict the existing
Ubuntu archive sources to `amd64`, and add a `riscv64`-only source for
`http://ports.ubuntu.com/ubuntu-ports` (`noble`, `noble-updates`,
`noble-security`). Install `libssl-dev:riscv64`; there is no
`libssl-dev-riscv64-cross` package. See
[the workflow](../../.github/workflows/riscv-cross.yml) for the complete setup.

```bash
sudo apt-get update
sudo apt-get install -y gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
    cmake ninja-build qemu-user-static libssl-dev:riscv64
```

---

## 3. Cross-Compilation

To reproduce the automated Ubuntu cross-build with the existing `riscv` preset:

```bash
cmake --preset riscv \
    --toolchain cmake/toolchains/riscv64-linux-gnu.cmake \
    -DCMAKE_CROSSCOMPILING_EMULATOR="qemu-riscv64-static;-L;/usr/riscv64-linux-gnu;-cpu;rv64,v=true,zbkb=true,zbkc=true"
cmake --build --preset riscv
ctest --preset riscv --output-on-failure
```

The toolchain sets the target system and compiler explicitly, preventing CMake
from treating the cross-build as an x86 host build. CTest invokes each test
through QEMU with RVV and the selected scalar crypto extensions enabled; test
failures fail the workflow rather than being ignored.

The [preset](../../CMakePresets.json) selects `-march=rv64gcv_zbkb_zbkc` and
leaves Prime off. Enable Prime with `-DWITH_PRIME=ON` only after installing
target Boost and GMP.

---

## 4. Native Compilation on RISC-V Hardware

From the repository root on a native RVV 1.0 system with Zbkb/Zbkc:

```bash
sudo apt-get install -y build-essential cmake git ninja-build libssl-dev
cmake --preset riscv
cmake --build --preset riscv
```

For an older board without RVV 1.0 (such as the StarFive VisionFive 2),
configure without the `riscv` preset or vector `-march` flags:

```bash
cmake -S . -B build/native-scalar -DCMAKE_BUILD_TYPE=Release
cmake --build build/native-scalar --parallel
```

Add `-DWITH_PRIME=ON` at configuration time if Boost and GMP are installed
and you need Prime mining.

---

## 5. QEMU Smoke-Test

After cross-compiling, verify the binary runs correctly under QEMU:

```bash
qemu-riscv64-static -L /usr/riscv64-linux-gnu -cpu rv64,v=true,zbkb=true,zbkc=true \
    ./build/riscv/NexusMiner --version
```

Expected output:

```
NexusMiner version: <version>
```

---

## 6. OpenSSL ChaCha20 Benchmark

Measure the OpenSSL command-line tool's throughput on the target:

```bash
openssl speed -evp chacha20-poly1305
```

This measures the installed OpenSSL build; it does not verify which
instructions a statically linked miner uses or establish mining performance.

---

## 7. Instruction Set Compatibility

The `riscv` preset applies `-march` to the entire build. Do not rely on
runtime detection to run that binary on systems without RVV 1.0, Zbkb, or
Zbkc. Use the scalar build above for those systems.

---

## 8. Compiler Flags Explained

| Flag | Meaning |
|------|---------|
| `-march=rv64gcv_zbkb_zbkc` | rv64gc base + V (RVV 1.0) + Zbkb/Zbkc scalar crypto bit-manipulation extensions |
| `-mabi=lp64d` | 64-bit LP64 ABI with hardware double-precision FPU |
| `-O3` | Higher optimization level |
| `-fstack-protector-strong` | Stack canaries (security hardening) |

---

## 9. Known Limitations

| Limitation | Detail |
|-----------|--------|
| **Older silicon** | U74 (VisionFive 2) and older draft vector implementations cannot run a binary built explicitly for RVV 1.0. Use a scalar build. |
| **QEMU instruction coverage** | Use an emulator that supports RVV 1.0, Zbkb and Zbkc for the `riscv` preset. |
| **Prime mining** | `WITH_PRIME=ON` requires Boost and GMP built for the RISC-V sysroot; binary packages may not be available on all distros. |

---

## 10. CI

The [RISC-V cross-build workflow](../../.github/workflows/riscv-cross.yml)
configures the toolchain, runs CTest under QEMU, and uploads the RISC-V binary.

---

## Diagram 5 — RISC-V Build Pipeline

```mermaid
flowchart TD
    SRC["NexusMiner source"] --> CMAKE["riscv preset + cross-toolchain"]
    CMAKE --> LINK["Compile for rv64gcv_zbkb_zbkc and link target OpenSSL"]
    LINK --> BIN["build/riscv/NexusMiner"]
    BIN --> QEMU["Run CTest through QEMU"]
    QEMU -->|"Pass"| DEPLOY["Test on matching RISC-V hardware"]
    QEMU -->|"Fail"| DEBUG["Check toolchain / QEMU version"]
```

---

## Diagram 6 — Cross-Compilation Host↔Target Flow

```mermaid
flowchart LR
    subgraph HOST["Host (x86_64 Linux)"]
        TC["riscv64-linux-gnu-g++ toolchain"]
        SYSROOT["RISC-V sysroot: libc, OpenSSL"]
        QEMU_S["qemu-riscv64-static"]
    end
    subgraph TARGET["Target (rv64gcv_zbkb_zbkc)"]
        HW["RISC-V hardware with RVV 1.0, Zbkb and Zbkc"]
    end
    TC -->|"Produces ELF"| BIN2["NexusMiner"]
    SYSROOT --> TC
    BIN2 -->|"QEMU CTest"| QEMU_S
    BIN2 -->|"scp / flash"| HW
```
