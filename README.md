# NexusMiner

Solo mining software for [Nexus](https://nexus.io), with CPU and GPU workers and Falcon miner authentication.

---

## Quick Start

1. Download a binary for your OS from the [release page](https://github.com/NamecoinGithub/NexusMiner/releases):
   a **CPU Prime** build for channel 1, or an **NVIDIA CUDA Hash** build for
   channel 2. Hash-only builds do not support Prime. GPU mining requires
   hardware testing.
2. Run a synchronized Nexus node with mining enabled, then choose the matching
   config: `configs/cpu-prime-solo.config` or `configs/gpu-hash-solo.config`.
3. Copy the template to `miner.config`, add your wallet genesis and Falcon
   keys, and start the miner. The [mining setup guide](configs/README.md)
   gives the complete Linux, macOS, and Windows steps.

To build from source instead, see [BUILD.md](BUILD.md).

For RISC-V, follow the [native and cross-build instructions](docs/riscv/BUILD-RISCV.md).

---

## Hardware Support

| Hardware | Channel | Status |
|----------|---------|--------|
| NVIDIA CUDA GPUs | Prime & Hash | Prime and Hash require a CUDA-enabled build; GPU hardware testing is needed |
| AMD Radeon RX6000 | Prime | ⚠️ Experimental ROCm/HIP; AMD Hash is not implemented |
| FPGA | Hash | Legacy worker interface; no current board setup guide |
| CPU (x86-64, ARM64) | Prime & Hash | Prime requires a Prime-enabled build |
| RISC-V | Hash & Prime | Source builds; Prime requires target Boost and GMP |

See the [hardware guide](docs/hardware/HARDWARE.md) for GPU and CPU setup and limitations.
See [docs/riscv/RISCV-OVERVIEW.md](docs/riscv/RISCV-OVERVIEW.md) for RISC-V
extension map, performance tables, and ecosystem status.

---

## Security Summary

| Layer | Algorithm | Notes |
|-------|-----------|-------|
| Authentication | Falcon-512 / Falcon-1024 | Key generation defaults to Falcon-1024 |
| Legacy packet wrapping | ChaCha20-Poly1305 | The key is derived from the transmitted genesis value and is not secret |
| Remote transport | Secure tunnel recommended | Mining TLS is not ready for deployment; Noise is an experimental Linux pilot with first-use key verification |

See [docs/current/security/security-overview.md](docs/current/security/security-overview.md).

---

## Documentation

| Category | Link | Description |
|----------|------|-------------|
| **Protocol Reference** | [docs/reference/block-formats.md](docs/reference/block-formats.md) | 216-byte Tritium vs 220-byte Legacy block wire formats |
| **Build** | [BUILD.md](BUILD.md) | All-platform build guide |
| **Hardware** | [docs/hardware/HARDWARE.md](docs/hardware/HARDWARE.md) | GPU/FPGA/CPU detail & power controls |
| **RISC-V** | [docs/riscv/RISCV-OVERVIEW.md](docs/riscv/RISCV-OVERVIEW.md) | RISC-V extensions, performance, ecosystem |
| **RISC-V Build** | [docs/riscv/BUILD-RISCV.md](docs/riscv/BUILD-RISCV.md) | Cross-compile & native build guide |
| **RISC-V Diagrams** | [docs/riscv/RISCV-DIAGRAMS.md](docs/riscv/RISCV-DIAGRAMS.md) | 12 Mermaid architecture diagrams |
| **Config reference** | [docs/reference/nexus.conf.md](docs/reference/nexus.conf.md) | All config options |
| **Authentication** | [Falcon key generation](docs/current/authentication/falcon-keygen-guide.md) | Falcon-1024 setup |
| **Security** | [docs/current/security/chacha20-encryption.md](docs/current/security/chacha20-encryption.md) | ChaCha20-Poly1305 details |
| **TLS / Noise** | [docs/current/security/tls-https.md](docs/current/security/tls-https.md) | Experimental mining transports and outstanding work |
| **Stateless protocol** | [docs/current/mining-protocols/stateless-mining.md](docs/current/mining-protocols/stateless-mining.md) | Modern push-notification protocol |
| **Miner architecture** | [docs/current/miner/README.md](docs/current/miner/README.md) | Current session-container architecture, roadmap, diagrams, and tests |
| **Diagrams** | [docs/diagrams/](docs/diagrams/) | Mermaid architecture diagrams |
| **Troubleshooting** | [docs/current/troubleshooting.md](docs/current/troubleshooting.md) | Common issues & solutions |
| **Upgrade guide** | [docs/upgrade-guides/legacy-to-stateless.md](docs/upgrade-guides/legacy-to-stateless.md) | Legacy → stateless migration |
| **Full docs index** | [docs/README.md](docs/README.md) | Complete documentation index |

---

## Command-Line Options

```
./NexusMiner [config_file]         Default config: miner.conf
  -h --help                        Show help
  -c --check                       Check JSON config, then start mining
  -v --version                     Print version
  --create-keys                    Generate Falcon keypair
  --create-falcon-config           Generate JSON Falcon SOLO config
  --create-falcon-config-with-privkey  Generate config with embedded privkey
```

The miner parses filenames ending in `.config` as TOML-style configuration;
other extensions, including the default `miner.conf`, are parsed as JSON.
`-c` does not validate `.config` files and is not a check-only mode.
The options that print or write private keys should only be used in a
private terminal and directory. See the [key generation guide](docs/current/authentication/falcon-keygen-guide.md).

---

## Wallet Setup (Solo Mining)

Use a synchronized [LLL-TAO node](https://github.com/NamecoinGithub/LLL-TAO)
with a compatible mining protocol and a wallet unlocked for mining:

```
-mining                          Enable mining LLP servers
```

For remote miners, configure node access and networking according to your
node's documentation. See [docs/PROTOCOL_LANES.md](docs/PROTOCOL_LANES.md)
for lane details (stateless port 9323 / legacy port 8323).

---

## License

[MIT](COPYING)
