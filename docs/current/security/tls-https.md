# Mining TLS

**Work in progress: do not deploy native mining TLS yet.** The node's TLS
stream handling needs fixes and end-to-end testing for fragmentation,
buffered data and backpressure. Use a trusted encrypted tunnel for mining
over an untrusted network until this work is complete.

The experimental client uses TLS for the entire mining connection when
`enable_tls` is true. It verifies the certificate chain and server identity
and does not retry failed TLS connections as plaintext. It retains the
existing packet format and Falcon authentication inside TLS. TLS is opt-in;
it is not automatically enabled for remote connections.

Configuration fields in the miner:

| Field | Meaning |
|---|---|
| `enable_tls` | Enable TLS; default false. |
| `ssl_port` | Physical TLS destination port; 0 uses the configured mining port. |
| `tls_ca_cert_path` | PEM CA bundle; empty uses system trust. |
| `tls_verify_peer` | Must be true when TLS is enabled. |
| `tls_server_name` | Certificate identity override; empty uses the connected host. An override applies to failover hosts too. |
| `tls_client_cert_path`, `tls_client_key_path` | Optional client certificate chain and key; both are required together. |
| `tls_client_key_password` | Optional client key password. |

The node's mining TLS listener requires a persistent certificate and key.
Its default TLS ports are 9325 for the stateless lane and 8325 for the
legacy lane. `[wallet] port` selects the framing lane, while `[tls] ssl_port`
selects the physical TLS destination: use 8323/8325 for legacy or 9323/9325
for stateless, matching the node's listener. Both lanes support the Prime and
Hash mining channels; the lab templates default to the legacy pair for both.
The certificate must be trusted by the miner and match the connected host or
configured identity override.
The experimental client and server prefer ChaCha20-Poly1305 and support
AES-GCM fallback. The negotiated suite depends on both peers.

See [Mutual TLS](mutual-tls.md) for client-certificate authentication.

## Certificate-free solo mining transport

Noise is an opt-in pilot for native 64-bit Linux. Build NexusMiner with
`-DNEXUSMINER_NOISE_CORE_SOURCE=/path/to/LLL-TAO` and Rust 1.88 or later.
On the matching node build, set `mining=1` and `miningnoise=1`. In
`miner.config` set `[noise]` followed by `enable = true` (JSON: `enable_noise`).
Use the ordinary mining port (`8323` for legacy or `9323` for stateless);
do not enable certificate-based mining TLS at the same time.

The miner saves first-use keys in its private `$HOME/.nexusminer-noise`
directory, keyed by the configured hostname or IP address and mining
port. DNS changes do not reset trust, distinct failover peers have their
own pins, and scoped IPv6 addresses use the numeric interface ID. The
first connection can be intercepted; establish initial trust over a
trusted connection, such as loopback on the node itself, and compare the
logged public key when enrolling a remote miner. Key changes fail closed
without plaintext fallback.

Earlier pilot builds used resolved IP addresses for hostname pins. If
upgrading from one of those builds, verify the logged key against the
previous pin or with the node operator when enrolling the hostname pin.

Noise allows 15 seconds for initial Falcon authentication and 5 seconds
to finish an encrypted record after its first byte arrives. The record
deadline does not apply while the miner is idle between records.

`bash scripts/test-mining-noise.sh /path/to/LLL-TAO` checks the shared library
and adapter. `python3 scripts/test-mining-noise-live.py /path/to/nexus
/path/to/NexusMiner` checks both binaries on loopback with ephemeral test
credentials and requires local port 8323 to be free.

The interoperability and live pilot workflows use pinned LLL-TAO
revisions in `.github/workflows/mining-noise.yml` and
`.github/workflows/mining-noise-pilot.yml`, respectively. Update the
appropriate pin when its companion transport changes.
