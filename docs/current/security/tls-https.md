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

The separate Noise transport foundation is available for interoperability
testing, but is not yet used by the live miner. With the matching LLL-TAO
transport checkout and a Rust and C++ toolchain, run
`bash scripts/test-mining-noise.sh /path/to/LLL-TAO` from NexusMiner. The
check uses the node's shared Noise library and the miner's C++ adapter to
exercise both mining lanes, stable node identity, independent connections and
pin mismatch rejection. No mining TLS configuration or certificates are needed
for this check.

The Noise interoperability CI job runs this script against a pinned LLL-TAO
revision. Update the revision in `.github/workflows/mining-noise.yml` when the
companion transport changes.
