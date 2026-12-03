# Genesis-First Protocol

The miner sends `hashGenesis` in the initial authentication packet. Both
peers derive the existing ChaCha20 wrapping key from that value and retain
the Falcon challenge-response authentication.

**This is not a confidential key exchange.** The genesis value is transmitted
to the peer and is observable on a plaintext connection. An observer can
derive the same wrapping key, decrypt wrapped fields and forge wrapped data.
Wrapping does not protect the rest of the mining traffic and is not a
replacement for authenticated transport encryption.

Native [mining TLS](../security/tls-https.md) is a work in progress and is
not ready for deployment. Until it has been validated end to end, use a
trusted encrypted tunnel when mining over an untrusted network.
