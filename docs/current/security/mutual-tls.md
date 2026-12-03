# Mutual TLS

**Work in progress: do not deploy native mining TLS or mTLS yet.** See
[Mining TLS](tls-https.md) for the outstanding transport limitations.

The experimental node listener can require and verify a miner certificate
against the CA specified by `miningsslclientca`. Configure the miner with
both `tls_client_cert_path` and `tls_client_key_path`, and optionally
`tls_client_key_password`. The miner must separately trust and verify the
node's certificate using `tls_ca_cert_path` or the system CA store.

A missing or rejected client certificate causes the TLS connection to fail;
there is no fallback to unauthenticated TLS or plaintext. Falcon
authentication remains inside the TLS connection.
