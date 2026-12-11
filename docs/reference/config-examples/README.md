# Historical configuration examples

These files preserve earlier JSON and TOML-style layouts. They are not
maintained starter profiles. Start with the [current mining setup and
templates](../../../configs/README.md) instead.

The historical `solo-mining-hash.conf`, `solo-mining-prime.conf`, and
`stateless-mining.conf` files contain TOML-style syntax despite their names.
The current miner treats `.conf` as JSON; do not copy any of those files to
`miner.conf`. Other examples may contain obsolete settings or placeholders.
See the [configuration reference](../nexus.conf.md) for current options and
the [transport notes](../../current/security/tls-https.md) before configuring
remote mining.
