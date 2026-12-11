# Switch NexusMiner to the stateless framing lane

The current NexusMiner and LLL-TAO node use the same push mining flow on both
lanes. Choose a lane for wire compatibility, not for faster notifications:

| Lane | Default node port | Node setting | Miner setting |
| --- | --- | --- | --- |
| Legacy 8-bit | `8323` | `legacyminingport` | `[wallet] port = 8323` |
| Stateless 16-bit | `9323` | `miningport` | `[wallet] port = 9323` |

These are not Prime/Hash channel selectors. The miner uses 8-bit framing
when the configured wallet port is `8323` and 16-bit framing otherwise.
It does not auto-negotiate or fall back between lanes. Keep the default
ports unless you have checked how any override will affect framing.

1. Back up your miner and node configuration. Install compatible builds
   from the [miner releases](https://github.com/NamecoinGithub/NexusMiner/releases)
   and [node releases](https://github.com/NamecoinGithub/LLL-TAO/releases).
2. Set `mining=1` in the
   [node configuration](https://github.com/NamecoinGithub/LLL-TAO/blob/NODE5/docs/reference/nexus.conf.md).
   On mainnet and testnet this enables the default stateless and legacy
   ports; `legacyminingport=0` disables only the legacy lane.
3. Keep your genesis, reward, miner keys, channel, and worker settings.
   In a [TOML `.config` file](../../configs/README.md), set:

   ```toml
   [wallet]
   ip = "127.0.0.1"
   port = 9323
   ```

4. Restart the node if its config changed. Wait for synchronization and an
   unlocked mining session. Start `./NexusMiner miner.config` and confirm
   it authenticates and receives a work template on the stateless lane.

For remote miners, use a trusted encrypted tunnel and port-scoped access
rules. Follow the [mining setup guide](../../configs/README.md) for the
experimental transport modes; for TLS, keep the wallet port as the framing
selector and put the TLS destination port in `[tls] ssl_port`.

If authentication or template delivery fails, see the
[troubleshooting guide](../current/troubleshooting.md) and
[protocol lane reference](../PROTOCOL_LANES.md).
