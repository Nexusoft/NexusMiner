# Generating Falcon miner keys

NexusMiner generates a Falcon-1024 key pair to authenticate the miner to a
compatible [LLL-TAO node](https://github.com/NamecoinGithub/LLL-TAO).
The miner keys are separate from your Nexus wallet credentials. Run the
command privately: it prints the full private key to the terminal.

On Linux or macOS:

```sh
./NexusMiner --create-keys
```

In Windows PowerShell:

```powershell
.\NexusMiner.exe --create-keys
```

The initial Falcon-512 banner in NexusMiner 1.5.2 is outdated; the key
generator actually creates Falcon-1024 keys.

1. Copy the full **PUBLIC KEY** and **PRIVATE KEY** hex lines into the
   `[falcon]` section of your `.config` file. The JSON snippet printed by the
   command is for `.conf` files only.

   ```toml
   [falcon]
   pubkey = "YOUR_FALCON_PUBKEY_HEX_HERE"
   privkey = "YOUR_FALCON_PRIVKEY_HEX_HERE"
   ```

2. Keep the private key local. On Linux and macOS, run `chmod 600 miner.config`;
   on Windows, restrict the file's permissions to your account. Do not put
   the key in screenshots, logs, issue reports, or version control.
3. Fill in the genesis and reward address and run the miner as described in
   the [mining setup guide](../../../configs/README.md).

For JSON configurations, use `miner_falcon_pubkey` and `miner_falcon_privkey`.
The older `--create-falcon-config` switches write a JSON `falconminer.conf`
and do not configure your genesis or reward address. Prefer the
[current templates](../../../configs/README.md). If authentication fails,
verify the full key pair, genesis, and node authorization; see the
[troubleshooting guide](../troubleshooting.md#authentication-problems).
