#!/usr/bin/env python3
"""Exercise the actual node and miner binaries on loopback only."""

import contextlib
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time


HOST = "127.0.0.1"


def free_port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def process(binary, args, work, name, env):
    log = work / f"{name}.log"
    with log.open("wb") as output:
        child = subprocess.Popen(
            [binary, *args], cwd=work, env=env, stdout=output, stderr=subprocess.STDOUT,
        )
        try:
            yield child, log
        except Exception:
            print(f"\n--- {name} ---\n{log.read_text(errors='replace')[-6000:]}", file=sys.stderr)
            raise
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def wait_log(child, log, message, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if message in log.read_text(errors="replace"):
            return
        if child.poll() is not None:
            raise AssertionError(f"{log.stem} exited {child.returncode} before {message!r}")
        time.sleep(0.1)
    raise AssertionError(f"{log.stem} did not log {message!r}")


def miner_config(path, port, public_key, private_key):
    genesis = "b1" + "4e" * 31
    path.write_text(f"""\
[wallet]
ip = "{HOST}"
port = {port}
[mining]
channel = 1
genesis = "{genesis}"
reward_address = "{genesis}"
[network]
local_ip = "{HOST}"
connection_retry_interval = 1
[workers]
count = 1
hardware = "cpu"
[cpu]
threads = 1
[stats]
mode = "console"
[logging]
level = 2
[falcon]
pubkey = "{public_key}"
privkey = "{private_key}"
enable_disposable_falcon = true
[noise]
enable = true
""")
    path.chmod(0o600)


@contextlib.contextmanager
def start_node(binary, work, env, name, ports, public_key):
    legacy, stateless = ports
    data = work / name
    data.mkdir(exist_ok=True, mode=0o700)
    args = [
        f"-datadir={data}", "-testnet=1", "-regtest=1", "-nodns=1", "-seedconnect=0",
        "-manager=0", "-listen=0", "-lookup=0", "-sync=0", "-mining=1", "-miningnoise=1",
        "-miningthreads=1", "-verbose=2", f"-miningport={stateless}", f"-legacyminingport={legacy}",
        f"-llpallowip={HOST}:{legacy}", f"-llpallowip={HOST}:{stateless}", f"-minerallowkey={public_key}",
    ]
    with process(binary, args, work, name, env) as (child, log):
        wait_log(child, log, f"Legacy Mining LLP server started on port {legacy}", timeout=60)
        yield child, log


def plaintext_is_rejected(port):
    with socket.create_connection((HOST, port), timeout=10) as sock:
        sock.sendall(b"\x01\x00\x00\x00\x00")
        sock.shutdown(socket.SHUT_WR)
        try:
            if sock.recv(1):
                raise AssertionError("Noise-enabled node sent a plaintext response")
        except ConnectionResetError:
            pass


def wait_falcon_exchange(child, log):
    wait_log(child, log, "[Noise] Mining transport established")
    wait_log(child, log, "[Solo Phase 2] Signed nonce with")
    # This isolated chain intentionally has no funded or registered mining account.
    wait_log(child, log, "[Solo Phase 2] Received MINER_AUTH_RESULT from node")


def run(node, miner):
    # NexusMiner deliberately selects legacy framing only on TCP 8323.
    ports = (8323, free_port())
    with tempfile.TemporaryDirectory(prefix="mining-noise-live-") as directory:
        work = Path(directory)
        env = {**os.environ, "HOME": directory}
        keys = subprocess.check_output([miner, "--create-keys"], cwd=work, env=env, text=True)
        public = re.search(r"PUBLIC KEY \([^\n]+\):\n([0-9a-fA-F]+)\n", keys)
        private = re.search(r"PRIVATE KEY \([^\n]+\):\n([0-9a-fA-F]+)\n", keys)
        if not (public and private):
            raise AssertionError("miner did not produce both Falcon keys")

        with start_node(node, work, env, "node", ports, public[1]) as (node_child, node_log):
            plaintext_is_rejected(ports[0])
            for name, port in zip(("legacy", "stateless"), ports):
                config = work / f"{name}.config"
                miner_config(config, port, public[1], private[1])
                with process(miner, [str(config)], work, name, env) as (child, log):
                    wait_falcon_exchange(child, log)
                    wait_log(child, log, "First-use server key")
                    wait_log(node_child, node_log, "Genesis not found on blockchain")

        with start_node(node, work, env, "node", ports, public[1]):
            with process(miner, [str(work / "legacy.config")], work, "reconnect", env) as (child, log):
                wait_falcon_exchange(child, log)
                if "First-use server key" in log.read_text(errors="replace"):
                    raise AssertionError("reconnect replaced a previously established pin")

        with start_node(node, work, env, "replacement", ports, public[1]):
            with process(miner, [str(work / "legacy.config")], work, "pin-mismatch", env) as (child, log):
                wait_log(child, log, "Server key changed; refusing connection")
                if "[Noise] Mining transport established" in log.read_text(errors="replace"):
                    raise AssertionError("connection accepted the replacement identity")

    print("Noise live smoke passed: both lanes, encrypted Falcon exchange, restart, and replacement rejection")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: test-mining-noise-live.py /path/to/nexus /path/to/NexusMiner")
    run(*(str(Path(path).resolve(strict=True)) for path in sys.argv[1:]))
