#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: %s <LLL-TAO checkout with src/LLP/mining-noise>\n' "$0" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
transport=$(cd -- "$1/src/LLP/mining-noise" && pwd)
cargo build --locked --manifest-path "$transport/Cargo.toml" --target-dir "$transport/target"
case "$(uname -s)" in
    Linux) system_libs=(-ldl -lpthread -lm) ;;
    Darwin) system_libs=(-framework Security -framework CoreFoundation -lSystem -lresolv) ;;
    *) printf 'Use Linux or macOS for this standalone interoperability script.\n' >&2; exit 2 ;;
esac

work=$(mktemp -d)
mkdir -- "$work/credentials"
cleanup() {
    local lane
    for lane in legacy stateless; do
        if [[ -d "$work/credentials/$lane" ]]; then
            rm -f -- "$work/credentials/$lane/node.key" "$work/credentials/$lane/node.pin" \
                "$work/credentials/$lane/replacement.key" "$work/credentials/$lane/rejected.pin"
            rmdir -- "$work/credentials/$lane"
        fi
    done
    rmdir -- "$work/credentials"
    rm -f -- "$work/interop"
    rmdir -- "$work"
}
trap cleanup EXIT

"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror \
    -I "$transport" -I "$root/src/network/inc" \
    "$root/src/network/src/network/noise/mining_noise_client.cpp" \
    "$root/src/network/mining_noise_connection_test.cpp" \
    "$transport/target/debug/libnexus_mining_noise.a" "${system_libs[@]}" -o "$work/interop"
"$work/interop" "$work/credentials"
