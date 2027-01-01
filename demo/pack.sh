#!/bin/sh
# Builds the browser version of the demo in data/site.
set -eu
cd "$(dirname "$0")/.."
cargo build --release --locked -p hopscotch-demo
cargo build --release --locked -p hopscotch-browser --target wasm32-unknown-unknown
[ -f data/demo.hop ] || target/release/hopscotch-demo build
target/release/hopscotch-demo pack
