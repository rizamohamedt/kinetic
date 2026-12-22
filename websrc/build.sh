#!/bin/sh
set -eu
cd "$(dirname "$0")"
./node_modules/.bin/esbuild main.js --bundle --minify --format=esm --target=es2022 --outfile=../web/studio.js
