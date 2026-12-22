#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
PY="$PWD/.runtime/bin/python"
if [[ ! -x "$PY" || ! -e .runtime/install.ok || requirements.txt -nt .runtime/install.ok ]]; then
  echo "Setting up Kinetic in this folder. The first setup may need a network connection."
  if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$PY" ]]; then uv venv --python 3.12 .runtime; fi
    uv pip install --python "$PY" -r requirements.txt
  else
    if ! command -v python3.12 >/dev/null 2>&1; then
      echo "Install Python 3.12 or uv, then run Launch.command again."
      exit 1
    fi
    if [[ ! -x "$PY" ]]; then python3.12 -m venv .runtime; fi
    "$PY" -m pip install -r requirements.txt
  fi
  touch .runtime/install.ok
fi
if [[ ! -f predictor/librapid.so || predictor/rapid.cpp -nt predictor/librapid.so ]]; then
  if command -v c++ >/dev/null 2>&1 && xcode-select -p >/dev/null 2>&1; then
    "$PY" predictor/rapid.py || echo "The optional Rapid CPU renderer could not be compiled."
  fi
fi
if [[ ! -f predictor/libhandheld.so || predictor/handheld.cpp -nt predictor/libhandheld.so || predictor/workers.h -nt predictor/libhandheld.so ]]; then
  if command -v c++ >/dev/null 2>&1 && xcode-select -p >/dev/null 2>&1; then
    "$PY" predictor/handheld.py || echo "The optional Sprint CPU renderer could not be compiled."
  fi
fi
if [[ ! -e demo/example.h5 || ! -e demo/open.h5 ]]; then "$PY" make_demo.py; fi
if [[ ! -f benchmark/libfastsyn.so || ! -f benchmark/libhandheld.so ]]; then
  if command -v c++ >/dev/null 2>&1; then "$PY" benchmark/build.py || echo "Only the Python renderer is available."; fi
fi
export PYTHONDONTWRITEBYTECODE=1
echo "Close this window or press Ctrl+C to stop the local server."
exec "$PY" server.py --open
