# Contributing to Kinetic

Start from [the first run](README.md#first-run). The quickest useful change is a failing regression test with a scene seed or a minimal NumPy fixture.

## Development loop

```sh
make setup
make quick
make test
make verify
```

For camera or export changes run `STUDIO_TEST_RGB=1 make test` on a host with a graphics context. For web changes use `make web` with Node 22+ and npm, then run `make studio`. Edit `websrc/main.js` and the scene modules before rebuilding the bundle. The clip explorer lives directly in `web/results.*`. The generated guide uses the README and the three technical chapters.

## Adding an experiment

1. Write the input contract before choosing a method. State color order, units, axis convention and what is available at prediction time.
2. Pick development recordings by an explicit rule. Keep later test episodes untouched during selection. Record unsuccessful runs.
3. Use a paired baseline on the same frames, a per-example table and a script that reconstructs the headline. State how shared frames and pose recurrences are handled.
4. For a physics change, rerun the matched plan comparison and explain changes to contact, controllers and time budgets. Keep older evidence separate.
5. Include a minimal reproducible example and the exact tests run. Avoid committing credentials, .env files, raw footage, user recordings or local binaries.

Use [issues](https://github.com/rizamohamedt/kinetic/issues) for reproducible bugs. Report the platform, Python version, graphics backend, expected result and a small input. Never post private data.
