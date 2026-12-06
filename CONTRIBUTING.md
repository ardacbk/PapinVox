# Contributing to PapinVox

> **Pull requests are not accepted yet.** The project is very new and its
> API still changes often, so outside code would soon need to be redone.
> Bug reports, questions and feedback in issues are welcome. This page
> describes how contributions will work once they open up.

Thanks for wanting to help. Once contributions open, bug reports, fixes,
new content (materials, plants, scenes), examples, documentation and
performance work will all be welcome.

## Getting set up

You need Rust (the version in `rust-toolchain.toml`; rustup installs it on
the first build) and a GPU with Vulkan, DirectX 12 or Metal for anything that
draws. The simulation, the generator and most tests run without a GPU.

```sh
git clone https://github.com/ardacbk/PapinVox.git
cd PapinVox
cargo run --release -p voxel-demo                  # the demo
cargo run --release -p voxel-app --example sandbox  # the smallest windowed game
cargo test --release --workspace                    # all tests (GPU tests skip themselves without a GPU)
```

Always build with `--release`: the debug build is far too slow to play, and
the tests are tuned for release timings.

Read [ARCHITECTURE.md](docs/ARCHITECTURE.md) before a larger change. It explains
how the crates fit together and which rules keep the simulation deterministic.

## Before you open a pull request

CI runs these, and a pull request has to pass them:

```sh
cargo fmt --all -- --check
cargo clippy --release --locked --workspace --all-targets -- -D warnings
cargo test --release --locked --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
cargo run --release --locked -p voxel-core --bin headless
```

- Keep a pull request to one topic. A refactor and a feature are two pull requests.
- Add a test for every bug fix and every new behaviour. Tests that need a GPU
  must skip themselves when no adapter is available (see `voxel-render/src/probe.rs`).
- A change that you can see should come with a before/after screenshot in the
  pull request. `cargo run --release -p voxel-demo -- --shot DIR` renders the
  standard set offscreen.
- A change that can cost frame time should come with numbers from
  `--bench` or `--play`, measured against `main` on the same machine,
  alternating runs.
- Write commit messages that say what changed for a player or a user of the
  engine, in the imperative mood ("Let water flow through open doors").

## Rules that keep the engine working

**Determinism.** The simulation must give the same result on every machine
and every run: the headless runner replays a session three times and compares
digests bit for bit. In `voxel-core`:

- never decide anything from the iteration order of a `HashMap` or `HashSet`;
  sort first, or use a `BTreeMap`;
- never read the clock, a thread id or an unseeded random number inside a tick;
- work spread over threads must be merged in a fixed order;
- every input reaches the simulation as a timed `Command`, so that it is
  recorded in replays and saves.

**Compatibility.** Saves must keep opening:

- the material catalog only grows: never change or reuse an id, add new
  materials at the end and raise `CATALOG_VERSION`;
- a change to what the generator builds raises `GENERATOR_VERSION`
  (old saves of that world are then refused with a clear message);
- a change to the save layout raises `FORMAT_VERSION` and, if it can, keeps
  reading the older layouts.

**Resolution.** The voxel size is a process-wide setting (`voxel_core::set_res`).
Unit tests run at 10 cm cells. A test at another size goes into its own
integration test file (see `crates/voxel-core/tests/res4.rs`), because every
test in one binary shares the setting.

**Style.** `rustfmt.toml` sets the format. Code, comments, messages and
documentation are in English. Comments say why, not what; public items get a
doc comment.

## Common tasks

**A new material in a game.** Call `voxel_core::material::register` before
the world is built, with a key, a colour, density and friction; the id it
returns is stable as long as the game registers the same materials in the same
order (saves check this). Give it a look with a `look <key> { .. }` recipe in
`Config::extra_looks`. The `sandbox` example adds copper and a glowing lantern.

**A new built-in material.** Add an id at the end of `material::ids`, add its entry to
`catalog()` (density, friction, whether it is foliage), raise
`CATALOG_VERSION`, and give it a look in `crates/voxel-render/assets/looks.txt`. If it is foliage,
also add it to `is_foliage`. The catalog test checks that the two agree.

**A new plant or scene feature.** Plants are built in `flora.rs` from limbs,
blobs and boxes in 10 cm units, so they come out the same at every voxel
size. Every part has to touch the rest through faces; the
`plants_hang_together` test checks it. Add the plant to `SPECIMENS` so it can
be compared with `--scene trees`, and raise `GENERATOR_VERSION`.

**A new game feature.** If it is game logic, it probably belongs in your own
crate on top of `voxel-app` rather than in the engine. If the engine is
missing a hook you need, open an issue describing the game you are building.

## Reporting bugs

Open an issue with what you did, what you expected and what happened. Include
the adapter line the demo prints at start-up, your OS, and the voxel size
(`--res`). For a simulation bug, a replay (`F5` writes `saves/quick.replay`)
lets anyone reproduce it exactly.

## License

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the Apache-2.0
license, shall be dual licensed under the [MIT License](LICENSE-MIT) and the
[Apache License, Version 2.0](LICENSE-APACHE), without any additional terms
or conditions.
