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
cargo run --release -p papinvox-demo                   # the demo
cargo run --release -p papinvox-app --example sandbox  # the smallest windowed game
cargo test --release --workspace                       # all tests (GPU tests skip themselves without a GPU)
```

Always build with `--release`: the debug build is far too slow to play, and
the tests are tuned for release timings.

Read [ARCHITECTURE.md](docs/ARCHITECTURE.md) before a larger change. It explains
how the crates fit together and which rules keep the simulation deterministic.


## Project layout

```
crates/
  papinvox-core/   the engine without a GPU: world storage and generation, the fixed-step
                   simulation (support, rigid bodies, water), effect emitters, light sources,
                   checkpoints, a CPU reference ray caster
    examples/      determinism, the headless replay check
    assets/        material_forest.vox, the forest scene (embedded at build time)
  papinvox-render/ the wgpu renderer
    src/           renderer.rs runs the passes of a frame; one module per part
                   (taa, reflect, ripples, lights, bodies, palette, sky, ...)
    src/shaders/   the WGSL: trace (the ray tracer, sky and clouds), effects and
                   particles (GPU particles and grass), taa, ripple, bloom, blit
    assets/        looks.txt, the appearance recipes (gradients and looks by material)
  papinvox-app/    window, input, sound and the frame loop for games: the Game trait,
                   Engine, built-in controls, saves, Offscreen
    examples/      hello_valley, sandbox, headless, glow_hunt, caves
  papinvox-demo/   the showcase, a game on papinvox-app (main.rs), and its offline
                   tools: stills (stills.rs) and burning (burn.rs)
docs/              features, the demo, making a game, architecture, roadmap,
                   the recipe language guide, screenshots
```

A cell is 1.25 cm. The world starts at 64 × 32 × 64 m, 160 × 80 × 160 chunks, and the land beyond is loaded as the player goes.

## Before you open a pull request

CI runs these, and a pull request has to pass them:

```sh
cargo fmt --all -- --check
cargo clippy --release --locked --workspace --all-targets -- -D warnings
cargo test --release --locked --workspace
cargo clippy --release --locked -p papinvox-app --no-default-features --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --release --locked --no-deps --workspace
cargo run --release --locked -p papinvox-core --example determinism
```

- Keep a pull request to one topic. A refactor and a feature are two pull requests.
- Add a test for every bug fix and every new behaviour. Tests that need a GPU
  must skip themselves when no adapter is available (see `papinvox-render/src/probe.rs`).
- A change that you can see should come with a before/after screenshot in the
  pull request. `cargo run --release -p papinvox-demo -- --shot DIR` renders
  the scene from a few places offscreen.
- A change that can cost frame time should come with numbers from
  `--bench`, measured against `main` on the same machine,
  alternating runs.
- Write commit messages that say what changed for a player or a user of the
  engine, in the imperative mood ("Let water flow through open doors").

## Rules that keep the engine working

**Determinism.** The simulation must give the same result on every run and
any number of cores: the `determinism` example replays a session twice and
compares digests bit for bit. In `papinvox-core`:

- never decide anything from the iteration order of a `HashMap` or `HashSet`;
  sort first, or use a `BTreeMap`;
- never read the clock, a thread id or an unseeded random number inside a tick;
- work spread over threads must be merged in a fixed order;
- every input reaches the simulation as a timed `Command`, so that it is
  recorded in replays and saves.

**Versions.** There is one set of rules. A save that cannot be read is
refused with a message, never read halfway:

- the material catalog only grows: never change or reuse an id, add new
  materials at the end and raise `CATALOG_VERSION`;
- a change to what the generator builds raises `GENERATOR_VERSION`
  (old saves of that world are then refused with a clear message);
- a change to the save layout raises `FORMAT_VERSION`. Saves from
  `OLDEST_FORMAT` on are read: what an older one lacks gets its value where
  it is read, and nothing else switches on a version.

**Sizes.** A cell is 1.25 cm (`papinvox_core::VOXEL_M`), eight to a decimetre
(`RES`). Physics and water work on a 10 cm grid. Write a size as a length
times `RES`, never as a bare number of cells, and lay out test scenes in
decimetres. A loose piece under one cubic decimetre crumbles, so test bodies
are built from whole decimetre blocks.

**Style.** `rustfmt.toml` sets the format. Code, comments, messages and
documentation are in English. Comments say why, not what; public items get a
doc comment.

## Common tasks

**A new material in a game.** Call `papinvox_core::material::register` before
the world is built, with a key, a colour, density and friction; the id it
returns is stable as long as the game registers the same materials in the same
order (saves check this). Give it a look with a `look <key> { .. }` recipe in
`Config::extra_looks`. The `sandbox` example adds copper and a glowing lantern.

**A new built-in material.** Add an id at the end of `material::ids`, add its entry to
`catalog()` (density, friction, whether it is foliage), raise
`CATALOG_VERSION`, and give it a look in `crates/papinvox-render/assets/looks.txt`. If it is foliage,
also add it to `is_foliage`. The catalog test checks that the two agree.

**A new plant or scene feature.** Plants are built in `flora.rs` from limbs,
blobs and boxes in decimetres. Every part has to touch the rest through faces; the
`plants_hang_together` test checks it. Add the plant to `SPECIMENS` so it can
be compared with `--scene trees`, and raise `GENERATOR_VERSION`.

**A new game feature.** If it is game logic, it probably belongs in your own
crate on top of `papinvox-app` rather than in the engine. If the engine is
missing a hook you need, open an issue describing the game you are building.

## Reporting bugs

Open an issue with what you did, what you expected and what happened. Include
the adapter line the demo prints at start-up and your OS. For a simulation bug, a replay (`F5` writes `saves/quick.replay`)
lets anyone reproduce it exactly.

## License

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the Apache-2.0
license, shall be dual licensed under the [MIT License](LICENSE-MIT) and the
[Apache License, Version 2.0](LICENSE-APACHE), without any additional terms
or conditions.
