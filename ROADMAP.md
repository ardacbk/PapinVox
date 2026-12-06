# Roadmap

PapinVox started as a single demo and is becoming an engine that others can
build games on. This page lists what is missing for that, roughly in order of
importance. Pick anything here; for the larger items, open an issue first to
agree on the design.

## Engine API

- **Runtime material registry.** The material catalog is compiled into
  `voxel-core`; a game cannot add its own materials without editing the engine.
  Materials should be registered at start-up (with stable string keys mapped to
  ids in saves), and foliage and other properties should come from the
  registry instead of fixed id ranges.
- **Pluggable generators.** `GenParams::scene` picks one of the built-in
  scenes. A `Generator` trait (chunk coordinates in, chunk out, deterministic)
  would let games bring their own terrain and still get parallel generation
  and seed-based saves.
- **Per-world resolution.** The voxel size is process-wide (`set_res`). It
  should belong to the world, so that one process can hold worlds of
  different sizes and tests need no separate binaries.
- **Unbounded worlds.** The world is a fixed box built at start-up. Streaming
  chunks in and out around the player needs the GPU grid to page as well.
- **Entities.** Besides the player and voxel bodies there is no notion of
  game objects (NPCs, items, triggers). A small entity layer with
  deterministic update order would make game logic much easier.
- **The demo on top of `voxel-app`.** The demo predates the app layer and
  repeats its loop; moving its features (carrying pieces, saves, undo, the
  debug views) onto `voxel-app` would make them available to every game.
- **Publishing.** `voxel-render` reads `assets/looks.txt` from outside its
  crate directory, which `cargo package` does not allow. Move the default
  recipes into the crate before publishing to crates.io, and decide on a
  semver policy for the public API.

## Features games will need

- **Text and UI.** The only on-screen UI is the crosshair and the hotbar.
  A way to draw text, panels and buttons (or an egui integration).
- **Audio.** No sound yet. Impacts, digging, water and footsteps are natural
  first sounds; the effect emitters already know where they happen.
- **Gamepad input**, and rebinding keys.
- **Networking.** The simulation is deterministic and every change is a
  command, which is the basis for lockstep multiplayer; nothing is built yet.
- **Scripting or hot-reloadable game logic.**
- **Day and night**, weather.

## Tooling and platforms

- **macOS and Linux runs.** CI builds and tests on Linux and builds on
  Windows; the demo has only been played on Windows.
- **Web.** wgpu can target WebGPU; the renderer uses compute shaders only,
  so a browser build is within reach but untested.
- **An editor.** Scenes are made in code or imported from MagicaVoxel.

## Documentation

- More examples: a small complete game, a custom generator, a headless server.
- A guide to the appearance recipe language (`assets/looks.txt` is the only
  reference today).
