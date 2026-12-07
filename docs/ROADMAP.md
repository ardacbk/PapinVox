# Roadmap

PapinVox started as a single demo and is becoming an engine that others can
build games on. This page lists what is missing for that, roughly in order of
importance.

## Engine API

- **Registered materials everywhere.** Games can register materials at
  start-up, but the built-in generators and the MagicaVoxel palette table
  only know the built-in ones. Generators should be able to use registered
  materials by key.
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
- **Save slots.** `Engine::save` stores the simulation and the game's own
  bytes (`Game::save_data`); there is one quick-save file and no list of
  saves, no thumbnails and no autosave.
- **Publishing.** Decide on a semver policy for the public API before
  publishing the crates to crates.io.

## Features games will need

- **Richer UI.** `Engine::ui` draws text, rectangles and panels with a
  built-in 8×8 pixel font (Latin-1 and Turkish). Buttons, mouse input on
  panels, other fonts and scripts are missing (or an egui integration).
- **More sound.** Sounds are synthesised from a fixed set of recipes, with
  beds for water and rain. Sound files, music, wind, sound muffled under
  water and echoes are missing.
- **Rebinding keys and gamepad buttons**, and pad vibration.
- **Networking.** The simulation is deterministic and every change is a
  command, which is the basis for lockstep multiplayer; nothing is built yet.
- **Scripting or hot-reloadable game logic.**
- **More weather.** Rain, clouds and wind are in; snow, fog banks, storms
  and puddles that collect are not.
- **A cheaper frame at full resolution.** In the valley a 1080p frame takes
  about 18.5 ms on a laptop RTX 3050 Ti; dynamic resolution hides this by
  tracing fewer pixels. Swaying leaves move only in what the eye sees, not
  in their shadows.

## Tooling and platforms

- **macOS and Linux runs.** CI builds and tests on Linux and builds on
  Windows; the demo has only been played on Windows.
- **Web.** wgpu can target WebGPU; the renderer uses compute shaders only,
  so a browser build is within reach but untested.
- **An editor.** Scenes are made in code or imported from MagicaVoxel.

## Documentation

- More examples: a custom generator, a headless server.
