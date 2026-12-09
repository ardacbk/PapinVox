# Roadmap

PapinVox started as a single demo and is becoming an engine that others can
build games on. This page lists what is missing for that, roughly in order of
importance.

## Engine API

- **Registered materials everywhere.** Games can register materials at
  start-up, but the built-in generators and the palette table of the
  MagicaVoxel scenes only know the built-in ones (a game's own `Generator`
  can use them, and `VoxScene::import` registers a model's own).
- **Generators that decorate across chunks.** A registered `Generator`
  makes one chunk at a time; trees, bridges and other structures that span
  chunks need a second, deterministic pass (the built-in landscape does this
  with its flora list).
- **Per-world resolution.** The voxel size is process-wide (`set_res`). It
  should belong to the world, so that one process can hold worlds of
  different sizes and tests need no separate binaries.
- **Unbounded worlds for every generator.** The built-in landscape has no
  edge: past its box the land is loaded into the simulation around the
  player and let go again behind them. A game's own `Generator` and a world
  built in code are still a fixed box.
- **Entities.** Besides the player and voxel bodies there is no notion of
  game objects (NPCs, items, triggers). A small entity layer with
  deterministic update order would make game logic much easier.
- **Save thumbnails.** Named slots, autosaves and backups are in; the Saves
  page lists names, ticks and sizes but shows no picture of each save.
- **Publishing.** Decide on a semver policy for the public API before
  publishing the crates to crates.io.

## Features games will need

- **Richer UI.** `Engine::ui` draws text, rectangles and panels with a
  built-in 8×8 pixel font (Latin-1 and Turkish). Buttons, mouse input on
  panels, other fonts and scripts are missing (or an egui integration).
- **More sound.** Sound files, music, muffling under water and behind
  terrain and echoes in enclosed spaces are in; wind is missing.
- **Pad vibration**, and rebinding the sticks (buttons, keys and mouse
  buttons can be rebound).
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
  Windows and macOS; the demo has only been played on Windows.
- **Web.** wgpu can target WebGPU; the renderer uses compute shaders only,
  so a browser build is within reach but untested.
- **An editor.** Scenes are made in code or imported from MagicaVoxel.

## Documentation

- More examples: a headless server (the simulation without a window, fed commands over the network).
