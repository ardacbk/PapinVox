# PapinVox

A voxel sandbox engine written in Rust. Voxels are drawn directly on the GPU: a compute shader casts a ray per pixel through a sparse brick grid, with no mesh generation step. The whole world can be edited, and every edit feeds into structural support, rigid-body physics and volumetric water.

![Overview](docs/screenshots/overview.png)

## Features

- **Direct voxel ray tracing.** A wgpu compute shader walks a two-level grid (32³ chunks, 8³ bricks) with DDA. It draws per-face lighting, ambient occlusion, sun shadows and a water surface. After an edit, only the changed bricks are uploaded.
- **Compact storage.** Mixed bricks use a packed format: occupancy mask, palette and variable-width indices. The CPU and the GPU share the same encoding, so the 64 × 32 × 64 m default world takes about 7 MiB, roughly 12× less than dense 16-bit storage.
- **Editing.** Dig and place with sphere or cube brushes of any radius, using nine materials. Undo is supported.
- **Structural support.** After each edit, any part that is no longer connected to the ground breaks off.
- **Rigid bodies.** Parts that break off become voxel bodies simulated with [Rapier](https://rapier.rs). Each material has its own density, which sets the body's mass and inertia. Bodies tumble, collide with the terrain and come to rest, and you can dig into a body or split it again.
- **Volumetric water.** Water flows on a 20 cm grid and keeps its volume exactly: it fills pits, runs through channels and makes way for placed blocks. A block is refused if the water has nowhere to go. Bodies that land in water get buoyancy and drag from it: a plank floats with about 60 % of its volume under water and drifts with the current. You can also look at the scene from under the water.
- **Deterministic simulation.** The simulation runs at a fixed 60 Hz, and every edit is a timed command. A save file is a replayable command log. A headless runner replays a session and checks that the state digests match bit for bit.
- **Walk mode.** A first-person player with gravity, jumping and automatic step-up.

## Screenshots

| | |
| --- | --- |
| ![Creek and bridge](docs/screenshots/creek-and-bridge.png) | ![Digging and building](docs/screenshots/editing.png) |
| Creek and bridge | Digging and building |
| ![Rigid bodies](docs/screenshots/rigid-bodies.png) | ![Ray step heatmap](docs/screenshots/step-heatmap.png) |
| Falling voxel bodies | Debug view: ray steps per pixel |
| ![Under water](docs/screenshots/underwater.png) | |
| A cut bridge deck floating, seen from under the water | |

## Requirements

- Rust 1.92. `rust-toolchain.toml` pins this version, and rustup installs it on the first build.
- A GPU that supports Vulkan, DirectX 12 or Metal.

## Getting started

```sh
git clone https://github.com/ardacbk/PapinVox.git
cd PapinVox
cargo run --release -p voxel-demo
```

Click inside the window to capture the mouse. Press Esc to release it.

The default voxel is 10 cm. Pass `--res 2` (5 cm) or `--res 4` (2.5 cm) for finer voxels; every tool below accepts it too. Physics colliders and water always work on a 10 cm grid.

## Controls

| Input | Action |
| --- | --- |
| WASD, Space, C | Fly camera (hold Shift to move faster) |
| F | Toggle walk mode (gravity, jump, auto step-up) |
| Left / right mouse | Dig / place (hold to repeat) |
| 1–9, mouse wheel | Material: stone, dirt, grass, sand, planks, log, brick, glowstone, water |
| `[` `]` | Brush radius (0 = single cell) |
| B | Sphere / cube brush |
| Ctrl+Z | Undo the last edit |
| K | Support check on placement (blocks placed in mid-air fall) |
| T / Y | Rotate the sun |
| F1–F4 | Shaded · ray-step heatmap · normals · depth |
| G / O / R / V | Shadows / ambient occlusion / render scale / vsync |
| F5 / F9 | Quick save / load (`saves/quick.replay`) |
| P | Print counters to the console |

## Tools

```sh
cargo run --release -p voxel-demo -- --bench                       # fixed camera path at 1920×1080, frame-time stats and CSV
cargo run --release -p voxel-demo -- --shot shots                  # render the screenshot set offscreen
cargo run --release -p voxel-core --bin headless                   # GPU-free simulation, three runs, digests compared
cargo run --release -p voxel-core --bin headless -- --scenario river   # water load scenario
cargo test --release --workspace                                   # GPU tests are skipped when no adapter is available
```

## Performance

These numbers come from a laptop RTX 3050 Ti at 1920 × 1080. Frame times on the benchmark path:

| Voxel size | Full quality | No shadows | Half render scale |
| --- | --- | --- | --- |
| 10 cm | 6.2 ms | 4.4 ms | 2.2 ms |
| 5 cm | 8.8 ms | 6.0 ms | 3.0 ms |
| 2.5 cm | 13.4 ms | 9.0 ms | 4.8 ms |

Full quality includes shadows and ambient occlusion. A simulation tick usually takes 1–3 ms. Large edits at fine voxel sizes, such as a crater several metres wide at 2.5 cm, can still take a few hundred milliseconds.

## Project layout

```
crates/
  voxel-core/    world storage and generation, fixed-step simulation, support analysis,
                 rigid bodies, water, CPU reference ray caster, headless runner (no GPU)
  voxel-render/  wgpu compute ray tracer (trace.wgsl) and GPU buffer management
  voxel-demo/    windowed app: input, editing, save/load, benchmark and screenshots
```

One cell is 10 cm. The default world is 20 × 10 × 20 chunks, which is 64 × 32 × 64 m.
