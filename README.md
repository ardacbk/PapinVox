# PapinVox

A voxel sandbox engine written in Rust. Voxels are drawn directly on the GPU: a compute shader casts a ray per pixel through a sparse brick grid, with no mesh generation step. The whole world can be edited, and every edit feeds into structural support, rigid-body physics and volumetric water.

![Overview](docs/screenshots/overview.png)

## Features

- **Direct voxel ray tracing.** A wgpu compute shader walks the grid with DDA, through a two-level brick index (groups of 4³ bricks, then 8³ bricks) that lets rays skip empty space in large steps. It draws per-face lighting, ambient occlusion and sun shadows. Water is clear and gets bluer with depth. Its surface is drawn as voxels too: every top cell has its own small tilt, the calm waves move across it as one-cell steps with lit sides, and sun glints flash on single cells. Reflections show the actual scene (banks, trees, the bridge), found in screen space in a pass after the trace, with the sky where the screen ends. Caustics on everything under the water are cell-sized, and a light line marks where it meets the shore. Rays are jittered every frame and blended over time (temporal anti-aliasing), so thin voxel edges and distant voxels do not crawl or form moiré bands. Where a voxel is smaller than a pixel, shading switches to a pre-filtered surface: a smooth normal and density from the surrounding bricks replace the per-voxel detail, so far terrain and tree tops stay clean instead of grainy, and shadow rays there step a whole brick at a time. The trace can run below the window resolution: the temporal pass then resolves to full size from the jittered samples of several frames (temporal upscaling), which halves the frame time at 0.67 scale. Moving bodies are found through a bounding volume hierarchy rebuilt every frame, so hundreds of them cost about as much as a few. After an edit, only the changed bricks are uploaded, and when bodies appear or change, only those bodies are encoded again.
- **Compact storage.** Mixed bricks use a packed format: occupancy mask, palette and variable-width indices. The CPU and the GPU share the same encoding, and empty or single-material bricks take no voxel storage at all. On the GPU, bricks with identical contents share one record (reference counted, so editing one copy never touches the others); this saves about a third of the voxel memory. A moving body is stored either in the same brick format or as a flat array of cells, whichever is smaller. The 64 × 32 × 64 m default world takes about 60 MiB at 2.5 cm voxels and 7 MiB at 10 cm.
- **Editing.** Dig and place with sphere or cube brushes of any radius, using nine materials. Bricks a brush covers completely are written in one step. Every change is recorded as runs of cells along a row rather than cell by cell, so large edits stay cheap for the systems that react to them (support, physics, water) and for undo, which is supported.
- **Structural support.** After each edit, any part that is no longer connected to the ground breaks off. The search for unsupported parts gets a fixed amount of work per tick: small ones are found in the same tick, a large one stays in place for a few ticks until its search is done and then falls whole, so cutting a big structure does not stall the game.
- **Rigid bodies.** Parts that break off become voxel bodies simulated with [Rapier](https://rapier.rs). Each material has its own density, which sets the body's mass and inertia. Bodies tumble, collide with the terrain and come to rest, and you can dig into a body or split it again.
- **Volumetric water.** Water flows on a 20 cm grid and keeps its volume exactly: it fills pits, runs through channels and makes way for placed blocks. Flow keeps its momentum from step to step, and deep water pushes through its whole depth, so pools drain and level out quickly. A block is refused if the water has nowhere to go. Bodies that land in water get buoyancy and drag from it: a plank floats with about 60 % of its volume under water and drifts with the current. You can also look at the scene from under the water. A body that comes down through the surface fast throws water out of it: the cells around where it enters lose what flies up, so the surface dips, and the water is put back where its arc comes down. The amount depends on the speed and on the area that crosses the surface, and the water in the air is counted with the rest, so the total still adds up to the last unit. Splashes and falling drops send rings across the surface.
- **GPU particles and grass.** Effects live entirely on the GPU. Each frame the CPU only describes where something happens (a waterfall landing, a block hitting the water, a dig): a few emitters, not particles. Compute shaders spawn the particles into a ring of 131,072, move them, collide them with the voxel grid and keep a compacted list of the living ones, which is drawn with an indirect call. Falling and fast water throws off spray and foam that drifts on the surface; the spray of a body hitting the water is the water the simulation threw out, drawn as drops along the same arcs; bodies and blocks that sink into water leave trails of bubbles that rise and burst at the surface; digging throws chips in the colours of the removed materials. Grass blades grow on grass-topped ground around the camera: a compute pass finds them on the GPU grid, works out once per blade whether the sun reaches it, and refreshes only when the camera moves far or the terrain changes. Grass is made of voxels too: each blade is a column of whole cells on its grass cell, cut into three runs that shift by whole cells as it bends, so gusts of wind travelling across the field move the cubes from cell to cell; further away a blade is a single box. Grass also grows in the shade under tree tops. The walking player pushes the grass aside and leaves a trail that rises again over two seconds; bodies lying in the grass flatten it to a single cell. Particles and grass are only drawn, never fed back into the simulation, so they never change a digest.
- **Deterministic simulation.** The simulation runs at a fixed 60 Hz, and every edit is a timed command. A headless runner replays a session and checks that the state digests match bit for bit.
- **Save and load.** A save is a checkpoint of one finished tick: the terrain chunks that changed since generation, the water volumes and the moving bodies, in one file that is replaced atomically. The base terrain is regenerated from the seed, so a save stays small (under 1 MiB for the demo scene at 2.5 cm). Loading into the running scene takes over its untouched chunks, generates only the missing ones and uploads only those to the GPU, which takes well under 0.1 s at 2.5 cm. Support searches still running and splashed water still in the air are saved too, so a load continues exactly. The command log is saved next to it as a replay.
- **Walk mode.** A first-person player with gravity, jumping and automatic step-up. It collides with falling pieces, can stand and ride on them, and swims in deep water (jump to swim up).

## Screenshots

| | |
| --- | --- |
| ![Creek and bridge](docs/screenshots/creek-and-bridge.png) | ![Digging and building](docs/screenshots/editing.png) |
| Creek and bridge | Digging and building |
| ![Rigid bodies](docs/screenshots/rigid-bodies.png) | ![Ray step heatmap](docs/screenshots/step-heatmap.png) |
| Falling voxel bodies | Debug view: ray steps per pixel |
| ![Under water](docs/screenshots/underwater.png) | ![Still water](docs/screenshots/still-water.png) |
| A cut bridge deck floating, seen from under the water | Shallow still water: cell-sized caustics, trunks reflected |
| ![Reflections](docs/screenshots/reflections.png) | |
| Low across the creek: wave steps and the bridge mirrored | |
| ![Spray](docs/screenshots/spray.png) | ![Splash](docs/screenshots/splash.png) |
| Water pouring from a channel into a basin, with spray and foam | The cut bridge deck hitting the creek |
| ![Grass](docs/screenshots/grass.png) | ![Block splash](docs/screenshots/block-splash.png) |
| Voxel grass in the wind | A block dropped into the creek: the surface dips where the water flies out |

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

The default voxel is 2.5 cm. Pass `--res 1` (10 cm) or `--res 2` (5 cm) for coarser voxels, or `--res 8` for 1.25 cm (startup about 16 seconds); the demo tools below accept it too. `--scale 0.67` traces at two thirds of the window size and upscales over time; at 1.25 cm this is the default. The headless runner defaults to 10 cm. Physics colliders and water always work on a 10 cm grid. Startup at 2.5 cm (world generation, GPU upload and water) takes about 2.5 seconds.

## Controls

| Input | Action |
| --- | --- |
| WASD, Space, C | Fly camera (hold Shift to move faster) |
| F | Toggle walk mode (gravity, jump, auto step-up, swimming) |
| Left / right mouse | Dig / place (hold to repeat) |
| 1–9, mouse wheel | Material: stone, dirt, grass, sand, planks, log, brick, glowstone, water |
| `[` `]` | Brush radius (0 = single cell) |
| B | Sphere / cube brush |
| Ctrl+Z | Undo the last edit |
| K | Support check on placement (blocks placed in mid-air fall) |
| T / Y | Rotate the sun |
| F1–F4 | Shaded · ray-step heatmap · normals · depth |
| G / O / H / L / R / V | Shadows / ambient occlusion / temporal anti-aliasing / distant-voxel filtering / render scale (1, 0.67, 0.5) / vsync |
| F5 / F9 | Quick save / load (`saves/quick.vxs`) |
| P | Print counters to the console |

## Tools

```sh
cargo run --release -p voxel-demo -- --bench                       # fixed camera path at 1920×1080, frame-time stats and CSV
                                                                   # (VOX_BENCH_ROWS="su yakın,tam" runs only matching rows)
cargo run --release -p voxel-demo -- --shot shots                  # render the screenshot set offscreen
cargo run --release -p voxel-core --bin headless                   # GPU-free simulation, three runs, digests compared
cargo run --release -p voxel-core --bin headless -- --scenario river   # water load scenario
cargo run --release -p voxel-core --bin headless -- --checkpoint-at 300 # save mid-run, load, compare with the uninterrupted run
cargo run --release -p voxel-demo -- --scene acceptance             # small test scene: a dam opens, a walkway's post is cut, the plank drifts (--free: no script)
cargo test --release --workspace                                   # GPU tests are skipped when no adapter is available
```

## Performance

These numbers come from a laptop RTX 3050 Ti at 1920 × 1080. Frame times on the benchmark path:

| Voxel size | Full quality | No shadows | 0.67 render scale | 0.5 render scale |
| --- | --- | --- | --- | --- |
| 10 cm | 8.8 ms | 6.4 ms | 5.0 ms | 3.3 ms |
| 5 cm | 11.8 ms | 8.9 ms | 6.3 ms | 3.9 ms |
| 2.5 cm (default) | 15.4 ms | 12.7 ms | 8.5 ms | 5.4 ms |
| 1.25 cm | 22.5 ms | 17.9 ms | 11.8 ms | 7.6 ms |

Full quality includes shadows, ambient occlusion and temporal anti-aliasing (under 0.3 ms). The scaled columns trace fewer pixels and upscale to 1920 × 1080 over time. Looking down into the creek from close by costs about 14 ms at 2.5 cm, reflections included (rays cross all-water bricks in one step); grass within 12 m of the camera takes about 0.9 ms, 64,000 particles about 0.6 ms, and 256 falling bodies in view about 3 ms. The benchmark prints the GPU time of each pass. A simulation tick usually takes 1–3 ms. The largest scripted edits at 2.5 cm (digging a channel of more than a million cells in one command) take about 60 ms in one tick.

## Project layout

```
crates/
  voxel-core/    world storage and generation, fixed-step simulation, support analysis,
                 rigid bodies, water, effect emitters, checkpoints, CPU reference ray caster,
                 headless runner (no GPU)
  voxel-render/  wgpu compute ray tracer (trace.wgsl), GPU particles and grass (effects.wgsl,
                 particles.wgsl) and GPU buffer management
  voxel-demo/    windowed app: input, editing, save/load, benchmark and screenshots
```

One cell is 2.5 cm by default. The world is 64 × 32 × 64 m at every voxel size: 20 × 10 × 20 chunks at 10 cm, 80 × 40 × 80 chunks at 2.5 cm.
