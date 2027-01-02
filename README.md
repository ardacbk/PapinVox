# PapinVox

An open-source voxel game engine written in Rust. Voxels are drawn directly on the GPU: a compute shader casts a ray per pixel through a sparse brick grid, with no mesh generation step. Every cell of the world can be dug, sculpted, built on, painted, burnt or flooded, and every change feeds into structural support, rigid-body physics and volumetric water. The simulation is deterministic, and games are built on it through a small `Game` trait.

![A pool in Wildwood between rock towers, spruces and red and orange crowns](docs/screenshots/overview.webp)

## Features

- **Direct voxel ray tracing:** 1.25 cm voxels, sun shadows, ambient occlusion, reflections, light shafts through the trees, bloom and temporal upscaling. A day runs from dawn to a starry night, with voxel clouds and rain.
- **A living landscape with no edge** grows from a seed in the High Alps, Silver Vale, Wildwood, Ember Gorge, River Valley and Highlands. Seven kinds of tree that lean and swing in the gusts from root to crown, ferns and saplings between them, grass and leaves that go with the same wind, pools, streams and rock passes. The land goes on in every direction and works the same everywhere.
- **Terrain sculpting:** pull a slope or a cliff towards you or tunnel into it, move soil between a hollow and its rim without losing any, level ground and lay paths.
- **Weather.** Snow falls on one side of Silver Vale. Watch it gather on roofs and melt back into the grass. On slower frames the game draws fewer flakes.
- **Editing tools** include brush, paint, line, box, room, ball and fill, a material picker and an inventory of 28 materials. Mark a box to copy, cut, fill or repaint it, then turn, mirror and stamp the copy. Undo and redo.
- **Field tools:** fell trees with an axe, tow logs with a rope, climb with a grapple, plant saplings and wildflowers, span a stream with a footbridge, row a skiff.
- **Structural support and physics:** whatever loses its connection to the ground breaks off and falls as a rigid body ([Rapier](https://rapier.rs)); a cut tree tips over from its foot, its limbs break and its leaves drift to the ground. Curtains and flags sway in the wind.
- **Volumetric water** fills wells, floats boats and drives moving blades in a falling stream. A return pump conserves water between two ports.
- **Fire** spreads through wood and leaves, follows falling branches and goes out on contact with water. Flames share a rising field of heat and fuel.
- **Material fracture** splits timber along the grain, sends radial cracks through connected panes and breaks stone into chunks.
- **Joints** include ropes, hinges, welds, ball joints, springs and sliders. Motors can drive, reverse or brake under a torque or force limit.
- **Torches, glass and polished floors:** flames made of voxels that flicker and light the room, clear, stained and frosted glass, ray-traced mirror images in stone and metal.
- **Appearance recipes:** how each material looks (rock strata, wood grain, masonry, mineral veins) is a small script, reloaded while the game runs.
- **Deterministic simulation and small saves:** replays match bit for bit; a save stores only what changed.
- **For games:** a window, input, gamepads, rebindable keys, English and Turkish menus, sound that echoes in caves and dulls under water, saves with autosave, MagicaVoxel and Blender import.

The full list, with numbers, is in [docs/FEATURES.md](docs/FEATURES.md).

| | |
| --- | --- |
| ![A footbridge laid across the stream](docs/screenshots/footbridge.webp) | ![Sunlight in the forest](docs/screenshots/light-shafts.webp) |
| ![A cherry tree tipping over from its cut trunk](docs/screenshots/felled-tree.webp) | ![The tool drawer open beside the stream](docs/screenshots/tools.webp) |

## Getting started

You need Rust (the pinned version installs itself on the first build) and a GPU with Vulkan, DirectX 12 or Metal. On Linux, also the ALSA and udev headers (`libasound2-dev libudev-dev` on Debian and Ubuntu).

```sh
git clone https://github.com/ardacbk/PapinVox.git
cd PapinVox
cargo run --release -p papinvox-demo
```

Choose **Play** to start on a wooded bank in the High Alps. **Shift+B** toggles the construction brush. **F12** starts a local snow shower. WASD walks, Space jumps, Esc opens the menu, and EN/TR on the home screen switches the language.

For a repeatable 1080p burning-tree benchmark, run
`cargo run --release -p papinvox-demo -- --burn output/burn`. It saves
sample frames and a CSV of simulation and rendering times. Use
`--fireline output/fireline` to compare four identical fires side by
side over time. The comparison also centres each silhouette to detect
horizontal copies. Append `--frames` to save a six-second 30 fps sequence
in `output/fireline/frames` (about 1.1 GB), with a close-up at the end.

| Key | Opens |
| --- | --- |
| **G** | The pack: Field and Workshop tools, Objects, Selection. Point at a tool and press 1–9 to pin it to the belt. |
| **B** | The side drawer of tools |
| **Tab** | Objects: glowstones, lanterns, the skiff, the footbridge |
| **R** | The previous tool |

| Tool group | Tools |
| --- | --- |
| Shaping the land | Sculpt, Earthshift, Grader, Path |
| Trees and plants | Wood axe, Sapling, Wildflowers |
| Getting around | Grapple, Tow rope, Waystone, Footbridge, Skiff |
| Workshop | Water jet, Fire, Blast, Box select, Stamp |

[docs/DEMO.md](docs/DEMO.md) lists every control.

## Making a game

Depend on `papinvox-app`, implement `Game`, and get the world, the camera and the player through `Engine`:

```rust
use papinvox_app::prelude::*;

struct Rain;

impl Game for Rain {
    // 60 times a second: drop a 30 cm block of sand 4 m above the player
    fn tick(&mut self, engine: &mut Engine) {
        if engine.sim.tick.is_multiple_of(60) {
            let m = Engine::cells_per_metre();
            let at = (engine.camera.pos + Vec3::Y * 4.0 * m).as_ivec3();
            let n = (0.3 * m) as i32;
            let cells: Vec<_> = (0..n * n * n).map(|i| (at + IVec3::new(i % n, i / n % n, i / (n * n)), ids::SAND)).collect();
            engine.spawn_body(&cells);
        }
    }
}

fn main() -> Result<(), String> {
    run(Config::default(), GenParams::default, Rain)
}
```

A game gets the building tools by default: Brush, Paint, Line, Box, Room, Ball and Fill with the 28-material inventory on **Tab**, the middle button picks up the material under the crosshair, and Ctrl+Z / Ctrl+Y undo and redo. `Engine::enable_sculpting` swaps them for the demo's field tools and objects; each group of controls can also be switched off.

[docs/GAMES.md](docs/GAMES.md) covers the rest (UI, menu pages, saves, sound, key bindings, your own terrain and materials) and the examples: `cargo run --release -p papinvox-app --example glow_hunt`.

## Crates

| Crate | What it is |
| --- | --- |
| [`papinvox-core`](crates/papinvox-core) | World, generation, simulation, physics, water, saves. Needs no GPU. |
| [`papinvox-render`](crates/papinvox-render) | The wgpu ray-tracing renderer. |
| [`papinvox-app`](crates/papinvox-app) | Window, input, tools, menus, sound and the frame loop. Depend on this one for a game. |
| [`papinvox-demo`](crates/papinvox-demo) | The demo and its benchmark and screenshot tools (not published). |

[ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the engine works inside; [ROADMAP.md](docs/ROADMAP.md) lists what it does not do yet; [CHANGELOG.md](CHANGELOG.md) lists the changes.

## Contributing

**Pull requests are not accepted yet**: the API still changes often. Bug reports, questions and feedback in [issues](https://github.com/ardacbk/PapinVox/issues) are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers the setup and the checks; please follow the [code of conduct](CODE_OF_CONDUCT.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
