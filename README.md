# PapinVox

An open-source voxel game engine written in Rust. Voxels are drawn directly on the GPU: a compute shader casts a ray per pixel through a sparse brick grid, with no mesh generation step. The whole world can be edited, and every edit feeds into structural support, rigid-body physics and volumetric water. The simulation is deterministic, and games are built on it through a small `Game` trait.

![Overview](docs/screenshots/overview.webp)

## Features

- **Direct voxel ray tracing** with shadows, ambient occlusion, reflections, light shafts, bloom and temporal upscaling; 1.25 cm voxels by default.
- **A fully editable world:** dig, build, blast, copy and paste, set fire; undo.
- **Structural support:** whatever loses its connection to the ground breaks off and falls as a rigid body ([Rapier](https://rapier.rs)).
- **Volumetric water** that keeps its volume exactly, floats bodies and splashes.
- **A generated landscape** with no edge: a valley, a creek and seven kinds of tree, grown from a seed.
- **Appearance recipes:** how each material looks is a small script, reloaded while the game runs.
- **Deterministic simulation and small saves:** replays match bit for bit; a save stores only what changed.
- **For games:** a window, input, gamepads, rebindable keys, sound, saves with autosave, MagicaVoxel import.

The full list, with numbers, is in [docs/FEATURES.md](docs/FEATURES.md).

| | |
| --- | --- |
| ![Creek and bridge](docs/screenshots/creek-and-bridge.webp) | ![Light shafts](docs/screenshots/light-shafts.webp) |
| ![Rigid bodies](docs/screenshots/rigid-bodies.webp) | ![Splash](docs/screenshots/splash.webp) |

## Getting started

You need Rust (the pinned version installs itself on the first build) and a GPU with Vulkan, DirectX 12 or Metal. On Linux, also the ALSA and udev headers (`libasound2-dev libudev-dev` on Debian and Ubuntu).

```sh
git clone https://github.com/ardacbk/PapinVox.git
cd PapinVox
cargo run --release -p papinvox-demo
```

Choose **Play** to start. WASD walks, hold left to dig or right to grow terrain,
and Esc opens the menu. Switch between English and Turkish with EN/TR.
Press **G** for field tools and the workshop, **Tab** for objects and
**R** for the previous tool. In the pack, point at a tool and press 1–9
to pin it to the belt. See [docs/DEMO.md](docs/DEMO.md) for the controls.

Use **Earthshift** to move soil out to a rim or back into a hollow.
Fell trees with the wood axe, pull a loose log with the tow rope, plant
saplings, light a trail or build a bridge between two banks.

Open the **Atlas** with **F7** to survey Wildwood, mark a camp and
unlock building plans. With **Skiff**, left click on open water to launch,
row with W/S, steer with A/D and leave with E. **F8** starts a two-lap
time trial on a wide stretch of water. You can also launch a copied build.
Right click with **Blast** to split a floating hull. Build a **Sluice**
from the Atlas, right click with **Water jet** to fill it, then dig through
the timber gate to release the water.
**New world** previews seeds for Wildwood, Ember Gorge, River Valley and Highlands.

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
    run(Config::default(), || GenParams::at_res(papinvox_core::res()), Rain)
}
```

[docs/GAMES.md](docs/GAMES.md) covers the rest (UI, saves, sound, key bindings, your own terrain and materials) and the examples: `cargo run --release -p papinvox-app --example glow_hunt`.

## Crates

| Crate | What it is |
| --- | --- |
| [`papinvox-core`](crates/papinvox-core) | World, generation, simulation, physics, water, saves. Needs no GPU. |
| [`papinvox-render`](crates/papinvox-render) | The wgpu ray-tracing renderer. |
| [`papinvox-app`](crates/papinvox-app) | Window, input, sound and the frame loop. Depend on this one for a game. |
| [`papinvox-demo`](crates/papinvox-demo) | The demo and its benchmark and screenshot tools (not published). |

[ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the engine works inside; [ROADMAP.md](docs/ROADMAP.md) lists what it does not do yet; [CHANGELOG.md](CHANGELOG.md) lists the changes.

## Contributing

**Pull requests are not accepted yet**: the API still changes often. Bug reports, questions and feedback in [issues](https://github.com/ardacbk/PapinVox/issues) are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers the setup and the checks; please follow the [code of conduct](CODE_OF_CONDUCT.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
