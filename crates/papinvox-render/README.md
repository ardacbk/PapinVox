# papinvox-render

The wgpu renderer of the [PapinVox](https://github.com/ardacbk/PapinVox) voxel
engine. A compute shader casts a ray per pixel straight through the sparse
brick grid of a [`papinvox-core`](https://crates.io/crates/papinvox-core)
world, with no mesh generation step; on top come temporal accumulation,
reflections, water ripples, GPU particles and grass, bloom, an on-screen UI
layer, and appearance recipes (`assets/looks.txt`) compiled to WGSL and
swapped in while running.

Most games do not use this crate directly: depend on
[`papinvox-app`](https://crates.io/crates/papinvox-app), which owns the window
and drives the renderer every frame. Use `papinvox-render` when you bring your
own window loop or render offscreen.

See the [root README](https://github.com/ardacbk/PapinVox#readme),
[ARCHITECTURE.md](https://github.com/ardacbk/PapinVox/blob/main/docs/ARCHITECTURE.md)
and the [appearance recipe guide](https://github.com/ardacbk/PapinVox/blob/main/docs/APPEARANCE_RECIPES.md).
