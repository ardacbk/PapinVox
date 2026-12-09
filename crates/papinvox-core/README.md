# papinvox-core

The part of the [PapinVox](https://github.com/ardacbk/PapinVox) voxel engine
that needs no GPU: world storage and generation, the deterministic fixed-step
simulation (structural support, rigid bodies through Rapier, volumetric
water), saves and checkpoints, and a CPU reference ray caster. It runs on a
server, in tests and in tools.

Depend on this crate for headless simulation. To make a game with a window,
depend on [`papinvox-app`](https://crates.io/crates/papinvox-app), which
re-exports what a game needs from here.

```rust,no_run
use papinvox_core::gen::{generate_world, GenParams};
use papinvox_core::sim::Sim;

let mut sim = Sim::new(generate_world(&GenParams::at_res(1)));
for _ in 0..60 {
    sim.step(); // one 1/60 s tick
}
println!("state digest {:016x}", sim.digest());
```

`cargo run --release -p papinvox-core --example determinism` replays a session
three times and checks that the digests match bit for bit. See the
[root README](https://github.com/ardacbk/PapinVox#readme) and
[ARCHITECTURE.md](https://github.com/ardacbk/PapinVox/blob/main/docs/ARCHITECTURE.md).
