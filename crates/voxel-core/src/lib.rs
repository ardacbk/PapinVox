//! voxel-core — GPU-free world, simulation and reference algorithms.
//!
//! Everything here builds and tests without a GPU (P01-T04).

pub mod body;
pub mod effects;
pub mod fasthash;
pub mod flora;
pub mod gen;
pub mod material;
pub mod packed;
pub mod physics;
pub mod player;
pub mod raycast;
pub mod rng;
pub mod save;
pub mod scenario;
pub mod sim;
pub mod support;
pub mod vox;
pub mod water;
pub mod world;

pub use glam;

use std::sync::atomic::{AtomicI32, Ordering};

static RES: AtomicI32 = AtomicI32::new(1);

/// Set the resolution (cells per 10 cm: 1, 2, 4) once at startup, before any
/// world, simulation or physics is built. Generation takes it from `GenParams`;
/// physics, bodies and the player read it from here.
pub fn set_res(r: i32) {
    RES.store(r.max(1), Ordering::Relaxed);
}

/// Cells per 10 cm.
pub fn res() -> i32 {
    RES.load(Ordering::Relaxed)
}

/// Size of one solid cell in metres.
pub fn voxel_size_m() -> f32 {
    0.1 / res() as f32
}
