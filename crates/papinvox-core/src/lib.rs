//! papinvox-core: the world, the simulation and the reference algorithms of the
//! PapinVox voxel engine. Everything here builds, runs and tests without a GPU.
//!
//! * [`world`]: the sparse world (chunks of 32³ cells in bricks of 8³) and edits.
//! * [`sim`]: the deterministic 60 Hz simulation: commands, edits, undo,
//!   structural support, water, rigid bodies; replays and digests.
//! * [`gen`] and [`flora`]: the seeded landscape and its plants.
//! * [`physics`] and [`body`]: voxel rigid bodies on Rapier.
//! * [`water`]: volume-conserving cellular water.
//! * [`fire`]: fire that spreads through what burns and leaves embers.
//! * [`player`]: the walking player (collision, steps, slopes, crouching).
//! * [`raycast`]: the CPU mirror of the GPU traversal and the GPU grid layout.
//! * [`lod`]: coarser copies of the world for distant pixels, and the far
//!   land beyond it.
//! * [`stream`]: the land past the generated box, loaded round the player.
//! * [`save`]: checkpoints (base seed plus changed chunks).
//! * [`material`]: the material catalog.
//! * [`prefab`]: boxes of cells to copy, turn and stamp back in.
//!
//! The voxel size is one setting for the whole process ([`set_res`]); set it
//! before building a world.

mod alpine;
pub mod body;
pub mod body_cells;
pub mod cache;
pub mod caves;
pub mod effects;
pub mod fall;
pub mod far;
pub mod fasthash;
pub mod field;
pub mod fire;
pub mod flora;
pub mod gen;
mod hull;
pub mod impact;
pub mod joint;
pub mod lights;
pub mod lod;
pub mod material;
pub mod mesh;
pub mod object;
pub mod packed;
pub mod physics;
pub mod player;
pub mod prefab;
pub mod raycast;
pub mod rng;
pub mod save;
pub mod scenario;
pub mod sim;
pub mod stream;
pub mod support;
pub mod vox;
pub mod water;
pub mod world;

pub use glam;

use std::sync::atomic::{AtomicI32, Ordering};

static RES: AtomicI32 = AtomicI32::new(1);

/// Set the resolution (cells per 10 cm: 1, 2, 4, 8) once at startup, before any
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

/// The crate README's example is compiled as a doc test.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctest;
