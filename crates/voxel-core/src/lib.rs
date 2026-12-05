//! voxel-core — GPU-free world, simulation and reference algorithms.
//!
//! Everything here builds and tests without a GPU (P01-T04).

pub mod body;
pub mod gen;
pub mod material;
pub mod packed;
pub mod physics;
pub mod player;
pub mod raycast;
pub mod rng;
pub mod sim;
pub mod support;
pub mod water;
pub mod world;

pub use glam;

/// Size of one solid cell in metres.
pub const VOXEL_SIZE_M: f32 = 0.1;
