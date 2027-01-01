//! papinvox-core: the world, the simulation and the reference algorithms of the
//! PapinVox voxel engine. Everything here builds, runs and tests without a GPU.
//!
//! * [`world`]: the sparse world (chunks of 32³ cells in bricks of 8³) and edits.
//! * [`sim`]: the deterministic 60 Hz simulation: commands, edits, undo,
//!   structural support, water, rigid bodies; replays and digests.
//! * [`gen`] and [`flora`]: the seeded landscape and its plants.
//! * [`physics`] and [`body`]: voxel rigid bodies on Rapier.
//! * [`water`]: volume-conserving cellular water.
//! * [`leaves`]: leaves that come off, drift down and lie.
//! * [`cloth`]: curtains, flags and awnings that hang and sway.
//! * [`fire`]: fire that spreads through what burns and leaves embers.
//! * [`player`]: the walking player (collision, steps, slopes, crouching).
//! * [`raycast`]: the CPU mirror of the GPU traversal and the GPU grid layout.
//! * [`lod`]: coarser copies of the world for distant pixels, and the far
//!   land beyond it.
//! * [`stream`]: the land past the generated box, loaded round the player.
//! * [`save`]: checkpoints (base seed plus changed chunks).
//! * [`material`]: the material catalog.
//! * [`prefab`]: boxes of cells to copy, turn and stamp back in.
//! * [`cast`]: forms of any size to put into the world whole.
//!
//! One cell is 1.25 cm ([`VOXEL_M`]); [`RES`] cells make up the 10 cm of a
//! physics cell.

mod alpine;
mod bits;
pub mod body;
pub mod body_cells;
pub mod cache;
pub mod cast;
pub mod caves;
pub mod cloth;
pub mod crew;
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
pub mod leaves;
pub mod lights;
pub mod lod;
pub mod material;
pub mod mesh;
pub mod nature;
pub mod object;
pub mod packed;
pub mod physics;
pub mod player;
pub mod prefab;
pub mod raycast;
pub mod replay;
pub mod river;
pub mod rng;
pub mod save;
pub mod scenario;
pub mod sim;
pub mod strain;
pub mod stream;
pub mod support;
pub mod vox;
pub mod water;
pub mod world;

pub use glam;

/// Cells per 10 cm, the edge of a physics cell and of a brick.
pub const RES: i32 = 8;

/// Edge of a physics cell, a brick, in metres.
pub const BRICK_M: f32 = 0.1;

/// Edge of a cell in metres.
pub const VOXEL_M: f32 = 0.1 / RES as f32;

/// The crate README's example is compiled as a doc test.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctest;

/// The tests lay their scenes out in decimetres.
#[cfg(test)]
pub(crate) mod scene {
    use crate::{world::MaterialId, RES};
    use glam::{IVec3, Vec3};

    pub(crate) fn dm(x: i32, y: i32, z: i32) -> IVec3 {
        IVec3::new(x, y, z) * RES
    }

    pub(crate) fn dmf(x: f32, y: f32, z: f32) -> Vec3 {
        Vec3::new(x, y, z) * RES as f32
    }

    /// The cells of a block of `size` cells.
    pub(crate) fn block(size: IVec3, m: MaterialId) -> Vec<(IVec3, MaterialId)> {
        (0..size.element_product()).map(|i| (IVec3::new(i % size.x, i / size.x % size.y, i / (size.x * size.y)), m)).collect()
    }
}
