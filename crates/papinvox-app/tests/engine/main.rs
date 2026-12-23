//! The runtime without a window: built-in controls, game hooks, drawing off
//! screen, saves and settings.

mod drawing;
mod runtime;
mod surroundings;
mod tools;

use papinvox_app::prelude::*;

/// A point given in decimetres, in cells.
pub fn dm(x: i32, y: i32, z: i32) -> IVec3 {
    IVec3::new(x, y, z) * papinvox_core::RES
}

pub fn dmf(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z) * S
}

/// Cells to a decimetre.
pub const S: f32 = papinvox_core::RES as f32;

/// The cells of a block, its corner and size in decimetres.
pub fn block(at: IVec3, size: IVec3, m: MaterialId) -> Vec<(IVec3, MaterialId)> {
    let (at, size) = (at * papinvox_core::RES, size * papinvox_core::RES);
    (0..size.element_product()).map(|k| (at + IVec3::new(k % size.x, k / size.x % size.y, k / (size.x * size.y)), m)).collect()
}

/// 10 × 4 × 10 m, a 50 cm stone floor and a 2 m wall on the +X side.
pub fn floor() -> Engine {
    let mut w = World::with_chunks(IVec3::new(24, 12, 24));
    w.fill_box(IVec3::ZERO, dm(96, 5, 96), ids::STONE);
    w.fill_box(dm(70, 5, 0), dm(72, 25, 96), ids::STONE);
    w.compact_all();
    Engine::new(w).expect("world")
}
