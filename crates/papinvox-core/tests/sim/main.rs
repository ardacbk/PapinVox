//! The simulation through its public interface, in one program.

mod cells;
mod combustion;
mod constraints;
mod disasters;
mod fracture;
mod generators;
mod materials;
mod rotation;
mod scale;
mod shatter;
mod standing;
mod water;

/// A position in decimetres.
fn dm(x: i32, y: i32, z: i32) -> papinvox_core::glam::IVec3 {
    papinvox_core::glam::IVec3::new(x, y, z) * papinvox_core::RES
}
