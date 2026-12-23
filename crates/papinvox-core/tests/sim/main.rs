//! The simulation through its public interface, in one program.

mod cascade;
mod cells;
mod combustion;
mod constraints;
mod drops;
mod fracture;
mod generators;
mod materials;
mod rotation;
mod scale;
mod shatter;

/// A position in decimetres.
fn dm(x: i32, y: i32, z: i32) -> papinvox_core::glam::IVec3 {
    papinvox_core::glam::IVec3::new(x, y, z) * papinvox_core::RES
}
