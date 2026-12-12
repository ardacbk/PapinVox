//! Time CPU preparation of the default landscape without a window or GPU.
//! Run with cargo run --release -p papinvox-core --example startup
use glam::IVec3;
use papinvox_core::{
    gen::{generate_world, GenParams},
    raycast::GpuGrid,
};
use std::time::Instant;

fn main() {
    let res = 4;
    papinvox_core::set_res(res);
    let p = GenParams::at_res(res);
    let start = Instant::now();
    let world = generate_world(&p);
    println!("Landscape (res {res}): {:?}", start.elapsed());
    for _ in 0..3 {
        let start = Instant::now();
        let grid = GpuGrid::from_world(&world, IVec3::ZERO, p.chunks * 4);
        let elapsed = start.elapsed();
        let hash = grid.groups.iter().chain(&grid.pool).fold(0u64, |h, &w| h.wrapping_mul(0x100000001b3) ^ u64::from(w));
        println!("Grid: {elapsed:?}, {} words, hash {hash:016x}", grid.pool.len());
    }
}
