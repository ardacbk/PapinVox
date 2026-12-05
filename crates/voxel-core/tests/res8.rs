//! Resolution 8 (1.25 cm cells, one brick per 10 cm). The resolution is
//! process-wide, so these tests live in their own test binary.

use voxel_core::glam::IVec3;
use voxel_core::material::ids::{STONE, WATER};
use voxel_core::sim::{Command, Sim};
use voxel_core::world::{EditShape, World, AIR, CHUNK};

const R: i32 = 8;

fn rock(n: IVec3, room: (IVec3, IVec3)) -> World {
    voxel_core::set_res(R);
    let mut w = World::new();
    for z in 0..n.z {
        for y in 0..n.y {
            for x in 0..n.x {
                w.ensure_chunk(IVec3::new(x, y, z));
            }
        }
    }
    w.apply_edit(1 << 40, EditShape::Box { min: IVec3::ZERO, max: n * CHUNK }, STONE);
    w.apply_edit((1 << 40) + 1, EditShape::Box { min: room.0, max: room.1 }, AIR);
    w
}

/// A cell is UNIT / 512 of a water unit at this size: placed water must still
/// count (it used to round to zero per cell), and the balance must hold.
#[test]
fn placed_water_counts_at_1_25cm() {
    let room = (IVec3::new(16, 16, 16), IVec3::new(80, 80, 80));
    let mut sim = Sim::new(rock(IVec3::new(3, 3, 3), room));
    assert_eq!(sim.water.total, 0);
    // 64 × 16 × 64 cells = 4 × 1 × 4 full 20 cm water cells (16 cells across) of 512 units
    sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: IVec3::new(16, 48, 16), max: IVec3::new(80, 64, 80) }, material: WATER });
    sim.step();
    assert_eq!(sim.water.total, 16 * 512, "placed water in units");
    for _ in 0..300 {
        sim.step();
    }
    let wt = &mut sim.water;
    assert_eq!(wt.total, wt.initial + wt.sources - wt.sinks);
    let (sum, over) = wt.audit(&sim.world);
    assert_eq!((sum, over), (wt.total, 0));
    // it fell to the floor of the room: the lowest water layer holds water
    let floor: i64 = (0..4).flat_map(|x| (0..4).map(move |z| (x, z))).map(|(x, z)| wt.vol(IVec3::new(1 + x, 1, 1 + z)) as i64).sum();
    assert!(floor > 0, "water reached the floor");
}
