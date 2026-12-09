//! Resolution 2 (5 cm cells). The resolution is process-wide, so these tests
//! live in their own test binary and all use the same value.

use papinvox_core::body::{density, VoxelBody};
use papinvox_core::glam::{IVec3, Quat, Vec3};
use papinvox_core::material::ids::{PLANKS, STONE, WATER};
use papinvox_core::sim::{Command, Sim};
use papinvox_core::water::wcell;
use papinvox_core::world::{EditShape, World, AIR, CHUNK};

const R: i32 = 2;

fn setup() {
    papinvox_core::set_res(R);
}

/// Chunks of stone with air rooms (coordinates in cells).
fn rock(n: IVec3, rooms: &[(IVec3, IVec3)]) -> World {
    let mut w = World::new();
    for z in 0..n.z {
        for y in 0..n.y {
            for x in 0..n.x {
                w.ensure_chunk(IVec3::new(x, y, z));
            }
        }
    }
    w.apply_edit(1 << 40, EditShape::Box { min: IVec3::ZERO, max: n * CHUNK }, STONE);
    for (i, &(min, max)) in rooms.iter().enumerate() {
        w.apply_edit((1 << 40) + 1 + i as u64, EditShape::Box { min, max }, AIR);
    }
    w
}

/// Mass does not depend on the resolution: 1 m³ of planks weighs ρ·1 m³, and the
/// block falls onto a floor and comes to rest on it (collider on the 10 cm grid).
#[test]
fn body_mass_and_rest_at_5cm() {
    setup();
    let mut w = World::new();
    for z in 0..3 {
        for y in 0..2 {
            for x in 0..3 {
                w.ensure_chunk(IVec3::new(x, y, z));
            }
        }
    }
    // 40 cm stone floor
    let floor = 4 * R;
    w.apply_edit(1, EditShape::Box { min: IVec3::ZERO, max: IVec3::new(96, floor, 96) }, STONE);
    let mut sim = Sim::new(w);
    let n = 10 * R; // 1 m
    let cells: Vec<(IVec3, u16)> = (0..n * n * n).map(|i| (IVec3::new(i % n, (i / n) % n, i / (n * n)), PLANKS)).collect();
    let b = VoxelBody::from_local(0, IVec3::splat(n), &cells, Vec3::new(30.0, 40.0, 30.0), Quat::from_rotation_y(0.3));
    let want = density(PLANKS) as f64;
    assert!((b.mass.mass_kg as f64 - want).abs() / want < 1e-3, "mass {} kg, want {want}", b.mass.mass_kg);
    sim.spawn_body(b);
    for _ in 0..600 {
        sim.step();
        if sim.bodies[0].sleeping {
            break;
        }
    }
    let b = &sim.bodies[0];
    let (lo, _) = b.world_aabb();
    assert!(b.sleeping, "block should come to rest");
    assert!((lo.y - floor as f32).abs() <= R as f32, "rests on the floor: bottom at {} cells, floor {floor}", lo.y);
}

/// Water released into a basin at 5 cm: integer balance holds, nothing exceeds
/// capacity, and it reaches the basin.
#[test]
fn water_balance_at_5cm() {
    setup();
    let reservoir = (IVec3::new(8, 40, 8), IVec3::new(40, 80, 40));
    let basin = (IVec3::new(48, 8, 8), IVec3::new(120, 60, 56));
    let mut w = rock(IVec3::new(4, 3, 2), &[reservoir, basin]);
    w.apply_edit(1 << 41, EditShape::Box { min: reservoir.0, max: reservoir.1 }, WATER);
    let mut sim = Sim::new(w);
    let start = sim.water.total;
    assert_eq!(start, 8 * 10 * 8 * 512, "each 20 cm water cell of the full reservoir holds FULL");
    sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: IVec3::new(40, 40, 16), max: IVec3::new(48, 60, 32) }, material: AIR });
    for _ in 0..600 {
        sim.step();
    }
    let wt = &mut sim.water;
    assert!(wt.balanced(), "water balance");
    let (sum, over) = wt.audit(&sim.world);
    assert_eq!((sum, over), (wt.total, 0));
    let in_basin: i64 = (basin.0.x..basin.1.x)
        .step_by(2 * R as usize)
        .flat_map(|x| (basin.0.z..basin.1.z).step_by(2 * R as usize).map(move |z| (x, z)))
        .map(|(x, z)| wt.vol(wcell(IVec3::new(x, basin.0.y, z))) as i64)
        .sum();
    assert!(in_basin > 0, "water reached the basin floor");
}

/// A solid block placed into a full closed tank is refused at 5 cm too.
#[test]
fn full_tank_refuses_block_at_5cm() {
    setup();
    let room = (IVec3::new(8, 8, 8), IVec3::new(24, 24, 24));
    let mut w = rock(IVec3::new(1, 1, 1), &[room]);
    w.apply_edit(1 << 41, EditShape::Box { min: room.0, max: room.1 }, WATER);
    let mut sim = Sim::new(w);
    let before = sim.world.content_hash();
    sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: IVec3::new(12, 12, 12), max: IVec3::new(20, 20, 20) }, material: STONE });
    sim.step();
    assert_eq!(sim.counters.rejected_no_room, 1);
    assert_eq!(sim.world.content_hash(), before);
}
