//! Resolution 8 (1.25 cm cells, one brick per 10 cm). The resolution is
//! process-wide, so these tests live in their own test binary.

use papinvox_core::glam::IVec3;
use papinvox_core::material::ids::{STONE, WATER};
use papinvox_core::sim::{Command, Sim};
use papinvox_core::world::{EditShape, World, AIR, CHUNK};

const R: i32 = 8;

#[test]
fn a_rotated_log_keeps_its_crosscut_at_shallow_view_angles() {
    use papinvox_core::body::VoxelBody;
    use papinvox_core::glam::{Quat, Vec3};
    use papinvox_core::material::ids::LOG;

    papinvox_core::set_res(R);
    let mut cells = Vec::new();
    for y in 0..160 {
        for z in 0..32 {
            for x in 0..32 {
                cells.push((IVec3::new(x, y, z), LOG));
            }
        }
    }
    let rot = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let mut sim = Sim::new(World::with_chunks(IVec3::splat(8)));
    sim.spawn_body(VoxelBody::from_local(0, IVec3::new(32, 160, 32), &cells, Vec3::splat(128.), rot));
    let local = IVec3::new(16, 80, 0);
    let dir = (rot.inverse() * Vec3::new(0., -8., 63.)).round().as_ivec3();
    sim.submit(Command::Hew { body: sim.bodies[0].id, local, dir, bite: 12 });
    sim.step();
    assert_eq!(sim.bodies.len(), 1);
    let removed: Vec<_> = cells.iter().filter(|(p, _)| sim.bodies[0].get(*p) == AIR).collect();
    assert!(!removed.is_empty());
    assert!(removed.iter().all(|(p, _)| (p.y - local.y).abs() <= 18));
}

fn rock(n: IVec3, room: (IVec3, IVec3)) -> World {
    papinvox_core::set_res(R);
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
    assert_eq!(sim.water.held(), 16 * 512, "placed water in units");
    for _ in 0..300 {
        sim.step();
    }
    let wt = &mut sim.water;
    assert!(wt.balanced(), "water balance");
    let (sum, over) = wt.audit(&sim.world);
    assert_eq!((sum, over), (wt.total, 0));
    // it fell to the floor of the room: the lowest water layer holds water
    let floor: i64 = (0..4).flat_map(|x| (0..4).map(move |z| (x, z))).map(|(x, z)| wt.vol(IVec3::new(1 + x, 1, 1 + z)) as i64).sum();
    assert!(floor > 0, "water reached the floor");
}

/// The placement guard scales with the voxel size: at 1.25 cm the player is
/// 48 cells wide and 132 tall, and a block at the shoulder is refused.
#[test]
fn placement_guard_at_1_25cm() {
    papinvox_core::set_res(R);
    let p = papinvox_core::player::Player::new(papinvox_core::glam::Vec3::new(100.0, 50.0, 100.0));
    assert!(p.overlaps_cells(&[IVec3::new(77, 60, 100)]), "shoulder, 23 cells out");
    assert!(p.overlaps_cells(&[IVec3::new(100, 181, 100)]), "head, 131 cells up");
    assert!(!p.overlaps_cells(&[IVec3::new(100, 182, 100)]), "on the head");
    assert!(!p.overlaps_cells(&[IVec3::new(75, 60, 100)]), "beside the body");
}

/// Walking cost at 1.25 cm: µs per player step on flat ground (printed).
#[test]
fn walk_step_cost_at_1_25cm() {
    let w = rock(IVec3::new(4, 7, 4), (IVec3::new(0, 16, 0), IVec3::new(128, 220, 128)));
    let mut p = papinvox_core::player::Player::new(papinvox_core::glam::Vec3::new(40.0, 16.0, 40.0));
    let wish = papinvox_core::glam::Vec3::new(1.0, 0.0, 0.7).normalize() * 4.0 / papinvox_core::voxel_size_m();
    let t = std::time::Instant::now();
    for i in 0..240 {
        p.step(&w, wish, i % 60 == 0, 1.0 / 60.0);
    }
    let us = t.elapsed().as_micros() as f64 / 240.0;
    println!("walk at 1.25 cm: {us:.1} µs per step, feet at {}", p.pos);
    assert!(p.pos.x > 50.0, "walked");
}

/// A 2 m × 2 m × 10 cm deck on one pillar (204 800 cells): its support
/// search is spread over ticks, each tick's support work stays bounded, and
/// the whole deck falls as one body (printed: ticks and worst tick).
#[test]
fn big_deck_falls_at_1_25cm() {
    papinvox_core::set_res(R);
    let mut w = World::new();
    for z in 0..6 {
        for y in 0..4 {
            for x in 0..6 {
                w.ensure_chunk(IVec3::new(x, y, z));
            }
        }
    }
    let mut sim = Sim::new(w);
    let log = papinvox_core::material::ids::LOG;
    let planks = papinvox_core::material::ids::PLANKS;
    sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: IVec3::new(92, 0, 92), max: IVec3::new(100, 100, 100) }, material: log });
    sim.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: IVec3::new(16, 100, 16), max: IVec3::new(176, 108, 176) }, material: planks });
    sim.step();
    sim.counters = Default::default();
    sim.submit(Command::Edit { op_id: 3, shape: EditShape::Box { min: IVec3::new(92, 50, 92), max: IVec3::new(100, 51, 100) }, material: AIR });
    let mut ticks = 0;
    while sim.counters.detached_clusters == 0 {
        sim.step();
        ticks += 1;
        assert!(ticks < 2000, "never fell");
    }
    let c = &sim.counters;
    println!("deck fell {ticks} ticks after the cut; worst support tick {} µs, worst tick {} µs", c.max_support_us, c.max_tick_us);
    assert_eq!(c.detached_cells, 160 * 160 * 8 + 8 * 8 * 49);
    assert_eq!(sim.bodies.len(), 1);
    assert_eq!(sim.world.material(IVec3::new(50, 104, 50)), AIR);
}

/// Parts of at most a 10 cm cube (512 cells at 1.25 cm) crumble away when
/// they break off; a bigger one still becomes a body.
#[test]
fn tiny_parts_crumble_at_1_25cm() {
    let room = (IVec3::new(16, 16, 16), IVec3::new(80, 80, 80));
    let mut sim = Sim::new(rock(IVec3::new(3, 3, 3), room));
    // a 4 × 4 × 4 chip and a 10 × 10 × 10 block hanging from the ceiling by a layer each
    sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: IVec3::new(24, 75, 24), max: IVec3::new(28, 80, 28) }, material: STONE });
    sim.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: IVec3::new(50, 69, 50), max: IVec3::new(60, 80, 60) }, material: STONE });
    sim.step();
    sim.submit(Command::Edit { op_id: 3, shape: EditShape::Box { min: IVec3::new(24, 79, 24), max: IVec3::new(28, 80, 28) }, material: AIR });
    sim.submit(Command::Edit { op_id: 4, shape: EditShape::Box { min: IVec3::new(50, 79, 50), max: IVec3::new(60, 80, 60) }, material: AIR });
    for _ in 0..10 {
        sim.step();
    }
    let c = &sim.counters;
    assert_eq!((c.crumbled_parts, c.crumbled_cells), (1, 64));
    assert_eq!((c.detached_clusters, c.detached_cells), (1, 1000));
    assert_eq!(sim.bodies.len(), 1);
    assert_eq!(sim.world.material(IVec3::new(25, 76, 25)), AIR, "the chip is gone");
    let crumb = sim.crumbs.last().expect("a crumb for the effects");
    assert_eq!((crumb.material, crumb.cells), (STONE, 64));
    assert!((crumb.at - papinvox_core::glam::Vec3::new(26.0, 77.0, 26.0)).length() < 0.01, "{}", crumb.at);
}

#[test]
fn terrain_mirror_counts_half_bricks_across_chunk_boundaries() {
    use papinvox_core::{body::VoxelBody, glam::Quat};
    papinvox_core::set_res(R);
    let mut world = World::with_chunks(IVec3::splat(4));
    let p = IVec3::splat(CHUNK);
    world.fill_box(p, p + IVec3::new(8, 4, 8), STONE);
    let q = p - IVec3::X * R;
    world.fill_box(q, q + IVec3::new(8, 4, 8), STONE);
    world.set_raw(q, AIR);
    world.compact_all();
    let mut sim = Sim::new(world);
    sim.spawn_body(VoxelBody::from_local(1, IVec3::ONE, &[(IVec3::ZERO, STONE)], (p + IVec3::Y * 12).as_vec3(), Quat::IDENTITY));
    sim.step();
    assert!(sim.rigid.mirrors(p) && sim.rigid.mirrors(q));
    assert!(sim.rigid.terrain_has(p));
    assert!(!sim.rigid.terrain_has(q));
}

/// Chiselling one 1.25 cm cell gives a puff of a crumb or two, no larger
/// than the cell and short-lived; a 20 cm brush still throws a spray.
#[test]
fn a_dig_throws_chips_in_proportion_to_the_cut() {
    use papinvox_core::effects::Effects;
    papinvox_core::set_res(R);
    let mut world = World::new();
    world.fill_box(IVec3::splat(-4 * R), IVec3::splat(4 * R), STONE);
    let thrown = |shape: EditShape| {
        let mut fx = Effects::new();
        fx.dig(&world, &shape);
        let n = fx.emitters.iter().map(|e| e.count).sum::<u32>();
        (n, fx.emitters.iter().map(|e| e.size).max().unwrap_or(0), fx.emitters.iter().map(|e| e.life.1).fold(0.0, f32::max))
    };
    let (one, size, life) = thrown(EditShape::Cell(IVec3::ZERO));
    assert!((1..=2).contains(&one), "one cell threw {one} chips");
    assert_eq!(size, 1, "a chip no larger than the cell");
    assert!(life < 1.0, "crumbs of a cell settle within a second: {life}");
    let (brush, ..) = thrown(EditShape::Sphere { center: IVec3::ZERO, radius: 2.0 * R as f32 });
    assert!(brush >= 40, "a brush threw only {brush} chips");
}
