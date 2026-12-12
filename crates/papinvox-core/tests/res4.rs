//! Resolution 4 (2.5 cm cells, the demo's default). The resolution is
//! process-wide, so these tests live in their own test binary.

use papinvox_core::flora::specimens;
use papinvox_core::gen::{generate_world, GenParams};
use papinvox_core::glam::Vec3;
use papinvox_core::player::Player;

const R: i32 = 4;

#[test]
fn pump_outlet_handles_every_floor_alignment_and_stops_at_a_thin_lid() {
    use papinvox_core::{
        glam::IVec3,
        material::ids::STONE,
        water::{pump_outlet, Water},
        world::World,
    };
    papinvox_core::set_res(R);
    for y in 8..16 {
        let mut world = World::with_chunks(IVec3::ONE);
        world.fill_box(IVec3::ZERO, IVec3::new(32, y + 1, 32), STONE);
        let floor = IVec3::new(16, y, 16);
        let nozzle = pump_outlet(&world, floor, IVec3::Y).unwrap();
        assert!(nozzle.y > y && nozzle.y <= y + R);
        let mut water = Water::from_world(&world);
        assert!(water.pump(&world, nozzle, false) > 0);
        assert!(water.balanced());
        if y == 14 {
            assert_eq!(nozzle.y, 16);
            world.fill_box(IVec3::new(0, 16, 0), IVec3::new(32, 17, 32), STONE);
            assert_eq!(pump_outlet(&world, floor, IVec3::Y), None);
        }
    }
}

/// When the last majority collider voxel disappears, a large thin piece
/// switches to all its occupied 10 cm cells. Later cuts patch that shape.
#[test]
fn large_carves_match_fresh_colliders_and_checkpoint_mass() {
    use papinvox_core::body::VoxelBody;
    use papinvox_core::glam::{IVec3, Quat};
    use papinvox_core::material::ids::{LOG, STONE};
    use papinvox_core::physics::Physics;
    use papinvox_core::world::{EditShape, World};
    papinvox_core::set_res(R);
    let world = World::with_chunks(IVec3::new(7, 2, 7));
    let mut cells: Vec<_> = (0..192).flat_map(|z| (0..192).map(move |x| (IVec3::new(x, 0, z), LOG))).collect();
    cells.extend((1..4).flat_map(|y| (88..92).flat_map(move |z| (88..92).map(move |x| (IVec3::new(x, y, z), STONE)))));
    let mut b = VoxelBody::from_local(1, IVec3::new(192, 4, 192), &cells, Vec3::Y * 20.0, Quat::IDENTITY);
    let mut ph = Physics::new();
    ph.sync(&world, &[], std::slice::from_ref(&b));
    assert!(ph.cast_ray_body(1, Vec3::new(7.0, 60.0, 7.0), Vec3::NEG_Y, 100.0).is_none());
    for shape in
        [EditShape::Box { min: IVec3::new(88, 21, 88), max: IVec3::new(92, 24, 92) }, EditShape::Box { min: IVec3::new(0, 20, 0), max: IVec3::new(16, 24, 16) }]
    {
        let motion = b.motion();
        let removed = b.carve(&shape);
        assert!(!removed.is_empty());
        let mut parts = b.rebuild_after_carve(&removed, motion, &mut 2);
        assert_eq!(parts.len(), 1);
        b = parts.pop().unwrap();
        let fresh = VoxelBody::from_local(b.id, b.dims, &b.solid_cells().collect::<Vec<_>>(), b.pos, b.rot);
        assert_eq!(b.mass, fresh.mass);
        ph.sync(&world, &[], std::slice::from_ref(&b));
        let mut reference = Physics::new();
        reference.sync(&world, &[], &[fresh]);
        for z in (1..192).step_by(4) {
            for x in (1..192).step_by(4) {
                let origin = Vec3::new(x as f32, 60.0, z as f32);
                let ray = |ph: &Physics| ph.cast_ray_body(1, origin, Vec3::NEG_Y, 100.0);
                assert_eq!(ray(&ph), ray(&reference), "collider at {x}, {z}");
            }
        }
    }
}

#[test]
fn a_thin_plank_settles_on_still_water_at_2_5cm() {
    use papinvox_core::body::cell_m;
    use papinvox_core::gen::AcceptanceLayout;
    use papinvox_core::glam::IVec3;
    use papinvox_core::material::ids;
    use papinvox_core::sim::{Command, Sim};
    use papinvox_core::world::EditShape;
    papinvox_core::set_res(R);
    let mut sim = Sim::new(generate_world(&GenParams::acceptance(R)));
    let min = IVec3::new(28, 192, 68);
    let shape = EditShape::Box { min, max: min + IVec3::new(5, 2, 7) };
    sim.submit(Command::Edit { op_id: 1, shape, material: ids::PLANKS });
    sim.step();
    sim.submit(Command::Object { op_id: 2, at: min, lift: true });
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    for tick in 0..1800 {
        sim.step();
        if tick >= 1500 {
            let y = sim.bodies[0].com_world().y * cell_m();
            low = low.min(y);
            high = high.max(y);
        }
    }
    assert!(sim.bodies[0].sleeping, "still active after 30 s");
    assert!(high - low <= 0.01, "late vertical excursion {} m", high - low);
    assert!((sim.water_forces[0].fraction - 0.6).abs() < 0.03, "floating at displaced water equilibrium");
    let (min, max) = AcceptanceLayout::at_res(R).dam;
    sim.submit(Command::Edit { op_id: 3, shape: EditShape::Box { min, max }, material: ids::AIR });
    for _ in 0..600 {
        sim.step();
    }
    assert!(sim.bodies[0].com_world().y * cell_m() < low - 0.02, "the plank follows the receding water");
}

/// A crouching player walks into the hollow plane tree through its doorway
/// and can stand up inside; standing it stops at the doorway.
#[test]
fn hollow_plane_fits_a_crouching_player_at_2_5cm() {
    papinvox_core::set_res(R);
    let p = GenParams::specimens(R, false);
    let world = generate_world(&p);
    let (f, _) = specimens(&p, false);
    let base = f.hollows[0].0;
    let none = |_: Vec3, _: Vec3| false;
    let walk = |crouch: bool| {
        let mut pl = Player::new(base - Vec3::Z * 25.0 * R as f32);
        pl.crouch(&world, &none, crouch);
        for _ in 0..240 {
            pl.step(&world, Vec3::Z * 12.0 * R as f32, false, 1.0 / 60.0);
        }
        pl
    };
    let mut pl = walk(true);
    assert!((pl.pos.z - base.z).abs() < 4.0 * R as f32 && (pl.pos.y - base.y).abs() < 1.0, "inside the hollow: {} (base {base})", pl.pos);
    pl.crouch(&world, &none, false);
    assert!(!pl.crouching, "room to stand up inside");
    let pl = walk(false);
    assert!(base.z - pl.pos.z > 5.0 * R as f32, "standing it stops at the doorway: {} (base {base})", pl.pos);
}
