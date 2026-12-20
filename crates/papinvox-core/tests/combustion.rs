//! Fine-grid fire and water contacts. This binary owns its resolution.
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    fire::{block_of, Fire},
    lights::brick_light,
    material::{glows, ids},
    sim::{Command, Sim},
    world::{brick_of, World, BRICK},
};

fn empty() -> World {
    papinvox_core::set_res(4);
    World::with_chunks(IVec3::splat(3))
}

#[test]
fn any_wet_face_quenches_even_across_a_brick() {
    for d in [IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z] {
        let mut w = empty();
        let c = IVec3::splat(24) - d.max(IVec3::ZERO);
        w.write_cells(&[(c, ids::PLANKS)]);
        let mut f = Fire::default();
        f.ignite(&mut w, c, 0);
        w.write_cells(&[(c + d, ids::WATER)]);
        f.step(&mut w, 6);
        assert_eq!(w.material(c), ids::CHAR, "wet face {d}");
        assert!(!f.is_burning(block_of(c)));
        w.write_cells(&[(c, ids::LOG)]);
        assert_eq!(f.ignite(&mut w, c, 7).cells_changed, 0, "wet fuel cannot ignite");
    }
}

#[test]
fn water_separated_by_a_wall_neither_quenches_nor_hides_the_flame() {
    let mut w = empty();
    let c = IVec3::splat(16);
    w.write_cells(&[(c, ids::PLANKS), (c + IVec3::X, ids::STONE), (c + 2 * IVec3::X, ids::WATER)]);
    let mut f = Fire::default();
    f.ignite(&mut w, c, 0);
    f.step(&mut w, 6);
    assert_eq!(w.material(c), ids::EMBER);
    let b = brick_of(c);
    assert!(brick_light(w.brick(b).unwrap(), b * BRICK, &glows()).unwrap().wick.is_some());
    // Taking the burning cell away cannot leave an invisible ignition source.
    w.write_cells(&[(c, 0)]);
    f.step(&mut w, 12);
    assert!(f.is_empty());
}

#[test]
fn a_horizontal_jet_hits_fuel_before_the_water_drains_down_the_column() {
    let mut w = empty();
    let at = IVec3::new(48, 40, 48);
    w.fill_box(at - IVec3::new(0, 20, 8), at + IVec3::new(4, 12, 8), ids::PLANKS);
    let mut s = Sim::new(w);
    let from = Vec3::new(24., 42., 49.);
    s.submit(Command::Ignite { at });
    s.submit(Command::SprayWater { from, dir: Vec3::X });
    let mut steam = 0;
    for _ in 0..10 {
        s.step();
        steam += s.fire.steam.len();
    }
    assert!(steam > 0);
    assert_eq!(s.world.material(at), ids::CHAR);
    assert!(!s.fire.is_burning(block_of(at)));
    assert!(s.water.balanced());
}

#[test]
fn an_aimed_jet_reaches_a_voxel_above_or_below_the_nozzle() {
    use papinvox_core::water::spray_direction;
    papinvox_core::set_res(4);
    let from = Vec3::new(12.5, 62.5, 18.5);
    assert!(spray_direction(from, from).is_none());
    assert!(spray_direction(from, from + Vec3::Y * 160.).is_none());
    for height in [34, 62, 87] {
        let mut w = World::with_chunks(IVec3::new(8, 5, 3));
        let at = IVec3::new(168, height, 41);
        w.write_cells(&[(at, ids::PLANKS)]);
        let dir = spray_direction(from, at.as_vec3() + 0.5).unwrap();
        let mut s = Sim::new(w);
        s.submit(Command::Ignite { at });
        s.submit(Command::SprayWater { from, dir });
        let mut quenched = false;
        for _ in 0..45 {
            s.step();
            quenched |= !s.fire.steam.is_empty();
        }
        assert!(quenched && s.world.material(at) == ids::CHAR, "target {at}");
    }
}

#[test]
fn submerged_loose_embers_char_in_the_body_frame() {
    let mut w = empty();
    w.fill_box(IVec3::ZERO, IVec3::splat(64), ids::WATER);
    let mut s = Sim::new(w);
    let b = VoxelBody::from_world_cells(0, &[(IVec3::splat(32), ids::EMBER)]);
    s.spawn_body(b);
    s.step();
    assert_eq!(s.bodies[0].get(IVec3::ZERO), ids::CHAR);
    assert_eq!(s.fire.steam.len(), 1);
    assert!(s.water.balanced());
}

#[test]
fn lifted_fuel_keeps_its_deadline_through_a_cut_and_resume() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save,
        world::EditShape,
    };
    let mut w = empty();
    w.fill_box(IVec3::ZERO, IVec3::new(96, 24, 96), ids::STONE);
    let lo = IVec3::splat(24);
    w.fill_box(lo, lo + IVec3::new(28, 8, 8), ids::PLANKS);
    let mut s = Sim::new(w);
    for x in 0..7 {
        for y in 0..2 {
            for z in 0..2 {
                s.submit(Command::Ignite { at: lo + 4 * IVec3::new(x, y, z) });
            }
        }
    }
    s.submit(Command::Object { op_id: 1, at: lo, lift: true });
    s.step();
    assert_eq!(s.bodies.len(), 1);
    s.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: IVec3::new(36, 24, 20), max: IVec3::new(40, 36, 36) }, material: ids::AIR });
    s.step();
    assert_eq!(s.bodies.len(), 2);
    assert_eq!(s.fire.len(), 24);
    let p = GenParams { res: 4, chunks: IVec3::splat(3), scene: Scene::Stored, ..Default::default() };
    let (mut copy, _) = save::read_checkpoint(&save::write_checkpoint(&s, &p)).unwrap();
    assert_eq!(copy.digest(), s.digest());
    let out = (papinvox_core::material::burn(ids::PLANKS) * papinvox_core::sim::TICK_HZ as f32).ceil() as u64;
    for sim in [&mut s, &mut copy] {
        while sim.tick < out {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 2);
        assert!(sim.bodies.iter().all(|b| b.solid_cells().all(|(_, m)| m == ids::EMBER)));
        sim.step();
        assert!(sim.fire.is_empty());
        assert!(sim.bodies.iter().all(|b| b.solid_cells().all(|(_, m)| m == ids::CHAR)));
        assert!(sim.fire.steam.is_empty());
    }
}
