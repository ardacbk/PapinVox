//! Equal input energy at 2.5 cm. The plate geometry and the material
//! decide the fracture, including when another plate is close behind.
use glam::{IVec3, Vec3};
use papinvox_core::{
    impact::{broken_cells, Damage},
    material::{ids::*, register, toughness, MaterialDef},
    world::MaterialId,
};

#[test]
fn the_same_tool_dents_a_board_more_deeply_than_stone() {
    papinvox_core::set_res(4);
    let blow = |m| Damage::natural(5000., m, Vec3::Z);
    let (plank, log, stone) = (blow(PLANKS), blow(LOG), blow(STONE));
    eprintln!(
        "plank, log, stone, J/m³: {}, {}, {}, crush depths: {}, {}, {}",
        toughness(PLANKS),
        toughness(LOG),
        toughness(STONE),
        plank.crush,
        log.crush,
        stone.crush
    );
    assert!(plank.crush > log.crush && log.crush > stone.crush);
    let energy = |m| toughness(m) * papinvox_core::impact::MIN_CRUSH_M3;
    assert!(energy(PLANKS) < energy(LOG) && energy(LOG) < energy(STONE));
    assert!(plank.crack > stone.crack);
}

fn sample(m: MaterialId, thickness: i32, energy: f32, seed: u32) -> [usize; 4] {
    use std::collections::BTreeMap;
    let hit = Vec3::new(64.5, 64.5, 0.5);
    let d = Damage::natural(energy, m, Vec3::Z);
    let cuts = broken_cells(|_| m, hit + Vec3::Z * d.crush * 0.4, &d, seed, IVec3::ZERO, IVec3::new(127, 127, thickness - 1));
    let mut columns = BTreeMap::new();
    for (c, _) in &cuts {
        *columns.entry((c.x, c.y)).or_insert(0) += 1;
    }
    let thru = columns.values().filter(|&&n| n == thickness).count();
    let centre = columns.get(&(64, 64)).copied().unwrap_or_default();
    [cuts.len(), columns.len(), thru, centre as usize]
}

#[test]
fn compare_equal_sheets_under_the_same_point_load() {
    papinvox_core::set_res(4);
    for energy in [1000., 2000., 5000., 10000.] {
        for thick in [4, 8, 16] {
            let mean = |m| {
                let mut sum = [0; 4];
                for seed in 0..16 {
                    for (s, n) in sum.iter_mut().zip(sample(m, thick, energy, seed)) {
                        *s += n;
                    }
                }
                sum.map(|n| n / 16)
            };
            let wood = mean(PLANKS);
            let stone = mean(STONE);
            eprintln!("{energy} J, {thick} layers: removed / area / through / depth, plank {wood:?}, stone {stone:?}");
            assert!(wood[0] > stone[0]);
            assert!(wood[2] >= stone[2]);
            if thick == 4 {
                assert!(wood[2] > stone[2]);
            }
            if thick == 16 && energy <= 2000. {
                assert!(wood[3] > stone[3]);
            }
        }
    }
}

#[test]
fn a_local_blow_cannot_cross_an_air_gap() {
    papinvox_core::set_res(4);
    let mut across = 0;
    for m in [STONE, PLANKS, BRICK, DIRT] {
        let hit = Vec3::new(40.5, 40.5, 0.5);
        let d = Damage::natural(5000., m, Vec3::Z);
        let cuts = broken_cells(|p| if p.z == 3 || p.x == 45 { AIR } else { m }, hit + Vec3::Z * d.crush * 0.4, &d, 119, IVec3::ZERO, IVec3::new(79, 79, 11));
        let beyond = cuts.iter().filter(|(c, _)| c.z > 3 || c.x > 45).count();
        eprintln!("material {m}: {beyond} beyond a gap out of {}", cuts.len());
        assert!(cuts.iter().any(|(c, _)| c.z < 3 && c.x < 45));
        across += beyond;
    }
    assert_eq!(across, 0);
}

/// A transverse point load peels real lengths of wood out of a board.
/// The remaining body must have loose, elongated solid components.
#[test]
fn transverse_bending_releases_solid_splinters() {
    use papinvox_core::body::VoxelBody;
    papinvox_core::set_res(4);
    let whole: Vec<_> = (0..4 * 80 * 80).map(|i| (IVec3::new(i % 80, i / 80 % 80, i / 6400), PLANKS)).collect();
    let mut splinters = 0;
    let mut strikes = 0;
    for seed in 0..16 {
        let mut board = VoxelBody::from_world_cells(7, &whole);
        board.rot = glam::Quat::from_rotation_y(0.67);
        let d = Damage::natural(5000., PLANKS, board.rot * Vec3::Z);
        let centre = board.to_world(Vec3::new(40.5, 40.5, 0.4 * d.crush));
        let gone = board.shatter(centre, &d, seed);
        assert!(gone.len() < whole.len() / 6);
        let count = board
            .components()
            .iter()
            .filter(|p| {
                let (a, b) = p.iter().fold((IVec3::MAX, IVec3::MIN), |(a, b), &(c, _)| (a.min(c), b.max(c)));
                let size = b - a + 1;
                size.x >= 3 * size.y.max(size.z) && size.y >= 2 && size.z >= 2 && p.len() >= 32
            })
            .count();
        strikes += usize::from(count > 0);
        splinters += count;
    }
    eprintln!("{splinters} long splinters across {strikes} of 16 point blows");
    assert!(strikes >= 12);
}

#[test]
fn a_saved_blow_keeps_its_rule_until_the_upgrade_is_replayed() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save::{read_checkpoint, write_checkpoint},
        sim::{parse_replay, write_replay, Command, Sim},
        world::World,
    };
    papinvox_core::set_res(4);
    let chunks = IVec3::splat(2);
    let p = GenParams { chunks, res: 4, scene: Scene::Stored, ..Default::default() };
    let mut world = World::with_chunks(chunks);
    for z in [24, 28] {
        world.fill_box(IVec3::new(5, 0, z), IVec3::new(60, 58, z + 3), STONE);
    }
    let mut sim = Sim::new(world);
    sim.support_rev = 11;
    let checkpoint = write_checkpoint(&sim, &p);
    let gap_damage = |s: &Sim| (5..60).flat_map(|x| (0..58).map(move |y| IVec3::new(x, y, 28))).filter(|&c| s.world.material(c) != STONE).count();
    let strike = Command::Strike { at: Vec3::new(32.5, 26.5, 24.), dir: Vec3::Z, energy: 5000. };
    for upgrade in [false, true] {
        let (mut s, _) = read_checkpoint(&checkpoint).unwrap();
        assert_eq!(s.support_rev, 11);
        if upgrade {
            s.submit(Command::Rules { rev: 12 });
        }
        s.submit(strike.clone());
        s.step();
        assert!(s.blows[0].broken > 0);
        let behind = gap_damage(&s);
        eprintln!("rule {}: {behind} missing on the next plate", s.support_rev);
        assert_eq!(behind == 0, upgrade);
        let (mut replay, _) = read_checkpoint(&checkpoint).unwrap();
        for c in parse_replay(&write_replay(&s.log)).unwrap() {
            replay.submit_timed(c);
        }
        replay.step();
        assert_eq!(replay.digest(), s.digest());
        assert_eq!(replay.blows, s.blows);
    }
}

/// The top patch of this sheet fills half a physics cell. Both of its
/// narrower lower patches used to disappear from the contact shape.
/// That put the entire collider *above* the centre of mass.
#[test]
fn the_thin_end_of_a_tapered_fragment_reaches_the_floor() {
    use papinvox_core::{body::VoxelBody, sim::Sim, world::World};
    papinvox_core::set_res(4);
    let cells: Vec<_> =
        (0..4 * 12 * 2).map(|i| IVec3::new(i % 4, i / 4 % 12, i / 48)).filter(|p| p.y >= 8 || (1..3).contains(&p.x)).map(|p| (p, STONE)).collect();
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::ZERO, IVec3::new(64, 8, 64), STONE);
    let mut sim = Sim::new(world);
    let mut part = VoxelBody::from_world_cells(0, &cells);
    part.pos = Vec3::new(30., 16., 30.);
    assert!(part.mass.com.y < 8.);
    let id = sim.spawn_body(part);
    sim.step();
    let foot = sim.rigid.cast_ray_body(id, Vec3::new(32., 8., 31.), Vec3::Y, 40.).unwrap();
    assert!(foot < 9., "only the top of the sheet had contacts: {foot} cells");
    for _ in 1..240 {
        sim.step();
    }
    eprintln!("tapered sheet: {foot:.2} cells above floor at first step, {} recoveries", sim.counters.bodies_surfaced);
    assert_eq!(sim.counters.bodies_surfaced, 0);
    assert_eq!(sim.bodies.len(), 1);
    assert!(sim.bodies[0].sleeping);
}

#[test]
fn coarse_blocks_also_stop_at_the_first_discontinuity() {
    papinvox_core::set_res(4);
    let damage = Damage::of(5000., STONE);
    let cells = broken_cells(|p| if p.z == 2 { AIR } else { STONE }, Vec3::new(11.5, 11.5, 0.5), &damage, 3, IVec3::ZERO, IVec3::splat(23));
    assert!(!cells.is_empty());
    assert!(cells.iter().all(|(p, _)| p.z < 2));
}

fn glass() -> MaterialId {
    use std::sync::OnceLock;
    static PANE: OnceLock<MaterialId> = OnceLock::new();
    *PANE.get_or_init(|| register(MaterialDef::new("clear_plate", [0.7; 3]).glass([0.96; 3], 0.01)).unwrap())
}

#[test]
fn cracking_stops_at_an_air_gap_in_front_or_along_the_pane() {
    papinvox_core::set_res(4);
    let m = glass();
    let material = |p: IVec3| if p.x != 50 && (p.z < 2 || p.z >= 8) { m } else { AIR };
    let centre = Vec3::new(40.0, 40.0, 0.5);
    let size = IVec3::new(80, 80, 10);
    let d = Damage::natural(1700., m, Vec3::Z);
    let gone = broken_cells(material, centre, &d, 19, IVec3::ZERO, size - 1);
    let beyond = gone.iter().filter(|(p, _)| p.z >= 8 || p.x > 50).count();
    eprintln!("{} glass cells broken, {beyond} across a gap", gone.len());
    assert_eq!(beyond, 0);
    assert!(gone.iter().any(|(p, _)| p.z == 1 && (p.y - 40).abs() > 20));
}

#[test]
fn a_glancing_blow_runs_cracks_in_the_pane_plane() {
    papinvox_core::set_res(4);
    let m = glass();
    let d = Damage::natural(1400., m, Vec3::new(0.96, 0., 0.28));
    let size = IVec3::new(88, 88, 5);
    let gone = broken_cells(|_| m, Vec3::new(44., 44., 0.5), &d, 32, IVec3::ZERO, size - 1);
    let through: std::collections::BTreeSet<_> = gone.iter().map(|(p, _)| (p.x, p.y, p.z)).collect();
    let across = (0..88)
        .flat_map(|x| (0..88).map(move |y| (x, y)))
        .filter(|&(x, y)| (x - 44i32).abs() > 16 && (y - 44i32).abs() > 16 && (0..5).all(|z| through.contains(&(x, y, z))))
        .count();
    eprintln!("{across} through cracks away from both centre lines");
    assert!(across > 8);
}
