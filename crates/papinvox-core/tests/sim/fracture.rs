//! Equal input energy: the plate geometry and the material
//! decide the fracture, including when another plate is close behind.
use glam::{IVec3, Vec3};
use papinvox_core::{
    impact::{broken_cells, Damage},
    material::{ids::*, register, toughness, MaterialDef},
    world::MaterialId,
};

#[test]
fn the_same_tool_dents_a_board_more_deeply_than_stone() {
    let blow = |m| Damage::of(5000., m, Vec3::Z);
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
    let hit = Vec3::new(128.5, 128.5, 0.5);
    let d = Damage::of(energy, m, Vec3::Z);
    let cuts = broken_cells(|_| m, hit + Vec3::Z * d.crush * 0.4, &d, seed, IVec3::ZERO, IVec3::new(255, 255, thickness - 1));
    let mut columns = BTreeMap::new();
    for (c, _) in &cuts {
        *columns.entry((c.x, c.y)).or_insert(0) += 1;
    }
    let thru = columns.values().filter(|&&n| n == thickness).count();
    let centre = columns.get(&(128, 128)).copied().unwrap_or_default();
    [cuts.len(), columns.len(), thru, centre as usize]
}

#[test]
fn compare_equal_sheets_under_the_same_point_load() {
    for energy in [1000., 2000., 5000., 10000.] {
        for thick in [8, 16, 32] {
            let mean = |m| {
                let mut sum = [0; 4];
                for seed in 0..8 {
                    for (s, n) in sum.iter_mut().zip(sample(m, thick, energy, seed)) {
                        *s += n;
                    }
                }
                sum.map(|n| n / 8)
            };
            let wood = mean(PLANKS);
            let stone = mean(STONE);
            eprintln!("{energy} J, {thick} layers: removed / area / through / depth, plank {wood:?}, stone {stone:?}");
            assert!(wood[0] > stone[0]);
            assert!(wood[2] >= stone[2]);
            if thick == 8 {
                assert!(wood[2] > stone[2]);
            }
            if thick == 32 && energy <= 2000. {
                assert!(wood[3] > stone[3]);
            }
        }
    }
}

#[test]
fn a_local_blow_cannot_cross_an_air_gap() {
    let mut across = 0;
    for m in [STONE, PLANKS, BRICK, DIRT] {
        let hit = Vec3::new(80.5, 80.5, 0.5);
        let d = Damage::of(5000., m, Vec3::Z);
        let cuts =
            broken_cells(|p: IVec3| if p.z == 6 || p.x == 90 { AIR } else { m }, hit + Vec3::Z * d.crush * 0.4, &d, 119, IVec3::ZERO, IVec3::new(159, 159, 23));
        let beyond = cuts.iter().filter(|(c, _)| c.z > 6 || c.x > 90).count();
        eprintln!("material {m}: {beyond} beyond a gap out of {}", cuts.len());
        assert!(cuts.iter().any(|(c, _)| c.z < 6 && c.x < 90));
        across += beyond;
    }
    assert_eq!(across, 0);
}

/// A transverse point load peels real lengths of wood out of a board.
/// The remaining body must have loose, elongated solid components.
#[test]
fn transverse_bending_releases_solid_splinters() {
    use papinvox_core::body::VoxelBody;
    let whole: Vec<_> = (0..8 * 160 * 160).map(|i| (IVec3::new(i % 160, i / 160 % 160, i / 25600), PLANKS)).collect();
    let mut splinters = 0;
    let mut strikes = 0;
    for seed in 0..16 {
        let mut board = VoxelBody::from_world_cells(7, &whole);
        board.rot = glam::Quat::from_rotation_y(0.67);
        let d = Damage::of(5000., PLANKS, board.rot * Vec3::Z);
        let centre = board.to_world(Vec3::new(80.5, 80.5, 0.4 * d.crush));
        let gone = board.shatter(centre, &d, seed);
        assert!(gone.len() < whole.len() / 6);
        let count = board
            .components()
            .iter()
            .filter(|p| {
                let (a, b) = p.iter().fold((IVec3::MAX, IVec3::MIN), |(a, b), &(c, _)| (a.min(c), b.max(c)));
                let size = b - a + 1;
                size.x >= 3 * size.y.max(size.z) && size.y >= 4 && size.z >= 4 && p.len() >= 256
            })
            .count();
        strikes += usize::from(count > 0);
        splinters += count;
    }
    eprintln!("{splinters} long splinters across {strikes} of 16 point blows");
    assert!(strikes >= 12);
}

/// The top patch of this sheet fills half a physics cell. Both of its
/// narrower lower patches used to disappear from the contact shape.
/// That put the entire collider *above* the centre of mass.
#[test]
fn the_thin_end_of_a_tapered_fragment_reaches_the_floor() {
    use papinvox_core::{body::VoxelBody, sim::Sim, world::World};
    let cells: Vec<_> =
        (0..8 * 24 * 4).map(|i| IVec3::new(i % 8, i / 8 % 24, i / 192)).filter(|p| p.y >= 16 || (2..6).contains(&p.x)).map(|p| (p, STONE)).collect();
    let mut world = World::with_chunks(IVec3::splat(4));
    world.fill_box(IVec3::ZERO, IVec3::new(128, 16, 128), STONE);
    let mut sim = Sim::new(world);
    let mut part = VoxelBody::from_world_cells(0, &cells);
    part.pos = Vec3::new(60., 32., 60.);
    assert!(part.mass.com.y < 16.);
    let id = sim.spawn_body(part);
    sim.step();
    let foot = sim.rigid.cast_ray_body(id, Vec3::new(64., 16., 62.), Vec3::Y, 80.).unwrap();
    assert!(foot < 18., "only the top of the sheet had contacts: {foot} cells");
    for _ in 1..240 {
        sim.step();
    }
    eprintln!("tapered sheet: {foot:.2} cells above floor at first step, {} recoveries", sim.counters.bodies_surfaced);
    assert_eq!(sim.counters.bodies_surfaced, 0);
    assert_eq!(sim.bodies.len(), 1);
    assert!(sim.bodies[0].sleeping);
}

fn glass() -> MaterialId {
    use std::sync::OnceLock;
    static PANE: OnceLock<MaterialId> = OnceLock::new();
    *PANE.get_or_init(|| register(MaterialDef::new("clear_plate", [0.7; 3]).glass([0.96; 3], 0.01)).unwrap())
}

#[test]
fn cracking_stops_at_an_air_gap_in_front_or_along_the_pane() {
    let m = glass();
    let material = |p: IVec3| if p.x != 100 && (p.z < 4 || p.z >= 16) { m } else { AIR };
    let centre = Vec3::new(80.0, 80.0, 0.5);
    let size = IVec3::new(160, 160, 20);
    let d = Damage::of(1700., m, Vec3::Z);
    let gone = broken_cells(material, centre, &d, 19, IVec3::ZERO, size - 1);
    let beyond = gone.iter().filter(|(p, _)| p.z >= 16 || p.x > 100).count();
    eprintln!("{} glass cells broken, {beyond} across a gap", gone.len());
    assert_eq!(beyond, 0);
    assert!(gone.iter().any(|(p, _)| p.z == 3 && (p.y - 80).abs() > 40));
}

#[test]
fn a_glancing_blow_runs_cracks_in_the_pane_plane() {
    let m = glass();
    let d = Damage::of(1400., m, Vec3::new(0.96, 0., 0.28));
    let size = IVec3::new(176, 176, 10);
    let gone = broken_cells(|_| m, Vec3::new(88., 88., 0.5), &d, 32, IVec3::ZERO, size - 1);
    let through: std::collections::BTreeSet<_> = gone.iter().map(|(p, _)| (p.x, p.y, p.z)).collect();
    let across = (0..176)
        .flat_map(|x| (0..176).map(move |y| (x, y)))
        .filter(|&(x, y)| (x - 88i32).abs() > 32 && (y - 88i32).abs() > 32 && (0..10).all(|z| through.contains(&(x, y, z))))
        .count();
    eprintln!("{across} through cracks away from both centre lines");
    assert!(across > 8);
}

/// Bodies that come down on a thin floor in the same tick break it together:
/// a cell counts once, all of them go on through, and what they broke loose
/// goes ahead of the one that did it.
#[test]
fn several_bodies_break_through_a_floor_at_once() {
    use papinvox_core::{body::VoxelBody, sim::Sim, world::World, VOXEL_M};
    let run = |apart: i32| {
        let mut world = World::with_chunks(IVec3::new(16, 16, 8));
        world.fill_box(IVec3::ZERO, IVec3::new(512, 8, 256), STONE);
        world.fill_box(IVec3::new(0, 8, 0), IVec3::new(8, 208, 256), STONE);
        world.fill_box(IVec3::new(504, 8, 0), IVec3::new(512, 208, 256), STONE);
        world.fill_box(IVec3::new(0, 200, 0), IVec3::new(512, 208, 256), BRICK);
        let mut s = Sim::new(world);
        for k in 0..3 {
            let at = IVec3::new(100 + apart * k, 212, 104);
            let cells: Vec<_> = (0..48 * 48 * 48).map(|i| (at + IVec3::new(i % 48, i / 48 % 48, i / 2304), STONE)).collect();
            s.spawn_body(VoxelBody::from_world_cells(0, &cells));
        }
        s.bodies.iter_mut().for_each(|b| b.linvel = Vec3::NEG_Y * 18.0);
        let solid = |s: &Sim| (0..512 * 8 * 256).filter(|i| s.world.material(IVec3::new(i % 512, 200 + i / 512 % 8, i / 4096)) != AIR).count();
        let whole = solid(&s);
        let mut most = 0;
        for _ in 0..6 {
            let before = solid(&s);
            let (bodies, dug) = (s.bodies.len(), s.counters.body_cells_dug);
            s.step();
            most = most.max(s.blows.iter().filter(|b| b.broken > 0).count());
            // (blows count what the bodies themselves lost, too)
            let broken = s.blows.iter().map(|b| b.broken as usize).sum::<usize>() - (s.counters.body_cells_dug - dug) as usize;
            let loose: usize = s.bodies[bodies..].iter().map(|b| b.solid).sum();
            let gone = before - solid(&s);
            assert!(gone >= broken && gone <= broken + loose + 200, "{broken} cells broken and {loose} loose of {gone}");
        }
        assert!(most >= 2, "{most} blows at once");
        assert!(solid(&s) < whole);
        let falling = s.bodies[..3].iter().map(|b| (b.com_world().y * VOXEL_M, b.linvel.y)).collect::<Vec<_>>();
        assert!(falling.iter().all(|b| b.1 < -9.0), "they stopped at the floor: {falling:?}");
        s.digest()
    };
    // side by side, and so close that they break the same cells
    for apart in [130, 49] {
        assert_eq!(run(apart), run(apart));
    }
}
