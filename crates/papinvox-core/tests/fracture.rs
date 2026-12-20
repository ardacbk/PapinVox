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
