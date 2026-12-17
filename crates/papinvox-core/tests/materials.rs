//! Registered materials (the registry is process-wide, so these tests have
//! their own binary).

use papinvox_core::body::density;
use papinvox_core::gen::{generate_world, GenParams};
use papinvox_core::glam::IVec3;
use papinvox_core::material::{blocks_player, blocks_ray, catalog, get, glows, is_foliage, lookup, register, Finish, MaterialDef, FIRST_CUSTOM};
use papinvox_core::save::{read_checkpoint, write_checkpoint};
use papinvox_core::sim::{Command, Sim};
use papinvox_core::world::EditShape;

#[test]
fn registered_materials_work_like_built_in_ones() {
    papinvox_core::set_res(1);
    let iron = register(MaterialDef { density: 7800.0, ..MaterialDef::new("iron", [0.5, 0.5, 0.55]) }).unwrap();
    let vine = register(MaterialDef { foliage: true, density: 300.0, ..MaterialDef::new("vine", [0.2, 0.5, 0.1]) }).unwrap();
    assert_eq!((iron, vine), (FIRST_CUSTOM, FIRST_CUSTOM + 1));
    // the same key again keeps its id; bad keys and built-in keys are refused
    assert_eq!(register(MaterialDef::new("iron", [0.0; 3])).unwrap(), iron);
    assert!(register(MaterialDef::new("stone", [0.0; 3])).is_err());
    assert!(register(MaterialDef::new("two words", [0.0; 3])).is_err());
    assert_eq!(lookup("vine"), Some(vine));
    assert_eq!(get(iron).unwrap().key, "iron");
    assert!(catalog().iter().any(|m| m.id == vine && m.foliage));
    assert!(is_foliage(vine) && !is_foliage(iron));
    assert!(blocks_player(iron) && !blocks_player(vine));
    assert_eq!(density(iron), 7800.0);

    // finishes and flames: solid to the player and the tools, listed for the
    // brick scan; numbers out of range and impossible mixtures are refused
    let pane = register(MaterialDef::new("pane", [0.9; 3]).glass([0.9, 0.5, 0.2], 0.3)).unwrap();
    let marble = register(MaterialDef::new("marble", [0.9; 3]).polished(0.1, false)).unwrap();
    let torch = register(MaterialDef::new("torch", [0.1; 3]).glowing([5.0, 2.0, 0.5]).burning(0.3)).unwrap();
    assert!(blocks_player(pane) && blocks_ray(pane) && get(pane).unwrap().transparent);
    let glow = |id| glows().into_iter().find(|g| g.id == id);
    assert_eq!((glow(pane).unwrap().finish, glow(marble).unwrap().finish), (Finish::GLASS, Finish::POLISHED));
    assert_eq!(glow(torch).unwrap().flame, 0.3);
    assert!(glow(iron).is_none());
    let bad = MaterialDef::new("bad", [0.5; 3]);
    assert!(register(bad.clone().glass([1.2, 0.0, 0.0], 0.0)).is_err());
    assert!(register(bad.clone().polished(f32::NAN, true)).is_err());
    assert!(register(bad.clone().burning(-1.0)).is_err());
    assert!(register(bad.polished(0.2, true).glowing([1.0; 3])).is_err());

    // placed in a world, broken off and saved: it keeps its weight and id
    let p = GenParams { chunks: IVec3::new(4, 4, 4), trees: false, bridge: false, ..GenParams::at_res(1) };
    let mut sim = Sim::new(generate_world(&p));
    // a placed block with nothing under it falls
    sim.support_on_place = true;
    let lo = IVec3::new(60, 118, 60);
    assert_eq!(sim.world.material(lo - IVec3::Y), papinvox_core::world::AIR);
    sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: lo, max: lo + IVec3::splat(4) }, material: iron });
    for _ in 0..10 {
        sim.step();
    }
    let body = sim.bodies.iter().find(|b| b.cells.iter().any(|m| m == iron)).expect("the floating block fell as a body");
    // 64 cells of 10 cm: 64 L of iron
    assert!((body.mass.mass_kg - 0.064 * 7800.0).abs() < 1.0, "{}", body.mass.mass_kg);
    let bytes = write_checkpoint(&sim, &p);
    let (back, _) = read_checkpoint(&bytes).expect("loads with the same materials");
    assert_eq!(back.digest(), sim.digest());
}
