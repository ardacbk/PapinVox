//! A MagicaVoxel scene brought into a game: its materials registered, their
//! looks compiled into the renderer's shader, the prefab stamped into the
//! world. Its own test binary, as it registers materials for the process.

use std::collections::BTreeMap;
use std::sync::Arc;

use papinvox_app::prelude::*;
use papinvox_core::vox::{decode_rotation, VoxInstance, VoxMaterial, VoxModel, VoxScene, VoxSurface};

#[test]
fn a_vox_scene_becomes_materials_looks_and_a_prefab() {
    // a lamp post: a 1×1×4 column of metal topped with a glowing voxel, and
    // a glass pane lying on its side next to it, turned a quarter about x
    let post = VoxModel { size: [1, 1, 5], voxels: (0..4).map(|z| [0, 0, z, 1]).chain([[0, 0, 4, 2]]).collect(), palette: vec![] };
    let pane = VoxModel { size: [3, 1, 2], voxels: (0..3).flat_map(|x| (0..2).map(move |z| [x, 0, z, 3])).collect(), palette: vec![] };
    let mut palette = vec![[128u8, 128, 128, 255]; 256];
    palette[0] = [150, 150, 160, 255];
    palette[1] = [255, 220, 120, 255];
    palette[2] = [180, 220, 255, 255];
    let mut materials = BTreeMap::new();
    materials.insert(1, VoxMaterial { surface: VoxSurface::Metal, metal: 1.0, rough: 0.3, ..VoxMaterial::default() });
    materials.insert(2, VoxMaterial { surface: VoxSurface::Emit, emit: 1.0, flux: 1.0, ..VoxMaterial::default() });
    materials.insert(3, VoxMaterial { surface: VoxSurface::Glass, trans: 0.8, rough: 0.05, ..VoxMaterial::default() });
    let scene = VoxScene {
        models: vec![post, pane],
        instances: vec![
            VoxInstance { model: 0, rotation: decode_rotation(4).unwrap(), translation: IVec3::new(0, 0, 3) },
            VoxInstance { model: 1, rotation: decode_rotation(0b0010_1000).unwrap(), translation: IVec3::new(4, 0, 1) },
        ],
        palette,
        materials,
    };
    // through the file and back, as a game would load it
    let scene = VoxScene::parse(&scene.write()).unwrap();

    let (prefab, looks) = scene.import("lamp", 1).unwrap();
    let ids: Vec<(String, MaterialId)> = papinvox_core::material::registered_keys().into_iter().map(|(id, k)| (k, id)).collect();
    assert_eq!(ids.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["lamp_1", "lamp_2", "lamp_3"]);
    let id = |k: &str| ids.iter().find(|(key, _)| key == k).unwrap().1;
    let mat = |k: &str| papinvox_core::material::get(id(k)).unwrap();
    assert!(mat("lamp_2").light.iter().all(|&c| c > 0.0), "the glowing top lights");
    assert!(mat("lamp_1").density > mat("lamp_3").density, "metal outweighs glass");
    use papinvox_core::material::Finish;
    assert!(matches!(mat("lamp_1").finish, Finish::Polished { metal: true, .. }) && matches!(mat("lamp_3").finish, Finish::Glass { .. }));

    // the recipes compile next to the built-in ones
    let keys: Vec<(&str, u16)> = papinvox_core::material::catalog().iter().map(|m| (m.key, m.id)).collect();
    let compiled =
        papinvox_render::looks::compile(&format!("{}\n{looks}", papinvox_render::looks::DEFAULT_LOOKS), &keys, 4).unwrap_or_else(|e| panic!("{e}\n{looks}"));
    for k in ["lamp_1", "lamp_2", "lamp_3"] {
        assert!(compiled.has_look[id(k) as usize], "{k} has its look");
    }

    // 5 post voxels and 6 pane voxels, all standing on the ground (y = 0)
    assert_eq!(prefab.solid(), 11);
    assert!((0..prefab.size.x).any(|x| (0..prefab.size.z).any(|z| prefab.get(IVec3::new(x, 0, z)) != AIR)));
    papinvox_core::set_res(1);
    let mut w = World::with_chunks(IVec3::new(1, 1, 1));
    w.fill_box(IVec3::ZERO, IVec3::new(32, 2, 32), ids::STONE);
    w.compact_all();
    let mut e = Engine::new(w).expect("world");
    let at = IVec3::new(10, 2, 10);
    e.stamp(Arc::new(prefab.clone()), at);
    e.step(&mut ());
    let placed = (0..prefab.size.x)
        .flat_map(|x| (0..prefab.size.y).flat_map(move |y| (0..prefab.size.z).map(move |z| IVec3::new(x, y, z))))
        .filter(|&p| prefab.get(p) != AIR)
        .filter(|&p| e.sim.world.material(at + p) == prefab.get(p))
        .count();
    assert_eq!(placed, 11, "every voxel stands in the world with its material");
}
