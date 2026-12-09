//! A game's own materials: registered, given a look, placed and drawn from
//! the palette (own binary: the registry is process-wide).

use papinvox_app::prelude::*;
use papinvox_core::material::{catalog, FIRST_CUSTOM};

#[test]
fn own_materials_get_looks_and_can_be_built_with() {
    papinvox_core::set_res(1);
    let copper = register(MaterialDef { density: 8900.0, ..MaterialDef::new("copper", [0.72, 0.45, 0.25]) }).unwrap();
    assert_eq!(copper, FIRST_CUSTOM);
    // the recipe compiler knows the new key
    let keys: Vec<(&str, u16)> = catalog().iter().map(|m| (m.key, m.id)).collect();
    let src = format!(
        "{}\nlook copper {{\n    albedo = base * (0.8 + 0.4 * hash(cell))\n    emission = vec3(0.1, 0.05, 0.0)\n}}\n",
        papinvox_render::looks::DEFAULT_LOOKS
    );
    papinvox_render::looks::compile(&src, &keys, 1).expect("compiles");
    // a recipe for a material nobody registered is refused
    assert!(papinvox_render::looks::compile("look tin {\n    albedo = base\n}\n", &keys, 1).is_err());
    // the built-in controls place it
    let mut w = World::with_chunks(IVec3::new(2, 1, 2));
    w.fill_box(IVec3::ZERO, IVec3::new(64, 4, 64), ids::STONE);
    w.compact_all();
    let mut e = Engine::new(w).unwrap();
    e.controls.materials = vec![copper];
    e.controls.brush = 0;
    e.camera = Camera::look_at(Vec3::new(20.5, 12.0, 20.5), Vec3::new(20.5, 0.0, 20.6), 70.0);
    e.input.captured = true;
    e.mouse(&mut (), MouseButton::Right, true);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(20, 4, 20)), copper);
}
