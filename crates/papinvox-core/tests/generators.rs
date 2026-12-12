//! A game's own generator (the registry is process-wide, so these tests have
//! their own binary).

use papinvox_core::gen::{chunk_from_fn, generate_chunks, generate_world, generator_scene, register_generator, BrickFill, GenParams, Generator, Scene};
use papinvox_core::glam::IVec3;
use papinvox_core::material::ids::*;
use papinvox_core::save::{read_checkpoint, read_checkpoint_with, write_checkpoint};
use papinvox_core::sim::{Command, Sim};
use papinvox_core::world::{Chunk, EditShape, MaterialId, AIR, CHUNK};
use std::sync::atomic::{AtomicU32, Ordering};

/// Stone up to a height that rises with x, a cave of air through it along x,
/// brick posts on a grid. `VERSION` lets a test pretend the generator changed.
struct Ridge;
static VERSION: AtomicU32 = AtomicU32::new(1);

impl Generator for Ridge {
    fn key(&self) -> &str {
        "ridge"
    }
    fn version(&self) -> u32 {
        VERSION.load(Ordering::Relaxed)
    }
    fn decorations(&self, _: &GenParams) -> Vec<(EditShape, MaterialId)> {
        vec![
            (EditShape::Box { min: IVec3::new(-2, 30, 31), max: IVec3::new(67, 34, 34) }, BRICK),
            (EditShape::Sphere { center: IVec3::splat(32), radius: 2.0 }, STONE),
            (EditShape::Cell(IVec3::splat(32)), AIR),
        ]
    }
    fn chunk(&self, p: &GenParams, c: IVec3) -> Chunk {
        let h = |x: i32| 20 + x / 8;
        chunk_from_fn(
            c,
            |o| if o.y > h(o.x + 7) + 2 { BrickFill::Uniform(AIR) } else { BrickFill::Cells(()) },
            |_, q| {
                if q.y < h(q.x) && !(q.y > 6 && q.y < 10 && (q.z - 40).abs() < 3) {
                    STONE
                } else if q.y < h(q.x) + 2 && q.x % 16 == 0 && q.z % 16 == 0 && p.seed > 0 {
                    BRICK
                } else {
                    AIR
                }
            },
        )
    }
}

#[test]
fn a_registered_generator_builds_saves_and_refuses_another_version() {
    papinvox_core::set_res(1);
    let scene = register_generator(Ridge).unwrap();
    assert_eq!(register_generator(Ridge).unwrap(), scene, "the same key keeps its scene");
    assert_eq!(generator_scene("ridge"), Some(scene));
    assert_eq!(Scene::from_id(scene.id()), Some(scene));
    struct Bad;
    impl Generator for Bad {
        fn key(&self) -> &str {
            "two words"
        }
        fn version(&self) -> u32 {
            1
        }
        fn chunk(&self, _: &GenParams, _: IVec3) -> Chunk {
            Chunk::default()
        }
    }
    assert!(register_generator(Bad).is_err());

    let p = GenParams::custom(scene, 5, IVec3::new(3, 2, 3), 1);
    let world = generate_world(&p);
    assert_eq!(world.material(IVec3::new(0, 19, 5)), STONE);
    assert_eq!(world.material(IVec3::new(0, 20, 5)), AIR);
    assert_eq!(world.material(IVec3::new(80, 29, 5)), STONE, "the ground rises with x");
    assert_eq!(world.material(IVec3::new(30, 8, 40)), AIR, "the cave");
    assert_eq!(world.material(IVec3::new(32, 24, 32)), BRICK);
    assert_eq!(world.material(IVec3::new(0, 31, 31)), BRICK);
    assert_eq!(world.material(IVec3::new(66, 33, 33)), BRICK);
    assert_eq!(world.material(IVec3::new(67, 33, 33)), AIR);
    assert_eq!(world.material(IVec3::splat(31)), STONE);
    assert_eq!(world.material(IVec3::splat(32)), AIR);
    for c in [IVec3::ONE, IVec3::ZERO, IVec3::new(2, 1, 1)] {
        let part = generate_chunks(&p, &[c]).unwrap().pop().unwrap().1;
        assert_eq!(papinvox_core::save::chunk_to_bytes(&part), papinvox_core::save::chunk_to_bytes(world.chunk(c).unwrap()));
    }
    // chunk by chunk, in any order, the same as the whole world
    let coords = [IVec3::new(2, 0, 1), IVec3::new(0, 1, 0), IVec3::new(1, 0, 2)];
    for (c, ch) in generate_chunks(&p, &coords).unwrap() {
        for q in [IVec3::ZERO, IVec3::new(5, 9, 17), IVec3::splat(CHUNK - 1)] {
            assert_eq!(ch.get(q), world.material(c * CHUNK + q), "{c} {q}");
        }
    }

    // a save stores only what changed and loads over a fresh base
    let mut sim = Sim::new(world);
    sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: IVec3::new(10, 10, 10), max: IVec3::new(14, 22, 14) }, material: AIR });
    sim.submit(Command::Explode { op_id: 2, center: IVec3::new(60, 20, 60), radius: 6.0 });
    for _ in 0..20 {
        sim.step();
    }
    let bytes = write_checkpoint(&sim, &p);
    let (back, info) = read_checkpoint(&bytes).unwrap();
    assert_eq!(back.digest(), sim.digest());
    assert!(info.changed_chunks < 18, "only changed chunks are stored: {}", info.changed_chunks);
    let mut base = generate_world(&p);
    let (over, _) = read_checkpoint_with(&bytes, Some((&mut base, &p))).unwrap();
    assert_eq!(over.digest(), sim.digest());

    // a save from another version of the generator is refused
    VERSION.store(2, Ordering::Relaxed);
    let err = read_checkpoint(&bytes).err().expect("refused");
    assert!(err.contains("'ridge' v1"), "{err}");
    VERSION.store(1, Ordering::Relaxed);
}
