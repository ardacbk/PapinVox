//! What the drawn land takes in memory, counted by the allocator.

use glam::IVec2;
use papinvox_core::far::FarLand;
use papinvox_core::gen::{generate_world, GenParams, Scene};
use papinvox_core::lod::{near_level, plan_at, FarTerrain, Lod};
use papinvox_core::world::{Brick, Chunk};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// One test: the counters are the whole program's.
#[test]
fn land_is_shared_and_the_old_goes_before_the_new() {
    let mb = |n: usize| n as f32 / 1e6;
    let p = GenParams { scene: Scene::Alpine, trees: false, ..GenParams::default() };
    let far = FarLand::new(&p).unwrap();
    let fine = p.size();
    let world = generate_world(&p);

    // the rock of a mountain is one chunk, however deep
    let peak = (0..40 * 40).map(|i| IVec2::new(fine.x + 200 * (i % 40), 200 * (i / 40)));
    let at = peak.max_by_key(|p| far.ground_y(p.x as f32, p.y as f32) as i32).unwrap();
    let top = far.top(at, at + 32) / 32 + 1;
    let column = far.column(0, at.x / 32, at.y / 32, 0..top);
    let rock: Vec<&Arc<Chunk>> = column.iter().flatten().filter(|c| c.is_collapsed() && matches!(c.brick(0), Brick::Uniform(_))).collect();
    assert!(rock.len() > 10 && rock.iter().all(|c| Arc::ptr_eq(c, rock[0])), "{} chunks of rock", rock.len());

    // the next window round the eye holds the last one's chunks themselves
    let a = near_level(fine, &far, at, 300, 4, None, None).unwrap();
    let b = near_level(fine, &far, at + IVec2::new(64, 0), 300, 4, None, Some((a.spec, a.world.snapshot()))).unwrap();
    let (mut shared, mut both) = (0, 0);
    for &c in b.world.chunk_coords() {
        if let Some(old) = a.world.shared_chunk(c) {
            both += 1;
            shared += usize::from(Arc::ptr_eq(old, b.world.shared_chunk(c).unwrap()));
        }
    }
    assert!(both > 100 && shared == both, "{shared} of {both} chunks shared");
    drop((a, b));

    // a jump so far that hardly anything can be lent: the levels left
    // behind are not kept while the new ones are made
    let levels = |centre: IVec2, old| {
        let f = Some((&far as &dyn FarTerrain, 6_000));
        let (before, t) = (LIVE.load(Relaxed), std::time::Instant::now());
        PEAK.store(before, Relaxed);
        let lod = Lod::build_lending(&world, fine, &plan_at(fine, f, centre), f.map(|f| f.0), 4, old);
        (lod, PEAK.load(Relaxed), t.elapsed())
    };
    let start = LIVE.load(Relaxed);
    let (mut first, _, _) = levels(at, vec![]);
    let cells = first.take_cells();
    drop(first);
    let held = LIVE.load(Relaxed) - start;
    let to = at + IVec2::new(0, 30_000);
    let (_, fresh, _) = levels(to, vec![]);
    let fresh = fresh - start - held;
    let (_, moved, took) = levels(to, cells);
    let moved = moved - start;
    println!("cells {:.1} MB; the new levels peak at {:.1} MB, over the old ones at {:.1} MB, in {took:?}", mb(held), mb(fresh), mb(moved));
    assert!(moved < fresh + held / 2, "both lands at once: {:.1} MB", mb(moved));
}
