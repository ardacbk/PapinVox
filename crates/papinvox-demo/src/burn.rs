//! Repeatable burning-tree run. One fixed tick per frame, including
//! the terrain, lighting and effects passes. Timings exclude readback.
use super::*;
use papinvox_app::Offscreen;
use papinvox_core::{
    flora::{grown, Grown},
    material::{ids, is_foliage},
    world::World,
};
use std::io::Write;

struct Tree;
impl Game for Tree {}

/// Four identical beds of coals photographed head-on. Only position in
/// the shared gas field varies. Compare the silhouettes across the row
/// and over time, independently of the spread through the tree.
pub(crate) fn line(dir: &str) {
    std::fs::create_dir_all(dir).expect("image directory");
    let r = papinvox_core::res();
    let m = 10 * r;
    let size = (1920, 1080);
    let chunks = (IVec3::new(6, 4, 6) * m + 31) / 32;
    let mut w = World::with_chunks(chunks);
    w.fill_box(IVec3::ZERO, IVec3::new(6 * m, 2 * r, 6 * m), ids::STONE);
    w.fill_box(IVec3::new(0, 2 * r, 5 * m), IVec3::new(6 * m, 4 * m, 6 * m), ids::STONE);
    let mut cells = vec![];
    for i in 0..4 {
        let foot = IVec3::new((15 + 10 * i) * r, 2 * r, 4 * m);
        for y in 0..8 * r {
            let h = (y as f32 + 0.5) / m as f32;
            let outer = if h < 0.12 {
                0.28 - 0.65 * h
            } else if h < 0.49 {
                0.125 + 0.6 * (h - 0.31).abs()
            } else if h < 0.75 {
                0.225 + (h - 0.49) * 0.52
            } else {
                0.36
            };
            for x in -4 * r..4 * r {
                for z in -4 * r..4 * r {
                    let p = IVec3::new(x, y, z);
                    let radius = Vec3::new(x as f32 + 0.5, 0., z as f32 + 0.5).length() / m as f32;
                    if radius > outer {
                        continue;
                    }
                    let material = if h > 0.67 && radius < 0.28 {
                        if h > 0.77 {
                            continue;
                        }
                        if radius < 0.16 {
                            ids::EMBER
                        } else {
                            ids::CHAR
                        }
                    } else if h > 0.50 && h < 0.75 {
                        ids::BRICK
                    } else {
                        ids::STONE
                    };
                    cells.push((foot + p, material));
                }
            }
        }
    }
    w.write_cells(&cells);
    w.compact_all();
    let mut e = Engine::with_chunks(w, chunks);
    e.input.captured = true;
    e.controls.movement = false;
    e.controls.editing = false;
    let mut gpu = Offscreen::new(&mut e, size, &Config { render_scale: 1.0, res: r, ..Default::default() }).expect("offscreen adapter");
    e.gpu_info.output_size = size;
    let record = std::env::args().any(|arg| arg == "--frames");
    if record {
        std::fs::create_dir_all(format!("{dir}/frames")).expect("frame directory");
    }
    let mut previous = vec![];
    for t in 0..if record { 420 } else { 133 } {
        // Hold the view still for all comparisons, then approach the second
        // bed so that the outlines and individual cube faces are visible.
        let u = ((t as f32 - 180.) / 130.).clamp(0., 1.);
        let d = u * u * (3. - 2. * u);
        let at = Vec3::new(3. - 0.5 * d, 1.22 + 0.05 * d, 4.);
        let eye = Vec3::new(3. - 1.1 * d, 1.22 + 0.13 * d, 0.4 + 2.06 * d);
        e.camera = Camera::look_at(eye * m as f32, at * m as f32, 2. * (1.0f32 / 3.).atan().to_degrees());
        e.step(&mut Tree);
        gpu.draw_frame(&mut e, &mut Tree, 0., DT as f32);
        let sample = matches!(t, 60 | 90 | 120 | 126 | 132);
        let capture = record && t >= 60 && t % 2 == 0;
        if !sample && !capture {
            continue;
        }
        let img = gpu.read_rgba();
        if capture {
            write_bmp(&format!("{dir}/frames/{:04}.bmp", (t - 60) / 2), size.0, size.1, &img).expect("movie frame");
        }
        if !sample {
            continue;
        }
        write_bmp(&format!("{dir}/row-{t}.bmp"), size.0, size.1, &img).expect("frame");
        let mut current = vec![];
        for x in [285, 735, 1185, 1635] {
            let mut mask = vec![];
            for y in 180..640 {
                for col in x - 152..x + 152 {
                    let k = (y * 1920 + col) * 4;
                    mask.push(img[k] > 220 && img[k + 1] > 60 && img[k] > img[k + 2].saturating_add(50));
                }
            }
            current.push(mask);
        }
        let delta = |a: &Vec<bool>, b: &Vec<bool>| a.iter().zip(b).filter(|(u, v)| u != v).count();
        let mut least = usize::MAX;
        let mut centred = usize::MAX;
        let mut aligned = vec![];
        for (i, a) in current.iter().enumerate() {
            assert!(a.iter().any(|&v| v), "no fire at {i}");
            let shape = centre_mask(a, 304);
            for (b, other) in current[..i].iter().zip(&aligned) {
                least = least.min(delta(a, b));
                centred = centred.min(delta(&shape, other));
            }
            aligned.push(shape);
        }
        let drift: Vec<_> = current.iter().zip(&previous).map(|(a, b)| delta(a, b)).collect();
        println!("tick {t}: closest pair differs by {least} hot pixels, {centred} after alignment, motion {drift:?}");
        assert!(least > 0 && centred > 0 && drift.iter().all(|&n| n > 0));
        previous = current;
    }
}

/// Compare silhouettes even if the same sprite were shifted sideways.
/// Double the width so aligning on the centroid cannot clip a flame.
fn centre_mask(mask: &[bool], width: usize) -> Vec<bool> {
    let mut total = 0;
    let mut count = 0;
    for (i, &hot) in mask.iter().enumerate() {
        if hot {
            total += i % width;
            count += 1;
        }
    }
    let offset = width - (total + count / 2) / count;
    let mut aligned = vec![false; 2 * mask.len()];
    for (row, src) in aligned.chunks_exact_mut(2 * width).zip(mask.chunks_exact(width)) {
        row[offset..offset + width].copy_from_slice(src);
    }
    aligned
}

pub(crate) fn run(dir: &str) {
    std::fs::create_dir_all(dir).expect("benchmark output");
    let r = papinvox_core::res();
    let tree = grown(Grown::Lime, 17, r);
    let base = IVec3::new(8, 1, 8) * 10 * r;
    let chunks = (IVec3::new(16, 16, 16) * 10 * r + 31) / 32;
    let mut w = World::with_chunks(chunks);
    w.fill_box(IVec3::ZERO, IVec3::new(chunks.x * 32, base.y, chunks.z * 32), ids::DIRT);
    let runs = tree.runs.iter().map(|&(p, n, m)| (base + p, n, m)).collect::<Vec<_>>();
    w.write_runs(&runs);
    w.compact_all();
    let ignite = runs.iter().filter(|(_, _, m)| is_foliage(*m)).min_by_key(|(at, _, _)| at.z).expect("leaf").0;
    let mut e = Engine::with_chunks(w, chunks);
    e.input.captured = true;
    e.controls.movement = false;
    let size = (1920, 1080);
    let height = tree.hi.y as f32;
    e.camera = Camera::look_at(base.as_vec3() + Vec3::new(0.35, 0.36, -0.91) * height, base.as_vec3() + Vec3::Y * height * 0.55, 64.);
    let mut gpu = Offscreen::new(&mut e, size, &Config { render_scale: 1.0, res: r, ..Default::default() }).expect("offscreen adapter");
    let mut csv = std::io::BufWriter::new(std::fs::File::create(format!("{dir}/frames.csv")).expect("frame log"));
    writeln!(csv, "tick,burning,lights,bodies,step_ms,draw_ms,frame_ms,gpu_ms,trace_ms,effects_ms").unwrap();
    let mut frames = Vec::new();
    let mut peak = 0;
    for t in 0..2400 {
        if t == 60 {
            e.ignite(ignite);
        }
        let start = Instant::now();
        e.step(&mut Tree);
        let step = start.elapsed().as_secs_f64() * 1000.;
        gpu.draw_frame(&mut e, &mut Tree, 0., DT as f32);
        gpu.gfx.device.poll(wgpu::Maintain::Wait);
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let gpu_ms = gpu.gfx.renderer.pass_times(&gpu.gfx.device).unwrap_or_default();
        let fire = e.sim.fire.len();
        peak = peak.max(fire);
        writeln!(
            csv,
            "{t},{fire},{},{},{step:.3},{:.3},{ms:.3},{:.3},{:.3},{:.3}",
            e.grid().lights.len(),
            e.sim.bodies.len(),
            ms - step,
            gpu_ms.total(),
            gpu_ms.trace,
            gpu_ms.particles
        )
        .unwrap();
        if matches!(t, 59 | 360 | 720 | 726 | 732 | 959 | 1200 | 1440 | 1800 | 2399) {
            write_bmp(&format!("{dir}/tree-{t}.bmp"), size.0, size.1, &gpu.read_rgba()).expect("frame");
        }
        if t >= 60 {
            frames.push(ms);
        }
        if (t + 1) % 120 == 0 {
            frames.sort_by(f64::total_cmp);
            println!(
                "tick {}: {fire} burning, {} lights, {} moving pieces, median {:.2} ms, p95 {:.2} ms",
                t + 1,
                e.grid().lights.len(),
                e.sim.bodies.len(),
                frames[frames.len() / 2],
                frames[frames.len() * 95 / 100]
            );
            frames.clear();
        }
    }
    assert!(peak > 0);
    println!("{} cells in tree, {peak} blocks burning at peak, digest {:016x}", tree.cells(), e.sim.digest());
}
