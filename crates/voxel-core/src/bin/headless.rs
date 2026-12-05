//! GPU-free runner (P01): `cargo run -p voxel-core --release --bin headless -- [--seed N] [--ticks N] [--replay file]`
//! Runs the same record three times and prints the integer digest of each run.

use std::time::Instant;
use voxel_core::gen::stream_center_z;
use voxel_core::gen::{generate_world, GenParams, GENERATOR_VERSION};
use voxel_core::glam::IVec3;
use voxel_core::material::ids::{STONE, WATER};
use voxel_core::sim::{parse_replay, run_headless, sample_commands, Command, TimedCommand};
use voxel_core::world::{EditShape, AIR};

/// P08 load scenario: cut a channel out of the stream into a pit, dam it with
/// a stone block (displacement), then pour extra water in (a source).
fn river_commands(p: &GenParams) -> Vec<TimedCommand> {
    let zc = stream_center_z(p, 303.0).round() as i32;
    let b = |min: IVec3, max: IVec3| EditShape::Box { min, max };
    let edit = |tick, op_id, shape, material| TimedCommand { tick, seq: 0, cmd: Command::Edit { op_id, shape, material } };
    vec![
        edit(0, 1, b(IVec3::new(300, 84, zc + 18), IVec3::new(306, 110, zc + 90)), AIR),
        edit(30, 2, b(IVec3::new(290, 70, zc + 90), IVec3::new(316, 110, zc + 116)), AIR),
        edit(200, 3, b(IVec3::new(299, 84, zc + 40), IVec3::new(307, 100, zc + 48)), STONE),
        edit(400, 4, b(IVec3::new(296, 112, zc + 96), IVec3::new(310, 118, zc + 110)), WATER),
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let seed: u32 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(1337);
    let ticks: u64 = get("--ticks").and_then(|s| s.parse().ok()).unwrap_or(600);
    let params = GenParams { seed, ..Default::default() };
    let cmds = match (get("--replay"), get("--scenario").as_deref()) {
        (Some(path), _) => parse_replay(&std::fs::read_to_string(&path).expect("read replay")).expect("parse replay"),
        (None, Some("river")) => river_commands(&params),
        _ => sample_commands(seed as u64, 150, params.chunks * 32, 130),
    };
    println!(
        "machine: {} logical cpus, {} {}",
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!(
        "scene: seed {seed}, generator v{GENERATOR_VERSION}, {} chunks, {} commands, {ticks} ticks",
        params.chunks.x * params.chunks.y * params.chunks.z,
        cmds.len()
    );
    {
        let w = generate_world(&params);
        let st = w.stats();
        println!(
            "memory: {} mixed bricks, packed heap {:.1} MiB (dense u16 would be {:.1} MiB); distinct materials per mixed brick (incl. air): 2:{} 3:{} 4:{} 5+:{}",
            st.mixed_bricks,
            st.heap_bytes as f64 / 1048576.0,
            (st.mixed_bricks * 1024) as f64 / 1048576.0,
            st.distinct_hist[2],
            st.distinct_hist[3],
            st.distinct_hist[4],
            st.distinct_hist[5..].iter().sum::<usize>()
        );
    }
    let mut digests = vec![];
    for run in 0..3 {
        let t = Instant::now();
        let world = generate_world(&params);
        let gen_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let sim = run_headless(world, &cmds, ticks);
        let sim_ms = t.elapsed().as_secs_f64() * 1e3;
        let c = &sim.counters;
        println!(
            "run {run}: digest {:016x} | gen {gen_ms:.0} ms, sim {sim_ms:.0} ms (max tick {} us) | applied {} rejected {} dup {} | cells {} | detached {} clusters / {} cells | bodies {} (asleep {}), rapier step max {} us, terrain mirror max {} us, {} bricks / {} voxels",
            sim.digest(),
            c.max_tick_us,
            c.commands_applied,
            c.commands_rejected,
            c.commands_duplicate,
            c.cells_changed,
            c.detached_clusters,
            c.detached_cells,
            sim.bodies.len(),
            sim.bodies.iter().filter(|b| b.sleeping).count(),
            sim.rigid.stats.max_step_us,
            sim.rigid.stats.max_mirror_us,
            sim.rigid.stats.bricks_mirrored,
            sim.rigid.stats.terrain_voxels
        );
        println!(
            "        worst tick by phase: edit {} us, support {} us, water {} us, rigid {} us",
            c.max_edit_us, c.max_support_us, c.max_water_us, c.max_rigid_us
        );
        let w = &sim.water;
        println!(
            "        water: init {:.1} ms, {} steps, step max {} us, active max {} cells, units {} = {} + {} sources - {} sinks (displace lost {}), rejected no-room {}",
            w.stats.init_us as f64 / 1e3,
            w.stats.steps,
            w.stats.step_us_max,
            w.stats.active_max,
            w.total,
            w.initial,
            w.sources,
            w.sinks,
            w.stats.displace_lost,
            sim.counters.rejected_no_room
        );
        digests.push(sim.digest());
    }
    let ok = digests.windows(2).all(|w| w[0] == w[1]);
    println!("deterministic: {}", if ok { "YES" } else { "NO" });
    std::process::exit(if ok { 0 } else { 1 });
}
