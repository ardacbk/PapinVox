//! GPU-free runner (P01): `cargo run -p voxel-core --release --bin headless -- [--seed N] [--ticks N] [--replay file]`
//! Runs the same record three times and prints the integer digest of each run.

use std::time::Instant;
use voxel_core::gen::{generate_world, GenParams, GENERATOR_VERSION};
use voxel_core::sim::{parse_replay, run_headless, sample_commands};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let seed: u32 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(1337);
    let ticks: u64 = get("--ticks").and_then(|s| s.parse().ok()).unwrap_or(600);
    let params = GenParams { seed, ..Default::default() };
    let cmds = match get("--replay") {
        Some(path) => parse_replay(&std::fs::read_to_string(&path).expect("read replay")).expect("parse replay"),
        None => sample_commands(seed as u64, 150, params.chunks * 32, 130),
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
        digests.push(sim.digest());
    }
    let ok = digests.windows(2).all(|w| w[0] == w[1]);
    println!("deterministic: {}", if ok { "YES" } else { "NO" });
    std::process::exit(if ok { 0 } else { 1 });
}
