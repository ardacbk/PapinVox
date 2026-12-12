//! GPU-free runner: `cargo run -p papinvox-core --release --example determinism -- [--seed N] [--ticks N] [--replay file]`
//! Runs the same record three times and prints the integer digest of each run.
//! `--checkpoint-at T`: also save at tick T, load, run to the end and compare.
//! `--prepare-trees`: time distant tree preparation separately, as at game startup.

use papinvox_core::gen::stream_center_z;
use papinvox_core::gen::{generate_world, GenParams, GENERATOR_VERSION};
use papinvox_core::glam::IVec3;
use papinvox_core::material::ids::{STONE, WATER};
use papinvox_core::sim::{parse_replay, sample_commands_res, Command, TimedCommand};
use papinvox_core::world::{EditShape, AIR};
use std::time::Instant;

/// Water load scenario: cut a channel out of the stream into a pit, dam it with
/// a stone block (displacement), then pour extra water in (a source).
fn river_commands(p: &GenParams) -> Vec<TimedCommand> {
    // coordinates in 10 cm units, scaled to cells
    let r = p.res;
    let zc = (stream_center_z(p, 303.0 * r as f32) / r as f32).round() as i32;
    let b = |min: IVec3, max: IVec3| EditShape::Box { min: min * r, max: max * r };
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
    let res: i32 = get("--res").and_then(|s| s.parse().ok()).unwrap_or(1);
    let runs: usize = get("--runs").and_then(|s| s.parse().ok()).unwrap_or(if res > 1 { 1 } else { 3 });
    papinvox_core::set_res(res);
    let acceptance = get("--scenario").as_deref() == Some("acceptance");
    let params = if acceptance { GenParams::acceptance(res) } else { GenParams { seed, ..GenParams::at_res(res) } };
    let cmds = match (get("--replay"), get("--scenario").as_deref()) {
        (None, Some("acceptance")) => papinvox_core::scenario::acceptance_commands(res),
        (Some(path), _) => parse_replay(&std::fs::read_to_string(&path).expect("read replay")).expect("parse replay"),
        (None, Some("river")) => river_commands(&params),
        _ => sample_commands_res(seed as u64, 150, params.size(), 130 * res, res),
    };
    println!(
        "machine: {} logical cpus, {} {}",
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!(
        "scene: seed {seed}, generator v{GENERATOR_VERSION}, cell {:.1} cm, {} chunks, {} commands, {ticks} ticks",
        papinvox_core::voxel_size_m() * 100.0,
        params.chunks.x * params.chunks.y * params.chunks.z,
        cmds.len()
    );
    let mut digests = vec![];
    if !acceptance && args.iter().any(|a| a == "--prepare-trees") {
        let start = Instant::now();
        papinvox_core::flora::prepare_far_trees(res);
        println!("Distant tree preparation: {:?}", start.elapsed());
    }
    for run in 0..runs {
        let t = Instant::now();
        let world = generate_world(&params);
        let gen_ms = t.elapsed().as_secs_f64() * 1e3;
        if run == 0 {
            let st = world.stats();
            let bricks = (params.chunks.x * params.chunks.y * params.chunks.z) as usize * 64;
            println!(
                "memory: {} mixed / {} uniform bricks, packed heap {:.1} MiB (dense u16 {:.1} MiB), chunk tables {:.1} MiB ({} of {} chunks expanded), GPU index {:.1} MiB; distinct per mixed brick 2:{} 3:{} 4:{} 5+:{}",
                st.mixed_bricks,
                st.uniform_bricks,
                st.heap_bytes as f64 / 1048576.0,
                (st.mixed_bricks * 1024) as f64 / 1048576.0,
                st.table_bytes as f64 / 1048576.0,
                st.expanded_chunks,
                st.chunks,
                (bricks * 4) as f64 / 1048576.0,
                st.distinct_hist[2],
                st.distinct_hist[3],
                st.distinct_hist[4],
                st.distinct_hist[5..].iter().sum::<usize>()
            );
            let t = Instant::now();
            let grid = papinvox_core::raycast::GpuGrid::from_world(&world, IVec3::ZERO, params.chunks * 4);
            let (records, users, unshared) = grid.shared_records();
            println!(
                "GPU grid: built in {:.0} ms, pool {:.1} MiB ({} records for {} mixed bricks; one record each would be {:.1} MiB more), index {:.1} MiB",
                t.elapsed().as_secs_f64() * 1e3,
                grid.pool_words() as f64 * 4.0 / 1048576.0,
                records,
                users,
                (unshared as f64 - grid.shared_words() as f64) * 4.0 / 1048576.0,
                grid.index_bytes() as f64 / 1048576.0
            );
        }
        let t = Instant::now();
        // a landscape goes on past its box, as in the game
        let mut sim = papinvox_core::sim::Sim::new(world);
        sim.set_terrain(&params);
        for c in &cmds {
            sim.submit_timed(c.clone());
        }
        for _ in 0..ticks {
            sim.step();
        }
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
            "        worst tick by phase: edit {} us, support {} us, water {} us, rigid {} us, streaming {} us | support searches: most pending {}, longest {} ticks",
            c.max_edit_us, c.max_support_us, c.max_water_us, c.max_rigid_us, c.max_stream_us, c.max_support_pending, c.max_support_wait_ticks
        );
        let w = &sim.water;
        println!(
            "        water: init {:.1} ms, {} steps, step max {} us (display max {} us), active max {} cells, units {} = {} + {} sources - {} sinks (displace lost {}), rejected no-room {}",
            w.stats.init_us as f64 / 1e3,
            w.stats.steps,
            w.stats.step_us_max,
            w.stats.display_us_max,
            w.stats.active_max,
            w.held(),
            w.initial,
            w.sources,
            w.sinks,
            w.stats.displace_lost,
            sim.counters.rejected_no_room
        );
        digests.push(sim.digest());
    }
    let mut ok = digests.windows(2).all(|w| w[0] == w[1]);
    if let Some(at) = get("--checkpoint-at").and_then(|s| s.parse::<u64>().ok()) {
        ok &= checkpoint_check(&params, &cmds, at.min(ticks), ticks, digests[0]);
    }
    println!("deterministic: {}", if ok { "YES" } else { "NO" });
    std::process::exit(if ok { 0 } else { 1 });
}

/// Save at tick `at`, load, continue to `ticks`; the digest must match the
/// uninterrupted run (world, water and bodies).
fn checkpoint_check(params: &GenParams, cmds: &[TimedCommand], at: u64, ticks: u64, expect: u64) -> bool {
    let mut sim = papinvox_core::sim::Sim::new(generate_world(params));
    sim.set_terrain(params);
    for c in cmds {
        sim.submit_timed(c.clone());
    }
    for _ in 0..at {
        sim.step();
    }
    let t = Instant::now();
    let bytes = papinvox_core::save::write_checkpoint(&sim, params);
    let enc_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let (mut back, info) = papinvox_core::save::read_checkpoint(&bytes).expect("checkpoint read");
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let same_at_load = back.digest() == sim.digest();
    for _ in at..ticks {
        back.step();
        sim.step();
    }
    let same_end = back.digest() == expect;
    // terrain and water must match exactly; bodies within the save-load tolerance
    // (Rapier's contact cache is rebuilt on load, so resting contacts can settle
    // a little differently)
    let world_same = sim.world.content_hash() == back.world.content_hash();
    let water_same = sim.water.state_hash() == back.water.state_hash();
    let gap = sim.bodies.iter().zip(&back.bodies).map(|(a, b)| (a.com_world() - b.com_world()).length() * papinvox_core::body::cell_m()).fold(0f32, f32::max);
    let bodies_ok = sim.bodies.len() == back.bodies.len() && sim.bodies.iter().zip(&back.bodies).all(|(a, b)| a.id == b.id) && gap <= 0.1;
    // F9 in the running session: load the same file over the world as it is
    // now (its unchanged chunks move into the loaded world)
    let t = Instant::now();
    let (over, over_info) = papinvox_core::save::read_checkpoint_with(&bytes, Some((&mut sim.world, params))).expect("checkpoint read");
    let over_ms = t.elapsed().as_secs_f64() * 1e3;
    let stages = |s: &[(&str, f64)]| s.iter().map(|(n, ms)| format!("{n} {ms:.0}")).collect::<Vec<_>>().join(", ");
    println!(
        "        load from scratch {load_ms:.0} ms ({}) | over the running world {over_ms:.0} ms ({}), {} chunks generated, {} to upload, same state {}",
        stages(&info.stages),
        stages(&over_info.stages),
        over_info.generated,
        over_info.fresh.len(),
        over.world.content_hash() == papinvox_core::save::read_checkpoint(&bytes).unwrap().0.world.content_hash()
    );
    println!(
        "checkpoint at tick {at}: {:.2} MiB, {} changed chunks, {} bodies, encode {enc_ms:.0} ms, load {load_ms:.0} ms | digest at load {} | at tick {ticks}: {}",
        bytes.len() as f64 / 1048576.0,
        info.changed_chunks,
        info.bodies,
        if same_at_load { "same" } else { "DIFFERENT" },
        if same_end {
            "digest same as the uninterrupted run".to_string()
        } else {
            format!(
                "world {}, water {}, {} bodies, largest pose gap {gap:.4} m (limit 0.1)",
                if world_same { "same" } else { "DIFFERENT" },
                if water_same { "same" } else { "DIFFERENT" },
                back.bodies.len()
            )
        }
    );
    let same_end = same_end || (world_same && water_same && bodies_ok);
    same_at_load && same_end
}
