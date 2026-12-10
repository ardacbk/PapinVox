//! Saves and replays made before a change to how loose pieces are found and
//! fall must play exactly as they did: the old way is kept for them. A big
//! plane tree is cut at 2.5 cm cells; the fixtures hold the record of the
//! cut (a replay), a checkpoint taken while the search for what broke off
//! was still running, and digests of the simulation every 10 ticks after
//! the cut, all written by the build they guard.
//!
//! `PAPINVOX_WRITE_FIXTURES=1 cargo test --release -p papinvox-core --test
//! support_compat` writes them again (only for a deliberate change of the
//! old behaviour, which old saves would then no longer follow).

use papinvox_core::gen::{generate_world, GenParams};
use papinvox_core::glam::{IVec3, Vec3};
use papinvox_core::save::{read_checkpoint, write_checkpoint};
use papinvox_core::sim::{parse_replay, save_header, write_replay, Command, Sim, TimedCommand};
use papinvox_core::world::{EditShape, AIR};
use std::path::PathBuf;

const R: i32 = 4;
/// The tick of the cut, the checkpoint and the last digest.
const CUT: u64 = 20;
const SAVED: u64 = CUT + 4;
const END: u64 = CUT + 360;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn params() -> GenParams {
    GenParams::specimens(R, false)
}

/// The cut through the plane tree's trunk, 1.25 m above its foot.
fn cut() -> TimedCommand {
    let p = params();
    let base = papinvox_core::flora::specimens(&p, false).1[15];
    let c = (base + Vec3::Y * (1.25 * 10.0 * R as f32)).as_ivec3();
    let reach = IVec3::new(15 * R, R, 15 * R);
    TimedCommand { tick: CUT, seq: 0, cmd: Command::Edit { op_id: 1, shape: EditShape::Box { min: c - reach, max: c + reach }, material: AIR } }
}

/// What every tick changes here, cheaply: the tick, the world's revision
/// and the bodies (the whole world's digest takes seconds at 2.5 cm).
fn light_digest(sim: &Sim) -> u64 {
    let mut h = sim.tick.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ sim.world.revision.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    for b in &sim.bodies {
        h = h.rotate_left(7) ^ b.digest();
    }
    h
}

/// Run `sim` to `END`: the light digest every 10 ticks from `from` on and
/// the full one at the end; `at_save` is called once the tick `SAVED` has
/// run.
fn digests(sim: &mut Sim, from: u64, mut at_save: impl FnMut(&Sim)) -> Vec<(u64, u64)> {
    let mut out = vec![];
    while sim.tick < END {
        sim.step();
        if sim.tick == SAVED {
            at_save(sim);
        }
        if sim.tick >= from && sim.tick.is_multiple_of(10) {
            out.push((sim.tick, light_digest(sim)));
        }
    }
    out.push((END, sim.digest()));
    out
}

fn digest_text(d: &[(u64, u64)]) -> String {
    d.iter().map(|(t, h)| format!("{t} {h:016x}\n")).collect()
}

fn read_digests(text: &str) -> Vec<(u64, u64)> {
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut it = l.split_whitespace();
            let t = it.next().unwrap().parse().unwrap();
            let h = u64::from_str_radix(it.next().unwrap(), 16).unwrap();
            (t, h)
        })
        .collect()
}

#[test]
fn an_old_replay_and_checkpoint_of_a_felled_tree_play_as_before() {
    papinvox_core::set_res(R);
    let dir = fixtures();
    if std::env::var("PAPINVOX_WRITE_FIXTURES").is_ok() {
        std::fs::create_dir_all(&dir).unwrap();
        let p = params();
        // as written before the search rule was stored: rule 1
        let header = save_header(p.seed, false);
        let header = header.split(" search=").next().unwrap();
        let replay = format!("{header}\n{}", write_replay(&[cut()]));
        let mut sim = Sim::new(generate_world(&p));
        (sim.support_rev, sim.support_slice) = (1, 12_000);
        sim.submit_timed(cut());
        let mut checkpoint = vec![];
        let d = digests(&mut sim, CUT, |sim| checkpoint = write_checkpoint(sim, &p));
        assert!(sim.bodies.iter().any(|b| b.solid > 1_000_000), "the plane tree came loose");
        std::fs::write(dir.join("plane_tree.replay"), replay).unwrap();
        std::fs::write(dir.join("plane_tree.vxs"), checkpoint).unwrap();
        std::fs::write(dir.join("plane_tree_digests.txt"), digest_text(&d)).unwrap();
    }
    let expected = read_digests(&std::fs::read_to_string(dir.join("plane_tree_digests.txt")).unwrap());
    assert_eq!(expected.last().map(|d| d.0), Some(END));

    // the replay, from the generated world
    let text = std::fs::read_to_string(dir.join("plane_tree.replay")).unwrap();
    let mut sim = Sim::new(generate_world(&params()));
    sim.configure_from_replay(&text);
    for c in parse_replay(&text).unwrap() {
        sim.submit_timed(c);
    }
    assert_eq!(digests(&mut sim, CUT, |_| {}), expected, "the old replay");

    // the checkpoint, taken while the search was running
    let (mut sim, info) = read_checkpoint(&std::fs::read(dir.join("plane_tree.vxs")).unwrap()).unwrap();
    assert_eq!(info.tick, SAVED);
    let tail: Vec<_> = expected.iter().copied().filter(|d| d.0 > SAVED).collect();
    assert_eq!(digests(&mut sim, SAVED + 1, |_| {}), tail, "the old checkpoint");
}
