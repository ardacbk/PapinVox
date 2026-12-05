//! P01 — runtime: fixed timestep, ordered commands, replay, counters.
//!
//! The core update never touches the window. Commands are ordered by
//! (tick, seq) and can come from a file (replay) or live input.

use crate::world::{EditShape, EditStatus, MaterialId, World};
use glam::{IVec3, Vec3};
use std::fmt::Write as _;

pub const TICK_HZ: u32 = 60;
pub const DT: f64 = 1.0 / TICK_HZ as f64;
pub const MAX_CATCHUP_STEPS: u32 = 4;

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Edit {
        op_id: u64,
        shape: EditShape,
        material: MaterialId,
    },
    /// Revert the cells changed by `target` that still hold its values.
    Undo {
        op_id: u64,
        target: u64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct TimedCommand {
    pub tick: u64,
    pub seq: u32,
    pub cmd: Command,
}

/// Accumulator-based fixed-step clock (Fiedler, "Fix Your Timestep").
#[derive(Debug, Default, Clone)]
pub struct FixedClock {
    acc: f64,
    pub dropped_time: f64,
    pub frames_with_drop: u64,
}

impl FixedClock {
    /// Feed real elapsed seconds; returns number of ticks to run (≤ 4) and
    /// the interpolation alpha for presentation.
    pub fn advance(&mut self, elapsed: f64) -> (u32, f32) {
        self.acc += elapsed.max(0.0);
        let mut n = (self.acc / DT).floor() as u64;
        if n > MAX_CATCHUP_STEPS as u64 {
            let drop = (n - MAX_CATCHUP_STEPS as u64) as f64 * DT;
            self.dropped_time += drop;
            self.frames_with_drop += 1;
            self.acc -= drop;
            n = MAX_CATCHUP_STEPS as u64;
        }
        self.acc -= n as f64 * DT;
        (n as u32, (self.acc / DT) as f32)
    }
}

#[derive(Debug, Default, Clone)]
pub struct Counters {
    pub ticks: u64,
    pub commands_applied: u64,
    pub commands_rejected: u64,
    pub commands_duplicate: u64,
    pub cells_changed: u64,
    pub max_tick_us: u64,
    pub detached_clusters: u64,
    pub detached_cells: u64,
    pub support_budget_hits: u64,
    /// Cells dug out of moving bodies (they leave the world like dug terrain).
    pub body_cells_dug: u64,
    /// Bodies split into several parts by digging.
    pub body_splits: u64,
    /// Cells of bodies that fell below the kill plane.
    pub cells_lost: u64,
    /// Solid placements refused because the water there had nowhere to go (P08-T03).
    pub rejected_no_room: u64,
    /// Worst single-tick time per phase (µs): writing edits, support search,
    /// water (displacement + flow + display writes), rigid-body sync and step.
    pub max_edit_us: u64,
    pub max_support_us: u64,
    pub max_water_us: u64,
    pub max_rigid_us: u64,
}

/// Max cells explored per support search before treating a part as supported,
/// at 10 cm cells.
pub const SUPPORT_BUDGET: usize = 250_000;

/// The budget at the current resolution. It grows linearly with cells per
/// 10 cm: a fixed cell count would cover res³ times less volume (at 1.25 cm a
/// cut bridge deck alone exceeds 250 000 cells and stayed in the air), while
/// res³ would make the worst search far too slow.
pub fn support_budget() -> usize {
    SUPPORT_BUDGET * crate::res() as usize
}

/// The simulation core: world + ordered command queue.
pub struct Sim {
    pub world: World,
    pub tick: u64,
    pub(crate) queue: Vec<TimedCommand>,
    next_seq: u32,
    pub log: Vec<TimedCommand>,
    pub counters: Counters,
    /// Detached rigid bodies, sorted by id.
    pub bodies: Vec<crate::body::VoxelBody>,
    pub(crate) next_body: u64,
    /// Rapier side of the bodies (transient runtime data).
    pub rigid: crate::physics::Physics,
    /// Volumetric water (P08), stepped at 30 Hz.
    pub water: crate::water::Water,
    /// Buoyancy and drag per body at the last tick (same order as `bodies`).
    pub water_forces: Vec<crate::physics::WaterForce>,
    /// Enable support checks + falling (P07 core).
    pub physics: bool,
    /// Also check support of newly placed cells (unsupported builds fall). Off = sandbox building.
    pub support_on_place: bool,
    /// Cells changed by each accepted edit (for undo).
    history: std::collections::HashMap<u64, Vec<(IVec3, MaterialId, MaterialId)>>,
}

impl Sim {
    pub fn new(world: World) -> Self {
        let water = crate::water::Water::from_world(&world);
        Self::with_water(world, water)
    }

    /// A simulation over a world whose water is already known (checkpoint load).
    pub(crate) fn with_water(world: World, water: crate::water::Water) -> Self {
        Self {
            water,
            world,
            tick: 0,
            queue: vec![],
            next_seq: 0,
            log: vec![],
            counters: Counters::default(),
            bodies: vec![],
            next_body: 1,
            rigid: crate::physics::Physics::new(),
            water_forces: vec![],
            physics: true,
            support_on_place: false,
            history: Default::default(),
        }
    }

    /// Schedule a live command for the next tick.
    pub fn submit(&mut self, cmd: Command) {
        let tc = TimedCommand { tick: self.tick, seq: self.next_seq, cmd };
        self.next_seq += 1;
        self.queue.push(tc);
    }

    /// Schedule a recorded command (replay).
    pub fn submit_timed(&mut self, tc: TimedCommand) {
        self.queue.push(tc);
    }

    /// Run one fixed tick: apply every command due at or before this tick in
    /// (tick, seq) order. Returns changed bricks for consumers.
    pub fn step(&mut self) -> Vec<crate::world::ChangeSet> {
        let start = std::time::Instant::now();
        self.queue.sort_by_key(|c| (c.tick, c.seq));
        let due: Vec<TimedCommand> = {
            let split = self.queue.partition_point(|c| c.tick <= self.tick);
            self.queue.drain(..split).collect()
        };
        let mut changes = vec![];
        let (mut edit_us, mut support_us, mut water_us) = (0u64, 0u64, 0u64);
        let lap = |t: &mut std::time::Instant| {
            let us = t.elapsed().as_micros() as u64;
            *t = std::time::Instant::now();
            us
        };
        let mut t = std::time::Instant::now();
        for tc in due {
            match &tc.cmd {
                Command::Edit { op_id, shape, material } => {
                    // P08-T03: a solid placement into water needs room for the displaced water
                    let room = !crate::material::blocks_ray(*material) || self.world.is_applied(*op_id) || self.water.can_fill(&self.world, &shape.cells());
                    water_us += lap(&mut t);
                    if !room {
                        self.counters.commands_rejected += 1;
                        self.counters.rejected_no_room += 1;
                        self.log.push(TimedCommand { tick: self.tick, ..tc });
                        continue;
                    }
                    let (status, cs) = self.world.apply_edit(*op_id, *shape, *material);
                    match status {
                        EditStatus::Accepted => {
                            self.counters.commands_applied += 1;
                            self.counters.cells_changed += cs.cells_changed as u64;
                            self.history.insert(*op_id, cs.cells.clone());
                            edit_us += lap(&mut t);
                            let detach = self.spawn_detached(&cs);
                            support_us += lap(&mut t);
                            self.water.on_world_change(&self.world, &cs);
                            if let Some(d) = &detach {
                                self.water.on_world_change(&self.world, d);
                            }
                            water_us += lap(&mut t);
                            changes.push(cs);
                            changes.extend(detach);
                            if *material == crate::world::AIR {
                                self.carve_bodies(shape);
                            }
                        }
                        EditStatus::RejectedUnloaded => self.counters.commands_rejected += 1,
                        EditStatus::Duplicate => self.counters.commands_duplicate += 1,
                    }
                }
                Command::Undo { op_id, target } => {
                    if !self.world.claim_op(*op_id) {
                        self.counters.commands_duplicate += 1;
                    } else if let Some(cells) = self.history.remove(target) {
                        let writes: Vec<(IVec3, MaterialId)> =
                            cells.iter().filter(|(p, _, new)| self.world.material(*p) == *new).map(|(p, old, _)| (*p, *old)).collect();
                        let cs = self.world.write_cells(&writes);
                        self.counters.commands_applied += 1;
                        self.counters.cells_changed += cs.cells_changed as u64;
                        edit_us += lap(&mut t);
                        let detach = self.spawn_detached(&cs);
                        support_us += lap(&mut t);
                        self.water.on_world_change(&self.world, &cs);
                        if let Some(d) = &detach {
                            self.water.on_world_change(&self.world, d);
                        }
                        water_us += lap(&mut t);
                        changes.push(cs);
                        changes.extend(detach);
                    } else {
                        self.counters.commands_rejected += 1;
                    }
                }
            }
            self.log.push(TimedCommand { tick: self.tick, ..tc });
            lap(&mut t);
        }
        // water (P08): flow at 30 Hz; edits are re-displayed in the same tick
        lap(&mut t);
        let writes = if self.tick.is_multiple_of(2) { self.water.step(&self.world) } else { self.water.render_writes(&self.world) };
        if !writes.is_empty() {
            changes.push(self.world.write_cells(&writes));
        }
        water_us += lap(&mut t);
        // rigid bodies (P06): collider sync at the accepted revision, then one step
        if !self.bodies.is_empty() || !changes.is_empty() {
            self.rigid.sync(&self.world, &changes, &self.bodies);
            if !self.bodies.is_empty() {
                self.water_forces = self.rigid.apply_water(&self.world, &mut self.water, &self.bodies);
                self.rigid.step();
                self.rigid.read_back(&mut self.bodies);
                let lost: u64 = self.bodies.iter().filter(|b| b.pos.y < crate::physics::KILL_Y_CELLS).map(|b| b.solid as u64).sum();
                self.counters.cells_lost += lost;
                self.bodies.retain(|b| b.pos.y >= crate::physics::KILL_Y_CELLS);
            }
        }
        let c = &mut self.counters;
        c.max_rigid_us = c.max_rigid_us.max(lap(&mut t));
        c.max_edit_us = c.max_edit_us.max(edit_us);
        c.max_support_us = c.max_support_us.max(support_us);
        c.max_water_us = c.max_water_us.max(water_us);
        self.tick += 1;
        self.next_seq = 0;
        self.counters.ticks += 1;
        self.counters.max_tick_us = self.counters.max_tick_us.max(start.elapsed().as_micros() as u64);
        changes
    }

    /// Support check after cells became non-solid. Detached parts leave the world
    /// in one transaction (one revision) and become rigid bodies in the same tick,
    /// so no cell is ever owned twice (P07).
    fn spawn_detached(&mut self, cs: &crate::world::ChangeSet) -> Option<crate::world::ChangeSet> {
        if !self.physics {
            return None;
        }
        let removed: Vec<IVec3> =
            cs.cells.iter().filter(|(_, old, new)| crate::material::blocks_ray(*old) && !crate::material::blocks_ray(*new)).map(|c| c.0).collect();
        let mut parts = if removed.is_empty() {
            vec![]
        } else {
            crate::support::detached_after_removal(&self.world, &removed, 0, support_budget(), &mut self.counters.support_budget_hits)
        };
        if self.support_on_place {
            let placed: Vec<IVec3> = cs.cells.iter().filter(|(_, _, new)| crate::material::blocks_ray(*new)).map(|c| c.0).collect();
            if !placed.is_empty() {
                let taken: std::collections::HashSet<IVec3> = parts.iter().flatten().copied().collect();
                for part in crate::support::detached_from_seeds(&self.world, &placed, 0, support_budget(), &mut self.counters.support_budget_hits) {
                    if !part.iter().any(|c| taken.contains(c)) {
                        parts.push(part);
                    }
                }
            }
        }
        if parts.is_empty() {
            return None;
        }
        let mut clear = vec![];
        for part in parts {
            self.counters.detached_clusters += 1;
            self.counters.detached_cells += part.len() as u64;
            let cells: Vec<(IVec3, MaterialId)> = part.iter().map(|&p| (p, self.world.material(p))).collect();
            self.bodies.push(crate::body::VoxelBody::from_world_cells(self.next_body, &cells));
            self.next_body += 1;
            clear.extend(part.iter().map(|&p| (p, crate::world::AIR)));
        }
        Some(self.world.write_cells(&clear))
    }

    /// A dig also removes body cells inside the brush; bodies that fall apart
    /// are split, each part inheriting the parent's motion at its own COM.
    fn carve_bodies(&mut self, shape: &EditShape) {
        let mut out = Vec::with_capacity(self.bodies.len());
        for mut b in std::mem::take(&mut self.bodies) {
            let motion = b.motion();
            let removed = b.carve(shape);
            if removed.is_empty() {
                out.push(b);
                continue;
            }
            self.counters.body_cells_dug += removed.len() as u64;
            self.counters.cells_changed += removed.len() as u64;
            let parts = b.rebuild_parts(motion, &mut self.next_body);
            if parts.len() > 1 {
                self.counters.body_splits += 1;
            }
            out.extend(parts);
        }
        out.sort_by_key(|b| b.id);
        self.bodies = out;
    }

    /// Move the walking player one frame: the grid and the moving bodies
    /// both block it, and a body it stands on carries it along (its velocity
    /// at the player's feet, rotation included). The player does not push
    /// bodies.
    pub fn player_step(&self, pl: &mut crate::player::Player, wish: Vec3, jump: bool, dt: f32) {
        let extra = |a: Vec3, b: Vec3| self.rigid.body_in_box(a, b).is_some();
        let (fa, fb) = pl.feet_box();
        if let Some(b) = self.rigid.body_in_box(fa, fb).and_then(|id| self.bodies.iter().find(|b| b.id == id)) {
            let cm = crate::body::cell_m();
            let r = (pl.pos - b.com_world()) * cm;
            let v = (b.linvel + b.angvel.cross(r)) / cm; // cells/s
            let np = pl.pos + v * dt;
            if !pl.collides_at(&self.world, np) {
                pl.pos = np;
            }
        }
        pl.step_with(&self.world, &extra, wish, jump, dt);
    }

    /// Add a body (tests, scripted scenes); returns its new id.
    pub fn spawn_body(&mut self, mut b: crate::body::VoxelBody) -> u64 {
        b.id = self.next_body;
        self.next_body += 1;
        let id = b.id;
        self.bodies.push(b);
        id
    }

    /// Material counts of all moving bodies (P07-T03 balance).
    pub fn body_material_counts(&self) -> std::collections::HashMap<MaterialId, u64> {
        let mut out = std::collections::HashMap::new();
        for b in &self.bodies {
            for (m, n) in b.material_counts() {
                *out.entry(m).or_insert(0) += n;
            }
        }
        out
    }

    /// Integer state digest: tick + revision + world content hash.
    pub fn digest(&self) -> u64 {
        let mut h = self.world.content_hash();
        h ^= self.tick.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= self.world.revision.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        for b in &self.bodies {
            h = h.rotate_left(7) ^ b.digest();
        }
        h ^= self.water.state_hash().rotate_left(13);
        h
    }
}

// ---------------------------------------------------------------------------
// Replay file format (plain text, one command per line):
//   tick seq edit op_id material shape args...
//   shape: cell x y z | sphere x y z r | box x0 y0 z0 x1 y1 z1
// ---------------------------------------------------------------------------

pub fn write_replay(cmds: &[TimedCommand]) -> String {
    let mut s = String::from("# voxel-engine replay v1\n");
    for c in cmds {
        let (op_id, shape, material) = match &c.cmd {
            Command::Edit { op_id, shape, material } => (op_id, shape, material),
            Command::Undo { op_id, target } => {
                let _ = writeln!(s, "{} {} undo {} {}", c.tick, c.seq, op_id, target);
                continue;
            }
        };
        let _ = write!(s, "{} {} edit {} {} ", c.tick, c.seq, op_id, material);
        let _ = match shape {
            EditShape::Cell(p) => writeln!(s, "cell {} {} {}", p.x, p.y, p.z),
            EditShape::Sphere { center: p, radius } => writeln!(s, "sphere {} {} {} {}", p.x, p.y, p.z, radius),
            EditShape::Box { min, max } => {
                writeln!(s, "box {} {} {} {} {} {}", min.x, min.y, min.z, max.x, max.y, max.z)
            }
        };
    }
    s
}

/// Save header written by the demo:
/// `# seed <seed> gen-v<version> place-support=<0|1> res=<cells per 10 cm>`.
pub fn save_header(seed: u32, support_on_place: bool) -> String {
    format!("# seed {seed} gen-v{} place-support={} res={}\n", crate::gen::GENERATOR_VERSION, support_on_place as u8, crate::res())
}

/// The run option stored in the header (absent = off).
pub fn save_support_on_place(text: &str) -> bool {
    text.lines().find(|l| l.starts_with("# seed ")).is_some_and(|l| l.contains("place-support=1"))
}

/// Check a save against the running generator. A save from another
/// generator version would replay onto a different world, so it is refused
/// with an explanation and the file is left untouched (P05-T04).
pub fn check_save_header(text: &str) -> Result<u32, String> {
    let line = text.lines().find(|l| l.starts_with("# seed ")).ok_or("kayıt başlığı yok (seed / üretici sürümü)")?;
    let t: Vec<&str> = line.split_whitespace().collect();
    let seed: u32 = t.get(2).and_then(|v| v.parse().ok()).ok_or("başlıkta seed okunamadı")?;
    let ver: u32 = t.get(3).and_then(|v| v.strip_prefix("gen-v")).and_then(|v| v.parse().ok()).ok_or("başlıkta üretici sürümü okunamadı")?;
    if ver != crate::gen::GENERATOR_VERSION {
        return Err(format!("desteklenmeyen kayıt: üretici v{ver}, bu sürüm v{}; dosya değiştirilmedi", crate::gen::GENERATOR_VERSION));
    }
    // edits are stored in cells, so a save only replays at its own voxel size (absent = 10 cm)
    let res: i32 = t.iter().find_map(|v| v.strip_prefix("res=")).and_then(|v| v.parse().ok()).unwrap_or(1);
    if res != crate::res() {
        return Err(format!(
            "kayıt {:.1} cm voxel ile alınmış, şu an {:.1} cm; `--res {res}` ile açın (dosya değiştirilmedi)",
            10.0 / res as f32,
            10.0 / crate::res() as f32
        ));
    }
    Ok(seed)
}

pub fn parse_replay(text: &str) -> Result<Vec<TimedCommand>, String> {
    let mut out = vec![];
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        let err = |m: &str| format!("line {}: {m}: {line}", ln + 1);
        if t.len() == 5 && t[2] == "undo" {
            let n = |i: usize| t[i].parse::<u64>().map_err(|_| err("bad int"));
            out.push(TimedCommand { tick: n(0)?, seq: n(1)? as u32, cmd: Command::Undo { op_id: n(3)?, target: n(4)? } });
            continue;
        }
        if t.len() < 6 || t[2] != "edit" {
            return Err(err("expected `tick seq edit op material shape ...`"));
        }
        let num = |i: usize| -> Result<i64, String> { t.get(i).ok_or(err("missing field"))?.parse::<i64>().map_err(|_| err("bad int")) };
        let tick = num(0)? as u64;
        let seq = num(1)? as u32;
        let op_id = num(3)? as u64;
        let material = num(4)? as MaterialId;
        let iv = |i: usize| -> Result<IVec3, String> { Ok(IVec3::new(num(i)? as i32, num(i + 1)? as i32, num(i + 2)? as i32)) };
        let shape = match t[5] {
            "cell" => EditShape::Cell(iv(6)?),
            "sphere" => EditShape::Sphere { center: iv(6)?, radius: t.get(9).ok_or(err("missing radius"))?.parse().map_err(|_| err("bad radius"))? },
            "box" => EditShape::Box { min: iv(6)?, max: iv(9)? },
            _ => return Err(err("unknown shape")),
        };
        out.push(TimedCommand { tick, seq, cmd: Command::Edit { op_id, shape, material } });
    }
    Ok(out)
}

/// Headless run: generate world from params, replay commands for `ticks`.
pub fn run_headless(world: World, cmds: &[TimedCommand], ticks: u64) -> Sim {
    let mut sim = Sim::new(world);
    for c in cmds {
        sim.submit_timed(c.clone());
    }
    for _ in 0..ticks {
        sim.step();
    }
    sim
}

/// A deterministic sample: a quarry scene with digs and placements.
pub fn sample_commands(seed: u64, n: usize, area: IVec3, base_y: i32) -> Vec<TimedCommand> {
    sample_commands_res(seed, n, area, base_y, 1)
}

/// `sample_commands` with brush sizes and height jitter in 10 cm units × `res`.
pub fn sample_commands_res(seed: u64, n: usize, area: IVec3, base_y: i32, res: i32) -> Vec<TimedCommand> {
    let mut rng = crate::rng::Rng::new(seed);
    let r = res as f32;
    (0..n)
        .map(|i| {
            let c = IVec3::new(rng.range_i32(8, area.x - 8), base_y + rng.range_i32(-10, 10) * res, rng.range_i32(8, area.z - 8));
            let dig = !rng.next_u32().is_multiple_of(3);
            TimedCommand {
                tick: (i as u64) * 3,
                seq: 0,
                cmd: Command::Edit {
                    op_id: i as u64 + 1,
                    shape: EditShape::Sphere { center: c, radius: (2.0 + rng.f32() * 4.0) * r },
                    material: if dig { 0 } else { 1 + (rng.next_u32() % 7) as MaterialId },
                },
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_world, GenParams};

    fn small() -> GenParams {
        GenParams { chunks: IVec3::new(3, 6, 3), ..Default::default() }
    }

    /// P01-T01: same record, three runs, identical integer digest.
    #[test]
    fn same_record_same_digest() {
        let p = small();
        let cmds = sample_commands(7, 150, p.chunks * 32, 110);
        let d: Vec<u64> = (0..3).map(|_| run_headless(generate_world(&p), &cmds, 600).digest()).collect();
        assert_eq!(d[0], d[1]);
        assert_eq!(d[1], d[2]);
    }

    /// P01-T02: 30 Hz vs 144 Hz presentation → same applied order and tick count.
    #[test]
    fn variable_presentation_same_ticks() {
        let p = small();
        let cmds = sample_commands(3, 40, p.chunks * 32, 110);
        let run = |hz: f64| {
            let mut sim = Sim::new(generate_world(&p));
            for c in &cmds {
                sim.submit_timed(c.clone());
            }
            let mut clock = FixedClock::default();
            // 10 s of presentation at `hz`
            let frames = (10.0 * hz) as u32;
            for _ in 0..frames {
                let (n, _) = clock.advance(1.0 / hz);
                for _ in 0..n {
                    sim.step();
                }
            }
            // flush to exactly 600 ticks
            while sim.tick < 600 {
                sim.step();
            }
            (sim.tick, sim.log.clone(), sim.digest())
        };
        let a = run(30.0);
        let b = run(144.0);
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert_eq!(a.2, b.2);
    }

    /// P01-T03: a 250 ms stall runs at most 4 catch-up steps and records the rest.
    #[test]
    fn stall_is_clamped() {
        let mut c = FixedClock::default();
        let (n, _) = c.advance(0.250);
        assert_eq!(n, MAX_CATCHUP_STEPS);
        assert!(c.dropped_time > 0.15 && c.dropped_time < 0.2, "dropped {}", c.dropped_time);
        assert_eq!(c.frames_with_drop, 1);
    }

    #[test]
    fn replay_roundtrip() {
        let p = small();
        let cmds = sample_commands(11, 20, p.chunks * 32, 100);
        let text = write_replay(&cmds);
        assert_eq!(parse_replay(&text).unwrap(), cmds);
        assert!(parse_replay("0 0 edit 1 2 blob 1 2 3").is_err());
    }

    /// Save = replay log. Rebuilding from the log reproduces the exact state at
    /// the same tick, including parts that detached and fell mid-way.
    #[test]
    fn save_load_roundtrip_with_falling_parts() {
        use crate::material::ids::*;
        let p = GenParams { chunks: IVec3::new(3, 6, 3), trees: false, bridge: false, ..Default::default() };
        let mut live = Sim::new(generate_world(&p));
        // a pillar standing on the ground with a deck on top; then cut the pillar
        let (g, _) = crate::gen::column(&p, 42, 42);
        live.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: IVec3::new(40, g, 40), max: IVec3::new(44, g + 40, 44) }, material: LOG });
        live.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: IVec3::new(30, g + 40, 30), max: IVec3::new(54, g + 43, 54) }, material: PLANKS });
        for _ in 0..5 {
            live.step();
        }
        assert_eq!(live.counters.detached_clusters, 0);
        live.submit(Command::Edit { op_id: 3, shape: EditShape::Box { min: IVec3::new(39, g + 10, 39), max: IVec3::new(45, g + 13, 45) }, material: AIR });
        for _ in 0..8 {
            live.step(); // stop mid-fall: the body is still moving when we "save"
        }
        assert!(!live.bodies.is_empty(), "part should still be falling");
        assert!(live.counters.detached_clusters >= 1, "expected something to fall");
        let text = write_replay(&live.log);
        let cmds = parse_replay(&text).unwrap();
        let loaded = run_headless(generate_world(&p), &cmds, live.tick);
        assert_eq!(loaded.tick, live.tick);
        assert_eq!(loaded.world.revision, live.world.revision);
        assert_eq!(loaded.digest(), live.digest());
        assert_eq!(loaded.bodies.len(), live.bodies.len());
    }

    /// Undo restores exactly the previous content, is idempotent, and replays.
    #[test]
    fn undo_restores_and_replays() {
        let p = GenParams { chunks: IVec3::new(3, 6, 3), trees: false, bridge: false, ..Default::default() };
        let mut sim = Sim::new(generate_world(&p));
        let before = sim.world.content_hash();
        // a dry spot well above the water level (water would flow into the hole and
        // legitimately keep the undo from restoring the exact old content)
        let (x, z, g) = (10..86)
            .flat_map(|x| (10..86).map(move |z| (x, z)))
            .map(|(x, z)| (x, z, crate::gen::column(&p, x, z).0))
            .find(|&(_, _, g)| g > p.water_level + 20)
            .expect("dry column");
        sim.submit(Command::Edit { op_id: 1, shape: EditShape::Sphere { center: IVec3::new(x, g, z), radius: 7.0 }, material: 0 });
        sim.step();
        assert_ne!(sim.world.content_hash(), before);
        sim.submit(Command::Undo { op_id: 2, target: 1 });
        sim.submit(Command::Undo { op_id: 2, target: 1 }); // duplicate id
        sim.submit(Command::Undo { op_id: 3, target: 1 }); // nothing left to undo
        sim.step();
        assert_eq!(sim.world.content_hash(), before);
        assert_eq!(sim.counters.commands_duplicate, 1);
        assert_eq!(sim.counters.commands_rejected, 1);
        let cmds = parse_replay(&write_replay(&sim.log)).unwrap();
        assert_eq!(cmds, sim.log);
        let again = run_headless(generate_world(&p), &cmds, sim.tick);
        assert_eq!(again.digest(), sim.digest());
    }

    /// P05-T04: an older generator's save is refused with a reason.
    #[test]
    fn old_save_is_refused() {
        let ok = format!(
            "{}0 0 edit 1 0 cell 1 2 3
",
            save_header(7, true)
        );
        assert_eq!(check_save_header(&ok), Ok(7));
        let old = "# seed 7 gen-v1
0 0 edit 1 0 cell 1 2 3
";
        let e = check_save_header(old).unwrap_err();
        assert!(e.contains("v1"), "{e}");
        assert!(check_save_header("0 0 edit 1 0 cell 1 2 3").is_err());
        // another voxel size: refused with the flag to use
        let fine = ok.replace("res=1", "res=4");
        let e = check_save_header(&fine).unwrap_err();
        assert!(e.contains("--res 4"), "{e}");
    }

    /// Optional rule: unsupported placed builds fall; default keeps them (sandbox).
    #[test]
    fn support_on_place_option() {
        use crate::material::ids::*;
        let p = GenParams { chunks: IVec3::new(3, 8, 3), trees: false, bridge: false, ..Default::default() };
        let (g, _) = crate::gen::column(&p, 48, 48);
        let float = EditShape::Box { min: IVec3::new(46, g + 30, 46), max: IVec3::new(50, g + 33, 50) };
        for on in [false, true] {
            let mut sim = Sim::new(generate_world(&p));
            sim.support_on_place = on;
            sim.submit(Command::Edit { op_id: 1, shape: float, material: PLANKS });
            for _ in 0..240 {
                sim.step();
            }
            let still_up = sim.world.material(IVec3::new(47, g + 31, 47)) == PLANKS;
            assert_eq!(still_up, !on, "support_on_place = {on}");
        }
        assert!(save_support_on_place(&save_header(1, true)));
        assert!(!save_support_on_place(&save_header(1, false)));
    }
}
