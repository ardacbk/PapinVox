//! Runtime: fixed timestep, ordered commands, replay, counters.
//!
//! The core update never touches the window. Commands are ordered by
//! (tick, seq) and can come from a file (replay) or live input.

use crate::world::{EditShape, EditStatus, MaterialId, World};
use glam::{IVec3, Vec3};
use std::fmt::Write as _;

pub const TICK_HZ: u32 = 60;
pub const DT: f64 = 1.0 / TICK_HZ as f64;
pub const MAX_CATCHUP_STEPS: u32 = 4;

/// What a plant grows into (see [`Command::Grow`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Growth {
    /// A young shape, its minimum corner at `at`.
    Shape { at: IVec3, prefab: std::sync::Arc<crate::prefab::Prefab> },
    /// Rows `rows[0]..rows[1]` (cells above `base`, where the trunk
    /// rises) of the grown tree [`crate::flora::grown`] of `kind` and
    /// `seed`.
    Tree { kind: crate::flora::Grown, seed: u32, base: IVec3, rows: [i32; 2] },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Edit {
        op_id: u64,
        shape: EditShape,
        material: MaterialId,
    },
    /// A single undoable stroke, centred at a global cell. The radius
    /// is in cells and bounded to one metre in the simulation.
    Stroke {
        op_id: u64,
        at: IVec3,
        radius: i32,
        mode: crate::field::Stroke,
    },
    /// Paddle a floating body along its local long axis. Inputs are signed
    /// percentages. Positive steering turns to starboard.
    Row {
        body: u64,
        throttle: i8,
        turn: i8,
        brake: bool,
    },
    /// A tension-only line from the player's hand to a loose body.
    Tow {
        body: u64,
        hand: Vec3,
        length_m: f32,
    },
    /// Revert the cells changed by `target` that still hold its values.
    Undo {
        op_id: u64,
        target: u64,
    },
    /// The walking player pushes `body` at `at` (global cells) towards `dir`
    /// (a unit vector) at `speed` m/s; see [`crate::physics::Physics::push`].
    Push {
        body: u64,
        at: Vec3,
        dir: Vec3,
        speed: f32,
    },
    /// Pull `body` by its point `at` towards `target` (both global cells)
    /// with at most `force` N this tick: a grab that swings a hanging
    /// weight or drags a piece; see [`crate::physics::Physics::pull`].
    Pull {
        body: u64,
        at: Vec3,
        target: Vec3,
        force: f32,
    },
    /// A blow of `energy` J at the point `at` (global cells) going along
    /// `dir`: it breaks the body or the land there the way a collision
    /// that hard would (see [`crate::impact`]). Does nothing before rule 9.
    Strike {
        at: Vec3,
        dir: Vec3,
        energy: f32,
    },
    /// The player holds `body` with its centre of mass at `target` (global
    /// cells) this tick; see [`crate::physics::Physics::hold`].
    Hold {
        body: u64,
        target: Vec3,
    },
    /// The player throws `body` along `dir` (a unit vector) at up to `speed` m/s.
    Throw {
        body: u64,
        dir: Vec3,
        speed: f32,
    },
    /// Take the whole object holding cell `at` (a flower, a log; see
    /// [`crate::object`]) out of the world: as a new body when `lift` (listed
    /// in [`Sim::lifted`]), else removed (and undoable like an edit).
    Object {
        op_id: u64,
        at: IVec3,
        lift: bool,
    },
    /// A blast of `radius` cells at `center`: blows cells out of the world
    /// by their [`crate::material::Material::hardness`] (soft ones out to the
    /// full radius, stone to about half of it, hardness 1 never), cuts the
    /// same core out of moving bodies and throws every body within twice the
    /// radius away from the centre. What it leaves unsupported falls; it is
    /// undoable like an edit. Water is not blown away.
    Explode {
        op_id: u64,
        center: IVec3,
        radius: f32,
    },
    /// Tie the points `a` and `b` (global cells) together with a joint of
    /// `kind` (a [`crate::joint::JointKind`]): each end holds on to the
    /// loose body that has material there (on it, or a third of a cell
    /// under its surface), else to that point of the world. A rope or spring
    /// is `length` cells long (0: as far as the points are apart). The other
    /// kinds hold the two together half way between `a` and `b`, which
    /// must be within a cell of both. A hinge turns about `axis`. A slider
    /// can move `length` cells each way along `axis`. It snaps above `strength` N (0:
    /// never). Nothing happens when neither end is on a body, or both
    /// are on the same one. The new joint is the last of [`Sim::joints`].
    Join {
        kind: u8,
        a: Vec3,
        b: Vec3,
        length: f32,
        axis: Vec3,
        strength: f32,
    },
    /// Change an actuator without moving its anchors. Invalid parameters
    /// and incompatible joint kinds leave the previous drive in place.
    Drive {
        joint: u64,
        drive: crate::joint::Drive,
    },
    /// Cut joint `joint` (an id of [`Sim::joints`]).
    Unjoin {
        joint: u64,
    },
    /// Set fire to the 10 cm block holding cell `at` (see [`crate::fire`]).
    /// Nothing happens when nothing in it burns or it is already burning.
    Ignite {
        at: IVec3,
    },
    /// Cut across a moving build in its own local frame.
    Crosscut {
        body: u64,
        local: IVec3,
    },
    /// One axe blow of size `bite` at a cell of a moving build, along `dir`,
    /// all in its own frame, across its grain. It breaks after enough of
    /// them.
    Hew {
        body: u64,
        local: IVec3,
        dir: IVec3,
        bite: i32,
    },
    /// Add or remove a bounded volume at a connected water cell: up to
    /// `litres`, at most [`PUMP_LITRES`]. A smaller amount is a steady
    /// trickle and is not listed in [`Sim::pumped`].
    Pump {
        at: IVec3,
        drain: bool,
        litres: u16,
    },
    /// Transfer water between two ports without an external source or
    /// sink. The outlet's layer is the maximum delivery head.
    Transfer {
        from: IVec3,
        to: IVec3,
        litres: u16,
    },
    /// Launch a water jet from a position in global cells along an aim direction.
    SprayWater {
        from: Vec3,
        dir: Vec3,
    },
    /// Drop a prefab as a single rigid body. Water may occupy its volume.
    Launch {
        op_id: u64,
        at: IVec3,
        prefab: std::sync::Arc<crate::prefab::Prefab>,
    },
    /// Write the non-air cells of `prefab` with its minimum corner at `at`
    /// (air leaves the world as it is). Undoable like an edit; refused, like
    /// a placement, when it would fill water that has nowhere to go.
    Stamp {
        op_id: u64,
        at: IVec3,
        prefab: std::sync::Arc<crate::prefab::Prefab>,
    },
    /// A plant grows: the cells of `from` (its minimum corner at `at`; an
    /// empty prefab for none) that still hold its material clear, then
    /// `into` fills the air it covers. What was built or dug since stays as
    /// it is and the crown grows round it; water is never displaced. Not
    /// undoable and not counted in [`Sim::taken`]: nothing was taken or
    /// spent. A grown tree comes a few rows a tick, from the roots up.
    Grow {
        op_id: u64,
        at: IVec3,
        from: std::sync::Arc<crate::prefab::Prefab>,
        into: Growth,
    },
    /// The player is around `at` (global cells): the land past the
    /// generated box is loaded around it (see [`crate::stream`]).
    Focus {
        at: IVec3,
    },
    /// Go on under the rules of this build (see [`SUPPORT_REV`]): a world
    /// saved earlier that is played on gets what was improved since, and its
    /// log still replays.
    Rules {
        rev: u8,
    },
}

/// How two halves of a cut body come apart.
#[derive(Clone, Copy, PartialEq)]
enum Parting {
    Loose,
    Pushed,
    Broken,
}

/// What the player does to a body this tick (applied with the bodies in sync).
#[derive(Clone, Copy, Debug)]
enum Nudge {
    Push(u64, Vec3, Vec3, f32),
    Pull(u64, Vec3, Vec3, f32),
    Hold(u64, Vec3),
    Tow(u64, Vec3, f32),
    Throw(u64, Vec3, f32),
    /// (centre in global cells, reach in cells, speed at the centre m/s).
    Blast(Vec3, f32, f32),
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
    /// Tiny parts that crumbled away (from the terrain or split off bodies)
    /// and their cells.
    pub crumbled_parts: u64,
    pub crumbled_cells: u64,
    /// Cells of bodies that fell below the kill plane.
    pub cells_lost: u64,
    /// Bodies lifted back out of solid ground they had sunk into.
    pub bodies_surfaced: u64,
    /// Solid placements refused because the water there had nowhere to go.
    pub rejected_no_room: u64,
    /// Worst single-tick time per phase (µs): writing edits, support search,
    /// water (displacement + flow + display writes), rigid-body sync and step.
    pub max_edit_us: u64,
    pub max_support_us: u64,
    pub max_water_us: u64,
    /// The longest a tick spent loading and letting go of land, µs.
    pub max_stream_us: u64,
    pub max_rigid_us: u64,
    /// Support searches still running at the end of a tick: most at once,
    /// and the longest one in ticks.
    pub max_support_pending: u64,
    pub max_support_wait_ticks: u64,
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

/// Support-search work units per tick, shared by all searches. A unit
/// visits a frame run, a loose cell or a batch of crown blocks. Longer
/// searches continue on later ticks, with the part still in the terrain.
/// Not scaled with the resolution: the point is a bounded tick.
pub const SUPPORT_SLICE: u64 = 12_000;

pub fn support_slice() -> u64 {
    SUPPORT_SLICE
}

/// How the searches for loose parts are scheduled; a save and a replay keep
/// the rule they were made with, so they play the same in later builds.
///
/// * 1: the tick's work units run on the simulation thread, at the edit and
///   at the search turn; what they find leaves the world at once (a big
///   part: at the next tick's search turn).
/// * 2: the tick's units run on another thread at the search turn, on a
///   snapshot of the world as it is then, while the rest of the tick and
///   the frame go on; what they find leaves the world at the next tick's
///   search turn. A cut no longer stalls the frames while the search runs.
/// * 3: as 2, but a finished search's bodies are built, and the clearing of
///   its cells worked out, on another thread from the next tick on; the
///   parts leave the world [`PUBLISH_DELAY`] ticks after that tick's start
///   (parts up to [`PUBLISH_AT_ONCE_CELLS`]: at that tick's search turn).
///   The tick that takes a felled tree out of the world no longer builds
///   it or writes it cell by cell.
/// * 4: small detached foliage and embers become particles. Loose bodies
///   experience speed-dependent water resistance. Earlier records keep
///   the original fragment threshold and linear drag.
/// * 5: flexible foliage on moving bodies and no collider churn for water edits.
/// * 6: a felled tree comes down: it brushes through the leaves around it,
///   tears free where it only touches other wood (see
///   [`crate::support::fell`]) and tips away from the blow.
/// * 7: hard collisions break what they hit and what hits (see
///   [`crate::impact`]).
/// * 8: loose bodies stand in the way of the water and a step in the water
///   level pushes them (see [`crate::water::Water::obstruct`]); water moves
///   them at the speed it runs at, however thin; falling water is drawn
///   as drops.
/// * 9: every material breaks its own way, cell by cell at any
///   resolution (see [`crate::impact::Damage::natural`]): glass in spokes
///   and rings, brick along its courses, wood in splinters along its
///   grain, stone in lumps; [`Command::Strike`] deals such a blow.
/// * 10: point controls use effective mass. Ball joints resist relative
///   rotation. Springs, guided slides and motors use SI units.
///   Free jets and water impacts carry momentum. Wet fuel goes out on
///   contact. Point blows split fibres and crack connected glass panes.
/// * 11: motion along a mechanical joint is preserved at low speed.
///   World bearings do not duplicate axial contacts with the terrain.
/// * 12: a contact propagates through solid faces. New fracture
///   area in brittle chunks is limited by the work of the impact.
///   Thin sheets retain their footing. Jets follow the open area
///   of an outlet when drawing cells and transferring momentum.
/// * 13: a spray carries mass and momentum through a finite cone.
///   Each parcel can be stopped by a different face.
/// * 14: ball joints and tethers retain slow motion until they
///   meet the same rest criteria as other moving mechanisms.
///   A taut rope resists bending relative to each attachment.
/// * 15: a shaft keeps its speed without a drive and a free body
///   carries angular momentum through each change of orientation.
/// * 16: water with nothing under it falls as parcels with a velocity of
///   their own: it leaves an edge with the speed it ran at, takes the
///   speed of a moving face it meets and gives that face the momentum
///   it lost, spreads over it and falls on.
/// * 17: water pushed sideways from under a column leaves the top of that
///   column, so a disturbed lake comes to rest, and the water of a new
///   world fills the open part of the cells of its bed.
/// * 18: a step of the water is shown in the world one tick later, by the
///   display pass of the tick between two steps.
pub const SUPPORT_REV: u8 = 18;

/// The most one [`Command::Pump`] moves, litres.
pub const PUMP_LITRES: u16 = 1024;

/// The part of the water's speed a player standing in it is carried with.
pub const CURRENT_CARRY: f32 = 0.85;

/// Rule 3: ticks between the start of a finished search's build and its
/// parts leaving the world.
pub const PUBLISH_DELAY: u64 = 5;

/// A search, the tick it started and its parts once they are ready.
type JobEntry = (crate::support::SupportJob, u64, Option<Ready>);

/// The searches handed to another thread for this tick's units (rule 2).
#[derive(Default)]
struct Flight {
    running: Option<std::thread::JoinHandle<(Vec<JobEntry>, World)>>,
    landed: Vec<JobEntry>,
    /// The world the landed searches read (rule 3 builds on it).
    base: Option<World>,
    /// Solid changes since the hand-over: they restart the searches that
    /// read them once those are back.
    changes: Vec<Vec<(IVec3, IVec3)>>,
}

impl Flight {
    /// Wait for the searches and apply the changes made meanwhile.
    fn settle(&mut self) {
        if let Some(h) = self.running.take() {
            let (jobs, base) = h.join().expect("support search thread");
            self.landed = jobs;
            self.base = Some(base);
        }
        for solid in std::mem::take(&mut self.changes) {
            restart_reading(&mut self.landed, &solid);
        }
    }
}

/// Restart the searches that read any of these solid runs (first, last).
fn restart_reading(jobs: &mut [JobEntry], solid: &[(IVec3, IVec3)]) {
    if solid.is_empty() {
        return;
    }
    let lo = solid.iter().fold(IVec3::MAX, |a, r| a.min(r.0));
    let hi = solid.iter().fold(IVec3::MIN, |a, r| a.max(r.1));
    for (job, _, ready) in jobs {
        let (a, b) = job.read_box();
        if a.cmpgt(hi).any() || b.cmplt(lo).any() {
            continue;
        }
        // a run is read if any of its cells is in the read box
        if solid.iter().any(|&(f, l)| f.y >= a.y && f.y <= b.y && f.z >= a.z && f.z <= b.z && f.x <= b.x && l.x >= a.x) {
            job.restart();
            *ready = None;
        }
    }
}

/// A search as a checkpoint keeps it.
pub struct SupportRecord {
    pub removal: Vec<IVec3>,
    pub placed: Vec<IVec3>,
    /// The trunk its cut went through (rule 6).
    pub felled: Option<crate::support::fell::Felled>,
    pub units: u64,
    /// Its parts are found and wait to leave the world.
    pub ready: bool,
    /// The tick at whose search turn they leave it at the earliest (rule 3).
    pub publish_at: u64,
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
    /// Volumetric water, stepped at 30 Hz.
    pub water: crate::water::Water,
    /// Buoyancy and drag per body at the last tick (same order as `bodies`).
    pub water_forces: Vec<crate::physics::WaterForce>,
    /// Enable support checks + falling.
    pub physics: bool,
    /// Also check support of newly placed cells (unsupported builds fall). Off = sandbox building.
    pub support_on_place: bool,
    /// Support searches carried over to the next tick, oldest first,
    /// with the tick each one started.
    pub(crate) support_jobs: Vec<JobEntry>,
    /// The search rule (see [`SUPPORT_REV`]); old saves keep 1.
    pub support_rev: u8,
    /// Search work units per tick (see [`SUPPORT_SLICE`]).
    pub support_slice: u64,
    /// Also encode a big detached part's bricks for the GPU while it is
    /// built (rule 3; off by default, a window turns it on). Not state.
    pub encode_bodies: bool,
    /// Bricks encoded so, by body id, until [`Sim::take_ready_bricks`].
    ready_bricks: crate::fasthash::FastMap<u64, crate::raycast::BodyBricks>,
    /// Searches on another thread (rule 2), behind a lock so that a
    /// checkpoint of a `&Sim` can wait for them.
    flight: std::sync::Mutex<Flight>,
    /// Work units the support searches may still use this tick.
    support_left: u64,
    /// Cells changed by each accepted edit (for undo).
    history: std::collections::HashMap<u64, UndoRuns>,
    /// Pushes from this tick's commands, applied once the bodies are in sync.
    pushes: Vec<Nudge>,
    /// This tick's [`Command::Strike`]s: where, which way, energy.
    strikes: Vec<(Vec3, Vec3, f32)>,
    /// The latest tiny parts that crumbled away (for the effects).
    pub crumbs: Vec<Crumb>,
    /// Successful transfers in the last tick, for visual feedback.
    pub pumped: Vec<(IVec3, bool, i64)>,
    /// Successful field strokes (operation id, change set index in this step).
    pub strokes: Vec<(u64, usize)>,
    /// Axe strokes of this step that broke the last of a trunk.
    pub breaks: Vec<u64>,
    /// What the commands of this step took out of the world (positive) or
    /// put into it (negative), in cells by material, sorted by material:
    /// every edit, stroke, stamp, blast and undo, and the wood of each trunk
    /// that came loose and started to fall. Water is not counted. A game
    /// can keep the player's stock of materials with it.
    pub taken: Vec<(MaterialId, i64)>,
    /// The trunk the stroke being applied cut through: along which axis it
    /// grew and the direction of the blow.
    felled: Option<(usize, IVec3)>,
    /// Prefabs launched this tick, paired with their rigid body ids.
    pub launched: Vec<(u64, u64)>,
    crumb_serial: u64,
    /// Objects lifted out of the world in the last tick: (op id, new body id).
    pub lifted: Vec<(u64, u64)>,
    /// The hard contacts of the last tick, at most [`MAX_BLOWS`] (rule 7).
    pub blows: Vec<crate::impact::Blow>,
    /// The joints between bodies and to the world, by id (see [`crate::joint`]).
    pub joints: Vec<crate::joint::Joint>,
    pub next_joint: u64,
    /// The joints that snapped or lost their hold in the last tick.
    pub snapped: Vec<crate::joint::Joint>,
    /// Burning 10 cm blocks (see [`crate::fire`]).
    pub fire: crate::fire::Fire,
    /// The land past the generated box, loaded around the player (see
    /// [`Sim::set_terrain`]); None keeps the world to its own chunks.
    pub stream: Option<crate::stream::Stream>,
}

/// A tiny part that crumbled away instead of becoming a body.
#[derive(Clone, Copy, Debug)]
pub struct Crumb {
    /// Counts up from 1 over the run: effects remember the last one they saw.
    pub serial: u64,
    /// Centre in global cells.
    pub at: Vec3,
    /// Velocity in cells per second (a split from a moving body keeps it).
    pub vel: Vec3,
    /// Its most common material.
    pub material: MaterialId,
    pub cells: u32,
}

/// Parts of at most one physics cell's worth of cells (a 10 cm cube, 64
/// cells at 2.5 cm) crumble when they break off instead of becoming rigid
/// bodies: their collider could not be any smaller than that cube, and a
/// crown dug into would otherwise shed dozens of leaf clumps that keep the
/// physics busy.
pub fn tiny_part_cells() -> usize {
    let e = crate::res() as f32;
    (e * e * e) as usize
}

// Detached embers and small leaf clumps can flutter as particles. Keep branches
// and larger crowns in the solver, even when most of their cells are leaves.
fn crumbles(rule: u8, count: usize, mut materials: impl Iterator<Item = MaterialId>) -> bool {
    let unit = tiny_part_cells();
    if rule >= 6 {
        // leaves without wood do not hold together: they flutter down
        let mut other = materials.filter(|&m| !crate::material::is_foliage(m));
        return count <= unit || other.all(|m| m == crate::material::ids::EMBER && count <= 8 * unit);
    }
    count <= unit || (rule >= 4 && count <= 8 * unit && materials.all(|m| crate::material::is_foliage(m) || m == crate::material::ids::EMBER))
}

/// Parts of a finished search up to this many cells in all leave the world
/// in the same tick; bigger ones (a felled tree: half a million cells at
/// 2.5 cm) are built in one tick and taken out of the world in the next.
pub const PUBLISH_AT_ONCE_CELLS: u64 = 50_000;

/// The parts of a finished search, built and waiting to leave the world.
#[derive(Default)]
pub(crate) struct Prepared {
    /// Each body with its collider cells.
    bodies: Vec<(crate::body::VoxelBody, Vec<IVec3>, rapier3d::prelude::SharedShape)>,
    /// Their bricks in GPU form (rule 3, when [`Sim::encode_bodies`]).
    gpu: Vec<crate::raycast::BodyBricks>,
    crumbs: Vec<Vec<(IVec3, MaterialId)>>,
    /// Runs of cells to clear, in y, z, x order per part.
    clear: Vec<(IVec3, u32, MaterialId)>,
    /// The blow that cut the parts' trunk through, if one did.
    blow: Option<IVec3>,
    /// Cells of all parts.
    cells: u64,
    /// The clearing worked out on a snapshot (rule 3).
    write: Option<Box<crate::world::PreparedWrite>>,
}

/// The parts of a finished search: being built on another thread (a big
/// part, so the tick that finished the search does not build it too), or
/// built. Either way they leave the world at the same tick: the search turn
/// of tick `at` or the first one after it.
pub(crate) struct Ready {
    at: u64,
    parts: Parts,
}

pub(crate) enum Parts {
    Building(std::thread::JoinHandle<Prepared>),
    Built(Prepared),
}

impl Ready {
    fn built(p: Prepared) -> Self {
        Self { at: 0, parts: Parts::Built(p) }
    }

    fn take(self) -> Prepared {
        match self.parts {
            Parts::Building(job) => job.join().expect("building the detached parts"),
            Parts::Built(p) => p,
        }
    }
}

/// The most hard contacts of one tick that are reported and break things.
pub const MAX_BLOWS: usize = 32;

/// Crumbs kept for the effects (a few ticks' worth).
const MAX_CRUMBS: usize = 128;

/// Speed a blast gives a body at its centre, m/s (it falls off to zero at
/// twice the blast radius).
pub const BLAST_SPEED_MS: f32 = 12.0;

/// Share of the blast radius out to which a material of this hardness is
/// blown away (1 for the softest, about half for stone, 0 at hardness 1).
pub fn blast_reach(hardness: f32) -> f32 {
    if hardness >= 1.0 {
        0.0
    } else {
        1.0 - 0.75 * hardness.max(0.0)
    }
}

/// The cells a blast blows out of the world, in (z, y, x) order: solid cells
/// within the reach of their material's hardness, the edge made ragged by a
/// per-cell hash of the op id so two blasts do not leave the same crater.
pub fn blast_cells(world: &World, op_id: u64, center: IVec3, radius: f32) -> Vec<(IVec3, MaterialId)> {
    let mut out = vec![];
    if radius.is_nan() || radius <= 0.0 {
        return out;
    }
    let seed = (op_id as u32) ^ ((op_id >> 32) as u32).wrapping_mul(0x9E37_79B9);
    EditShape::Sphere { center, radius }.for_each_cell(|p| {
        let m = world.material(p);
        if !crate::material::blocks_ray(m) {
            return;
        }
        let d = p - center;
        let dist = ((d.x * d.x + d.y * d.y + d.z * d.z) as f32).sqrt();
        let h = crate::rng::hash2(crate::rng::hash2(seed, p.x, p.y), p.z, 0x5eed);
        let jitter = 0.85 + 0.3 * ((h >> 8) as f32 / (1u32 << 24) as f32);
        if dist <= radius * blast_reach(crate::material::hardness(m)) * jitter {
            out.push((p, m));
        }
    });
    out
}

/// The cells an edit changed, for undo: runs of consecutive cells along x
/// with the same old and new material (a brush is mostly such runs), 20
/// bytes a run instead of 16 bytes a cell.
#[derive(Clone, Debug, Default)]
pub struct UndoRuns(Vec<crate::world::CellRun>);

impl UndoRuns {
    /// The edit's change record is already in runs: it is kept as it is.
    pub fn new(runs: &[crate::world::CellRun]) -> Self {
        Self(runs.to_vec())
    }

    /// (cell, old, new) in the order they were recorded.
    pub fn cells(&self) -> impl Iterator<Item = (IVec3, MaterialId, MaterialId)> + '_ {
        self.0.iter().flat_map(|r| r.cells().map(move |p| (p, r.old, r.new)))
    }

    // Undo only cells still holding this operation's result. A large
    // continuous floor needs one comparison per brick row and no
    // temporary vector of individual voxel coordinates.
    fn restorable(&self, world: &World) -> Vec<(IVec3, u32, MaterialId)> {
        use crate::world::{brick_of, cell_index_in_brick, Brick, AIR, BRICK};
        let mut writes: Vec<(IVec3, u32, MaterialId)> = Vec::with_capacity(self.0.len());
        let mut add = |start, len, material| {
            if let Some((p, n, m)) = writes.last_mut() {
                if *m == material && *p + IVec3::X * (*n as i32) == start {
                    *n += len;
                    return;
                }
            }
            writes.push((start, len, material));
        };
        for run in &self.0 {
            for (a, b) in run.segments(BRICK) {
                let len = (b.x - a.x + 1) as u32;
                match world.brick(brick_of(a)) {
                    Some(brick @ (Brick::Packed(_) | Brick::Mixed(_))) => {
                        let i = cell_index_in_brick(a);
                        for dx in 0..len {
                            if brick.get(i + dx as usize) == run.new {
                                add(a + IVec3::X * dx as i32, 1, run.old);
                            }
                        }
                    }
                    uniform if uniform.map_or(AIR, |v| v.get(0)) == run.new => add(a, len, run.old),
                    _ => {}
                }
            }
        }
        writes
    }

    pub fn bytes(&self) -> usize {
        self.0.len() * std::mem::size_of::<crate::world::CellRun>()
    }
}

impl Sim {
    /// A launch needs empty space or water and a solid payload.
    pub fn can_launch(&self, p: &crate::prefab::Prefab, at: IVec3) -> bool {
        let hi = at + p.size;
        if self.bodies.iter().any(|b| {
            let (l, h) = b.world_aabb();
            l.cmplt(hi.as_vec3()).all() && h.cmpgt(at.as_vec3()).all()
        }) {
            return false;
        }
        use crate::world::Voxel;
        let mut solid = false;
        for (i, &m) in p.cells.iter().enumerate() {
            if m == crate::world::AIR {
                continue;
            }
            let i = i as i32;
            let row = i / p.size.x;
            let q = at + IVec3::new(i % p.size.x, row % p.size.y, row / p.size.y);
            if !crate::material::blocks_ray(m) || !matches!(self.world.get(q), Voxel::Air | Voxel::Solid(crate::material::ids::WATER)) {
                return false;
            }
            solid = true;
        }
        solid
    }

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
            support_jobs: vec![],
            support_rev: SUPPORT_REV,
            support_slice: SUPPORT_SLICE,
            encode_bodies: false,
            ready_bricks: Default::default(),
            flight: Default::default(),
            support_left: 0,
            history: Default::default(),
            pushes: vec![],
            strikes: vec![],
            crumbs: vec![],
            pumped: vec![],
            strokes: vec![],
            breaks: vec![],
            taken: vec![],
            felled: None,
            launched: vec![],
            crumb_serial: 0,
            lifted: vec![],
            blows: vec![],
            joints: vec![],
            next_joint: 1,
            snapped: vec![],
            fire: Default::default(),
            stream: None,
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

    /// Is a search for detached pieces still under way?
    pub fn support_pending(&self) -> bool {
        let flight = self.flight.lock().expect("support search");
        !self.support_jobs.is_empty() || flight.running.is_some() || !flight.landed.is_empty()
    }

    /// Can the interactive loop start a tick without waiting on a worker?
    /// A busy worker only changes when the host draws another frame. The
    /// publish tick, command order and blocking headless path stay identical.
    pub fn step_ready(&mut self) -> bool {
        if self.stream.as_ref().is_some_and(|s| !s.ready()) {
            return false;
        }
        let flight = self.flight.get_mut().unwrap();
        if flight.running.as_ref().is_some_and(|h| !h.is_finished()) {
            return false;
        }
        flight.settle();
        !flight
            .landed
            .iter()
            .chain(&self.support_jobs)
            .any(|(_, _, ready)| ready.as_ref().is_some_and(|r| r.at <= self.tick && matches!(&r.parts,Parts::Building(h) if !h.is_finished())))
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
        // the searches handed over at the last tick are back before any
        // edit can depend on them
        self.land_support();
        support_us += lap(&mut t);
        let mut stream_us = 0;
        self.support_left = self.support_slice;
        self.lifted.clear();
        self.pumped.clear();
        self.strokes.clear();
        self.breaks.clear();
        self.taken.clear();
        self.launched.clear();
        self.blows.clear();
        self.snapped.clear();
        self.fire.steam.clear();
        self.water.impacts.clear();
        self.water.set_rule(self.support_rev);
        let mut oars = Vec::new();
        for tc in due {
            match &tc.cmd {
                Command::Edit { op_id, shape, material } => {
                    let (lo, hi) = shape.bounds();
                    self.stream_ensure(lo, hi);
                    stream_us += lap(&mut t);
                    // A solid placement into water needs room for the displaced water
                    let room = !crate::material::blocks_ray(*material) || self.world.is_applied(*op_id) || self.water.can_fill(&self.world, shape);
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
                            self.record(*op_id, &cs);
                            edit_us += lap(&mut t);
                            let detach = self.spawn_detached(&cs);
                            support_us += lap(&mut t);
                            self.water.on_world_change(&self.world, &cs);
                            for d in &detach {
                                self.water.on_world_change(&self.world, d);
                            }
                            water_us += lap(&mut t);
                            changes.push(cs);
                            changes.extend(detach);
                            if *material == crate::world::AIR {
                                self.carve_bodies(shape);
                                edit_us += lap(&mut t);
                            }
                        }
                        EditStatus::RejectedUnloaded => self.counters.commands_rejected += 1,
                        EditStatus::Duplicate => self.counters.commands_duplicate += 1,
                    }
                }
                Command::Undo { op_id, target } => {
                    if !self.world.claim_op(*op_id) {
                        self.counters.commands_duplicate += 1;
                    } else if let Some(runs) = self.history.remove(target) {
                        let writes = runs.restorable(&self.world);
                        let cs = self.world.write_runs(&writes);
                        self.counters.commands_applied += 1;
                        self.counters.cells_changed += cs.cells_changed as u64;
                        // undoing the undo brings the edit back
                        self.record(*op_id, &cs);
                        edit_us += lap(&mut t);
                        let detach = self.spawn_detached(&cs);
                        support_us += lap(&mut t);
                        self.water.on_world_change(&self.world, &cs);
                        for d in &detach {
                            self.water.on_world_change(&self.world, d);
                        }
                        water_us += lap(&mut t);
                        changes.push(cs);
                        changes.extend(detach);
                    } else {
                        self.counters.commands_rejected += 1;
                    }
                }
                Command::Row { body, throttle, turn, brake } => {
                    oars.push((*body, *throttle, *turn, *brake));
                    self.counters.commands_applied += 1;
                }
                Command::Tow { body, hand, length_m } => {
                    self.pushes.push(Nudge::Tow(*body, *hand, *length_m));
                    self.counters.commands_applied += 1;
                }
                Command::Stroke { op_id, at, radius, mode } => {
                    let chop = *mode == crate::field::Stroke::Chop;
                    let limit = if chop { crate::field::FELL_DM } else { 10 };
                    let r = (*radius).clamp(1, limit * crate::res());
                    let pad = match mode {
                        crate::field::Stroke::Chop => IVec3::new(r + 1, crate::res() + 1, r + 1),
                        crate::field::Stroke::Hew { .. } => IVec3::splat((crate::field::FELL_DM + 1) * crate::res()),
                        crate::field::Stroke::Sweep { to, .. } => to.abs().min(IVec3::splat(crate::field::MAX_SWEEP * r)) + IVec3::splat(2 * r + 1),
                        _ => IVec3::splat(2 * r + 1),
                    };
                    if self.world.is_applied(*op_id) {
                        self.counters.commands_duplicate += 1;
                    } else if at.as_i64vec3().abs().max_element() > i64::from(i32::MAX - 1024) {
                        self.counters.commands_rejected += 1;
                    } else {
                        self.stream_ensure(*at - pad, *at + pad);
                        stream_us += lap(&mut t);
                        let (writes, broke) = crate::field::plan_stroke(&self.world, &self.water, *at, r, *mode);
                        if let Some(axis) = broke {
                            self.breaks.push(*op_id);
                            if let crate::field::Stroke::Hew { dir, .. } = mode {
                                self.felled = Some((axis, *dir));
                            }
                        }
                        if writes.is_empty() {
                            self.counters.commands_rejected += 1;
                        } else {
                            self.world.claim_op(*op_id);
                            let cs = self.world.write_runs(&writes);
                            self.counters.commands_applied += 1;
                            self.counters.cells_changed += cs.cells_changed as u64;
                            self.strokes.push((*op_id, changes.len()));
                            self.record(*op_id, &cs);
                            edit_us += lap(&mut t);
                            let detach = self.spawn_detached(&cs);
                            support_us += lap(&mut t);
                            self.water.on_world_change(&self.world, &cs);
                            for d in &detach {
                                self.water.on_world_change(&self.world, d);
                            }
                            water_us += lap(&mut t);
                            changes.push(cs);
                            changes.extend(detach);
                        }
                    }
                }
                Command::Push { body, at, dir, speed } => {
                    self.counters.commands_applied += 1;
                    self.pushes.push(Nudge::Push(*body, *at, *dir, *speed));
                }
                Command::Pull { body, at, target, force } => {
                    self.counters.commands_applied += 1;
                    self.pushes.push(Nudge::Pull(*body, *at, *target, *force));
                }
                Command::Strike { at, dir, energy } => {
                    self.counters.commands_applied += 1;
                    if self.support_rev >= 9 && at.is_finite() && dir.is_finite() && energy.is_finite() {
                        self.strikes.push((*at, *dir, *energy));
                    }
                }
                Command::Hold { body, target } => {
                    self.counters.commands_applied += 1;
                    self.pushes.push(Nudge::Hold(*body, *target));
                }
                Command::Join { kind, a, b, length, axis, strength } => {
                    if let Some(kind) = crate::joint::JointKind::from_u8(*kind) {
                        if self.join(kind, [*a, *b], *length, *axis, *strength) {
                            self.counters.commands_applied += 1;
                        }
                    }
                }
                Command::Drive { joint, drive } => {
                    if self.support_rev >= 10 {
                        if let Some(j) = self.joints.iter_mut().find(|j| j.id == *joint && drive.valid(j.kind)) {
                            j.drive = *drive;
                            self.counters.commands_applied += 1;
                        }
                    }
                }
                Command::Unjoin { joint } => {
                    let before = self.joints.len();
                    self.joints.retain(|j| j.id != *joint);
                    self.counters.commands_applied += (self.joints.len() < before) as u64;
                }
                Command::Throw { body, dir, speed } => {
                    self.counters.commands_applied += 1;
                    self.pushes.push(Nudge::Throw(*body, *dir, *speed));
                }
                Command::Object { op_id, at, lift } => {
                    self.stream_ensure(*at, *at);
                    stream_us += lap(&mut t);
                    let cells = if self.world.is_applied(*op_id) { None } else { crate::object::object_at(&self.world, *at, crate::object::MAX_CELLS) };
                    match cells {
                        Some(cells) if self.world.claim_op(*op_id) => {
                            let clear: Vec<(IVec3, MaterialId)> = cells.iter().map(|c| (c.0, crate::world::AIR)).collect();
                            let cs = self.world.write_cells(&clear);
                            self.counters.commands_applied += 1;
                            self.counters.cells_changed += cs.cells_changed as u64;
                            if *lift {
                                let id = self.spawn_body(crate::body::VoxelBody::from_world_cells(0, &cells));
                                if self.support_rev >= 10 {
                                    self.fire.detach(self.bodies.last().unwrap());
                                }
                                self.lifted.push((*op_id, id));
                            } else {
                                self.record(*op_id, &cs);
                                self.fracture(&cells, |p| (p, Vec3::ZERO));
                            }
                            edit_us += lap(&mut t);
                            let detach = self.spawn_detached(&cs);
                            support_us += lap(&mut t);
                            self.water.on_world_change(&self.world, &cs);
                            for d in &detach {
                                self.water.on_world_change(&self.world, d);
                            }
                            water_us += lap(&mut t);
                            changes.push(cs);
                            changes.extend(detach);
                        }
                        _ if self.world.is_applied(*op_id) => self.counters.commands_duplicate += 1,
                        _ => self.counters.commands_rejected += 1,
                    }
                }
                Command::Ignite { at } => {
                    self.stream_ensure(*at, *at);
                    stream_us += lap(&mut t);
                    let cs = self.fire.light(&mut self.world, *at, self.tick, self.support_rev >= 10);
                    edit_us += lap(&mut t);
                    if cs.cells_changed > 0 {
                        self.counters.commands_applied += 1;
                        self.water.on_world_change(&self.world, &cs);
                        water_us += lap(&mut t);
                        changes.push(cs);
                    } else {
                        self.counters.commands_rejected += 1;
                    }
                }
                Command::Crosscut { body, local } => {
                    let before = self.counters.body_cells_dug;
                    self.cut_bodies(|b| if b.id == *body { b.crosscut(*local) } else { vec![] }, Parting::Pushed);
                    if self.counters.body_cells_dug > before {
                        self.counters.commands_applied += 1;
                    } else {
                        self.counters.commands_rejected += 1;
                    }
                    edit_us += lap(&mut t);
                }
                Command::Hew { body, local, dir, bite } => {
                    let before = self.counters.body_cells_dug;
                    let bite = (*bite).clamp(1, 10 * crate::res());
                    self.cut_bodies(|b| if b.id == *body { b.hew(*local, *dir, bite) } else { vec![] }, Parting::Broken);
                    if self.counters.body_cells_dug > before {
                        self.counters.commands_applied += 1;
                    } else {
                        self.counters.commands_rejected += 1;
                    }
                    edit_us += lap(&mut t);
                }
                Command::Rules { rev } => {
                    if *rev > self.support_rev && *rev <= SUPPORT_REV {
                        self.support_rev = *rev;
                        self.water.set_rule(*rev);
                        // searches under way start over under the new rule
                        for (job, _, ready) in &mut self.support_jobs {
                            job.restart();
                            *ready = None;
                        }
                        // trees felled before lose their leaves now
                        if *rev >= 6 {
                            for b in &mut self.bodies {
                                if b.fall.is_none()
                                    && b.tilt() > 0.9
                                    && b.solid_cells().all(|c| crate::fall::grown(c.1))
                                    && b.solid_cells().any(|c| crate::material::is_foliage(c.1))
                                {
                                    let f = crate::fall::Fall { dir: Vec3::X, foot: Vec3::ZERO, stump: 0.0, since: self.tick, down: self.tick, shed: 0 };
                                    b.fall = Some(f);
                                }
                            }
                        }
                        self.counters.commands_applied += 1;
                    } else {
                        self.counters.commands_rejected += 1;
                    }
                }
                Command::Transfer { from, to, litres } => {
                    let pad = IVec3::splat(20 * crate::res());
                    for &at in [from, to] {
                        self.stream_ensure(at.saturating_sub(pad), at.saturating_add(pad));
                    }
                    stream_us += lap(&mut t);
                    if self.water.transfer(&self.world, *from, *to, *litres) > 0 {
                        self.counters.commands_applied += 1;
                    } else {
                        self.counters.commands_rejected += 1;
                    }
                    water_us += lap(&mut t);
                }
                Command::Pump { at, drain, litres } => {
                    let pad = IVec3::splat(20 * crate::res());
                    self.stream_ensure(at.saturating_sub(pad), at.saturating_add(pad));
                    stream_us += lap(&mut t);
                    let units = self.water.pump_up_to(&self.world, *at, *drain, *litres);
                    if units > 0 {
                        self.counters.commands_applied += 1;
                        if *litres >= PUMP_LITRES {
                            self.pumped.push((*at, *drain, units));
                        }
                    } else {
                        self.counters.commands_rejected += 1;
                    }
                    water_us += lap(&mut t);
                }
                Command::SprayWater { from, dir } => {
                    if self.water.spray(&self.world, self.tick, *from, *dir) {
                        self.counters.commands_applied += 1;
                    } else {
                        self.counters.commands_rejected += 1;
                    }
                    water_us += lap(&mut t);
                }
                Command::Launch { op_id, at, prefab } => {
                    let hi = *at + prefab.size;
                    self.stream_ensure(*at, hi);
                    stream_us += lap(&mut t);
                    if self.world.is_applied(*op_id) {
                        self.counters.commands_duplicate += 1;
                    } else if !self.can_launch(prefab, *at) {
                        self.counters.commands_rejected += 1;
                    } else if self.world.claim_op(*op_id) {
                        let id = self.spawn_body(crate::body::VoxelBody::from_world_cells(0, &prefab.cells_at(*at)));
                        self.launched.push((*op_id, id));
                        self.counters.commands_applied += 1;
                    }
                    edit_us += lap(&mut t);
                }
                Command::Stamp { op_id, at, prefab } => {
                    self.stream_ensure(*at, *at + prefab.size);
                    stream_us += lap(&mut t);
                    let solid = prefab.cells.iter().any(|&m| crate::material::blocks_ray(m));
                    let bounds = EditShape::Box { min: *at, max: *at + prefab.size };
                    edit_us += lap(&mut t);
                    if self.world.is_applied(*op_id) {
                        self.counters.commands_duplicate += 1;
                    } else if solid && !self.water.can_fill(&self.world, &bounds) {
                        water_us += lap(&mut t);
                        self.counters.commands_rejected += 1;
                        self.counters.rejected_no_room += 1;
                    } else if self.world.claim_op(*op_id) {
                        water_us += lap(&mut t);
                        let cs = self.world.write_runs(&prefab.spans(*at));
                        self.counters.commands_applied += 1;
                        self.counters.cells_changed += cs.cells_changed as u64;
                        self.record(*op_id, &cs);
                        edit_us += lap(&mut t);
                        let detach = self.spawn_detached(&cs);
                        support_us += lap(&mut t);
                        self.water.on_world_change(&self.world, &cs);
                        for d in &detach {
                            self.water.on_world_change(&self.world, d);
                        }
                        water_us += lap(&mut t);
                        changes.push(cs);
                        changes.extend(detach);
                    }
                }
                Command::Grow { op_id, at, from, into } => {
                    let tree = match into {
                        Growth::Tree { kind, seed, .. } => Some(crate::flora::grown(*kind, *seed, crate::res())),
                        Growth::Shape { .. } => None,
                    };
                    let fill: Vec<_> = match (into, &tree) {
                        (Growth::Shape { at, prefab }, _) => prefab.spans(*at),
                        (Growth::Tree { base, rows, .. }, Some(t)) => t.rows(rows[0], rows[1]).iter().map(|&(p, n, m)| (*base + p, n, m)).collect(),
                        _ => vec![],
                    };
                    let (lo, hi) = fill.iter().fold((*at, *at + from.size), |(lo, hi), &(p, n, _)| (lo.min(p), hi.max(p + IVec3::new(n as i32, 1, 1))));
                    self.stream_ensure(lo, hi);
                    stream_us += lap(&mut t);
                    if self.world.is_applied(*op_id) {
                        self.counters.commands_duplicate += 1;
                    } else if self.world.claim_op(*op_id) {
                        let mut clear = self.world.runs_where(&from.spans(*at), |there, own| there == own);
                        for r in &mut clear {
                            r.2 = crate::world::AIR;
                        }
                        self.counters.commands_applied += 1;
                        // Nothing is let fall: the young plant gives way to the
                        // larger one in the same place, and a crown still
                        // waiting for the limb below it stays where it grows.
                        if !clear.is_empty() {
                            let cs = self.world.write_runs(&clear);
                            self.counters.cells_changed += cs.cells_changed as u64;
                            self.water.on_world_change(&self.world, &cs);
                            changes.push(cs);
                        }
                        // (after the young plant cleared: it grows through it)
                        let fill = self.world.runs_where(&fill, |there, _| there == crate::world::AIR);
                        if !fill.is_empty() {
                            let cs = self.world.write_runs(&fill);
                            self.counters.cells_changed += cs.cells_changed as u64;
                            edit_us += lap(&mut t);
                            self.water.on_world_change(&self.world, &cs);
                            changes.push(cs);
                        }
                        water_us += lap(&mut t);
                    }
                }
                Command::Explode { op_id, center, radius } => {
                    let r = IVec3::splat(radius.ceil() as i32 + 1);
                    self.stream_ensure(*center - r, *center + r);
                    stream_us += lap(&mut t);
                    if !self.world.claim_op(*op_id) {
                        self.counters.commands_duplicate += 1;
                    } else {
                        let blown = blast_cells(&self.world, *op_id, *center, *radius);
                        let clear: Vec<(IVec3, MaterialId)> = blown.iter().map(|c| (c.0, crate::world::AIR)).collect();
                        let cs = self.world.write_cells(&clear);
                        self.counters.commands_applied += 1;
                        self.counters.cells_changed += cs.cells_changed as u64;
                        self.record(*op_id, &cs);
                        // chips fly out of each eighth of the blast (effects only)
                        let (parts, crumbled) = (self.counters.crumbled_parts, self.counters.crumbled_cells);
                        let c = center.as_vec3() + Vec3::splat(0.5);
                        for k in 0..8 {
                            let side = |p: IVec3| ((p.x >= center.x) as usize) | ((p.y >= center.y) as usize) << 1 | ((p.z >= center.z) as usize) << 2;
                            let cells: Vec<&(IVec3, MaterialId)> = blown.iter().filter(|b| side(b.0) == k).collect();
                            if cells.is_empty() {
                                continue;
                            }
                            let at = cells.iter().fold(Vec3::ZERO, |a, b| a + b.0.as_vec3()) / cells.len() as f32 + Vec3::splat(0.5);
                            let vel = (at - c).normalize_or(Vec3::Y) * (BLAST_SPEED_MS * 0.5 / crate::body::cell_m());
                            self.crumble(at, vel, cells.iter().map(|b| b.1));
                        }
                        (self.counters.crumbled_parts, self.counters.crumbled_cells) = (parts, crumbled);
                        edit_us += lap(&mut t);
                        let detach = self.spawn_detached(&cs);
                        support_us += lap(&mut t);
                        self.water.on_world_change(&self.world, &cs);
                        for d in &detach {
                            self.water.on_world_change(&self.world, d);
                        }
                        water_us += lap(&mut t);
                        changes.push(cs);
                        changes.extend(detach);
                        // moving bodies lose the core a medium-hard material would, and are thrown
                        self.carve_bodies(&EditShape::Sphere { center: *center, radius: radius * blast_reach(0.35) });
                        self.pushes.push(Nudge::Blast(c, radius * 2.0, BLAST_SPEED_MS));
                        edit_us += lap(&mut t);
                    }
                }
                Command::Focus { at } => {
                    self.counters.commands_applied += 1;
                    self.set_focus(*at);
                    stream_us += lap(&mut t);
                }
            }
            self.log.push(TimedCommand { tick: self.tick, ..tc });
            lap(&mut t);
        }
        // the land past the box comes in round the player and the bodies
        self.stream_tick();
        stream_us += lap(&mut t);
        self.counters.max_stream_us = self.counters.max_stream_us.max(stream_us);
        // searches carried over from earlier ticks (or this one) go on; they
        // always get half a slice so a stream of edits cannot starve them
        lap(&mut t);
        if !self.support_jobs.is_empty() {
            let detach = if self.support_rev >= 2 {
                self.support_turn()
            } else {
                let units = self.support_left.max(self.support_slice / 2);
                self.run_support(0, units)
            };
            support_us += lap(&mut t);
            for d in &detach {
                self.water.on_world_change(&self.world, d);
            }
            changes.extend(detach);
            let c = &mut self.counters;
            let flight = self.flight.get_mut().unwrap();
            let pending = self.support_jobs.len() + flight.landed.len();
            c.max_support_pending = c.max_support_pending.max(pending as u64);
            if let Some((_, start, _)) = self.support_jobs.first().or(flight.landed.first()) {
                c.max_support_wait_ticks = c.max_support_wait_ticks.max(self.tick + 1 - start);
            }
            if self.support_rev >= 2 {
                self.launch_support();
            }
        }
        // fire spreads and burns out at 10 Hz; what burns away may leave
        // parts unsupported
        if !self.fire.is_empty() && self.tick.is_multiple_of(crate::fire::EVERY_TICKS) {
            lap(&mut t);
            let cs = self.fire.advance(&mut self.world, self.tick, self.support_rev >= 10, self.water.total > 0);
            if cs.cells_changed > 0 {
                self.counters.cells_changed += cs.cells_changed as u64;
                let detach = self.spawn_detached(&cs);
                self.water.on_world_change(&self.world, &cs);
                for d in &detach {
                    self.water.on_world_change(&self.world, d);
                }
                changes.push(cs);
                changes.extend(detach);
            }
            support_us += lap(&mut t);
        }
        // water: flow at 30 Hz; edits are re-displayed in the same tick
        // (from rule 18 what a tick with a step changes in the next one)
        lap(&mut t);
        let impacts = if self.support_rev >= 10 { self.water.contacts(&self.world, &self.bodies, self.tick) } else { vec![] };
        self.water.land(&self.world, self.tick);
        self.water.strands = (8..10).contains(&self.support_rev);
        if self.support_rev >= 8 {
            self.water.obstruct_first(&self.bodies);
        }
        let writes = if self.tick.is_multiple_of(2) { self.water.step_with_bodies(&self.world, &self.bodies) } else { self.water.render_writes(&self.world) };
        if !writes.is_empty() {
            changes.push(self.world.write_cells(&writes));
        }
        water_us += lap(&mut t);
        if self.support_rev >= 10 {
            if !impacts.is_empty() || (self.water.total > 0 && (self.tick == 0 || !changes.is_empty())) {
                let cs = self.fire.cool_land(&mut self.world, &changes, &impacts, self.tick == 0);
                if cs.cells_changed > 0 {
                    self.counters.cells_changed += cs.cells_changed as u64;
                    self.invalidate_support(&cs);
                    self.water.on_world_change(&self.world, &cs);
                    changes.push(cs);
                }
            }
            self.fire.cool_bodies(&self.world, &self.water, &mut self.bodies, &impacts, self.tick);
            water_us += lap(&mut t);
        }
        // rigid bodies: collider sync at the accepted revision, then one step
        if !self.bodies.is_empty() || !changes.is_empty() || !self.strikes.is_empty() {
            self.rigid.set_rules(self.support_rev >= 5, self.support_rev >= 6, self.support_rev >= 12);
            self.rigid.track_impacts = self.support_rev >= 7;
            self.rigid.set_joint_rules(self.support_rev);
            self.tend_joints();
            self.rigid.sync(&self.world, &changes, &self.bodies);
            self.rigid.sync_joints(&self.joints, &self.bodies);
            for n in self.pushes.drain(..) {
                match n {
                    Nudge::Push(id, at, dir, speed) => self.rigid.push(id, at, dir, speed),
                    Nudge::Pull(id, at, target, force) if self.support_rev < 10 => self.rigid.pull_legacy(id, at, target, force),
                    Nudge::Pull(id, at, target, force) => self.rigid.pull(id, at, target, force),
                    Nudge::Tow(id, hand, length) => self.rigid.tow(id, hand, length),
                    Nudge::Hold(id, target) => self.rigid.hold(id, target),
                    Nudge::Throw(id, dir, speed) => self.rigid.throw(id, dir, speed),
                    Nudge::Blast(at, reach, speed) => self.rigid.blast(at, reach, speed),
                }
            }
            if !self.bodies.is_empty() {
                self.water_forces = self.rigid.apply_water_with_drag(&self.world, &mut self.water, &self.bodies, self.support_rev >= 4, self.support_rev >= 8);
                for (id, throttle, turn, brake) in oars {
                    if let Ok(i) = self.bodies.binary_search_by_key(&id, |b| b.id) {
                        self.rigid.row(&self.bodies[i], self.water_forces[i].fraction, throttle, turn, brake);
                    }
                }
                self.splash();
                if self.support_rev >= 6 {
                    let falling: Vec<_> =
                        self.bodies.iter().filter_map(|b| b.fall.filter(|f| f.falling()).map(|f| (b.id, f.stump, self.tick - f.since))).collect();
                    self.rigid.step_falling(Some(&self.world), &falling);
                } else {
                    self.rigid.step();
                }
                let hits = if self.support_rev >= 7 { self.rigid.collisions() } else { vec![] };
                self.rigid.read_back(&mut self.bodies);
                // a joint that had to carry too much is gone for the next step
                let torn = self.rigid.torn_joints(&mut self.joints);
                if !torn.is_empty() {
                    self.snapped.extend(self.joints.iter().filter(|j| torn.contains(&j.id)).copied());
                    self.joints.retain(|j| !torn.contains(&j.id));
                }
                for j in &mut self.joints {
                    for k in 0..2 {
                        j.at[k] = j.end_world(k, &self.bodies).unwrap_or(j.at[k]);
                    }
                }
                if self.support_rev >= 6 {
                    self.tend_falls();
                }
                self.counters.bodies_surfaced += self.rigid.surface_buried(&self.world, &mut self.bodies) as u64;
                let lost: u64 = self.bodies.iter().filter(|b| b.pos.y < crate::physics::KILL_Y_CELLS).map(|b| b.solid as u64).sum();
                self.counters.cells_lost += lost;
                self.bodies.retain(|b| b.pos.y >= crate::physics::KILL_Y_CELLS);
                if lost > 0 && self.support_rev >= 10 {
                    self.fire.retain_bodies(&self.bodies);
                }
                if !hits.is_empty() || !self.strikes.is_empty() {
                    let broke = self.break_on_impact(&hits);
                    for cs in &broke {
                        self.water.on_world_change(&self.world, cs);
                    }
                    // the pieces and the dents are there for the next step
                    self.rigid.sync(&self.world, &broke, &self.bodies);
                    changes.extend(broke);
                }
            }
            if !self.strikes.is_empty() {
                // a blow on the land with no body about
                let broke = self.break_on_impact(&[]);
                for cs in &broke {
                    self.water.on_world_change(&self.world, cs);
                }
                self.rigid.sync(&self.world, &broke, &self.bodies);
                changes.extend(broke);
            }
        }
        self.pushes.clear();
        self.strikes.clear();
        if self.support_rev >= 8 {
            self.water.obstruct(&self.bodies);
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

    /// Make a joint between the world points `p` (see [`Command::Join`]).
    fn join(&mut self, kind: crate::joint::JointKind, p: [Vec3; 2], length: f32, axis: Vec3, strength: f32) -> bool {
        use crate::joint::{Drive, End, Joint, JointKind};
        if !(p[0].is_finite() && p[1].is_finite() && length.is_finite() && axis.is_finite() && strength.is_finite()) {
            return false;
        }
        if matches!(kind, JointKind::Slider | JointKind::Spring) && (self.support_rev < 10 || length < 0.0) {
            return false;
        }
        let hold = if matches!(kind, JointKind::Rope | JointKind::Spring) { p } else { [(p[0] + p[1]) * 0.5; 2] };
        let end = |k: usize| match self.bodies.iter().find(|b| b.touches(p[k])) {
            Some(b) => (End::Body { id: b.id, at: b.to_pattern(hold[k]) }, b.rot.inverse()),
            None => (End::World(hold[k]), glam::Quat::IDENTITY),
        };
        let ((a, fa), (b, fb)) = (end(0), end(1));
        match (a, b) {
            (End::World(_), End::World(_)) => return false,
            (End::Body { id: x, .. }, End::Body { id: y, .. }) if x == y => return false,
            _ => {}
        }
        let length = if length > 0.0 { length } else { p[0].distance(p[1]) };
        let axis = axis.try_normalize().unwrap_or(Vec3::Y);
        let drive = if kind == JointKind::Spring { Drive::Elastic { stiffness: 1000.0, damping: 20.0 } } else { Drive::Free };
        self.joints.push(Joint {
            id: self.next_joint,
            kind,
            ends: [a, b],
            frames: [fa, fb],
            length,
            axis,
            drive,
            load: 0.0,
            strength: strength.max(0.0),
            at: hold,
        });
        self.next_joint += 1;
        true
    }

    /// Every joint still has its hold: an end whose body was cut goes with
    /// the part that has its cell, and a joint whose cell is gone lets go
    /// (listed in [`Sim::snapped`]).
    fn tend_joints(&mut self) {
        use crate::joint::End;
        let bodies = &self.bodies;
        let mut lost = vec![];
        for j in &mut self.joints {
            for k in 0..2 {
                let End::Body { id, at } = j.ends[k] else { continue };
                if bodies.binary_search_by_key(&id, |b| b.id).is_ok_and(|i| bodies[i].holds(at)) {
                    continue;
                }
                // the part that has the cell, where the end last was
                match bodies.iter().find(|b| b.holds(at) && b.from_pattern(at).distance_squared(j.at[k]) <= 9.0) {
                    Some(b) => j.ends[k] = End::Body { id: b.id, at },
                    None => lost.push(j.id),
                }
            }
        }
        if !lost.is_empty() {
            self.snapped.extend(self.joints.iter().filter(|j| lost.contains(&j.id)).copied());
            self.joints.retain(|j| !lost.contains(&j.id));
        }
        // two ends on one body tie nothing
        self.joints.retain(|j| !matches!(j.ends, [End::Body { id: a, .. }, End::Body { id: b, .. }] if a == b));
    }

    /// Rule 7: what this tick's hard contacts break (see [`crate::impact`]).
    /// The terrain loses the crushed and cracked cells at once (what that
    /// leaves unsupported falls like after any edit), the bodies are cut and
    /// fall apart. A body that broke through goes on with the speed the
    /// breaking did not take. Felled trees on their way down neither break
    /// nor break anything. Returns the changes to the terrain.
    fn break_on_impact(&mut self, hits: &[crate::physics::Collision]) -> Vec<crate::world::ChangeSet> {
        use crate::impact::{crush_work, energy_shares, local_work, Blow, Damage};
        let r = crate::res();
        let cm = crate::body::cell_m();
        let mut out = vec![];
        let mut cuts: Vec<(u64, Vec3, Damage, u32)> = vec![];
        let rev = self.support_rev;
        let natural = rev >= 9;
        let legacy = rev < 10;
        let resistance = if legacy { crate::material::old_toughness } else { crate::material::toughness };
        let damage = |energy: f32, m: MaterialId, along: Vec3| if natural { Damage::directed(energy, m, along, rev) } else { Damage::legacy(energy, m) };
        for (k, &(at, dir, energy)) in std::mem::take(&mut self.strikes).iter().take(MAX_BLOWS).enumerate() {
            let dir = dir.try_normalize().unwrap_or(Vec3::NEG_Y);
            let seed = crate::rng::hash2(crate::rng::hash2(self.tick as u32, k as i32, 0x57a1), (self.tick >> 32) as i32, 0x1b0e);
            // the body there, else the land
            let body = self.bodies.iter().filter(|b| b.fall.is_none()).find_map(|b| {
                let (lo, hi) = b.world_aabb();
                (at.cmpge(lo - r as f32).all() && at.cmple(hi + r as f32).all()).then(|| b.material_near(at, r)).flatten().map(|m| (b.id, m))
            });
            let (material, broken) = match body {
                Some((id, m)) => {
                    let d = damage(energy, m, dir);
                    if !d.is_none() {
                        cuts.push((id, at + dir * (d.crush * 0.4), d, seed));
                    }
                    (m, 0)
                }
                None => {
                    let Some(m) = self.land_near(at, r) else { continue };
                    let d = damage(energy, m, dir);
                    let cells = if d.is_none() { vec![] } else { self.break_land(at + dir * (d.crush * 0.4), &d, seed, -dir * (2.0 / cm), &mut out) };
                    (m, cells.len() as u32)
                }
            };
            self.blows.push(Blow { at, energy, material, broken });
        }
        for (k, collision) in hits.iter().take(MAX_BLOWS).enumerate() {
            let mut hit = collision.hit;
            let Ok(i) = self.bodies.binary_search_by_key(&hit.body, |b| b.id) else { continue };
            if self.bodies[i].fall.is_some() {
                continue;
            }
            let Some((face, axis, ma)) = collision.on_body(&self.bodies[i]) else { continue };
            let mut opposite = (hit.point, -hit.normal);
            let other = match hit.other {
                Some(o) => match self.bodies.binary_search_by_key(&o, |b| b.id) {
                    Ok(j) if self.bodies[j].fall.is_none() => collision.on_body(&self.bodies[j]).map(|(point, axis, m)| {
                        opposite = (point, axis);
                        m
                    }),
                    _ => None,
                },
                // the nearest solid cell on the terrain's side of the contact
                None => {
                    let near = |p| self.land_near(p - hit.normal * (0.5 * r as f32), r);
                    near(hit.point).or_else(|| {
                        hit.point = collision.land_point()?;
                        near(hit.point)
                    })
                }
            };
            let Some(mb) = other else { continue };
            let (sa, sb) = energy_shares(ma, mb, resistance);
            let seed = crate::rng::hash2(crate::rng::hash2(self.tick as u32, hit.body as i32, k as i32), (self.tick >> 32) as i32, 0x1b0e);
            let contact = |m, share, axis| {
                let e = hit.energy * share;
                damage(if legacy { e } else { local_work(e, m, hit.spread) }, m, axis)
            };
            // The two fronts enter opposite sides of the contact.
            let inward = if rev >= 12 { axis } else { -hit.normal };
            let (da, db) = (contact(ma, sa, inward), contact(mb, sb, opposite.1));
            let mut broken = 0;
            if !da.is_none() {
                cuts.push((hit.body, face + axis * (da.crush * 0.4), da, seed));
            }
            match hit.other {
                Some(o) if !db.is_none() => cuts.push((o, opposite.0 + opposite.1 * (db.crush * 0.4), db, seed ^ 0x9E37)),
                None if !db.is_none() => {
                    let centre = hit.point - hit.normal * (db.crush * 0.4);
                    let mut cells = self.land_breaks(centre, &db, seed ^ 0x9E37);
                    let reach = (db.crush + 0.5) * (db.crush + 0.5);
                    let crushed: Vec<_> = cells.iter().copied().filter(|c| (c.0.as_vec3() + 0.5 - centre).length_squared() <= reach).collect();
                    let mut work = crush_work(&crushed, resistance);
                    if rev >= 15 && work < hit.energy * sb {
                        let loaded = collision.loaded_cells(&self.bodies[i], &self.world);
                        work += db.spall(&self.world, &loaded, collision.hit.point, hit.energy * sb - work, &mut cells);
                    }
                    if !cells.is_empty() {
                        self.apply_land_break(&cells, hit.normal * (0.3 * hit.speed / cm), &mut out);
                        broken = cells.len() as u32;
                        if rev >= 15 {
                            // Retain 90% of the remaining contact speed, or 81% of its energy.
                            self.rigid.follow_through(&mut self.bodies[i], face, -axis, (hit.energy - work).max(0.) * 0.81);
                        } else {
                            let left = (1.0 - work / hit.energy).max(0.0).sqrt() * hit.speed * 0.9;
                            if left > 0.5 {
                                self.rigid.kick(hit.body, -hit.normal * left);
                                self.bodies[i].linvel -= hit.normal * left;
                            }
                        }
                    }
                }
                _ => {}
            }
            self.blows.push(Blow { at: hit.point, energy: hit.energy, material: mb, broken });
        }
        if !cuts.is_empty() {
            let before = self.counters.body_cells_dug;
            self.cut_bodies(
                |b| {
                    let (id, mut gone) = (b.id, vec![]);
                    for (_, centre, d, seed) in cuts.iter().filter(|c| c.0 == id) {
                        gone.extend(b.shatter_under(*centre, d, *seed, rev));
                    }
                    gone
                },
                Parting::Loose,
            );
            let cut = (self.counters.body_cells_dug - before) as u32;
            if let Some(b) = self.blows.last_mut() {
                b.broken += cut;
            }
        }
        out
    }

    /// The material of the solid cell of the land nearest to `at` (global
    /// cells), looking `reach` cells each way.
    fn land_near(&self, at: Vec3, reach: i32) -> Option<MaterialId> {
        let c = at.floor().as_ivec3();
        let mut best = None;
        for z in -reach..=reach {
            for y in -reach..=reach {
                for x in -reach..=reach {
                    let d = IVec3::new(x, y, z);
                    let m = self.world.material(c + d);
                    if crate::material::blocks_ray(m) && best.is_none_or(|(n, _)| d.length_squared() < n) {
                        best = Some((d.length_squared(), m));
                    }
                }
            }
        }
        best.map(|b: (i32, MaterialId)| b.1)
    }

    /// Take what a blow of damage `d` round `centre` breaks out of the
    /// land, chips flying off at `away` (cells/s); what that leaves
    /// unsupported comes loose. The changes go to `out`; returns the cells.
    fn break_land(
        &mut self,
        centre: Vec3,
        d: &crate::impact::Damage,
        seed: u32,
        away: Vec3,
        out: &mut Vec<crate::world::ChangeSet>,
    ) -> Vec<(IVec3, MaterialId)> {
        let cells = self.land_breaks(centre, d, seed);
        self.apply_land_break(&cells, away, out);
        cells
    }

    fn land_breaks(&self, centre: Vec3, d: &crate::impact::Damage, seed: u32) -> Vec<(IVec3, MaterialId)> {
        crate::impact::broken_under(|c| self.world.material(c), centre, d, seed, IVec3::MIN / 2, IVec3::MAX / 2, self.support_rev)
    }

    fn apply_land_break(&mut self, cells: &[(IVec3, MaterialId)], away: Vec3, out: &mut Vec<crate::world::ChangeSet>) {
        if !cells.is_empty() {
            let clear: Vec<(IVec3, MaterialId)> = cells.iter().map(|c| (c.0, crate::world::AIR)).collect();
            let cs = self.world.write_cells(&clear);
            self.counters.cells_changed += cs.cells_changed as u64;
            self.fracture(cells, |p| (p, away));
            let detach = self.spawn_detached(&cs);
            out.push(cs);
            out.extend(detach);
        }
    }

    /// Bodies coming down through the water surface throw water up: the part
    /// of the volume they sweep through the surface this tick, more the
    /// faster they are (none under 0.8 m/s, up to 30 % from 3.8 m/s).
    fn splash(&mut self) {
        let cm = crate::body::cell_m();
        for (i, b) in self.bodies.iter().enumerate() {
            let Some(f) = self.water_forces.get(i) else { continue };
            let speed = -b.linvel.y;
            if f.fraction <= 0.0 || f.fraction >= 0.98 || speed <= 0.8 {
                continue;
            }
            let (lo, hi) = b.world_aabb();
            let ext = (hi - lo) * cm;
            let volume = b.solid as f32 * cm * cm * cm;
            let swept = (ext.x * ext.z * speed * DT as f32).min(volume * (1.0 - f.fraction));
            let k = ((speed - 0.8) / 10.0).clamp(0.0, 0.3);
            let units = (swept * k * crate::water::UNITS_PER_M3) as i64;
            if units >= 8 {
                self.water.splash(self.tick, lo, hi, units, speed, b.id);
            }
        }
    }

    /// Support check after an edit: searches that depend on the
    /// changed solid cells start over, a new search starts from the edit and
    /// runs with what is left of this tick's slice. Detached parts leave the
    /// world in one transaction (one revision) per search and become rigid
    /// bodies in the same tick, so no cell is ever owned twice.
    /// Keep an operation for undo and count what it took and gave.
    fn record(&mut self, op_id: u64, cs: &crate::world::ChangeSet) {
        self.history.insert(op_id, UndoRuns::new(&cs.runs));
        for r in &cs.runs {
            let n = i64::from(r.len);
            if crate::material::blocks_ray(r.old) {
                Self::count(&mut self.taken, r.old, n);
            }
            if crate::material::blocks_ray(r.new) {
                Self::count(&mut self.taken, r.new, -n);
            }
        }
    }

    fn count(taken: &mut Vec<(MaterialId, i64)>, m: MaterialId, n: i64) {
        match taken.binary_search_by_key(&m, |t| t.0) {
            Ok(i) => taken[i].1 += n,
            Err(i) => taken.insert(i, (m, n)),
        }
    }

    fn spawn_detached(&mut self, cs: &crate::world::ChangeSet) -> Vec<crate::world::ChangeSet> {
        if !self.physics {
            return vec![];
        }
        self.invalidate_support(cs);
        let blow = self.felled.take();
        let removed = crate::support::merge_runs(
            cs.runs.iter().filter(|r| crate::material::blocks_ray(r.old) && !crate::material::blocks_ray(r.new)).map(|r| (r.start, r.len)),
        );
        let placed: Vec<IVec3> =
            if self.support_on_place { cs.runs.iter().filter(|r| crate::material::blocks_ray(r.new)).flat_map(|r| r.cells()).collect() } else { vec![] };
        if removed.is_empty() && placed.is_empty() {
            return vec![];
        }
        let mut job = crate::support::SupportJob::new(&removed, placed, support_budget());
        if self.support_rev >= 6 {
            job.felled = blow.map(|(axis, dir)| crate::support::fell::Felled::new(&self.world, &removed, axis, dir));
        }
        self.support_jobs.push((job, self.tick, None));
        if self.support_rev >= 2 {
            // searched at the search turn, on the other thread
            return vec![];
        }
        let units = self.support_left;
        self.run_support(self.support_jobs.len() - 1, units)
    }

    /// Restart the pending searches that read a solid cell that changed (a
    /// cell that became or stopped being solid, or a solid that changed
    /// material: the walk records materials for the bodies).
    fn invalidate_support(&mut self, cs: &crate::world::ChangeSet) {
        let flight = self.flight.get_mut().unwrap();
        let away = flight.running.is_some() || !flight.landed.is_empty();
        if self.support_jobs.is_empty() && !away {
            return;
        }
        // runs of solid cells that changed, as (first, last)
        let solid: Vec<(IVec3, IVec3)> = cs
            .runs
            .iter()
            .filter(|r| r.old != r.new && (crate::material::blocks_ray(r.old) || crate::material::blocks_ray(r.new)))
            .map(|r| (r.start, r.end() - IVec3::X))
            .collect();
        if solid.is_empty() {
            return;
        }
        restart_reading(&mut self.support_jobs, &solid);
        if away {
            flight.changes.push(solid);
        }
    }

    /// Take back the searches handed to the other thread (rule 2), older
    /// than any started since.
    fn land_support(&mut self) {
        let flight = self.flight.get_mut().unwrap();
        let mut base = None;
        if flight.running.is_some() || !flight.landed.is_empty() {
            flight.settle();
            let mut jobs = std::mem::take(&mut flight.landed);
            jobs.append(&mut self.support_jobs);
            self.support_jobs = jobs;
            base = flight.base.take();
        }
        if self.support_rev >= 3 {
            self.start_builds(base);
        }
    }

    /// Rule 3: build the parts of the searches that are done on another
    /// thread, each with the clearing of its cells worked out on `base` (a
    /// snapshot of the world; what changed since is written as usual).
    fn start_builds(&mut self, base: Option<World>) {
        let rule = self.support_rev;
        let mut base = base.map(std::sync::Arc::new);
        let at = self.tick + PUBLISH_DELAY;
        for (job, _, ready) in &mut self.support_jobs {
            if ready.is_some() || !job.done() {
                continue;
            }
            let blow = job.felled.as_ref().map(|f| f.dir);
            let parts = job.take_parts();
            if parts.iter().map(|p| p.len() as u64).sum::<u64>() <= PUBLISH_AT_ONCE_CELLS {
                // small: built here, out of the world at this tick's turn
                *ready = Some(Ready { at: self.tick, parts: Parts::Built(Prepared { blow, ..Self::prepare_parts(parts, rule) }) });
                continue;
            }
            let world = base.get_or_insert_with(|| std::sync::Arc::new(self.world.snapshot())).clone();
            let encode = self.encode_bodies;
            let build = std::thread::spawn(move || {
                let mut p = Self::prepare_parts(parts, rule);
                p.write = Some(Box::new(world.prepare_runs(&p.clear)));
                p.clear = Vec::new();
                p.blow = blow;
                if encode {
                    p.gpu = p.bodies.iter().map(|b| crate::raycast::GpuGrid::encode_body_bricks(&b.0)).collect();
                }
                p
            });
            *ready = Some(Ready { at, parts: Parts::Building(build) });
        }
    }

    /// The search turn under rule 2: the parts found by the units handed
    /// over at the last tick leave the world, oldest search first.
    fn support_turn(&mut self) -> Vec<crate::world::ChangeSet> {
        let mut out = vec![];
        let mut i = 0;
        while i < self.support_jobs.len() {
            if self.support_jobs[i].2.as_ref().is_none_or(|r| r.at > self.tick) {
                i += 1;
                continue;
            }
            let (job, _, ready) = self.support_jobs.remove(i);
            self.counters.support_budget_hits += job.budget_hits;
            // Releasing a whole crown's visited set can itself take a frame.
            if job.units > 1_000_000 {
                std::thread::spawn(move || drop(job));
            }
            if let Some(cs) = self.publish(ready.expect("ready").take()) {
                out.push(cs);
            }
        }
        out
    }

    /// Hand the searches with this tick's units to another thread, with a
    /// snapshot of the world as it is now. A search that finishes builds
    /// its bodies there too.
    fn launch_support(&mut self) {
        // none left to search (only parts being built): no hand-over
        if self.support_jobs.iter().all(|j| j.2.is_some()) {
            return;
        }
        let mut jobs = std::mem::take(&mut self.support_jobs);
        let world = self.world.snapshot();
        let units = self.support_slice;
        let rule = self.support_rev;
        let build_here = rule < 3;
        let flight = self.flight.get_mut().unwrap();
        flight.running = Some(std::thread::spawn(move || {
            let mut left = units;
            for (job, _, ready) in &mut jobs {
                if ready.is_some() {
                    continue;
                }
                if left == 0 {
                    break;
                }
                // the last step may go a little past its share
                left = left.saturating_sub(job.run(&world, 0, left));
                if build_here && job.done() {
                    *ready = Some(Ready::built(Self::prepare_parts(job.take_parts(), rule)));
                }
            }
            (jobs, world)
        }));
    }

    /// Run the searches from index `from` on, oldest first, with `units` work
    /// units in all. A finished search's parts are made ready (bodies built
    /// off the world) and, when small, published at once; a big one is
    /// published at the next tick's search turn, so building a whole tree
    /// and taking it out of the world do not land in the same tick.
    fn run_support(&mut self, from: usize, units: u64) -> Vec<crate::world::ChangeSet> {
        let mut out = vec![];
        let mut left = units;
        let rule = self.support_rev;
        let mut i = from;
        while i < self.support_jobs.len() {
            if self.support_jobs[i].2.is_none() {
                if left == 0 {
                    i += 1;
                    continue;
                }
                let used = self.support_jobs[i].0.run(&self.world, 0, left);
                left = left.saturating_sub(used);
                self.support_left = self.support_left.saturating_sub(used);
                if !self.support_jobs[i].0.done() {
                    i += 1;
                    continue;
                }
                let parts = self.support_jobs[i].0.take_parts();
                let cells: u64 = parts.iter().map(|p| p.len() as u64).sum();
                if cells > PUBLISH_AT_ONCE_CELLS {
                    // built on another thread while the rest of this tick
                    // and the frame go on; published at the next search turn
                    self.support_jobs[i].2 = Some(Ready { at: 0, parts: Parts::Building(std::thread::spawn(move || Self::prepare_parts(parts, rule))) });
                    i += 1;
                    continue;
                }
                self.support_jobs[i].2 = Some(Ready::built(Self::prepare_parts(parts, rule)));
            }
            let (job, _, ready) = self.support_jobs.remove(i);
            self.counters.support_budget_hits += job.budget_hits;
            // Releasing a whole crown's visited set can itself take a frame.
            if job.units > 1_000_000 {
                std::thread::spawn(move || drop(job));
            }
            if let Some(cs) = self.publish(ready.expect("ready").take()) {
                out.push(cs);
            }
        }
        out
    }

    /// Build the bodies off the world. A checkpoint repeats this step
    /// with the original search rule before publishing a pending job.
    fn prepare_parts(parts: Vec<Vec<(IVec3, MaterialId)>>, rule: u8) -> Prepared {
        let mut ready = Prepared::default();
        for part in parts {
            ready.cells += part.len() as u64;
            if crumbles(rule, part.len(), part.iter().map(|c| c.1)) {
                ready.clear.extend(part.iter().map(|&(c, _)| (c, 1, crate::world::AIR)));
                ready.crumbs.push(part);
                continue;
            }
            // the walk recorded each cell's material (a change to it restarts
            // the search); the id is given when it is published
            let mut body = crate::body::VoxelBody::from_world_cells_on(0, &part, if rule >= 9 { crate::res() } else { 1 });
            if let Some(s) = body.stance() {
                (body.angvel, body.linvel) = body.tip(&s, s.lean);
                if rule >= 6 && s.trunk {
                    // which way it goes is settled when it leaves the world
                    body.fall = Some(crate::fall::Fall { dir: s.lean, foot: s.foot, stump: body.to_world(s.foot).y, since: 0, down: 0, shed: 0 });
                }
            }
            // cleared in y, z, x order, read off the body's grid
            let at = body.pos.as_ivec3();
            let keys = crate::physics::contact_cells(&body, crate::res(), rule >= 5, rule >= 12, |c, n| ready.clear.push((at + c, n, crate::world::AIR)));
            let shape = crate::physics::body_shape(&keys);
            ready.bodies.push((body, keys, shape));
        }
        ready
    }

    /// Take the parts out of the world: crumbs crumble, bodies start moving.
    fn publish(&mut self, ready: Prepared) -> Option<crate::world::ChangeSet> {
        if ready.cells == 0 {
            return None;
        }
        for part in &ready.crumbs {
            if part.len() > 8 * tiny_part_cells() {
                // a whole clump of leaves comes down from all over
                self.counters.crumbled_parts += 1;
                self.counters.crumbled_cells += part.len() as u64;
                for batch in part.chunks(part.len().div_ceil(24)) {
                    let (p, m) = batch[batch.len() / 2];
                    self.record_chips(p.as_vec3() + Vec3::splat(0.5), Vec3::ZERO, m, batch.len() as u32);
                }
                continue;
            }
            let at = part.iter().fold(Vec3::ZERO, |a, c| a + c.0.as_vec3()) / part.len() as f32 + Vec3::splat(0.5);
            self.crumble(at, Vec3::ZERO, part.iter().map(|c| c.1));
        }
        let mut gpu = ready.gpu.into_iter();
        let first = self.next_body;
        for (mut body, keys, shape) in ready.bodies {
            self.counters.detached_clusters += 1;
            self.counters.detached_cells += body.solid as u64;
            body.id = self.next_body;
            self.next_body += 1;
            if body.fall.is_some() {
                // a felled trunk is the wood of the blow that brought it down
                for (_, m) in body.solid_cells().filter(|c| !crate::material::is_foliage(c.1)) {
                    Self::count(&mut self.taken, m, 1);
                }
            }
            if self.support_rev >= 10 {
                self.fire.detach(&body);
            }
            self.rigid.set_ready_keys(body.id, keys, shape);
            if let Some(g) = gpu.next() {
                self.ready_bricks.insert(body.id, g);
            }
            self.bodies.push(body);
        }
        let cs = match ready.write {
            Some(w) => self.world.apply_prepared(*w),
            None => self.world.write_runs(&ready.clear),
        };
        self.invalidate_support(&cs);
        self.start_falls(first, ready.blow);
        Some(cs)
    }

    /// The trees among the bodies from id `first` on begin to fall: away
    /// from the blow that felled them, or the way they lean.
    fn start_falls(&mut self, first: u64, blow: Option<IVec3>) {
        let from = self.bodies.partition_point(|b| b.id < first);
        for b in &mut self.bodies[from..] {
            let Some(mut f) = b.fall else { continue };
            let wish = blow.map(|d| d.as_vec3().with_y(0.0)).filter(|d| d.length_squared() > 1.0).unwrap_or(f.dir);
            f.dir = crate::fall::Fall::choose(&self.world, b.to_world(f.foot), 2.0 * (b.mass.com - f.foot).y, wish);
            f.since = self.tick;
            b.fall = Some(f);
            (b.angvel, b.linvel) = b.tip(&crate::body::Stance { foot: f.foot, lean: f.dir, trunk: true }, f.dir);
        }
    }

    /// Falling trees get the push they need, fallen ones lose their leaves,
    /// and small twigs that lie about rot away (rule 6).
    fn tend_falls(&mut self) {
        let mut shed = vec![];
        for b in &mut self.bodies {
            let Some(mut f) = b.fall else { continue };
            if f.falling() {
                if crate::fall::landed(b, &f, self.tick) {
                    f.down = self.tick;
                } else {
                    let dw = crate::fall::urge(b, &f);
                    if dw != Vec3::ZERO {
                        self.rigid.urge(b.id, dw, b.to_world(f.foot));
                    }
                }
            }
            let to = crate::fall::shed_at(&f, self.tick);
            if to > f.shed {
                let motion = b.motion();
                for (p, m, n) in b.shed(f.shed, to) {
                    let at = b.to_world(p);
                    shed.push((at, motion.at(at) * (0.4 / crate::body::cell_m()), m, n));
                }
                f.shed = to;
            }
            b.fall = (f.shed < 1000).then_some(f);
        }
        // a tick's leaves in at most a dozen flurries
        for group in shed.chunks(shed.len().div_ceil(12).max(1)) {
            let (at, vel, m, _) = group[0];
            self.record_chips(at, vel, m, group.iter().map(|g| g.3).sum());
        }
        let mut rotten = vec![];
        let rigid = &mut self.rigid;
        self.bodies.retain_mut(|b| {
            let gone = b.fall.is_none() && crate::fall::rot(b);
            if !gone {
                rigid.settle(b, crate::fall::rests(b));
            }
            if gone {
                let m = b.solid_cells().next().map_or(crate::world::AIR, |c| c.1);
                rotten.push((b.com_world(), m, b.solid as u32));
            }
            !gone
        });
        for (at, m, n) in rotten {
            self.counters.crumbled_parts += 1;
            self.counters.crumbled_cells += n as u64;
            self.record_chips(at, Vec3::ZERO, m, n);
        }
    }

    /// The bricks of new bodies encoded for the GPU on the build thread, for
    /// [`crate::raycast::GpuGrid::set_bodies_prepared`].
    pub fn take_ready_bricks(&mut self) -> crate::fasthash::FastMap<u64, crate::raycast::BodyBricks> {
        std::mem::take(&mut self.ready_bricks)
    }

    /// Searches still running (or done, their parts waiting to be published),
    /// oldest first, each with whether its parts are ready (for checkpoints).
    /// Waits for the searches on another thread.
    pub fn support_jobs(&self) -> Vec<SupportRecord> {
        let mut flight = self.flight.lock().unwrap();
        flight.settle();
        let record = |(j, _, r): &JobEntry| SupportRecord {
            removal: j.removal.clone(),
            placed: j.placed.clone(),
            felled: j.felled.clone(),
            units: j.units,
            ready: r.is_some(),
            publish_at: r.as_ref().map_or(0, |r| r.at),
        };
        flight.landed.iter().chain(&self.support_jobs).map(record).collect()
    }

    /// Put back a search from a checkpoint: re-run its recorded units on the
    /// loaded world, which rebuilds exactly the state it was saved in, and
    /// make its parts ready again if they were (to leave the world at the
    /// search turn of tick `publish_at` or the first after it).
    pub fn restore_support_job(&mut self, r: SupportRecord) {
        let SupportRecord { removal, placed, felled, units, ready, publish_at } = r;
        let mut job = crate::support::SupportJob::from_seeds(removal, placed, support_budget());
        let blow = felled.as_ref().map(|f| f.dir);
        job.felled = felled;
        // Older checkpoints counted individual leaves. A ready job must
        // rebuild its entire result regardless of how its work was counted.
        job.run(&self.world, 0, if ready { u64::MAX } else { units });
        let ready = (ready && job.done()).then(|| {
            let built = Self::prepare_parts(job.take_parts(), self.support_rev);
            Ready { at: publish_at, parts: Parts::Built(Prepared { blow, ..built }) }
        });
        self.support_jobs.push((job, self.tick, ready));
    }

    /// A dig also removes body cells inside the brush; bodies that fall apart
    /// are split, each part inheriting the parent's motion at its own COM.
    fn carve_bodies(&mut self, shape: &EditShape) {
        self.cut_bodies(|b| b.carve(shape), Parting::Loose);
    }

    fn cut_bodies(&mut self, cut: impl Fn(&mut crate::body::VoxelBody) -> Vec<(IVec3, MaterialId)>, parting: Parting) {
        let mut out = Vec::with_capacity(self.bodies.len());
        for mut b in std::mem::take(&mut self.bodies) {
            let motion = b.motion();
            let fall = b.fall;
            let removed = cut(&mut b);
            if removed.is_empty() {
                out.push(b);
                continue;
            }
            self.counters.body_cells_dug += removed.len() as u64;
            self.counters.cells_changed += removed.len() as u64;
            self.fracture(&removed, |local| {
                let at = b.to_world(local);
                (at, motion.at(at) / crate::body::cell_m())
            });
            // from rule 9 the parts keep to the collider blocks of the whole
            let grid = if self.support_rev >= 9 { crate::res() } else { 1 };
            let parent = b.id;
            let first = out.len();
            let mut parts = b.into_parts_on(&removed, motion, &mut self.next_body, grid);
            // Equal and opposite impulses open the cut without propelling
            // the pair. The heavier half of a loaded deck moves less.
            let halves = match &mut parts[..] {
                [a, b] if parting == Parting::Pushed => Some((a, b)),
                // The two halves come first, then any splinters.
                [a, b, ..] if parting == Parting::Broken => Some((a, b)),
                _ => None,
            };
            if let Some((a, b)) = halves {
                let away = (b.com_world() - a.com_world()).normalize_or_zero();
                let dv = away * if parting == Parting::Broken { 1.9 } else { 0.85 };
                let ratio = a.mass.mass_kg / (a.mass.mass_kg + b.mass.mass_kg).max(f32::EPSILON);
                a.linvel -= dv * (1.0 - ratio);
                b.linvel += dv * ratio;
                if parting == Parting::Broken {
                    // The back is broken: both ends kick up around the break.
                    let fold = away.cross(Vec3::Y) * 0.9;
                    a.angvel -= fold * (1.0 - ratio);
                    b.angvel += fold * ratio;
                }
            }
            if parts.len() > 1 {
                self.counters.body_splits += 1;
            }
            for p in &mut parts {
                // what was felled goes on losing its leaves in pieces
                p.fall = fall.map(|f| crate::fall::Fall { down: if f.falling() { self.tick } else { f.down }, ..f });
                p.still = 0;
            }
            for p in parts {
                if !crumbles(self.support_rev, p.solid, p.solid_cells().map(|c| c.1)) {
                    out.push(p);
                    continue;
                }
                let cells: Vec<(IVec3, MaterialId)> = p.solid_cells().collect();
                let at = cells.iter().fold(Vec3::ZERO, |a, c| a + p.to_world(c.0.as_vec3() + Vec3::splat(0.5))) / cells.len().max(1) as f32;
                let vel = p.linvel / crate::body::cell_m();
                self.crumble(at, vel, cells.iter().map(|c| c.1));
            }
            if self.support_rev >= 10 {
                self.fire.repartition(parent, &out[first..]);
            }
        }
        out.sort_by_key(|b| b.id);
        self.bodies = out;
    }

    // Sample actual cut faces in storage order, including the ends of
    // long objects. Cosmetic events never count as detached bodies.
    fn fracture(&mut self, cells: &[(IVec3, MaterialId)], pose: impl Fn(Vec3) -> (Vec3, Vec3)) {
        let stride = cells.len().div_ceil(12).max(1);
        for batch in cells.chunks(stride) {
            let (p, material) = batch[batch.len() / 2];
            let (at, vel) = pose(p.as_vec3() + Vec3::splat(0.5));
            self.record_chips(at, vel + Vec3::Y * (1.15 / crate::body::cell_m()), material, batch.len() as u32);
        }
    }

    /// Note a tiny part that crumbled away at `at` (global cells).
    fn crumble(&mut self, at: Vec3, vel: Vec3, materials: impl Iterator<Item = MaterialId>) {
        let mut counts: Vec<(MaterialId, u32)> = vec![];
        for m in materials {
            match counts.iter_mut().find(|c| c.0 == m) {
                Some(c) => c.1 += 1,
                None => counts.push((m, 1)),
            }
        }
        let cells: u32 = counts.iter().map(|c| c.1).sum();
        let material = counts.iter().max_by_key(|c| c.1).map_or(crate::world::AIR, |c| c.0);
        self.counters.crumbled_parts += 1;
        self.counters.crumbled_cells += cells as u64;
        self.record_chips(at, vel, material, cells);
    }

    fn record_chips(&mut self, at: Vec3, vel: Vec3, material: MaterialId, cells: u32) {
        self.crumb_serial += 1;
        if self.crumbs.len() == MAX_CRUMBS {
            self.crumbs.remove(0);
        }
        self.crumbs.push(Crumb { serial: self.crumb_serial, at, vel, material, cells });
    }

    /// Move the walking player one frame: the grid and the moving bodies
    /// both block it, and a body it stands on carries it along (its velocity
    /// at the player's feet, rotation included). The player does not push
    /// bodies.
    /// Crouch, or stand up when neither the grid nor a body is in the way.
    pub fn player_crouch(&self, pl: &mut crate::player::Player, want: bool) {
        self.player_crouch_in(&self.world, pl, want);
    }

    /// Crouch using the terrain currently loaded around the walker.
    pub fn player_crouch_in(&self, world: &World, pl: &mut crate::player::Player, want: bool) {
        pl.crouch(world, &|a, b| self.rigid.body_in_box(a, b).is_some(), want);
    }

    pub fn player_step(&self, pl: &mut crate::player::Player, wish: Vec3, jump: bool, dt: f32) {
        self.player_step_in(&self.world, pl, wish, jump, dt);
    }

    /// Move against the walker's local terrain and the simulation's bodies.
    pub fn player_step_in(&self, world: &World, pl: &mut crate::player::Player, wish: Vec3, jump: bool, dt: f32) {
        let extra = |a: Vec3, b: Vec3| self.rigid.body_in_box(a, b).is_some();
        let (fa, fb) = pl.feet_box();
        if let Some(b) = self.rigid.body_in_box(fa, fb).and_then(|id| self.bodies.iter().find(|b| b.id == id)) {
            let cm = crate::body::cell_m();
            let r = (pl.pos - b.com_world()) * cm;
            let v = (b.linvel + b.angvel.cross(r)) / cm; // cells/s
            let np = pl.pos + v * dt;
            if !pl.collides_at(world, np) {
                pl.pos = np;
            }
        }
        // the current carries a player who is in it to the waist or deeper
        let tall = crate::player::HEIGHT * crate::res() as f32;
        let flow = [0.25, 0.5, 0.75].iter().map(|&k| self.water.current(pl.pos + Vec3::Y * (k * tall))).sum::<Vec3>() / 3.0;
        if flow.length_squared() > 1e-4 {
            let v = flow.with_y(0.0) * (CURRENT_CARRY / crate::body::cell_m());
            for step in [Vec3::X * v.x * dt, Vec3::Z * v.z * dt] {
                let np = pl.pos + step;
                let (a, b) = pl.bounds(np);
                if !pl.collides_at(world, np) && !extra(a, b) {
                    pl.pos = np;
                }
            }
        }
        pl.step_with(world, &extra, wish, jump, dt);
    }

    /// The push the walking player gives this tick, if it walks into a body
    /// (`wish`: horizontal walking velocity, cells/s): the body in a thin slab
    /// in front of it, above the height it steps onto (STEP_UP_BODY), other
    /// than the one it stands on.
    pub fn push_contact(&self, pl: &crate::player::Player, wish: Vec3) -> Option<Command> {
        let dir = Vec3::new(wish.x, 0.0, wish.z).normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        let r = crate::res() as f32;
        let (lo, hi) = pl.body_box();
        let reach = dir * 0.4 * r; // 4 cm ahead
        let probe = (lo + reach + Vec3::Y * (crate::player::STEP_UP_BODY as f32 * r + 0.1), hi + reach);
        let id = self.rigid.body_in_box(probe.0, probe.1)?;
        let (fa, fb) = pl.feet_box();
        if self.rigid.body_in_box(fa, fb) == Some(id) {
            return None;
        }
        // lean on it in the middle of where the two overlap in height
        let (blo, bhi) = self.bodies.iter().find(|b| b.id == id)?.world_aabb();
        let y = (lo.y.max(blo.y) + hi.y.min(bhi.y)) * 0.5;
        let half = (hi.x - lo.x) * 0.5;
        let at = Vec3::new(pl.pos.x, y, pl.pos.z) + dir * half;
        let speed = wish.length() * crate::voxel_size_m();
        Some(Command::Push { body: id, at, dir, speed })
    }

    /// Add a body (tests, scripted scenes); returns its new id.
    pub fn spawn_body(&mut self, mut b: crate::body::VoxelBody) -> u64 {
        b.id = self.next_body;
        self.next_body += 1;
        let id = b.id;
        self.bodies.push(b);
        id
    }

    /// Material counts of all moving bodies (for the material balance).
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
        h ^= self.fire.state_hash().rotate_left(29);
        for j in &self.joints {
            h = h.rotate_left(11) ^ j.digest_with_load(self.support_rev >= 10);
        }
        h
    }
}

// ---------------------------------------------------------------------------
// Replay file format (plain text, one command per line):
//   tick seq edit op_id material shape args...
//   shape: cell x y z | sphere x y z r | box x0 y0 z0 x1 y1 z1
//   tick seq undo op_id target
//   tick seq push body x y z dx dy dz speed
//   tick seq explode op_id x y z radius
//   tick seq ignite x y z
//   tick seq join kind ax ay az bx by bz length axis_x axis_y axis_z strength
//   tick seq drive joint free | motor speed limit | elastic stiffness damping
//   tick seq unjoin joint
//   tick seq focus x y z
//   tick seq rules rev
//   tick seq stamp op_id x y z sx sy sz runs (count material)...
// ---------------------------------------------------------------------------

/// A prefab as the replay writes it: size, run count, runs.
fn write_prefab(s: &mut String, p: &crate::prefab::Prefab) {
    let runs = p.runs();
    let _ = write!(s, "{} {} {} {}", p.size.x, p.size.y, p.size.z, runs.len());
    for (n, m) in runs {
        let _ = write!(s, " {n} {m}");
    }
}

pub fn write_replay(cmds: &[TimedCommand]) -> String {
    let mut s = String::from("# voxel-engine replay v1\n");
    // Multiple placements of one immutable template share the payload.
    // Reuse its bytes, leaving the replay text identical and self-contained.
    let mut encoded = std::collections::HashMap::new();
    for c in cmds {
        let (op_id, shape, material) = match &c.cmd {
            Command::Edit { op_id, shape, material } => (op_id, shape, material),
            Command::Undo { op_id, target } => {
                let _ = writeln!(s, "{} {} undo {} {}", c.tick, c.seq, op_id, target);
                continue;
            }
            Command::Push { body, at, dir, speed } => {
                let _ = writeln!(s, "{} {} push {} {} {} {} {} {} {} {}", c.tick, c.seq, body, at.x, at.y, at.z, dir.x, dir.y, dir.z, speed);
                continue;
            }
            Command::Strike { at, dir, energy } => {
                let _ = writeln!(s, "{} {} strike {} {} {} {} {} {} {}", c.tick, c.seq, at.x, at.y, at.z, dir.x, dir.y, dir.z, energy);
                continue;
            }
            Command::Pull { body, at, target, force } => {
                let _ = writeln!(s, "{} {} pull {} {} {} {} {} {} {} {}", c.tick, c.seq, body, at.x, at.y, at.z, target.x, target.y, target.z, force);
                continue;
            }
            Command::Hold { body, target } => {
                let _ = writeln!(s, "{} {} hold {} {} {} {}", c.tick, c.seq, body, target.x, target.y, target.z);
                continue;
            }
            Command::Throw { body, dir, speed } => {
                let _ = writeln!(s, "{} {} throw {} {} {} {} {}", c.tick, c.seq, body, dir.x, dir.y, dir.z, speed);
                continue;
            }
            Command::Object { op_id, at, lift } => {
                let _ = writeln!(s, "{} {} object {} {} {} {} {}", c.tick, c.seq, op_id, at.x, at.y, at.z, *lift as u8);
                continue;
            }
            Command::Explode { op_id, center, radius } => {
                let _ = writeln!(s, "{} {} explode {} {} {} {} {}", c.tick, c.seq, op_id, center.x, center.y, center.z, radius);
                continue;
            }
            Command::Ignite { at } => {
                let _ = writeln!(s, "{} {} ignite {} {} {}", c.tick, c.seq, at.x, at.y, at.z);
                continue;
            }
            Command::Join { kind, a, b, length, axis, strength } => {
                let _ = writeln!(
                    s,
                    "{} {} join {kind} {} {} {} {} {} {} {length} {} {} {} {strength}",
                    c.tick, c.seq, a.x, a.y, a.z, b.x, b.y, b.z, axis.x, axis.y, axis.z
                );
                continue;
            }
            Command::Drive { joint, drive } => {
                use crate::joint::Drive;
                let _ = write!(s, "{} {} drive {joint} ", c.tick, c.seq);
                match drive {
                    Drive::Free => s.push_str("free\n"),
                    Drive::Motor { speed, limit } => {
                        let _ = writeln!(s, "motor {speed} {limit}");
                    }
                    Drive::Elastic { stiffness, damping } => {
                        let _ = writeln!(s, "elastic {stiffness} {damping}");
                    }
                }
                continue;
            }
            Command::Unjoin { joint } => {
                let _ = writeln!(s, "{} {} unjoin {joint}", c.tick, c.seq);
                continue;
            }
            Command::Stroke { op_id, at, radius, mode } => {
                let _ = writeln!(s, "{} {} stroke {op_id} {} {} {} {radius} {}", c.tick, c.seq, at.x, at.y, at.z, mode.name());
                continue;
            }
            Command::Row { body, throttle, turn, brake } => {
                let _ = writeln!(s, "{} {} row {body} {throttle} {turn} {}", c.tick, c.seq, *brake as u8);
                continue;
            }
            Command::Tow { body, hand, length_m } => {
                let _ = writeln!(s, "{} {} tow {body} {} {} {} {length_m}", c.tick, c.seq, hand.x, hand.y, hand.z);
                continue;
            }
            Command::Crosscut { body, local } => {
                let _ = writeln!(s, "{} {} crosscut {body} {} {} {}", c.tick, c.seq, local.x, local.y, local.z);
                continue;
            }
            Command::Hew { body, local, dir, bite } => {
                let _ = writeln!(s, "{} {} hew {body} {} {} {} {} {} {} {bite}", c.tick, c.seq, local.x, local.y, local.z, dir.x, dir.y, dir.z);
                continue;
            }
            Command::Transfer { from, to, litres } => {
                let _ = writeln!(s, "{} {} transfer {} {} {} {} {} {} {}", c.tick, c.seq, from.x, from.y, from.z, to.x, to.y, to.z, litres);
                continue;
            }
            Command::Pump { at, drain, litres } => {
                let verb = if *drain { "drain" } else { "pour" };
                let _ = write!(s, "{} {} {verb} {} {} {}", c.tick, c.seq, at.x, at.y, at.z);
                if *litres < PUMP_LITRES {
                    let _ = write!(s, " {litres}");
                }
                let _ = writeln!(s);
                continue;
            }
            Command::Focus { at } => {
                let _ = writeln!(s, "{} {} focus {} {} {}", c.tick, c.seq, at.x, at.y, at.z);
                continue;
            }
            Command::Rules { rev } => {
                let _ = writeln!(s, "{} {} rules {rev}", c.tick, c.seq);
                continue;
            }
            Command::SprayWater { from, dir } => {
                let _ = writeln!(s, "{} {} spray {} {} {} {} {} {}", c.tick, c.seq, from.x, from.y, from.z, dir.x, dir.y, dir.z);
                continue;
            }
            Command::Grow { op_id, at, from, into } => {
                let _ = write!(s, "{} {} grow {} {} {} {} ", c.tick, c.seq, op_id, at.x, at.y, at.z);
                write_prefab(&mut s, from);
                match into {
                    Growth::Shape { at, prefab } => {
                        let _ = write!(s, " shape {} {} {} ", at.x, at.y, at.z);
                        write_prefab(&mut s, prefab);
                    }
                    Growth::Tree { kind, seed, base, rows } => {
                        let _ = write!(s, " tree {} {seed} {} {} {} {} {}", *kind as u8, base.x, base.y, base.z, rows[0], rows[1]);
                    }
                }
                s.push('\n');
                continue;
            }
            Command::Stamp { op_id, at, prefab } | Command::Launch { op_id, at, prefab } => {
                let verb = if matches!(c.cmd, Command::Launch { .. }) { "launch" } else { "stamp" };
                let _ = write!(s, "{} {} {verb} {} {} {} {} ", c.tick, c.seq, op_id, at.x, at.y, at.z);
                let id = std::sync::Arc::as_ptr(prefab);
                if let Some(&(lo, hi)) = encoded.get(&id) {
                    s.extend_from_within(lo..hi);
                } else {
                    let start = s.len();
                    let z = prefab.size;
                    let runs = prefab.runs();
                    let _ = write!(s, "{} {} {} {}", z.x, z.y, z.z, runs.len());
                    for (n, m) in runs {
                        let _ = write!(s, " {n} {m}");
                    }
                    s.push('\n');
                    encoded.insert(id, (start, s.len()));
                }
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

/// Save header written by the demo: `# seed <seed> gen-v<version>
/// place-support=<0|1> res=<cells per 10 cm> search=<rule>/<units>` (the
/// search rule of a new simulation, see [`SUPPORT_REV`]).
pub fn save_header(seed: u32, support_on_place: bool) -> String {
    format!(
        "# seed {seed} gen-v{} place-support={} res={} search={SUPPORT_REV}/{SUPPORT_SLICE}\n",
        crate::gen::GENERATOR_VERSION,
        support_on_place as u8,
        crate::res()
    )
}

impl Sim {
    /// Take the run options a replay's header records (see [`save_header`]):
    /// a replay then plays as it did when it was recorded.
    pub fn configure_from_replay(&mut self, text: &str) {
        self.support_on_place = save_support_on_place(text);
        (self.support_rev, self.support_slice) = save_search_rule(text);
        // Older replays count a majority-wet 10 cm cell as one litre.
        // Choose the importer before the first step. Changing rules in
        // a live world or resuming a checkpoint keeps its measured volume.
        let (coupled, level_tops) = (self.support_rev >= 10, self.support_rev >= 17);
        if self.tick == 0 && (self.water.coupled, self.water.level_tops) != (coupled, level_tops) {
            self.water = crate::water::Water::from_world_with_rule(&self.world, self.support_rev);
        }
    }
}

/// The search rule and units per tick stored in the header; a replay
/// recorded before they were stored searched by rule 1, 12 000 units a tick.
pub fn save_search_rule(text: &str) -> (u8, u64) {
    text.lines()
        .find(|l| l.starts_with("# seed "))
        .and_then(|l| l.split_whitespace().find_map(|t| t.strip_prefix("search=")))
        .and_then(|v| v.split_once('/'))
        .and_then(|(r, n)| Some((r.parse().ok()?, n.parse().ok()?)))
        .filter(|&(r, n)| (1..=SUPPORT_REV).contains(&r) && n > 0)
        .unwrap_or((1, 12_000))
}

/// The run option stored in the header (absent = off).
pub fn save_support_on_place(text: &str) -> bool {
    text.lines().find(|l| l.starts_with("# seed ")).is_some_and(|l| l.contains("place-support=1"))
}

/// Check a save against the running generator. A save from another
/// generator version would replay onto a different world, so it is refused
/// with an explanation and the file is left untouched.
pub fn check_save_header(text: &str) -> Result<u32, String> {
    let line = text.lines().find(|l| l.starts_with("# seed ")).ok_or("no save header (seed / generator version)")?;
    let t: Vec<&str> = line.split_whitespace().collect();
    let seed: u32 = t.get(2).and_then(|v| v.parse().ok()).ok_or("cannot read the seed in the header")?;
    let ver: u32 = t.get(3).and_then(|v| v.strip_prefix("gen-v")).and_then(|v| v.parse().ok()).ok_or("cannot read the generator version in the header")?;
    if !matches!(ver, 7..=crate::gen::GENERATOR_VERSION) {
        return Err(format!("unsupported save: generator v{ver}, this build is v{}; the file was not changed", crate::gen::GENERATOR_VERSION));
    }
    // edits are stored in cells, so a save only replays at its own voxel size (absent = 10 cm)
    let res: i32 = t.iter().find_map(|v| v.strip_prefix("res=")).and_then(|v| v.parse().ok()).unwrap_or(1);
    if res != crate::res() {
        return Err(format!(
            "the save was made with {:.1} cm voxels, now {:.1} cm; open it with `--res {res}` (the file was not changed)",
            10.0 / res as f32,
            10.0 / crate::res() as f32
        ));
    }
    Ok(seed)
}

pub fn parse_replay(text: &str) -> Result<Vec<TimedCommand>, String> {
    let mut out = vec![];
    let mut templates = std::collections::HashMap::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        let err = |m: &str| format!("line {}: {m}: {line}", ln + 1);
        if matches!((t.get(2).copied(), t.len()), (Some("stroke"), 9) | (Some("row"), 7) | (Some("tow"), 8)) {
            let id = t[3].parse().map_err(|_| err("bad id"))?;
            let cmd = match t[2] {
                "stroke" => {
                    let n = |i: usize| t[i].parse::<i32>().map_err(|_| err("bad stroke"));
                    Command::Stroke {
                        op_id: id,
                        at: IVec3::new(n(4)?, n(5)?, n(6)?),
                        radius: n(7)?,
                        mode: crate::field::Stroke::parse(t[8]).ok_or_else(|| err("bad tool"))?,
                    }
                }
                "row" => Command::Row {
                    body: id,
                    throttle: t[4].parse().map_err(|_| err("bad throttle"))?,
                    turn: t[5].parse().map_err(|_| err("bad steering"))?,
                    brake: match t[6] {
                        "1" => true,
                        "0" => false,
                        _ => return Err(err("bad brake")),
                    },
                },
                _ => {
                    let n = |i: usize| t[i].parse::<f32>().ok().filter(|v| v.is_finite()).ok_or_else(|| err("bad tow line"));
                    Command::Tow { body: id, hand: Vec3::new(n(4)?, n(5)?, n(6)?), length_m: n(7)? }
                }
            };
            out.push(TimedCommand { tick: t[0].parse().map_err(|_| err("bad tick"))?, seq: t[1].parse().map_err(|_| err("bad sequence"))?, cmd });
            continue;
        }
        if t.len() == 7 && t[2] == "crosscut" {
            let n = |i: usize| t[i].parse::<i32>().map_err(|_| err("bad local cell"));
            out.push(TimedCommand {
                tick: t[0].parse().map_err(|_| err("bad tick"))?,
                seq: t[1].parse().map_err(|_| err("bad sequence"))?,
                cmd: Command::Crosscut { body: t[3].parse().map_err(|_| err("bad body"))?, local: IVec3::new(n(4)?, n(5)?, n(6)?) },
            });
            continue;
        }
        if (t.len() == 11 || t.len() == 14) && t[2] == "hew" {
            let n = |i: usize| t[i].parse::<i32>().map_err(|_| err("bad axe blow"));
            out.push(TimedCommand {
                tick: t[0].parse().map_err(|_| err("bad tick"))?,
                seq: t[1].parse().map_err(|_| err("bad sequence"))?,
                cmd: Command::Hew {
                    body: t[3].parse().map_err(|_| err("bad body"))?,
                    local: IVec3::new(n(4)?, n(5)?, n(6)?),
                    dir: IVec3::new(n(7)?, n(8)?, n(9)?),
                    bite: n(10)?,
                },
            });
            continue;
        }
        if t.len() == 4 && t[2] == "rules" {
            out.push(TimedCommand {
                tick: t[0].parse().map_err(|_| err("bad tick"))?,
                seq: t[1].parse().map_err(|_| err("bad sequence"))?,
                cmd: Command::Rules { rev: t[3].parse().map_err(|_| err("bad rule"))? },
            });
            continue;
        }
        if t.len() == 5 && t[2] == "undo" {
            let n = |i: usize| t[i].parse::<u64>().map_err(|_| err("bad int"));
            out.push(TimedCommand { tick: n(0)?, seq: n(1)? as u32, cmd: Command::Undo { op_id: n(3)?, target: n(4)? } });
            continue;
        }
        if t.len() == 8 && t[2] == "object" {
            let n = |i: usize| t[i].parse::<i64>().map_err(|_| err("bad int"));
            let at = IVec3::new(n(4)? as i32, n(5)? as i32, n(6)? as i32);
            out.push(TimedCommand { tick: n(0)? as u64, seq: n(1)? as u32, cmd: Command::Object { op_id: n(3)? as u64, at, lift: n(7)? != 0 } });
            continue;
        }
        if t.len() == 9 && t[2] == "spray" {
            let f = |i: usize| t[i].parse::<f32>().map_err(|_| err("bad number"));
            let v = |i: usize| -> Result<Vec3, String> { Ok(Vec3::new(f(i)?, f(i + 1)?, f(i + 2)?)) };
            out.push(TimedCommand {
                tick: t[0].parse().map_err(|_| err("bad tick"))?,
                seq: t[1].parse().map_err(|_| err("bad sequence"))?,
                cmd: Command::SprayWater { from: v(3)?, dir: v(6)? },
            });
            continue;
        }
        if t.len() == 10 && t[2] == "transfer" {
            let p = |i: usize| t[i].parse::<i32>().map_err(|_| err("bad port coordinate"));
            out.push(TimedCommand {
                tick: t[0].parse().map_err(|_| err("bad tick"))?,
                seq: t[1].parse().map_err(|_| err("bad sequence"))?,
                cmd: Command::Transfer {
                    from: IVec3::new(p(3)?, p(4)?, p(5)?),
                    to: IVec3::new(p(6)?, p(7)?, p(8)?),
                    litres: t[9].parse().map_err(|_| err("bad transfer volume"))?,
                },
            });
            continue;
        }
        if matches!(t.len(), 6 | 7) && matches!(t[2], "pour" | "drain") {
            let n = |i: usize| t[i].parse::<i32>().map_err(|_| err("bad pump coordinate"));
            out.push(TimedCommand {
                tick: t[0].parse().map_err(|_| err("bad tick"))?,
                seq: t[1].parse().map_err(|_| err("bad sequence"))?,
                cmd: Command::Pump {
                    at: IVec3::new(n(3)?, n(4)?, n(5)?),
                    drain: t[2] == "drain",
                    litres: match t.get(6) {
                        Some(l) => l.parse().map_err(|_| err("bad pump volume"))?,
                        None => PUMP_LITRES,
                    },
                },
            });
            continue;
        }
        if t.len() == 6 && t[2] == "focus" {
            let n = |i: usize| t[i].parse::<i64>().map_err(|_| err("bad int"));
            out.push(TimedCommand { tick: n(0)? as u64, seq: n(1)? as u32, cmd: Command::Focus { at: IVec3::new(n(3)? as i32, n(4)? as i32, n(5)? as i32) } });
            continue;
        }
        if t.get(2) == Some(&"drive") {
            use crate::joint::Drive;
            let f = |i: usize| t[i].parse::<f32>().map_err(|_| err("bad drive value"));
            let drive = match (t.get(4), t.len()) {
                (Some(&"free"), 5) => Drive::Free,
                (Some(&"motor"), 7) => Drive::Motor { speed: f(5)?, limit: f(6)? },
                (Some(&"elastic"), 7) => Drive::Elastic { stiffness: f(5)?, damping: f(6)? },
                _ => return Err(err("bad drive")),
            };
            let joint = t[3].parse().map_err(|_| err("bad joint id"))?;
            out.push(TimedCommand {
                tick: t[0].parse().map_err(|_| err("bad tick"))?,
                seq: t[1].parse().map_err(|_| err("bad sequence"))?,
                cmd: Command::Drive { joint, drive },
            });
            continue;
        }
        if (t.len() == 15 && t[2] == "join") || (t.len() == 4 && t[2] == "unjoin") {
            let n = |i: usize| t[i].parse::<u64>().map_err(|_| err("bad int"));
            let f = |i: usize| t[i].parse::<f32>().map_err(|_| err("bad number"));
            let v = |i: usize| -> Result<Vec3, String> { Ok(Vec3::new(f(i)?, f(i + 1)?, f(i + 2)?)) };
            let cmd = if t[2] == "join" {
                Command::Join { kind: n(3)? as u8, a: v(4)?, b: v(7)?, length: f(10)?, axis: v(11)?, strength: f(14)? }
            } else {
                Command::Unjoin { joint: n(3)? }
            };
            out.push(TimedCommand { tick: n(0)?, seq: n(1)? as u32, cmd });
            continue;
        }
        if t.len() == 6 && t[2] == "ignite" {
            let n = |i: usize| t[i].parse::<i64>().map_err(|_| err("bad int"));
            out.push(TimedCommand { tick: n(0)? as u64, seq: n(1)? as u32, cmd: Command::Ignite { at: IVec3::new(n(3)? as i32, n(4)? as i32, n(5)? as i32) } });
            continue;
        }
        if t.len() >= 11 && t[2] == "grow" {
            // (a cell, so the field reader and the words between share it)
            let i = std::cell::Cell::new(3);
            let mut next = || -> Result<i64, String> {
                let v = t.get(i.get()).ok_or(err("missing field"))?.parse::<i64>().map_err(|_| err("bad int"));
                i.set(i.get() + 1);
                v
            };
            let op_id = next()? as u64;
            let vec3 =
                |next: &mut dyn FnMut() -> Result<i64, String>| -> Result<IVec3, String> { Ok(IVec3::new(next()? as i32, next()? as i32, next()? as i32)) };
            let prefab = |next: &mut dyn FnMut() -> Result<i64, String>| -> Result<std::sync::Arc<crate::prefab::Prefab>, String> {
                let size = IVec3::new(next()? as i32, next()? as i32, next()? as i32);
                let count = next()? as usize;
                if count > t.len() {
                    return Err(err("grow: wrong number of runs"));
                }
                let runs: Vec<(u32, MaterialId)> = (0..count).map(|_| Ok((next()? as u32, next()? as MaterialId))).collect::<Result<_, String>>()?;
                Ok(std::sync::Arc::new(crate::prefab::Prefab::from_runs(size, &runs).map_err(|e| err(&e))?))
            };
            let at = vec3(&mut next)?;
            let from = prefab(&mut next)?;
            let into = match t.get(i.get()).copied() {
                Some("shape") => {
                    i.set(i.get() + 1);
                    let at = vec3(&mut next)?;
                    let prefab = prefab(&mut next)?;
                    Growth::Shape { at, prefab }
                }
                Some("tree") => {
                    i.set(i.get() + 1);
                    let kind = *crate::flora::Grown::ALL.get(next()? as usize).ok_or(err("grow: unknown tree"))?;
                    let seed = next()? as u32;
                    let base = vec3(&mut next)?;
                    let rows = [next()? as i32, next()? as i32];
                    Growth::Tree { kind, seed, base, rows }
                }
                _ => return Err(err("grow: what into")),
            };
            if i.get() != t.len() {
                return Err(err("grow: trailing fields"));
            }
            let tick = t[0].parse().map_err(|_| err("bad tick"))?;
            let seq = t[1].parse().map_err(|_| err("bad sequence"))?;
            out.push(TimedCommand { tick, seq, cmd: Command::Grow { op_id, at, from, into } });
            continue;
        }
        if t.len() >= 11 && matches!(t[2], "stamp" | "launch") {
            let n = |i: usize| t.get(i).ok_or(err("missing field"))?.parse::<i64>().map_err(|_| err("bad int"));
            let at = IVec3::new(n(4)? as i32, n(5)? as i32, n(6)? as i32);
            let size = IVec3::new(n(7)? as i32, n(8)? as i32, n(9)? as i32);
            let count = n(10)? as usize;
            if count > t.len() || t.len() != 11 + 2 * count {
                return Err(err("stamp: wrong number of runs"));
            }
            let runs: Vec<(u32, MaterialId)> = (0..count).map(|k| Ok((n(11 + 2 * k)? as u32, n(12 + 2 * k)? as MaterialId))).collect::<Result<_, String>>()?;
            // Recover sharing on load. Only retain keys whose run lists
            // cost less than the dense payload of the template.
            let key = (size, runs);
            let prefab: std::sync::Arc<crate::prefab::Prefab> = if let Some(p) = templates.get(&key) {
                std::sync::Arc::clone(p)
            } else {
                let p = std::sync::Arc::new(crate::prefab::Prefab::from_runs(size, &key.1).map_err(|e| err(&e))?);
                if count < p.cells.len() / 4 {
                    templates.insert(key, p.clone());
                }
                p
            };
            out.push(TimedCommand {
                tick: n(0)? as u64,
                seq: n(1)? as u32,
                cmd: if t[2] == "launch" { Command::Launch { op_id: n(3)? as u64, at, prefab } } else { Command::Stamp { op_id: n(3)? as u64, at, prefab } },
            });
            continue;
        }
        if t.len() == 8 && t[2] == "explode" {
            let n = |i: usize| t[i].parse::<i64>().map_err(|_| err("bad int"));
            let center = IVec3::new(n(4)? as i32, n(5)? as i32, n(6)? as i32);
            let radius = t[7].parse::<f32>().map_err(|_| err("bad radius"))?;
            out.push(TimedCommand { tick: n(0)? as u64, seq: n(1)? as u32, cmd: Command::Explode { op_id: n(3)? as u64, center, radius } });
            continue;
        }
        if t.len() == 10 && t[2] == "strike" {
            let n = |i: usize| t[i].parse::<u64>().map_err(|_| err("bad int"));
            let f = |i: usize| t[i].parse::<f32>().map_err(|_| err("bad number"));
            let v = |i: usize| -> Result<Vec3, String> { Ok(Vec3::new(f(i)?, f(i + 1)?, f(i + 2)?)) };
            out.push(TimedCommand { tick: n(0)?, seq: n(1)? as u32, cmd: Command::Strike { at: v(3)?, dir: v(6)?, energy: f(9)? } });
            continue;
        }
        if t.len() == 11 && t[2] == "pull" {
            let n = |i: usize| t[i].parse::<u64>().map_err(|_| err("bad int"));
            let f = |i: usize| t[i].parse::<f32>().map_err(|_| err("bad number"));
            let v = |i: usize| -> Result<Vec3, String> { Ok(Vec3::new(f(i)?, f(i + 1)?, f(i + 2)?)) };
            out.push(TimedCommand { tick: n(0)?, seq: n(1)? as u32, cmd: Command::Pull { body: n(3)?, at: v(4)?, target: v(7)?, force: f(10)? } });
            continue;
        }
        if t.len() == 11 && t[2] == "push" {
            let n = |i: usize| t[i].parse::<u64>().map_err(|_| err("bad int"));
            let f = |i: usize| t[i].parse::<f32>().map_err(|_| err("bad number"));
            let v = |i: usize| -> Result<Vec3, String> { Ok(Vec3::new(f(i)?, f(i + 1)?, f(i + 2)?)) };
            out.push(TimedCommand { tick: n(0)?, seq: n(1)? as u32, cmd: Command::Push { body: n(3)?, at: v(4)?, dir: v(7)?, speed: f(10)? } });
            continue;
        }
        if (t.len() == 7 && t[2] == "hold") || (t.len() == 8 && t[2] == "throw") {
            let n = |i: usize| t[i].parse::<u64>().map_err(|_| err("bad int"));
            let f = |i: usize| t[i].parse::<f32>().map_err(|_| err("bad number"));
            let v = |i: usize| -> Result<Vec3, String> { Ok(Vec3::new(f(i)?, f(i + 1)?, f(i + 2)?)) };
            let cmd = if t[2] == "hold" { Command::Hold { body: n(3)?, target: v(4)? } } else { Command::Throw { body: n(3)?, dir: v(4)?, speed: f(7)? } };
            out.push(TimedCommand { tick: n(0)?, seq: n(1)? as u32, cmd });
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

    /// Same record, three runs, identical integer digest.
    #[test]
    fn taken_counts_what_edits_and_undo_move() {
        use crate::material::ids;
        let mut sim = Sim::new(World::with_chunks(IVec3::ONE));
        let wall = EditShape::Box { min: IVec3::ZERO, max: IVec3::new(4, 2, 3) };
        sim.submit(Command::Edit { op_id: 1, shape: wall, material: ids::BRICK });
        sim.step();
        assert_eq!(sim.taken, [(ids::BRICK, -24)], "built: given");
        sim.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: IVec3::ZERO, max: IVec3::new(4, 1, 3) }, material: ids::STONE });
        sim.step();
        assert_eq!(sim.taken, [(ids::STONE, -12), (ids::BRICK, 12)], "rebuilt in stone");
        sim.submit(Command::Undo { op_id: 3, target: 2 });
        sim.step();
        assert_eq!(sim.taken, [(ids::STONE, 12), (ids::BRICK, -12)], "and back");
        sim.step();
        assert!(sim.taken.is_empty(), "a quiet step takes nothing");
    }

    #[test]
    fn same_record_same_digest() {
        let p = small();
        let cmds = sample_commands(7, 150, p.chunks * 32, 110);
        let d: Vec<u64> = (0..3).map(|_| run_headless(generate_world(&p), &cmds, 600).digest()).collect();
        assert_eq!(d[0], d[1]);
        assert_eq!(d[1], d[2]);
    }

    /// 30 Hz vs 144 Hz presentation → same applied order and tick count.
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

    #[test]
    fn leaf_litter_spares_the_solver_but_twigs_and_crowns_fall() {
        use crate::material::ids::{LEAVES, LOG};
        let part = |n: usize| (0..n).map(|x| (IVec3::X * x as i32, LEAVES)).collect::<Vec<_>>();
        let n = 8 * tiny_part_cells();
        let mut twig = part(n);
        twig[0].1 = LOG;
        assert_eq!(Sim::prepare_parts(vec![part(n)], 3).bodies.len(), 1);
        let ready = Sim::prepare_parts(vec![part(n), twig, part(n + 1)], SUPPORT_REV);
        assert_eq!(ready.crumbs, [part(n), part(n + 1)]);
        assert_eq!(ready.bodies.len(), 1);
        // before rule 6 a larger clump fell in one piece
        assert_eq!(Sim::prepare_parts(vec![part(n + 1)], 5).bodies.len(), 1);
        assert_eq!(ready.clear.iter().map(|c| c.1 as usize).sum::<usize>(), 3 * n + 1);
    }

    /// A 250 ms stall runs at most 4 catch-up steps and records the rest.
    #[test]
    fn stall_is_clamped() {
        let mut c = FixedClock::default();
        let (n, _) = c.advance(0.250);
        assert_eq!(n, MAX_CATCHUP_STEPS);
        assert!(c.dropped_time > 0.15 && c.dropped_time < 0.2, "dropped {}", c.dropped_time);
        assert_eq!(c.frames_with_drop, 1);
    }

    /// A tall trunk cut straight through tips over as if notched: it lies
    /// on the ground within three seconds.
    #[test]
    fn a_cut_trunk_falls_over_soon() {
        let mut w = World::with_chunks(IVec3::new(6, 6, 6));
        w.fill_box(IVec3::ZERO, IVec3::new(192, 8, 192), crate::material::ids::STONE);
        w.fill_box(IVec3::new(92, 8, 92), IVec3::new(100, 150, 100), crate::material::ids::LOG);
        let mut sim = Sim::new(w);
        sim.submit(Command::Edit {
            op_id: 1,
            shape: EditShape::Box { min: IVec3::new(90, 12, 90), max: IVec3::new(102, 14, 102) },
            material: crate::world::AIR,
        });
        for _ in 0..180 {
            sim.step();
        }
        let b = sim.bodies.iter().max_by_key(|b| b.solid).expect("the trunk came loose");
        let tilt = (b.rot * Vec3::Y).y.clamp(-1.0, 1.0).acos().to_degrees();
        assert!(tilt > 60.0, "tilted only {tilt:.0} degrees after 3 s");
    }

    #[test]
    fn replay_roundtrip() {
        let p = small();
        let cmds = sample_commands(11, 20, p.chunks * 32, 100);
        let text = write_replay(&cmds);
        assert_eq!(parse_replay(&text).unwrap(), cmds);
        assert!(parse_replay("0 0 edit 1 2 blob 1 2 3").is_err());
        let push = vec![
            TimedCommand { tick: 7, seq: 3, cmd: Command::Push { body: 4, at: Vec3::new(10.25, 3.1, -2.0), dir: Vec3::new(0.6, 0.0, 0.8), speed: 1.3 } },
            TimedCommand { tick: 8, seq: 4, cmd: Command::Pull { body: 4, at: Vec3::new(1.5, 2.0, -3.25), target: Vec3::new(4.0, 6.5, 0.0), force: 900.0 } },
            TimedCommand { tick: 8, seq: 5, cmd: Command::Strike { at: Vec3::new(1.5, 2.0, -3.25), dir: Vec3::new(0.0, -1.0, 0.0), energy: 4500.5 } },
        ];
        assert_eq!(parse_replay(&write_replay(&push)).unwrap(), push);
        let hold = vec![
            TimedCommand { tick: 6, seq: 0, cmd: Command::Pump { at: IVec3::NEG_X, drain: false, litres: PUMP_LITRES } },
            TimedCommand { tick: 7, seq: 0, cmd: Command::Pump { at: IVec3::NEG_X, drain: true, litres: 40 } },
            TimedCommand { tick: 8, seq: 0, cmd: Command::Hold { body: 4, target: Vec3::new(1.5, -2.25, 30.0) } },
            TimedCommand { tick: 9, seq: 1, cmd: Command::Throw { body: 4, dir: Vec3::new(0.0, 0.6, 0.8), speed: 9.5 } },
            TimedCommand { tick: 9, seq: 2, cmd: Command::Object { op_id: 12, at: IVec3::new(-3, 40, 7), lift: true } },
            TimedCommand { tick: 10, seq: 0, cmd: Command::Object { op_id: 13, at: IVec3::new(5, 41, 9), lift: false } },
            TimedCommand { tick: 11, seq: 0, cmd: Command::Explode { op_id: 14, center: IVec3::new(-5, 20, 3), radius: 12.5 } },
            TimedCommand { tick: 11, seq: 1, cmd: Command::Ignite { at: IVec3::new(-5, 20, 3) } },
            TimedCommand { tick: 11, seq: 2, cmd: Command::SprayWater { from: Vec3::new(2.5, -0.125, 4.0), dir: Vec3::new(0.0, 1.0, -0.5) } },
            TimedCommand {
                tick: 12,
                seq: 0,
                cmd: Command::Stamp {
                    op_id: 15,
                    at: IVec3::new(4, -2, 9),
                    prefab: crate::prefab::Prefab::from_runs(IVec3::new(2, 3, 1), &[(2, 0), (3, 7), (1, 1)]).unwrap().into(),
                },
            },
        ];
        assert_eq!(parse_replay(&write_replay(&hold)).unwrap(), hold);
    }

    #[test]
    fn launched_boards_float_replay_and_reject_overlap() {
        use crate::material::ids::*;
        let make = || {
            let mut w = World::with_chunks(IVec3::splat(2));
            w.fill_box(IVec3::ZERO, IVec3::new(64, 16, 64), WATER);
            w.fill_box(IVec3::ZERO, IVec3::new(64, 2, 64), STONE);
            w
        };
        let mut sim = Sim::new(make());
        let mut board = crate::prefab::Prefab::new(IVec3::new(12, 2, 6));
        board.cells.fill(PLANKS);
        let prefab = std::sync::Arc::new(board);
        for (op_id, y) in [(1, 0), (2, 19), (3, 19), (2, 19)] {
            sim.submit(Command::Launch { op_id, at: IVec3::new(22, y, 22), prefab: prefab.clone() });
        }
        for _ in 0..120 {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 1);
        assert_eq!(sim.counters.commands_rejected, 2);
        assert_eq!(sim.counters.commands_duplicate, 1);
        assert!(sim.water_forces[0].submerged > 0.0);
        let id = sim.bodies[0].id;
        sim.submit(Command::Crosscut { body: id, local: IVec3::new(5, 0, 2) });
        for _ in 0..30 {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 2);
        assert_eq!(sim.bodies.iter().map(|b| b.solid).sum::<usize>(), 11 * 2 * 6);
        assert_eq!(sim.counters.body_splits, 1);
        assert!(sim.water.balanced());
        let again = run_headless(make(), &parse_replay(&write_replay(&sim.log)).unwrap(), sim.tick);
        assert_eq!(again.digest(), sim.digest());
    }

    /// Soft material is blown out further than stone, water and air are
    /// left alone, and hardness 1 is never blown out.
    #[test]
    fn a_blast_takes_soft_material_further_than_stone() {
        use crate::material::ids::*;
        let mut w = World::with_chunks(IVec3::new(2, 2, 2));
        // stone below y 32, dirt above, a pocket of water in the dirt
        w.fill_box(IVec3::ZERO, IVec3::new(64, 32, 64), STONE);
        w.fill_box(IVec3::new(0, 32, 0), IVec3::new(64, 64, 64), DIRT);
        w.fill_box(IVec3::new(30, 40, 30), IVec3::new(34, 44, 34), WATER);
        let c = IVec3::new(32, 32, 32);
        let blown = blast_cells(&w, 1, c, 20.0);
        let reach = |m: MaterialId| blown.iter().filter(|b| b.1 == m).map(|b| (b.0 - c).as_vec3().length()).fold(0.0f32, f32::max);
        assert!(reach(DIRT) > 18.0, "dirt to {}", reach(DIRT));
        assert!(reach(STONE) < 12.0 && reach(STONE) > 6.0, "stone to {}", reach(STONE));
        assert!(blown.iter().all(|b| b.1 != WATER));
        // the same op gives the same crater, another op a different edge
        assert_eq!(blown, blast_cells(&w, 1, c, 20.0));
        assert_ne!(blown, blast_cells(&w, 2, c, 20.0));
        assert!(blast_cells(&w, 1, c, 0.0).is_empty() && blast_cells(&w, 1, c, f32::NAN).is_empty());
        assert_eq!(blast_reach(1.0), 0.0);
    }

    /// A blast at the foot of a post brings down the deck on it, throws a
    /// loose crate away from it, is undone like an edit and replays to the
    /// same digest.
    #[test]
    fn a_blast_brings_down_a_deck_throws_pieces_and_replays() {
        use crate::material::ids::*;
        let make = || {
            let mut w = World::with_chunks(IVec3::new(4, 4, 4));
            w.fill_box(IVec3::ZERO, IVec3::new(128, 8, 128), STONE);
            w.fill_box(IVec3::new(60, 8, 60), IVec3::new(64, 40, 64), LOG);
            w.fill_box(IVec3::new(50, 40, 50), IVec3::new(74, 42, 74), PLANKS);
            w
        };
        let mut sim = Sim::new(make());
        let crate_cells: Vec<(IVec3, MaterialId)> = (0..27).map(|i| (IVec3::new(70 + i % 3, 8 + i / 3 % 3, 61 + i / 9), PLANKS)).collect();
        let before = sim.world.content_hash();
        sim.submit(Command::Explode { op_id: 1, center: IVec3::new(62, 10, 62), radius: 6.0 });
        sim.step();
        // the post is cut, so the deck and the post above the cut come loose
        assert_eq!(sim.world.material(IVec3::new(61, 10, 61)), AIR);
        assert_eq!(sim.world.material(IVec3::new(62, 2, 62)), STONE, "stone under a small blast stays");
        for _ in 0..30 {
            sim.step();
        }
        assert!(sim.bodies.iter().any(|b| b.solid > 600), "the deck fell: {:?}", sim.bodies.iter().map(|b| b.solid).collect::<Vec<_>>());
        assert!(sim.counters.crumbled_parts == 0, "blast chips are not counted as crumbled parts");

        // replay from the log
        let again = run_headless(make(), &parse_replay(&write_replay(&sim.log)).unwrap(), sim.tick);
        assert_eq!(again.digest(), sim.digest());

        // undo puts the blown cells back
        let mut sim = Sim::new(make());
        sim.submit(Command::Explode { op_id: 1, center: IVec3::new(30, 7, 30), radius: 5.0 });
        sim.step();
        assert_ne!(sim.world.content_hash(), before);
        sim.submit(Command::Undo { op_id: 2, target: 1 });
        sim.step();
        assert_eq!(sim.world.content_hash(), before);

        // a loose crate next to a blast flies away from it
        let mut sim = Sim::new(make());
        let id = sim.spawn_body(crate::body::VoxelBody::from_world_cells(0, &crate_cells));
        for _ in 0..30 {
            sim.step();
        }
        let x0 = sim.bodies.iter().find(|b| b.id == id).unwrap().pos.x;
        sim.submit(Command::Explode { op_id: 1, center: IVec3::new(66, 9, 62), radius: 3.0 });
        for _ in 0..20 {
            sim.step();
        }
        let b = sim.bodies.iter().find(|b| b.id == id).expect("the crate is still whole");
        assert!(b.pos.x > x0 + 2.0, "crate moved from {x0} to {}", b.pos.x);
    }

    /// A copied post and deck stamped elsewhere, turned: the copy is in the
    /// world, air in the prefab keeps what was there, undo removes it and the
    /// log replays to the same digest.
    #[test]
    fn a_stamped_prefab_is_placed_undone_and_replayed() {
        use crate::material::ids::*;
        use crate::prefab::Prefab;
        let make = || {
            let mut w = World::with_chunks(IVec3::new(4, 4, 4));
            w.fill_box(IVec3::ZERO, IVec3::new(128, 8, 128), STONE);
            w.fill_box(IVec3::new(20, 8, 20), IVec3::new(22, 20, 22), LOG);
            w.fill_box(IVec3::new(16, 20, 20), IVec3::new(26, 21, 22), PLANKS);
            w
        };
        let mut sim = Sim::new(make());
        let (p, off) = Prefab::extract(&sim.world, IVec3::new(10, 8, 10), IVec3::new(30, 30, 30)).unwrap().trimmed();
        assert_eq!(off, IVec3::new(6, 0, 10));
        let p = std::sync::Arc::new(p.rotated_y(1));
        let before = sim.world.content_hash();
        let at = IVec3::new(80, 8, 80);
        sim.submit(Command::Stamp { op_id: 1, at, prefab: p.clone() });
        sim.step();
        let placed = p.cells_at(at);
        assert!(placed.iter().all(|&(c, m)| sim.world.material(c) == m));
        assert_eq!(sim.world.material(at + IVec3::new(0, 0, 0)), AIR, "air in the prefab stays air");
        assert!(sim.bodies.is_empty(), "the copy stands on its post");
        sim.submit(Command::Stamp { op_id: 1, at, prefab: p.clone() }); // duplicate id
        sim.step();
        assert_eq!(sim.counters.commands_duplicate, 1);
        let again = run_headless(make(), &parse_replay(&write_replay(&sim.log)).unwrap(), sim.tick);
        assert_eq!(again.digest(), sim.digest());
        sim.submit(Command::Undo { op_id: 2, target: 1 });
        sim.step();
        assert_eq!(sim.world.content_hash(), before);
    }

    /// A sapling grows into the next shape: its own cells clear, the new
    /// shape fills only air (a wall built since stays whole, a cell dug out
    /// of the sapling stays dug), nothing counts as taken, and the log
    /// replays to the same digest.
    #[test]
    fn a_plant_grows_round_what_was_built_and_replays() {
        use crate::material::ids::*;
        use crate::prefab::Prefab;
        let make = || {
            let mut w = World::with_chunks(IVec3::new(4, 4, 4));
            w.fill_box(IVec3::ZERO, IVec3::new(128, 8, 128), DIRT);
            w
        };
        let mut sim = Sim::new(make());
        let mut sprout = Prefab::new(IVec3::new(3, 6, 3));
        sprout.fill_box(IVec3::new(1, 0, 1), IVec3::new(2, 4, 2), LOG);
        sprout.fill_box(IVec3::new(0, 4, 0), IVec3::new(3, 6, 3), LEAVES);
        let at = IVec3::new(40, 8, 40);
        sim.submit(Command::Stamp { op_id: 1, at, prefab: std::sync::Arc::new(sprout.clone()) });
        // a wall right beside it, and a leaf of it picked
        sim.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: IVec3::new(43, 8, 38), max: IVec3::new(44, 20, 46) }, material: STONE });
        sim.step();
        sim.submit(Command::Edit { op_id: 3, shape: EditShape::Cell(at + IVec3::new(0, 5, 0)), material: AIR });
        sim.step();
        let mut tree = Prefab::new(IVec3::new(9, 14, 9));
        tree.fill_box(IVec3::new(4, 0, 4), IVec3::new(5, 9, 5), LOG);
        tree.fill_box(IVec3::new(0, 9, 0), IVec3::new(9, 14, 9), LEAVES);
        let into = Growth::Shape { at: at - IVec3::new(3, 0, 3), prefab: std::sync::Arc::new(tree) };
        sim.submit(Command::Grow { op_id: 4, at, from: std::sync::Arc::new(sprout), into });
        sim.step();
        assert!(sim.taken.is_empty(), "{:?}", sim.taken);
        let m = |p: IVec3| sim.world.material(p);
        assert_eq!(m(at + IVec3::new(1, 4, 1)), LOG, "the trunk thickened through the old crown");
        assert_eq!(m(at + IVec3::new(0, 5, 0)), AIR, "the old crown cleared");
        assert_eq!(m(at + IVec3::new(2, 4, 2)), AIR);
        assert_eq!(m(at + IVec3::new(1, 11, 1)), LEAVES, "the new crown");
        assert_eq!(m(IVec3::new(43, 18, 40)), STONE, "the wall stays");
        assert_eq!(m(IVec3::new(44, 18, 40)), LEAVES, "the crown goes round it");
        assert!(sim.bodies.is_empty());
        // and on into a grown birch, a slice of rows a tick from the roots up
        let base = at + IVec3::new(1, 0, 1) + IVec3::X * 40;
        let tree = crate::flora::grown(crate::flora::Grown::Birch, 5, 1);
        let mut op = 5;
        for y in (tree.lo.y..tree.hi.y).step_by(4) {
            let into = Growth::Tree { kind: crate::flora::Grown::Birch, seed: 5, base, rows: [y, y + 4] };
            sim.submit(Command::Grow { op_id: op, at: base, from: std::sync::Arc::new(Prefab::new(IVec3::ZERO)), into });
            op += 1;
            sim.step();
        }
        assert!(sim.bodies.is_empty(), "grown from the roots up, nothing fell");
        let wood = tree.runs.iter().filter(|r| r.0.y >= 0 && r.2 == BARK_BIRCH).map(|r| r.1 as usize).sum::<usize>();
        let there: usize = tree
            .runs
            .iter()
            .filter(|r| r.0.y >= 0 && r.2 == BARK_BIRCH)
            .map(|r| (0..r.1 as i32).filter(|&k| sim.world.material(base + r.0 + IVec3::X * k) == BARK_BIRCH).count())
            .sum();
        assert_eq!(there, wood, "the whole birch above ground");
        let log = write_replay(&sim.log);
        assert!(log.contains(" grow 4 ") && log.contains(" tree 2 5 "));
        let again = run_headless(make(), &parse_replay(&log).unwrap(), sim.tick);
        assert_eq!(again.digest(), sim.digest());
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

    /// Undo runs give back the recorded cells in order, much smaller.
    #[test]
    fn undo_runs_round_trip() {
        let mut w = World::new();
        w.ensure_chunk(IVec3::ZERO);
        w.ensure_chunk(IVec3::new(1, 0, 0));
        w.apply_edit(1, EditShape::Box { min: IVec3::new(0, 0, 0), max: IVec3::new(64, 20, 32) }, 1);
        let (_, cs) = w.apply_edit(2, EditShape::Sphere { center: IVec3::new(30, 15, 16), radius: 9.5 }, 0);
        assert!(cs.cells().count() > 1000);
        let runs = UndoRuns::new(&cs.runs);
        assert!(runs.cells().eq(cs.cells()));
        let cell_bytes = cs.cells().count() * std::mem::size_of::<(IVec3, MaterialId, MaterialId)>();
        println!("undo: {} cells, {cell_bytes} bytes as cells, {} as runs", cs.cells().count(), runs.bytes());
        assert!(runs.bytes() * 4 < cell_bytes);
    }

    #[test]
    fn undo_skips_later_changes_across_brick_and_chunk_boundaries() {
        use crate::material::ids::*;
        let mut w = World::new();
        let min = IVec3::new(-39, 8, 8);
        let max = IVec3::new(71, 17, 23);
        w.fill_box(min, max, DIRT);
        let (_, cs) = w.apply_edit(1, EditShape::Box { min, max }, PLANKS);
        w.apply_edit(2, EditShape::Sphere { center: IVec3::new(-2, 11, 13), radius: 8.2 }, STONE);
        w.compact_all();
        w.set_raw(IVec3::new(35, 11, 13), GRASS);
        let undo = UndoRuns::new(&cs.runs);
        let cells: Vec<_> = undo.cells().filter(|(p, _, m)| w.material(*p) == *m).map(|(p, old, _)| (p, old)).collect();
        assert!(cells.len() < cs.cells().count() && cells.len() > 10000);
        assert_eq!(undo.restorable(&w), World::cell_runs(&cells));
    }

    #[test]
    fn repeated_stamp_replays_restore_shared_templates() {
        use std::sync::Arc;
        let mut prefab = crate::prefab::Prefab::new(IVec3::new(20, 2, 20));
        prefab.fill_box(IVec3::ZERO, prefab.size, crate::material::ids::PLANKS);
        let prefab = Arc::new(prefab);
        let commands: Vec<_> = (0..24)
            .map(|i| TimedCommand { tick: i, seq: 0, cmd: Command::Stamp { op_id: i + 1, at: IVec3::X * (i as i32 * 20), prefab: prefab.clone() } })
            .collect();
        let text = write_replay(&commands);
        let copy = parse_replay(&text).unwrap();
        assert_eq!(copy, commands);
        assert_eq!(write_replay(&copy), text);
        let stamps: Vec<_> = copy
            .iter()
            .filter_map(|c| match &c.cmd {
                Command::Stamp { prefab, .. } => Some(prefab),
                _ => None,
            })
            .collect();
        assert_eq!(stamps.len(), commands.len());
        assert!(stamps.iter().all(|p| Arc::ptr_eq(p, stamps[0])));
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

    /// An older generator's save is refused with a reason.
    #[test]
    fn old_save_is_refused() {
        let ok = format!(
            "{}0 0 edit 1 0 cell 1 2 3
",
            save_header(7, true)
        );
        assert_eq!(check_save_header(&ok), Ok(7));
        assert_eq!(check_save_header("# seed 7 gen-v8 place-support=0 res=1"), Ok(7));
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
        // the search rule: a new header has this build's, an old one rule 1
        assert_eq!(save_search_rule(&save_header(1, false)), (SUPPORT_REV, SUPPORT_SLICE));
        assert_eq!(
            save_search_rule(
                "# seed 1 gen-v9 place-support=0 res=4
"
            ),
            (1, 12_000)
        );
        let mut sim = Sim::new(World::new());
        sim.configure_from_replay(
            "# seed 1 gen-v9 place-support=0 res=4 search=1/9000
",
        );
        assert_eq!((sim.support_rev, sim.support_slice), (1, 9000));
        assert!(!save_support_on_place(&save_header(1, false)));
    }

    const TOP: i32 = 200;
    const DECK: u64 = 88 * 88 * 4;
    /// Cells of one 2 × 2 pillar between the cut and the deck.
    const STUB: u64 = 2 * 2 * 19;

    /// An 88 × 88 plank deck on 2 × 2 log pillars: its support search needs
    /// about two ticks' worth of work.
    fn deck_scene(legs: &[(i32, i32)]) -> (GenParams, Sim) {
        use crate::material::ids::*;
        let p = GenParams { chunks: IVec3::new(3, 8, 3), trees: false, bridge: false, ..Default::default() };
        let mut sim = Sim::new(generate_world(&p));
        let hill = (4..92).flat_map(|x| (4..92).map(move |z| (x, z))).map(|(x, z)| crate::gen::column(&p, x, z).0).max().unwrap();
        assert!(hill < TOP - 25, "the deck clears the ground ({hill})");
        for (k, &(x, z)) in legs.iter().enumerate() {
            let (g, _) = crate::gen::column(&p, x, z);
            sim.submit(Command::Edit {
                op_id: 1 + k as u64,
                shape: EditShape::Box { min: IVec3::new(x, g, z), max: IVec3::new(x + 2, TOP, z + 2) },
                material: LOG,
            });
        }
        sim.submit(Command::Edit { op_id: 100, shape: EditShape::Box { min: IVec3::new(4, TOP, 4), max: IVec3::new(92, TOP + 4, 92) }, material: PLANKS });
        sim.step();
        (p, sim)
    }

    fn cut(sim: &mut Sim, op_id: u64, (x, z): (i32, i32)) {
        sim.submit(Command::Edit {
            op_id,
            shape: EditShape::Box { min: IVec3::new(x, TOP - 20, z), max: IVec3::new(x + 2, TOP - 19, z + 2) },
            material: crate::world::AIR,
        });
    }

    fn deck_cell(sim: &Sim) -> MaterialId {
        sim.world.material(IVec3::new(60, TOP + 1, 70))
    }

    /// A part too big for one tick's search stays in the terrain until the
    /// search is done, then falls whole.
    #[test]
    fn big_part_falls_over_several_ticks() {
        use crate::material::ids::*;
        let (_, mut sim) = deck_scene(&[(47, 47)]);
        cut(&mut sim, 200, (47, 47));
        sim.step();
        assert_eq!(sim.counters.detached_clusters, 0, "more work than one tick");
        assert_eq!(deck_cell(&sim), PLANKS, "stays in the terrain while pending");
        let mut ticks = 1;
        while sim.counters.detached_clusters == 0 {
            sim.step();
            ticks += 1;
            assert!(ticks < 30, "never finished: {:?} jobs {} log {}", sim.counters, sim.support_jobs().len(), sim.log.len());
        }
        assert_eq!(sim.counters.detached_cells, DECK + STUB);
        assert_eq!(sim.bodies.len(), 1);
        assert_eq!(deck_cell(&sim), AIR);
        assert!(sim.support_jobs().is_empty());
        assert!(sim.counters.max_support_wait_ticks >= 1, "waited {}", sim.counters.max_support_wait_ticks);
        println!("deck fell {ticks} ticks after the cut");
    }

    /// The same deck on a second pillar stays.
    #[test]
    fn anchored_part_of_same_size_stays() {
        use crate::material::ids::*;
        let (_, mut sim) = deck_scene(&[(47, 47), (10, 80)]);
        cut(&mut sim, 200, (47, 47));
        for _ in 0..30 {
            sim.step();
        }
        assert_eq!(sim.counters.detached_clusters, 0);
        assert_eq!(deck_cell(&sim), PLANKS);
        assert!(sim.support_jobs().is_empty());
    }

    /// A pillar built while the search runs holds the deck.
    #[test]
    fn support_added_mid_search() {
        use crate::material::ids::*;
        let (p, mut sim) = deck_scene(&[(47, 47)]);
        cut(&mut sim, 200, (47, 47));
        sim.step();
        assert!(!sim.support_jobs().is_empty());
        let (g, _) = crate::gen::column(&p, 80, 20);
        sim.submit(Command::Edit { op_id: 201, shape: EditShape::Box { min: IVec3::new(80, g, 20), max: IVec3::new(82, TOP, 22) }, material: LOG });
        for _ in 0..30 {
            sim.step();
        }
        assert_eq!(sim.counters.detached_clusters, 0);
        assert_eq!(deck_cell(&sim), PLANKS);
    }

    /// Cutting the last pillar while the first search runs: the deck falls
    /// once, as one body (no cell owned twice).
    #[test]
    fn last_leg_cut_mid_search() {
        use crate::material::ids::*;
        let (_, mut sim) = deck_scene(&[(47, 47), (10, 80)]);
        cut(&mut sim, 200, (47, 47));
        sim.step();
        cut(&mut sim, 201, (10, 80));
        for _ in 0..40 {
            sim.step();
        }
        assert_eq!(sim.counters.detached_clusters, 1);
        assert_eq!(sim.counters.detached_cells, DECK + 2 * STUB);
        assert_eq!(sim.bodies.len(), 1);
        assert_eq!(deck_cell(&sim), AIR);
    }

    /// A checkpoint taken mid-search loads into the same future: the part
    /// falls on the same tick with the same world.
    #[test]
    fn checkpoint_mid_search() {
        let (p, mut sim) = deck_scene(&[(47, 47)]);
        cut(&mut sim, 200, (47, 47));
        sim.step();
        assert!(!sim.support_jobs().is_empty());
        let bytes = crate::save::write_checkpoint(&sim, &p);
        let (mut back, _) = crate::save::read_checkpoint(&bytes).unwrap();
        assert_eq!(back.support_jobs().len(), sim.support_jobs().len());
        for _ in 0..10 {
            sim.step();
            back.step();
            assert_eq!(back.counters.detached_clusters, sim.counters.detached_clusters, "tick {}", sim.tick);
            assert_eq!(back.world.revision, sim.world.revision);
            assert_eq!(back.world.content_hash(), sim.world.content_hash());
        }
        assert_eq!(sim.counters.detached_clusters, 1);
    }

    /// A part over [`PUBLISH_AT_ONCE_CELLS`] is built in one tick and leaves
    /// the world in the next; a checkpoint taken in between (the part
    /// ready, still in the world) loads into the same future.
    #[test]
    fn checkpoint_with_a_part_ready() {
        use crate::material::ids::*;
        let (p, mut sim) = deck_scene(&[(47, 47)]);
        sim.submit(Command::Edit { op_id: 101, shape: EditShape::Box { min: IVec3::new(4, TOP + 4, 4), max: IVec3::new(92, TOP + 8, 92) }, material: PLANKS });
        sim.step();
        cut(&mut sim, 200, (47, 47));
        let mut ticks = 0;
        while !sim.support_jobs().iter().any(|j| j.ready) {
            sim.step();
            ticks += 1;
            assert!(ticks < 60, "never ready");
        }
        assert_eq!(sim.counters.detached_clusters, 0, "ready, not yet out of the world");
        assert_eq!(deck_cell(&sim), PLANKS);
        let bytes = crate::save::write_checkpoint(&sim, &p);
        let (mut back, _) = crate::save::read_checkpoint(&bytes).unwrap();
        assert!(back.support_jobs().iter().all(|j| j.ready));
        // out of the world at the next tick (rule 3: [`PUBLISH_DELAY`] ticks
        // after the build started), the same in both
        for _ in 0..PUBLISH_DELAY {
            let tick = sim.tick;
            while !sim.step_ready() {
                assert_eq!(sim.tick, tick);
                std::thread::yield_now();
            }
            sim.step();
            back.step();
            assert_eq!(back.counters.detached_cells, sim.counters.detached_cells, "tick {}", sim.tick);
            assert_eq!(back.world.content_hash(), sim.world.content_hash());
            if sim.counters.detached_cells > 0 {
                break;
            }
        }
        assert_eq!(sim.counters.detached_cells, 2 * DECK + STUB, "out of the world by then");
        for _ in 0..10 {
            assert_eq!(back.counters.detached_cells, sim.counters.detached_cells, "tick {}", sim.tick);
            assert_eq!(back.world.content_hash(), sim.world.content_hash());
            assert_eq!(back.digest(), sim.digest());
            sim.step();
            back.step();
        }
    }
}
