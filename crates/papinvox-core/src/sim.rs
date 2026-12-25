//! Runtime: fixed timestep, ordered commands, replay, counters.
//!
//! The core update never touches the window. Commands are ordered by
//! (tick, seq) and can come from a file (replay) or live input.

mod work;
pub use work::{Coming, WORK_SHARE};

use crate::crew::Task;
use crate::material::{is_empty, is_water};
use crate::support::parts::{Parts, Prepared, Ready};
use crate::support::search::{build, Flight, Past, Search};
use crate::support::CellSet;
use crate::world::{ChangeSet, EditShape, EditStatus, MaterialId, Patch, World, AIR};
use glam::{IVec3, Vec3};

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
    /// that hard would (see [`crate::impact`]).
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
    /// Take away what a stamp of `prefab` put there: its cells that still
    /// hold its material clear, everything else stays. Undoable like an
    /// edit.
    Unstamp {
        op_id: u64,
        at: IVec3,
        prefab: std::sync::Arc<crate::prefab::Prefab>,
    },
    /// Put up `cast`: what it cuts is cleared and what it fills written, all
    /// at once. Rejected where there is water that has nowhere to go, like a
    /// stamp. The game leaves out of it what has to stay.
    Raise {
        op_id: u64,
        cast: std::sync::Arc<crate::cast::Cast>,
    },
    /// Take away what [`Command::Raise`] put there: the cells of `cast` that
    /// still hold its materials. What it cut stays cut.
    Raze {
        op_id: u64,
        cast: std::sync::Arc<crate::cast::Cast>,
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
    /// A work of several commands, such as a hill that is levelled over some
    /// ticks, has its last at the tick before `until`. What it leaves without
    /// support falls then: half of it may well hang in the air. See
    /// [`Sim::submit_work`].
    Underway {
        until: u64,
    },
    /// The player is around `at` (global cells): the land past the
    /// generated box is loaded around it (see [`crate::stream`]).
    Focus {
        at: IVec3,
    },
}

impl Command {
    /// The id of the undoable operation it is, if it is one ([`Command::Undo`]
    /// has an id of its own).
    pub fn op_id(&self) -> Option<u64> {
        match self {
            Command::Edit { op_id, .. }
            | Command::Stroke { op_id, .. }
            | Command::Undo { op_id, .. }
            | Command::Object { op_id, .. }
            | Command::Explode { op_id, .. }
            | Command::Launch { op_id, .. }
            | Command::Stamp { op_id, .. }
            | Command::Unstamp { op_id, .. }
            | Command::Raise { op_id, .. }
            | Command::Raze { op_id, .. }
            | Command::Grow { op_id, .. } => Some(*op_id),
            _ => None,
        }
    }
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
    /// The time of all ticks (µs), and of that edits, support, water, bodies
    /// and land.
    pub spent_us: [u64; 6],
    /// Support searches still running at the end of a tick: most at once,
    /// and the longest one in ticks.
    pub max_support_pending: u64,
    pub max_support_wait_ticks: u64,
}

/// Support-search work units per tick, shared by all searches. A unit
/// visits a brick or a few lumps of cells, about 3 us: these are a third of
/// a tick. Longer searches continue on later ticks, with the part still in
/// the terrain.
///
/// The tick's units run on another thread, on a snapshot of the world as it
/// is then, while the rest of the tick and the frame go on. A finished
/// search's bodies are built, and the clearing of its cells worked out, on
/// another thread too. The parts leave the world [`PUBLISH_DELAY`] ticks
/// after that (parts up to [`PUBLISH_AT_ONCE_CELLS`]: at the next tick's
/// search turn), so what the threads take does not change a result.
pub const SUPPORT_SLICE: u64 = 2_000;

/// Bytes that undo keeps, at most: ten minutes of digging without a pause, or
/// twenty towers of 165,000 bricks. The oldest edits go first
/// ([`Sim::forgot`]).
pub const UNDO_ROOM: usize = 512 << 20;

/// The most one [`Command::Pump`] moves, litres.
pub const PUMP_LITRES: u16 = 1024;

/// The part of the water's speed a player standing in it is carried with.
pub const CURRENT_CARRY: f32 = 0.85;

/// Ticks between the start of a finished search's build and its parts
/// leaving the world, for a part like a deck or a bush.
pub const PUBLISH_DELAY: u64 = 5;

/// And for parts of so many cells: a tree of several million takes longer
/// to build, and nobody may have to wait for it.
pub(crate) fn publish_delay(cells: u64) -> u64 {
    PUBLISH_DELAY + cells / 1_000_000
}

/// A search as a checkpoint keeps it.
pub struct SupportRecord {
    pub(crate) seeds: Vec<(IVec3, crate::bits::Bits)>,
    /// The trunk its cut went through.
    pub felled: Vec<crate::support::fell::Felled>,
    pub units: u64,
    /// Its parts are found and wait to leave the world.
    pub ready: bool,
    /// The tick at whose search turn they leave it at the earliest.
    pub publish_at: u64,
    /// What has changed since in the land it goes by, in order.
    pub since: Vec<crate::world::CellRun>,
    /// The work whose changes it goes through first, or that still goes on.
    pub(crate) work: Option<crate::support::WorkRecord>,
}

/// A body on its way out of the world, with what was made for it ahead: its
/// collider, for a revision of it, and its bricks for the GPU.
struct Loose {
    body: crate::body::VoxelBody,
    collider: Option<(crate::physics::Collider, u64)>,
    gpu: Option<crate::raycast::BodyBricks>,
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
    /// Volumetric water. Its part of a tick may still be under way after
    /// [`Sim::step`]: what asks for it waits then. A frame finds in
    /// [`Sim::sight`] what it needs.
    pub water: crate::water::Worked,
    /// The water as the cells of the world show it now. Not state.
    pub sight: crate::water::Sight,
    /// Where the water is looked at from (see [`Sim::watch`]).
    eye: Option<Vec3>,
    /// Buoyancy and drag per body at the last tick (same order as `bodies`).
    pub water_forces: Vec<crate::physics::WaterForce>,
    /// Enable support checks + falling.
    pub physics: bool,
    /// Also check support of newly placed cells (unsupported builds fall). Off = sandbox building.
    pub support_on_place: bool,
    /// Support searches carried over to the next tick, oldest first.
    pub(crate) searches: Vec<Search>,
    /// Also encode a big detached part's bricks for the GPU while it is
    /// built (off by default, a window turns it on). Not state.
    pub encode_bodies: bool,
    /// Bricks encoded so, by body id, until [`Sim::take_ready_bricks`].
    ready_bricks: crate::fasthash::FastMap<u64, crate::raycast::BodyBricks>,
    /// Searches on another thread, behind a lock so that a
    /// checkpoint of a `&Sim` can wait for them.
    flight: std::sync::Mutex<Flight>,
    /// Cells changed by each accepted edit (for undo).
    history: History,
    /// Pushes from this tick's commands, applied once the bodies are in sync.
    pushes: Vec<Nudge>,
    /// The land changed after the joints were last seen to.
    land_changed: bool,
    /// This tick's [`Command::Strike`]s: where, which way, energy.
    strikes: Vec<(Vec3, Vec3, f32)>,
    /// The latest tiny parts that crumbled away (for the effects).
    pub crumbs: Vec<Crumb>,
    /// Successful transfers in the last tick, for visual feedback.
    pub pumped: Vec<(IVec3, bool, i64)>,
    /// Successful field strokes (operation id, change set index in this step).
    pub strokes: Vec<(u64, usize)>,
    /// Axe strokes of this step that cut the trunk or limb they met through.
    pub breaks: Vec<u64>,
    /// What came of such a stroke, told once the search for what it cut loose
    /// is through: did a tree come down? (Else only a limb fell, or nothing:
    /// what is over the cut still hangs in the trees around.)
    pub parted: Vec<(u64, bool)>,
    /// What the commands of this step took out of the world (positive) or
    /// put into it (negative), in cells by material, sorted by material:
    /// every edit, stroke, stamp, blast and undo, and the wood of each trunk
    /// that came loose and started to fall. Water is not counted. A game
    /// can keep the player's stock of materials with it.
    pub taken: Vec<(MaterialId, i64)>,
    /// The trunk the stroke being applied cut through: along which axis it
    /// grew and the direction of the blow.
    felled: Option<(u64, usize, IVec3)>,
    /// Prefabs launched this tick, paired with their rigid body ids.
    pub launched: Vec<(u64, u64)>,
    crumb_serial: u64,
    /// Objects lifted out of the world in the last tick: (op id, new body id).
    pub lifted: Vec<(u64, u64)>,
    /// The hard contacts of the last tick, at most [`MAX_BLOWS`].
    pub blows: Vec<crate::impact::Blow>,
    /// The joints between bodies and to the world, by id (see [`crate::joint`]).
    pub joints: Vec<crate::joint::Joint>,
    pub next_joint: u64,
    /// Until this tick a work goes on, and what stands is not asked for its
    /// support ([`Command::Underway`]).
    pub(crate) underway: u64,
    /// What it has changed until now, which is asked after when it is done.
    hanging: Vec<std::sync::Arc<crate::support::Change>>,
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

/// Parts of at most one physics cell's worth of cells (a 10 cm cube)
/// crumble when they break off instead of becoming rigid bodies: their
/// collider could not be any smaller than that cube, and a crown dug into
/// would otherwise shed dozens of leaf clumps that keep the physics busy.
pub const TINY_PART_CELLS: usize = (crate::RES * crate::RES * crate::RES) as usize;

// Detached embers and small leaf clumps can flutter as particles. Keep branches
// and larger crowns in the solver, even when most of their cells are leaves.
pub(crate) fn crumbles(count: usize, materials: impl Iterator<Item = MaterialId>) -> bool {
    // leaves without wood do not hold together: they flutter down
    let mut other = materials.filter(|&m| !crate::material::is_foliage(m));
    count <= TINY_PART_CELLS || other.all(|m| m == crate::material::ids::EMBER && count <= 8 * TINY_PART_CELLS)
}

/// Parts of a finished search up to this many cells in all leave the world
/// in the same tick; bigger ones (a felled tree: millions) are built in one
/// tick and taken out of the world in the next.
pub const PUBLISH_AT_ONCE_CELLS: u64 = 50_000;

/// What a tick can be kept waiting for (see [`Sim::waits_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// The water's part of the tick before.
    Water,
    /// The land that comes in with it.
    Land,
    /// The search for what hangs loose.
    Search,
    /// The bodies made of what was found loose.
    Parts,
}

/// What became of a command.
enum Outcome {
    Applied,
    /// Its operation id was used before.
    Duplicate,
    Rejected,
}

impl Outcome {
    fn done(did: bool) -> Self {
        if did {
            Self::Applied
        } else {
            Self::Rejected
        }
    }
}

/// The parts of a tick that are timed (`Counters::max_*_us`).
#[derive(Clone, Copy)]
enum Part {
    Stream,
    Edit,
    Support,
    Water,
    Rigid,
}

/// What a tick has done so far.
struct TickWork {
    changes: Vec<ChangeSet>,
    /// Oars pulled this tick: body, throttle, turn, brake.
    oars: Vec<(u64, i8, i8, bool)>,
    start: std::time::Instant,
    lap: std::time::Instant,
    /// Microseconds per [`Part`].
    us: [u64; 5],
}

impl TickWork {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Self { changes: vec![], oars: vec![], start: now, lap: now, us: [0; 5] }
    }

    /// The time since the last lap went to `part`.
    fn lap(&mut self, part: Part) {
        self.us[part as usize] += self.lap.elapsed().as_micros() as u64;
        self.lap = std::time::Instant::now();
    }
}

/// How far round its spout water is poured or drawn, cells.
const POUR_REACH: IVec3 = IVec3::splat(20 * crate::RES);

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

/// The cells an edit changed, for undo, the way it recorded them: a box or a
/// ball in runs along x, 20 bytes each instead of 16 a cell, and what was
/// shaped by the brick (a stroke, a work of the builder's) by the brick.
#[derive(Clone, Debug)]
enum UndoRecord {
    Runs(std::sync::Arc<Vec<crate::world::CellRun>>),
    Bricks(std::sync::Arc<Vec<crate::world::Swap>>),
}

/// What undo can put back: the records of the last edits, by operation, as
/// many as there is room for.
struct History {
    records: std::collections::HashMap<u64, UndoRecord>,
    /// The operations in the order they were done, with some that are gone.
    order: std::collections::VecDeque<u64>,
    bytes: usize,
    room: usize,
    /// The last operation let go for want of room.
    forgotten: u64,
}

impl Default for History {
    fn default() -> Self {
        Self { records: Default::default(), order: Default::default(), bytes: 0, room: UNDO_ROOM, forgotten: 0 }
    }
}

impl History {
    fn get(&self, op: u64) -> Option<&UndoRecord> {
        self.records.get(&op)
    }

    fn insert(&mut self, op: u64, record: UndoRecord) {
        self.bytes += record.bytes();
        self.order.push_back(op);
        let old = self.records.insert(op, record);
        self.bytes -= old.map_or(0, |r| r.bytes());
    }

    fn remove(&mut self, op: u64) -> Option<UndoRecord> {
        let record = self.records.remove(&op)?;
        self.bytes -= record.bytes();
        Some(record)
    }

    /// Let the oldest go until the rest has room. The last one stays, and so
    /// does what is `wanted` still.
    fn trim(&mut self, wanted: impl Fn(u64) -> bool) {
        let mut spared = vec![];
        while self.bytes > self.room && self.order.len() > 1 {
            let op = self.order.pop_front().expect("more than one");
            if !self.records.contains_key(&op) {
                continue;
            }
            if wanted(op) {
                spared.push(op);
            } else {
                self.remove(op);
                self.forgotten = self.forgotten.max(op);
            }
        }
        spared.into_iter().rev().for_each(|op| self.order.push_front(op));
        // (those that were taken back leave their place in the row)
        if self.order.len() > 2 * self.records.len() + 64 {
            self.order.retain(|op| self.records.contains_key(op));
        }
    }
}

impl UndoRecord {
    /// The edit's own record of its changes is kept as it is, the smaller if
    /// it has two.
    fn new(cs: &ChangeSet) -> Self {
        let runs = Self::Runs(cs.runs.clone());
        cs.swaps.clone().map(Self::Bricks).filter(|swaps| swaps.bytes() < runs.bytes()).unwrap_or(runs)
    }

    fn swaps(&self) -> std::sync::Arc<Vec<crate::world::Swap>> {
        match self {
            Self::Runs(runs) => crate::world::Swap::of_runs(runs).into(),
            Self::Bricks(swaps) => swaps.clone(),
        }
    }

    /// The patches that put back the cells still holding this operation's
    /// result, those of a brick together.
    fn restorable(&self, world: &World) -> Vec<Patch> {
        let swaps = self.swaps();
        let bricks: Vec<_> = swaps.chunk_by(|a, b| a.brick == b.brick).collect();
        let left = |of: &&[crate::world::Swap]| {
            let there = world.brick(of[0].brick).unwrap_or(&crate::world::Brick::Empty);
            let still = |s: &crate::world::Swap| {
                let held = there.bits_where(&|m| s.new == AIR || m == s.new).map(|w| if s.new == AIR { !w } else { w });
                let cells = crate::bits::and(&s.cells, &held);
                crate::bits::any(&cells).then_some(Patch { brick: s.brick, cells, material: s.old })
            };
            of.iter().filter_map(still).collect::<smallvec::SmallVec<[Patch; 4]>>()
        };
        crate::crew::batches(&bricks, |some| some.iter().flat_map(left).collect::<Vec<_>>()).concat()
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Runs(runs) => std::mem::size_of_val(&runs[..]),
            Self::Bricks(swaps) => std::mem::size_of_val(&swaps[..]),
        }
    }
}

/// Damage to do to a body: which one, where (global cells), how much and
/// the seed of its cracks.
type Cut = (u64, Vec3, crate::impact::Damage, u32);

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
            if m == AIR {
                continue;
            }
            let i = i as i32;
            let row = i / p.size.x;
            let q = at + IVec3::new(i % p.size.x, row % p.size.y, row / p.size.y);
            let free = match self.world.get(q) {
                Voxel::Unloaded => false,
                Voxel::Air => true,
                Voxel::Solid(there) => is_water(there),
            };
            if !free || !crate::material::blocks_ray(m) {
                return false;
            }
            solid = true;
        }
        solid
    }

    pub fn new(world: World) -> Self {
        let water = crate::water::Water::from_world(&world);
        Self::resume(world, water, Default::default())
    }

    /// A simulation over a world whose water and fires are known already
    /// (checkpoint load).
    pub(crate) fn resume(world: World, water: crate::water::Water, mut fire: crate::fire::Fire) -> Self {
        fire.meet(&world, &world.chunk_coords().collect::<Vec<_>>());
        Self {
            water: crate::water::Worked::new(water),
            sight: Default::default(),
            eye: None,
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
            searches: vec![],
            encode_bodies: false,
            ready_bricks: Default::default(),
            flight: Default::default(),
            history: Default::default(),
            pushes: vec![],
            land_changed: true,
            strikes: vec![],
            crumbs: vec![],
            pumped: vec![],
            strokes: vec![],
            breaks: vec![],
            parted: vec![],
            taken: vec![],
            felled: None,
            launched: vec![],
            crumb_serial: 0,
            lifted: vec![],
            blows: vec![],
            joints: vec![],
            next_joint: 1,
            underway: 0,
            hanging: vec![],
            snapped: vec![],
            fire,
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
        !(self.searches.is_empty() && self.hanging.is_empty()) || flight.away()
    }

    /// Can the interactive loop start a tick without waiting on a worker?
    /// A busy worker only changes when the host draws another frame. The
    /// publish tick, command order and blocking headless path stay identical.
    pub fn step_ready(&mut self) -> bool {
        self.waits_for().is_none()
    }

    /// The work on other threads that the next tick cannot do without and
    /// that is not back yet.
    pub fn waits_for(&mut self) -> Option<Wait> {
        if !self.water.back() {
            return Some(Wait::Water);
        }
        if self.stream.as_mut().is_some_and(|s| !s.ready(self.tick)) {
            return Some(Wait::Land);
        }
        let flight = self.flight.get_mut().unwrap();
        if flight.running.as_mut().is_some_and(|h| !h.done()) {
            return Some(Wait::Search);
        }
        flight.settle();
        let mut searches = flight.landed.iter_mut().chain(&mut self.searches);
        let built = searches.all(|s| s.ready.as_mut().is_none_or(|r| r.at > self.tick || r.built()));
        (!built).then_some(Wait::Parts)
    }

    /// Run one fixed tick: apply every command due at or before this tick in
    /// (tick, seq) order. Returns changed bricks for consumers.
    pub fn step(&mut self) -> Vec<ChangeSet> {
        let mut w = TickWork::new();
        self.water.wait();
        w.lap(Part::Water);
        crate::crew::tick(|| self.tick(w))
    }

    /// Look at the water from `eye` (cells): [`Sim::sight`] has its surface
    /// round there from the next tick on, or at once where it is far from
    /// what was looked at before.
    pub fn watch(&mut self, eye: Vec3) {
        self.eye = Some(eye);
        if !self.sight.chart.shows(eye) {
            self.water.look(&self.world, self.eye);
            self.water.publish(&mut self.sight);
        }
    }

    fn tick(&mut self, mut w: TickWork) -> Vec<ChangeSet> {
        let shown = self.water.arrive(&mut self.world, &mut self.sight);
        if shown.cells_changed > 0 {
            w.changes.push(shown);
        }
        w.lap(Part::Water);
        self.queue.sort_by_key(|c| (c.tick, c.seq));
        let split = self.queue.partition_point(|c| c.tick <= self.tick);
        let due: Vec<TimedCommand> = self.queue.drain(..split).collect();
        // the searches handed over at the last tick are back before any
        // edit can depend on them
        self.land_support();
        w.lap(Part::Support);
        self.clear_reports();
        for tc in due {
            let c = match self.apply(&tc.cmd, &mut w) {
                Outcome::Applied => &mut self.counters.commands_applied,
                Outcome::Duplicate => &mut self.counters.commands_duplicate,
                Outcome::Rejected => &mut self.counters.commands_rejected,
            };
            *c += 1;
            self.log.push(TimedCommand { tick: self.tick, ..tc });
            w.lap(Part::Edit);
        }
        // the land past the box comes in round the player and the bodies
        self.stream_tick();
        w.lap(Part::Stream);
        self.support_phase(&mut w);
        // fire spreads and burns out at 10 Hz; what burns away may leave
        // parts unsupported
        if !self.fire.is_empty() && self.tick.is_multiple_of(crate::fire::EVERY_TICKS) {
            let cs = self.fire.step(&mut self.world, self.tick);
            self.changed(cs, &mut w);
        }
        self.matter_phase(&mut w);
        // the water is last: it has its turn while the host goes on
        self.water.send(crate::water::Scene { land: self.world.snapshot(), bodies: self.bodies.clone(), tick: self.tick, eye: self.eye });
        w.lap(Part::Water);
        let c = &mut self.counters;
        for (max, us) in [&mut c.max_stream_us, &mut c.max_edit_us, &mut c.max_support_us, &mut c.max_water_us, &mut c.max_rigid_us].into_iter().zip(w.us) {
            *max = us.max(*max);
        }
        let all = w.start.elapsed().as_micros() as u64;
        c.max_tick_us = c.max_tick_us.max(all);
        let [land, edits, support, water, bodies] = w.us;
        c.spent_us.iter_mut().zip([all, edits, support, water, bodies, land]).for_each(|(sum, us)| *sum += us);
        c.ticks += 1;
        self.tick += 1;
        self.next_seq = 0;
        w.changes
    }

    /// Forget what the last tick reported to the effects and the sounds.
    fn clear_reports(&mut self) {
        self.lifted.clear();
        self.pumped.clear();
        self.strokes.clear();
        self.breaks.clear();
        self.parted.clear();
        self.taken.clear();
        self.launched.clear();
        self.blows.clear();
        self.snapped.clear();
        self.fire.steam.clear();
    }

    /// Every change to the world's cells goes through here: what it leaves
    /// without support is searched for, and the water takes its new shape.
    fn changed(&mut self, cs: ChangeSet, w: &mut TickWork) {
        if cs.cells_changed == 0 {
            return;
        }
        w.lap(Part::Edit);
        self.counters.cells_changed += cs.cells_changed as u64;
        self.search_support(&cs);
        w.lap(Part::Support);
        self.water.on_world_change(&cs);
        w.lap(Part::Water);
        w.changes.push(cs);
    }

    /// Load the land in the box `lo..hi`, which a command is about to touch.
    fn ensure(&mut self, lo: IVec3, hi: IVec3, w: &mut TickWork) {
        w.lap(Part::Edit);
        self.stream_ensure(lo, hi);
        w.lap(Part::Stream);
    }

    fn apply(&mut self, cmd: &Command, w: &mut TickWork) -> Outcome {
        match cmd {
            Command::Edit { op_id, shape, material } => return self.edit(*op_id, shape, *material, w),
            Command::Undo { op_id, target } => return self.undo(*op_id, *target, w),
            Command::Stroke { op_id, at, radius, mode } => return self.stroke(*op_id, *at, *radius, *mode, w),
            Command::Object { op_id, at, lift } => return self.take_object(*op_id, *at, *lift, w),
            Command::Launch { op_id, at, prefab } => return self.launch(*op_id, *at, prefab, w),
            Command::Stamp { op_id, at, prefab } => return self.stamp(*op_id, *at, prefab, w),
            Command::Unstamp { op_id, at, prefab } => return self.unstamp(*op_id, *at, prefab, w),
            Command::Raise { op_id, cast } => return self.raise(*op_id, cast, w),
            Command::Raze { op_id, cast } => return self.raze(*op_id, cast, w),
            Command::Grow { op_id, at, from, into } => return self.grow(*op_id, *at, from, into, w),
            Command::Explode { op_id, center, radius } => return self.explode(*op_id, *center, *radius, w),
            Command::Row { body, throttle, turn, brake } => w.oars.push((*body, *throttle, *turn, *brake)),
            Command::Tow { body, hand, length_m } => self.pushes.push(Nudge::Tow(*body, *hand, *length_m)),
            Command::Push { body, at, dir, speed } => self.pushes.push(Nudge::Push(*body, *at, *dir, *speed)),
            Command::Pull { body, at, target, force } => self.pushes.push(Nudge::Pull(*body, *at, *target, *force)),
            Command::Hold { body, target } => self.pushes.push(Nudge::Hold(*body, *target)),
            Command::Throw { body, dir, speed } => self.pushes.push(Nudge::Throw(*body, *dir, *speed)),
            Command::Strike { at, dir, energy } => {
                if !(at.is_finite() && dir.is_finite() && energy.is_finite()) {
                    return Outcome::Rejected;
                }
                self.strikes.push((*at, *dir, *energy));
            }
            Command::Join { kind, a, b, length, axis, strength } => {
                let kind = crate::joint::JointKind::from_u8(*kind);
                return Outcome::done(kind.is_some_and(|kind| self.join(kind, [*a, *b], *length, *axis, *strength)));
            }
            Command::Drive { joint, drive } => match self.joints.iter_mut().find(|j| j.id == *joint && drive.valid(j.kind)) {
                Some(j) => j.drive = *drive,
                None => return Outcome::Rejected,
            },
            Command::Unjoin { joint } => {
                let before = self.joints.len();
                self.joints.retain(|j| j.id != *joint);
                return Outcome::done(self.joints.len() < before);
            }
            Command::Ignite { at } => {
                self.ensure(*at, *at, w);
                let cs = self.fire.ignite(&mut self.world, *at, self.tick);
                let lit = cs.cells_changed > 0;
                self.changed(cs, w);
                return Outcome::done(lit);
            }
            Command::Crosscut { body, local } => {
                return Outcome::done(self.cut_bodies(|b| if b.id == *body { b.crosscut(*local) } else { vec![] }, Parting::Pushed) > 0);
            }
            Command::Hew { body, local, dir, bite } => {
                let bite = (*bite).clamp(1, 10 * crate::RES);
                return Outcome::done(self.cut_bodies(|b| if b.id == *body { b.hew(*local, *dir, bite) } else { vec![] }, Parting::Broken) > 0);
            }
            Command::Transfer { from, to, litres } => {
                for at in [*from, *to] {
                    self.ensure(at.saturating_sub(POUR_REACH), at.saturating_add(POUR_REACH), w);
                }
                let moved = self.water.transfer(&self.world, *from, *to, *litres);
                w.lap(Part::Water);
                return Outcome::done(moved > 0);
            }
            Command::Pump { at, drain, litres } => {
                self.ensure(at.saturating_sub(POUR_REACH), at.saturating_add(POUR_REACH), w);
                let units = self.water.pump(&self.world, *at, *drain, *litres);
                w.lap(Part::Water);
                if units > 0 && *litres >= PUMP_LITRES {
                    self.pumped.push((*at, *drain, units));
                }
                return Outcome::done(units > 0);
            }
            Command::SprayWater { from, dir } => {
                let sprayed = self.water.spray(&self.world, self.tick, *from, *dir);
                w.lap(Part::Water);
                return Outcome::done(sprayed);
            }
            Command::Underway { until } => self.underway = self.underway.max((*until).min(self.tick + work::MAX_WORK)),
            Command::Focus { at } => {
                self.set_focus(*at);
                w.lap(Part::Stream);
            }
        }
        Outcome::Applied
    }

    fn edit(&mut self, op_id: u64, shape: &EditShape, material: MaterialId, w: &mut TickWork) -> Outcome {
        let (lo, hi) = shape.bounds();
        self.ensure(lo, hi, w);
        // A solid placement into water needs room for the displaced water
        if crate::material::blocks_ray(material) && !self.world.is_applied(op_id) && !crate::water::can_fill(&self.world, shape) {
            w.lap(Part::Water);
            self.counters.rejected_no_room += 1;
            return Outcome::Rejected;
        }
        w.lap(Part::Water);
        let (status, cs) = self.world.apply_edit(op_id, *shape, material);
        match status {
            EditStatus::Accepted => {
                self.record(op_id, &cs);
                self.changed(cs, w);
                if material == AIR {
                    self.carve_bodies(shape);
                }
                Outcome::Applied
            }
            EditStatus::RejectedUnloaded => Outcome::Rejected,
            EditStatus::Duplicate => Outcome::Duplicate,
        }
    }

    fn undo(&mut self, op_id: u64, target: u64, w: &mut TickWork) -> Outcome {
        if !self.world.claim_op(op_id) {
            return Outcome::Duplicate;
        }
        let Some(kept) = self.history.remove(target) else { return Outcome::Rejected };
        let cs = self.world.write_over(kept.restorable(&self.world));
        // undoing the undo brings the edit back
        self.record(op_id, &cs);
        self.changed(cs, w);
        Outcome::Applied
    }

    fn stroke(&mut self, op_id: u64, at: IVec3, radius: i32, mode: crate::field::Stroke, w: &mut TickWork) -> Outcome {
        use crate::field::{Stroke, FELL_DM, MAX_SWEEP};
        if self.world.is_applied(op_id) {
            return Outcome::Duplicate;
        }
        if at.as_i64vec3().abs().max_element() > i64::from(i32::MAX - 1024) {
            return Outcome::Rejected;
        }
        let r = radius.clamp(1, 10 * crate::RES);
        let pad = match mode {
            Stroke::Hew { .. } => IVec3::splat((FELL_DM + 1) * crate::RES),
            Stroke::Sweep { to, .. } => to.abs().min(IVec3::splat(MAX_SWEEP * r)) + IVec3::splat(2 * r + 1),
            _ => IVec3::splat(2 * r + 1),
        };
        self.ensure(at - pad, at + pad, w);
        let (writes, broke) = crate::field::plan_stroke(&self.world, at, r, mode);
        if let Some(axis) = broke {
            self.breaks.push(op_id);
            if let Stroke::Hew { dir, .. } = mode {
                self.felled = Some((op_id, axis, dir));
            }
        }
        if writes.is_empty() {
            return Outcome::Rejected;
        }
        self.world.claim_op(op_id);
        let cs = match writes {
            crate::field::Planned::Runs(runs) => self.world.write_runs(&runs),
            crate::field::Planned::Bricks(patches) => self.world.write_bricks(patches),
        };
        self.strokes.push((op_id, w.changes.len()));
        self.record(op_id, &cs);
        self.changed(cs, w);
        Outcome::Applied
    }

    /// Take a whole object out of the world: into the hand (`lift`), or in
    /// pieces.
    fn take_object(&mut self, op_id: u64, at: IVec3, lift: bool, w: &mut TickWork) -> Outcome {
        self.ensure(at, at, w);
        if self.world.is_applied(op_id) {
            return Outcome::Duplicate;
        }
        let Some(cells) = crate::object::object_at(&self.world, at, crate::object::MAX_CELLS) else { return Outcome::Rejected };
        self.world.claim_op(op_id);
        let cs = self.clear_cells(&cells);
        if lift {
            let id = self.spawn_body(crate::body::VoxelBody::from_world_cells(0, &cells));
            self.fire.detach(self.bodies.last().unwrap());
            self.lifted.push((op_id, id));
        } else {
            self.record(op_id, &cs);
            self.fracture(&cells, |p| (p, Vec3::ZERO));
        }
        self.changed(cs, w);
        Outcome::Applied
    }

    fn launch(&mut self, op_id: u64, at: IVec3, prefab: &crate::prefab::Prefab, w: &mut TickWork) -> Outcome {
        self.ensure(at, at + prefab.size, w);
        if self.world.is_applied(op_id) {
            return Outcome::Duplicate;
        }
        if !self.can_launch(prefab, at) || !self.world.claim_op(op_id) {
            return Outcome::Rejected;
        }
        let id = self.spawn_body(crate::body::VoxelBody::from_world_cells(0, &prefab.cells_at(at)));
        self.launched.push((op_id, id));
        Outcome::Applied
    }

    fn stamp(&mut self, op_id: u64, at: IVec3, prefab: &crate::prefab::Prefab, w: &mut TickWork) -> Outcome {
        self.ensure(at, at + prefab.size, w);
        if self.world.is_applied(op_id) {
            return Outcome::Duplicate;
        }
        let bounds = EditShape::Box { min: at, max: at + prefab.size };
        let room = !prefab.cells.iter().any(|&m| crate::material::blocks_ray(m)) || crate::water::can_fill(&self.world, &bounds);
        w.lap(Part::Water);
        if !room {
            self.counters.rejected_no_room += 1;
            return Outcome::Rejected;
        }
        self.world.claim_op(op_id);
        let cs = self.world.write_runs(&prefab.spans(at));
        self.record(op_id, &cs);
        self.changed(cs, w);
        Outcome::Applied
    }

    fn unstamp(&mut self, op_id: u64, at: IVec3, prefab: &crate::prefab::Prefab, w: &mut TickWork) -> Outcome {
        self.ensure(at, at + prefab.size, w);
        if !self.world.claim_op(op_id) {
            return Outcome::Duplicate;
        }
        let cs = self.world.write_runs(&self.left_of(at, prefab));
        self.record(op_id, &cs);
        self.changed(cs, w);
        Outcome::Applied
    }

    fn raise(&mut self, op_id: u64, cast: &crate::cast::Cast, w: &mut TickWork) -> Outcome {
        let (lo, hi) = cast.bounds();
        self.ensure(lo, hi, w);
        if self.world.is_applied(op_id) {
            return Outcome::Duplicate;
        }
        let room = cast.count().0 == 0 || crate::water::can_fill(&self.world, &EditShape::Box { min: lo, max: hi });
        w.lap(Part::Water);
        if !room {
            self.counters.rejected_no_room += 1;
            return Outcome::Rejected;
        }
        self.world.claim_op(op_id);
        let cs = self.world.write_over(cast.patches());
        self.record(op_id, &cs);
        self.changed(cs, w);
        Outcome::Applied
    }

    fn raze(&mut self, op_id: u64, cast: &crate::cast::Cast, w: &mut TickWork) -> Outcome {
        let (lo, hi) = cast.bounds();
        self.ensure(lo, hi, w);
        if !self.world.claim_op(op_id) {
            return Outcome::Duplicate;
        }
        let cs = self.world.write_over(self.world.left_of(cast));
        self.record(op_id, &cs);
        self.changed(cs, w);
        Outcome::Applied
    }

    /// Runs of air over the cells of a stamp of `prefab` at `at` that are
    /// still there.
    fn left_of(&self, at: IVec3, prefab: &crate::prefab::Prefab) -> Vec<(IVec3, u32, MaterialId)> {
        let mut runs = self.world.runs_where(&prefab.spans(at), |there, own| there == own);
        for r in &mut runs {
            r.2 = AIR;
        }
        runs
    }

    /// A plant gives way to a larger one in the same place.
    fn grow(&mut self, op_id: u64, at: IVec3, from: &crate::prefab::Prefab, into: &Growth, w: &mut TickWork) -> Outcome {
        let fill: Vec<_> = match into {
            Growth::Shape { at, prefab } => prefab.spans(*at),
            Growth::Tree { kind, seed, base, rows } => {
                let tree = crate::flora::grown(*kind, *seed);
                tree.rows(rows[0], rows[1]).iter().map(|&(p, n, m)| (*base + p, n, m)).collect()
            }
        };
        let (lo, hi) = fill.iter().fold((at, at + from.size), |(lo, hi), &(p, n, _)| (lo.min(p), hi.max(p + IVec3::new(n as i32, 1, 1))));
        self.ensure(lo, hi, w);
        if !self.world.claim_op(op_id) {
            return Outcome::Duplicate;
        }
        let clear = self.left_of(at, from);
        self.regrow(&clear, w);
        // (after the young plant cleared: it grows through it)
        let fill = self.world.runs_where(&fill, |there, _| is_empty(there));
        self.regrow(&fill, w);
        Outcome::Applied
    }

    /// [`Self::changed`] for a growing plant, of which nothing is let fall:
    /// a crown still waiting for the limb below it stays where it grows.
    fn regrow(&mut self, runs: &[(IVec3, u32, MaterialId)], w: &mut TickWork) {
        if runs.is_empty() {
            return;
        }
        let cs = self.world.write_runs(runs);
        self.counters.cells_changed += cs.cells_changed as u64;
        self.tell_searches(&cs);
        w.lap(Part::Edit);
        self.water.on_world_change(&cs);
        w.lap(Part::Water);
        w.changes.push(cs);
    }

    fn explode(&mut self, op_id: u64, center: IVec3, radius: f32, w: &mut TickWork) -> Outcome {
        let r = IVec3::splat(radius.ceil() as i32 + 1);
        self.ensure(center - r, center + r, w);
        if !self.world.claim_op(op_id) {
            return Outcome::Duplicate;
        }
        let blown = blast_cells(&self.world, op_id, center, radius);
        let cs = self.clear_cells(&blown);
        self.record(op_id, &cs);
        // chips fly out of each eighth of the blast
        let c = center.as_vec3() + Vec3::splat(0.5);
        for k in 0..8 {
            let side = |p: IVec3| ((p.x >= center.x) as usize) | ((p.y >= center.y) as usize) << 1 | ((p.z >= center.z) as usize) << 2;
            let cells: Vec<&(IVec3, MaterialId)> = blown.iter().filter(|b| side(b.0) == k).collect();
            if cells.is_empty() {
                continue;
            }
            let at = cells.iter().fold(Vec3::ZERO, |a, b| a + b.0.as_vec3()) / cells.len() as f32 + Vec3::splat(0.5);
            let vel = (at - c).normalize_or(Vec3::Y) * (BLAST_SPEED_MS * 0.5 / crate::VOXEL_M);
            self.chips(at, vel, cells.iter().map(|b| b.1));
        }
        self.changed(cs, w);
        // moving bodies lose the core a medium-hard material would, and are thrown
        self.carve_bodies(&EditShape::Sphere { center, radius: radius * blast_reach(0.35) });
        self.pushes.push(Nudge::Blast(c, radius * 2.0, BLAST_SPEED_MS));
        Outcome::Applied
    }

    /// Empty these cells.
    fn clear_cells(&mut self, cells: &[(IVec3, MaterialId)]) -> ChangeSet {
        let clear: Vec<(IVec3, MaterialId)> = cells.iter().map(|c| (c.0, AIR)).collect();
        self.world.write_cells(&clear)
    }

    /// The support searches that are done let their parts go; the others
    /// go on, on another thread.
    fn support_phase(&mut self, w: &mut TickWork) {
        if self.searches.is_empty() && self.hanging.is_empty() {
            return;
        }
        for cs in self.support_turn() {
            self.water.on_world_change(&cs);
            w.changes.push(cs);
        }
        let c = &mut self.counters;
        c.max_support_pending = c.max_support_pending.max(self.searches.len() as u64);
        if let Some(oldest) = self.searches.iter().map(|s| s.since).min() {
            c.max_support_wait_ticks = c.max_support_wait_ticks.max(self.tick + 1 - oldest);
        }
        self.launch_support();
        w.lap(Part::Support);
    }

    /// The bodies move, in the water as it was left by its last step; then
    /// their hard contacts and this tick's strikes break things.
    fn matter_phase(&mut self, w: &mut TickWork) {
        let edited = |changes: &[ChangeSet]| changes.iter().any(|cs| !cs.runs.is_empty());
        self.tend_joints(self.land_changed || edited(&w.changes));
        if !self.bodies.is_empty() || !w.changes.is_empty() {
            self.rigid.sync(&self.world, &w.changes, &self.bodies);
            self.rigid.sync_joints(&self.joints, &self.bodies);
        }
        for n in &self.pushes {
            match *n {
                Nudge::Push(id, at, dir, speed) => self.rigid.push(id, at, dir, speed),
                Nudge::Pull(id, at, target, force) => self.rigid.pull(id, at, target, force),
                Nudge::Tow(id, hand, length) => self.rigid.tow(id, hand, length),
                Nudge::Hold(id, target) => self.rigid.hold(id, target),
                Nudge::Throw(id, dir, speed) => self.rigid.throw(id, dir, speed),
                Nudge::Blast(at, reach, speed) => self.rigid.blast(at, reach, speed),
            }
        }
        self.pushes.clear();
        let done = w.changes.len();
        let blows = self.move_bodies(&w.oars);
        w.lap(Part::Rigid);
        self.quench(w);
        w.lap(Part::Water);
        let struck = !blows.is_empty() || !self.strikes.is_empty();
        if struck {
            self.break_on_impact(&blows, w);
        }
        // the pieces and the dents are there for the next step
        self.land_changed = edited(&w.changes[done..]);
        if struck || self.land_changed {
            self.rigid.sync(&self.world, &w.changes[done..], &self.bodies);
            self.fire.note(&w.changes[done..]);
        }
        w.lap(Part::Rigid);
    }

    /// Water puts out what burns where it gets to.
    fn quench(&mut self, w: &mut TickWork) {
        let hits = self.water.hits().to_vec();
        self.fire.note(&w.changes);
        if !hits.is_empty() || self.tick == 0 || !w.changes.is_empty() {
            let cs = self.fire.cool_land(&mut self.world, &w.changes, &hits, self.tick == 0);
            self.changed(cs, w);
        }
        let wet = |id| self.water.force_on(id).is_some_and(|f| f.submerged > 0.0);
        self.fire.cool_bodies(&self.world, wet, &mut self.bodies, &hits, self.tick);
    }

    /// One step of the bodies in their water; returns their hard contacts.
    fn move_bodies(&mut self, oars: &[(u64, i8, i8, bool)]) -> Vec<crate::physics::Collision> {
        if self.bodies.is_empty() {
            return vec![];
        }
        self.water_forces = self.rigid.apply_water(&self.water, &self.bodies);
        for &(id, throttle, turn, brake) in oars {
            if let Ok(i) = self.bodies.binary_search_by_key(&id, |b| b.id) {
                self.rigid.row(&self.bodies[i], self.water_forces[i].fraction, throttle, turn, brake);
            }
        }
        self.splash();
        let falling: Vec<_> = self.bodies.iter().filter_map(|b| b.fall.filter(|f| f.falling()).map(|f| (b.id, f.stump, self.tick - f.since))).collect();
        if falling.is_empty() {
            self.rigid.step();
        } else {
            // (what falls through a crown looks at its cells)
            self.rigid.step_falling(Some(&self.world), &falling);
        }
        let hits = self.rigid.collisions();
        self.rigid.read_back(&mut self.bodies);
        // a joint that had to carry too much is gone for the next step
        let torn = self.rigid.torn_joints(&mut self.joints);
        self.snap(|j| torn.contains(&j.id));
        for j in &mut self.joints {
            for k in 0..2 {
                j.at[k] = j.end_world(k, &self.bodies).unwrap_or(j.at[k]);
            }
        }
        self.tend_falls();
        self.counters.bodies_surfaced += self.rigid.surface_buried(&self.world, &mut self.bodies) as u64;
        let lost: u64 = self.bodies.iter().filter(|b| b.pos.y < crate::physics::KILL_Y_CELLS).map(|b| b.solid as u64).sum();
        if lost > 0 {
            self.counters.cells_lost += lost;
            self.bodies.retain(|b| b.pos.y >= crate::physics::KILL_Y_CELLS);
            self.fire.retain_bodies(&self.bodies);
        }
        hits
    }

    /// Let go of the joints `gone` picks and report them.
    fn snap(&mut self, gone: impl Fn(&crate::joint::Joint) -> bool) {
        let snapped = &mut self.snapped;
        self.joints.retain(|j| {
            let go = gone(j);
            if go {
                snapped.push(*j);
            }
            !go
        });
    }

    /// Make a joint between the world points `p` (see [`Command::Join`]).
    fn join(&mut self, kind: crate::joint::JointKind, p: [Vec3; 2], length: f32, axis: Vec3, strength: f32) -> bool {
        use crate::joint::{Drive, End, Joint, JointKind};
        if !(p[0].is_finite() && p[1].is_finite() && length.is_finite() && axis.is_finite() && strength.is_finite()) {
            return false;
        }
        if matches!(kind, JointKind::Slider | JointKind::Spring) && length < 0.0 {
            return false;
        }
        let hold = if matches!(kind, JointKind::Rope | JointKind::Spring) { p } else { [(p[0] + p[1]) * 0.5; 2] };
        let end = |k: usize| match self.bodies.iter().find(|b| b.touches(p[k])) {
            Some(b) => (End::Body { id: b.id, at: b.to_pattern(hold[k]) }, Some(b.to_pattern(p[k])), b.rot.inverse()),
            None => (End::World(hold[k]), self.world.holds(p[k]).then_some(p[k]), glam::Quat::IDENTITY),
        };
        let ((a, grip_a, fa), (b, grip_b, fb)) = (end(0), end(1));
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
            grips: [grip_a, grip_b],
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

    /// Every joint still has its hold: an end goes with the piece that has
    /// the material it is tied to, out of the land or off a body that was
    /// cut, and a joint whose material is gone lets go (listed in
    /// [`Sim::snapped`]). The land is looked at when it `changed`.
    fn tend_joints(&mut self, changed: bool) {
        use crate::joint::End;
        let bodies = &self.bodies;
        let mut lost = vec![];
        for j in &mut self.joints {
            for k in 0..2 {
                let Some(grip) = j.grips[k] else { continue };
                match j.ends[k] {
                    End::World(at) if changed && !self.world.holds(grip) => match bodies.iter().find(|b| b.holds(b.to_pattern(grip))) {
                        Some(b) => {
                            j.ends[k] = End::Body { id: b.id, at: b.to_pattern(at) };
                            j.grips[k] = Some(b.to_pattern(grip));
                            j.frames[k] = b.rot.inverse();
                        }
                        None => lost.push(j.id),
                    },
                    End::World(_) => {}
                    End::Body { id, at } => {
                        if bodies.binary_search_by_key(&id, |b| b.id).is_ok_and(|i| bodies[i].holds(grip)) {
                            continue;
                        }
                        // the part that has the material, where the end last was
                        match bodies.iter().find(|b| b.holds(grip) && b.from_pattern(at).distance_squared(j.at[k]) <= 9.0) {
                            Some(b) => j.ends[k] = End::Body { id: b.id, at },
                            None => lost.push(j.id),
                        }
                    }
                }
            }
        }
        self.snap(|j| lost.contains(&j.id));
        // two ends on one body tie nothing
        self.joints.retain(|j| !matches!(j.ends, [End::Body { id: a, .. }, End::Body { id: b, .. }] if a == b));
    }

    /// What this tick's hard contacts break (see [`crate::impact`]).
    /// The terrain loses the crushed and cracked cells at once (what that
    /// leaves unsupported falls like after any edit), the bodies are cut and
    /// fall apart. A body that broke through goes on with the speed the
    /// breaking did not take. Felled trees on their way down neither break
    /// nor break anything.
    fn break_on_impact(&mut self, hits: &[crate::physics::Collision], w: &mut TickWork) {
        let mut cuts = vec![];
        self.land_strikes(&mut cuts, w);
        for (k, collision) in hits.iter().take(MAX_BLOWS).enumerate() {
            self.collide(k as i32, collision, &mut cuts, w);
        }
        if cuts.is_empty() {
            return;
        }
        let cut = self.cut_bodies(
            |b| {
                let id = b.id;
                cuts.iter().filter(|c| c.0 == id).flat_map(|(_, centre, d, seed)| b.shatter(*centre, d, *seed)).collect()
            },
            Parting::Loose,
        );
        if let Some(b) = self.blows.last_mut() {
            b.broken += cut as u32;
        }
    }

    /// The blows of this tick's [`Command::Strike`]s: breaks the land where
    /// they fall on it, adds what they do to a body to `cuts`.
    fn land_strikes(&mut self, cuts: &mut Vec<Cut>, w: &mut TickWork) {
        use crate::impact::{Blow, Damage};
        let r = crate::RES;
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
                    let d = Damage::of(energy, m, dir);
                    if !d.is_none() {
                        cuts.push((id, at + dir * (d.crush * 0.4), d, seed));
                    }
                    (m, 0)
                }
                None => {
                    let Some(m) = self.land_near(at, r) else { continue };
                    let d = Damage::of(energy, m, dir);
                    let cells = if d.is_none() { vec![] } else { self.break_land(at + dir * (d.crush * 0.4), &d, seed, -dir * (2.0 / crate::VOXEL_M), w) };
                    (m, cells.len() as u32)
                }
            };
            self.blows.push(Blow { at, energy, material, broken });
        }
    }

    /// What collision `k` of this tick breaks: the land at once, the bodies
    /// through `cuts`.
    fn collide(&mut self, k: i32, collision: &crate::physics::Collision, cuts: &mut Vec<Cut>, w: &mut TickWork) {
        use crate::impact::{local_work, shares, spent, Blow, Damage};
        let r = crate::RES;
        let cm = crate::VOXEL_M;
        let mut hit = collision.hit;
        let Ok(i) = self.bodies.binary_search_by_key(&hit.body, |b| b.id) else { return };
        if self.bodies[i].fall.is_some() {
            return;
        }
        let Some((face, axis, ma)) = collision.on_body(&self.bodies[i]) else { return };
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
                    hit.point = collision.land_point();
                    near(hit.point)
                })
            }
        };
        let Some(mb) = other else { return };
        let (sa, sb) = shares(ma, mb);
        let seed = crate::rng::hash2(crate::rng::hash2(self.tick as u32, hit.body as i32, k), (self.tick >> 32) as i32, 0x1b0e);
        let contact = |m, share, axis| Damage::of(local_work(hit.energy * share, m, hit.spread), m, axis);
        // The two fronts enter opposite sides of the contact.
        let (da, db) = (contact(ma, sa, axis), contact(mb, sb, opposite.1));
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
                let mut work = spent(&crushed);
                if work < hit.energy * sb {
                    let loaded = collision.loaded_cells(&self.bodies[i], &self.world);
                    work += db.spall(&self.world, &loaded, collision.hit.point, hit.energy * sb - work, &mut cells);
                }
                if !cells.is_empty() {
                    let loose = self.apply_land_break(&cells, hit.normal * (0.3 * hit.speed / cm), w);
                    broken = cells.len() as u32;
                    // Of the energy the breaking left, the body keeps
                    // 81% (nine tenths of its speed) and drives the
                    // pieces it broke loose ahead of it with the rest.
                    let left = (hit.energy - work).max(0.);
                    self.rigid.follow_through(&mut self.bodies[i], face, -axis, left * 0.81);
                    let ahead = self.bodies[i].linvel.dot(-hit.normal).max(0.);
                    let weight: f32 = self.bodies[loose.clone()].iter().map(|b| b.mass.mass_kg).sum();
                    let speed = (2. * left * 0.19 / weight.max(f32::EPSILON)).sqrt().min(ahead);
                    self.bodies[loose].iter_mut().for_each(|b| b.linvel -= hit.normal * speed);
                }
            }
            _ => {}
        }
        self.blows.push(Blow { at: hit.point, energy: hit.energy, material: mb, broken });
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
    /// unsupported comes loose. Returns the cells.
    fn break_land(&mut self, centre: Vec3, d: &crate::impact::Damage, seed: u32, away: Vec3, w: &mut TickWork) -> Vec<(IVec3, MaterialId)> {
        let cells = self.land_breaks(centre, d, seed);
        self.apply_land_break(&cells, away, w);
        cells
    }

    fn land_breaks(&self, centre: Vec3, d: &crate::impact::Damage, seed: u32) -> Vec<(IVec3, MaterialId)> {
        crate::impact::broken_cells(|c| self.world.material(c), centre, d, seed, IVec3::MIN / 2, IVec3::MAX / 2)
    }

    /// Take the broken `cells` out of the land. The pieces the cracks part
    /// from it are loose from this tick on: whatever struck must push them
    /// aside, not stop at them until the support search has come round.
    /// Returns where they are in the list of bodies.
    fn apply_land_break(&mut self, cells: &[(IVec3, MaterialId)], away: Vec3, w: &mut TickWork) -> std::ops::Range<usize> {
        let first = self.bodies.len();
        if cells.is_empty() {
            return first..first;
        }
        let cs = self.clear_cells(cells);
        self.fracture(cells, |p| (p, away));
        if self.physics {
            let world = &self.world;
            let solid = |c| world.get(c) == crate::world::Voxel::Unloaded || crate::material::blocks_ray(world.material(c));
            let pieces = crate::impact::freed(solid, cells, 2 * crate::RES);
            let parts: Vec<_> = pieces.iter().map(|p| CellSet::of_runs(&p.iter().map(|&c| (c, 1)).collect::<Vec<_>>())).collect();
            if let Some(cs) = self.publish(Prepared::new(world, &parts)) {
                self.tell_searches(&cs);
                self.water.on_world_change(&cs);
                w.changes.push(cs);
            }
        }
        self.changed(cs, w);
        first..self.bodies.len()
    }

    /// Bodies coming down through the water surface throw water up: the part
    /// of the volume they sweep through the surface this tick, more the
    /// faster they are (none under 0.8 m/s, up to 30 % from 3.8 m/s).
    fn splash(&mut self) {
        let cm = crate::VOXEL_M;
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

    /// Keep an operation for undo and count what it took and gave.
    fn record(&mut self, op_id: u64, cs: &ChangeSet) {
        self.history.insert(op_id, UndoRecord::new(cs));
        if self.history.bytes > self.history.room {
            let undos: crate::fasthash::FastSet<u64> =
                self.queue.iter().filter_map(|c| if let Command::Undo { target, .. } = c.cmd { Some(target) } else { None }).collect();
            self.history.trim(|op| undos.contains(&op));
        }
        for r in cs.runs.iter() {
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

    /// Support check after an edit: a new search starts from it at this
    /// tick's search turn. Detached parts leave the world in one transaction
    /// (one revision) per search and become rigid bodies in the same tick,
    /// so no cell is ever owned twice.
    fn search_support(&mut self, cs: &ChangeSet) {
        let blow = self.felled.take();
        if !self.physics {
            self.parted.extend(blow.map(|b| (b.0, false)));
            return;
        }
        self.tell_searches(cs);
        if self.tick < self.underway && blow.is_none() {
            self.hanging.extend(crate::support::Change::of(cs));
            return;
        }
        let runs = |of: &dyn Fn(&crate::world::CellRun) -> bool| cs.runs.iter().filter(|r| of(r)).map(|r| (r.start, r.len)).collect::<Vec<_>>();
        let solid = crate::material::blocks_ray;
        let removed = crate::support::merge_runs(runs(&|r| solid(r.old) && !solid(r.new)));
        let placed = if self.support_on_place { runs(&|r| !solid(r.old) && solid(r.new)) } else { vec![] };
        if removed.is_empty() && placed.is_empty() {
            self.parted.extend(blow.map(|b| (b.0, false)));
            return;
        }
        let felled = blow.map(|(op, axis, dir)| crate::support::fell::Felled::new(&self.world, &removed, axis, dir, op));
        let mut job = crate::support::SupportJob::new(removed, placed);
        job.felled.extend(felled);
        self.searches.push(Search::new(job, self.tick));
    }

    /// The searches under way hear what changed (see [`crate::support::search`]).
    fn tell_searches(&mut self, cs: &ChangeSet) {
        let flight = self.flight.get_mut().unwrap();
        if self.searches.iter().any(|s| s.job.units > 0) || flight.away() {
            let runs = cs.runs.iter().copied().filter(crate::support::search::solid);
            flight.note(runs, &mut self.searches);
        }
    }

    /// Take back the searches handed to the other thread, older
    /// than any started since.
    fn land_support(&mut self) {
        let flight = self.flight.get_mut().unwrap();
        if flight.away() {
            flight.settle();
            let mut home = std::mem::take(&mut flight.landed);
            home.append(&mut self.searches);
            self.searches = home;
        }
        self.start_builds();
    }

    /// Build the parts of the searches that are done on another
    /// thread, each with the clearing of its cells worked out on the land it
    /// went by (what changed since is written as usual).
    fn start_builds(&mut self) {
        let last = self.flight.get_mut().unwrap().land.clone();
        for s in &mut self.searches {
            if !s.open() || !s.job.done() {
                continue;
            }
            let land = s.past.as_ref().map(|p| &p.land).or(last.as_ref()).expect("the land it looked at").clone();
            let blow = s.job.felled.last().map(|f| f.dir);
            let parts = s.job.take_parts();
            let cells = parts.iter().map(|p| p.len() as u64).sum::<u64>();
            if cells <= PUBLISH_AT_ONCE_CELLS {
                // small: built here, out of the world at this tick's turn
                s.ready = Some(Ready { at: self.tick, parts: Parts::Built(build(&land, &parts, blow)) });
                continue;
            }
            let encode = self.encode_bodies;
            let task = Task::new(move || {
                let mut p = build(&land, &parts, blow);
                if encode {
                    p.encode();
                }
                p
            });
            s.ready = Some(Ready { at: self.tick + publish_delay(cells), parts: Parts::Building(task) });
        }
    }

    /// The search turn: the parts found by the units handed
    /// over at the last tick leave the world, oldest search first.
    fn support_turn(&mut self) -> Vec<ChangeSet> {
        let mut out = vec![];
        let mut i = 0;
        while i < self.searches.len() {
            if self.searches[i].ready.as_ref().is_none_or(|r| r.at > self.tick) {
                i += 1;
                continue;
            }
            let Search { job, ready, past, .. } = self.searches.remove(i);
            self.counters.support_budget_hits += job.budget_hits;
            let mut ready = ready.expect("ready").take();
            if let Some(past) = &past {
                ready.follow(&self.world, &past.since);
            }
            let cuts: Vec<u64> = job.felled.iter().map(|f| f.op).collect();
            // (letting go of all a big search has seen can take a while)
            crate::crew::spawn(move || drop((job, past)));
            let before = self.next_body;
            let loose = self.publish(ready);
            if !cuts.is_empty() {
                let down = self.bodies.iter().rev().take_while(|b| b.id >= before).any(|b| b.fall.is_some());
                self.parted.extend(cuts.into_iter().map(|op| (op, down)));
            }
            if let Some(cs) = loose {
                // (only an older search starts one over, so each gets there)
                let (older, younger) = self.searches.split_at_mut(i);
                // (with none left, nobody asks what the land was)
                if !(older.is_empty() && younger.is_empty() && !self.flight.get_mut().unwrap().away()) {
                    self.flight.get_mut().unwrap().note(cs.runs.iter().copied(), older);
                }
                younger.iter_mut().for_each(|s| s.part_left(&cs.runs));
                out.push(cs);
            }
        }
        out
    }

    /// Hand the searches with this tick's units to another thread, with a
    /// snapshot of the world as it is now.
    fn launch_support(&mut self) {
        let flight = self.flight.get_mut().unwrap();
        if self.searches.is_empty() {
            flight.rest();
        }
        if self.tick + 1 < self.underway {
            // (what was asked before is asked of the land there is then)
            self.searches.iter_mut().filter(|s| s.open() && s.job.units > 0).for_each(Search::start_over);
            return;
        }
        if !self.hanging.is_empty() {
            let seeds = crate::support::Seeds::Work { changes: std::mem::take(&mut self.hanging), on_place: self.support_on_place };
            self.searches.push(Search::new(crate::support::SupportJob::from_seeds(seeds), self.tick));
        }
        // none left to search (only parts being built): no hand-over
        if self.searches.iter().any(Search::open) {
            crate::support::search::queue_up(&mut self.searches);
            flight.launch(std::mem::take(&mut self.searches), self.world.snapshot(), SUPPORT_SLICE);
        }
    }

    /// Take the parts out of the world: crumbs crumble, bodies start moving.
    fn publish(&mut self, ready: Prepared) -> Option<ChangeSet> {
        if ready.cells == 0 {
            return None;
        }
        for part in &ready.crumbs {
            if part.len() > 8 * TINY_PART_CELLS {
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
        let first = self.next_body;
        for part in ready.bodies {
            for Loose { body, collider, gpu } in self.whole_parts(part) {
                self.counters.detached_clusters += 1;
                self.counters.detached_cells += body.solid as u64;
                if body.fall.is_some() {
                    // a felled trunk is the wood of the blow that brought it down
                    for (m, n) in body.material_counts().into_iter().filter(|c| !crate::material::is_foliage(c.0)) {
                        Self::count(&mut self.taken, m, n as i64);
                    }
                }
                self.fire.detach(&body);
                if let Some(c) = collider {
                    self.rigid.set_ready(body.id, c.0, c.1);
                }
                if let Some(g) = gpu {
                    self.ready_bricks.insert(body.id, g);
                }
                self.bodies.push(body);
            }
        }
        let cs = ChangeSet { runs: ready.clear.into(), ..self.world.apply_patches(ready.write) };
        debug_assert_eq!(cs.cells_changed as u64, ready.cells);
        self.start_falls(first, ready.blow);
        Some(cs)
    }

    /// A part as the bodies it is in once it has lost what was taken out of
    /// it since it was built, each with its collider (made for a revision)
    /// and its bricks if they still do.
    fn whole_parts(&mut self, part: crate::support::parts::Part) -> Vec<Loose> {
        let crate::support::parts::Part { mut body, collider, gpu, lost } = part;
        body.id = self.next_body;
        self.next_body += 1;
        let made = (collider, body.revision);
        if lost.is_empty() {
            return vec![Loose { body, collider: Some(made), gpu }];
        }
        let (motion, fall) = (body.motion(), body.fall);
        let mut parts = body.into_parts_on(&lost, motion, &mut self.next_body, crate::RES);
        if parts.len() == 1 && parts[0].edit_bounds.is_some_and(|e| e.0 == made.1) {
            // (in its old frame)
            let mut one = parts.remove(0);
            one.fall = fall;
            return vec![Loose { body: one, collider: Some(made), gpu }];
        }
        let mut out = vec![];
        for mut b in parts {
            if crumbles(b.solid, b.solid_cells().map(|c| c.1)) {
                let cells: Vec<(IVec3, MaterialId)> = b.solid_cells().collect();
                let at = cells.iter().fold(Vec3::ZERO, |a, c| a + b.to_world(c.0.as_vec3() + Vec3::splat(0.5))) / cells.len().max(1) as f32;
                self.crumble(at, Vec3::ZERO, cells.iter().map(|c| c.1));
                continue;
            }
            (b.linvel, b.angvel) = (Vec3::ZERO, Vec3::ZERO);
            crate::support::parts::set_off(&mut b);
            out.push(Loose { body: b, collider: None, gpu: None });
        }
        out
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
    /// and small twigs that lie about rot away.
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
                    shed.push((at, motion.at(at) * (0.4 / crate::VOXEL_M), m, n));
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
                let m = b.solid_cells().next().map_or(AIR, |c| c.1);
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
        let record = |s: &Search| SupportRecord {
            seeds: if s.job.of_work() { vec![] } else { s.job.seeds().cells() },
            felled: s.job.felled.clone(),
            units: s.job.units,
            ready: s.ready.is_some(),
            publish_at: s.ready.as_ref().map_or(0, |r| r.at),
            since: s.past.as_ref().map_or(vec![], |p| p.since.clone()),
            work: s.job.work(),
        };
        let mut all: Vec<_> = flight.landed.iter().chain(&self.searches).map(record).collect();
        if !self.hanging.is_empty() {
            let work = Some(crate::support::WorkRecord { changes: self.hanging.clone(), on_place: true, known: 0, going_on: true });
            all.push(SupportRecord { seeds: vec![], felled: vec![], units: 0, ready: false, publish_at: 0, since: vec![], work });
        }
        all
    }

    /// Put back a search from a checkpoint: re-run its recorded units on the
    /// loaded world, as it was before the changes `since`, which rebuilds
    /// exactly the state it was saved in, and
    /// make its parts ready again if they were (to leave the world at the
    /// search turn of tick `publish_at` or the first after it).
    pub fn restore_support_job(&mut self, r: SupportRecord) {
        let SupportRecord { seeds, felled, units, ready, publish_at, since, work } = r;
        let mut known = 0;
        let seeds = if let Some(work) = work {
            if work.going_on {
                self.hanging = work.changes;
                return;
            }
            known = work.known;
            crate::support::Seeds::Work { changes: work.changes, on_place: work.on_place }
        } else {
            crate::support::Seeds::Cells(seeds)
        };
        let mut land = self.world.snapshot();
        for r in since.iter().rev() {
            land.write_runs(&[(r.start, r.len, r.old)]);
        }
        let mut job = crate::support::SupportJob::from_seeds(seeds);
        job.go_through(known);
        let blow = felled.last().map(|f| f.dir);
        job.felled = felled;
        job.run(&land, if ready { u64::MAX } else { units });
        let ready = (ready && job.done()).then(|| {
            let built = crate::crew::run(|| build(&land, &job.take_parts(), blow));
            Ready { at: publish_at, parts: Parts::Built(built) }
        });
        let past = (!since.is_empty()).then(|| Past { land: land.into(), since });
        self.searches.push(Search { job, since: self.tick, ready, past });
        self.flight.get_mut().unwrap().land.get_or_insert_with(|| self.world.snapshot().into());
    }

    /// A dig also removes body cells inside the brush; bodies that fall apart
    /// are split, each part inheriting the parent's motion at its own COM.
    fn carve_bodies(&mut self, shape: &EditShape) {
        self.cut_bodies(|b| b.carve(shape), Parting::Loose);
    }

    /// Take the cells `cut` picks out of each body; returns how many.
    fn cut_bodies(&mut self, cut: impl Fn(&mut crate::body::VoxelBody) -> Vec<(IVec3, MaterialId)>, parting: Parting) -> u64 {
        let before = self.counters.body_cells_dug;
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
                (at, motion.at(at) / crate::VOXEL_M)
            });
            // the parts keep to the collider blocks of the whole
            let parent = b.id;
            let first = out.len();
            let mut parts = b.into_parts_on(&removed, motion, &mut self.next_body, crate::RES);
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
                if !crumbles(p.solid, p.solid_cells().map(|c| c.1)) {
                    out.push(p);
                    continue;
                }
                let cells: Vec<(IVec3, MaterialId)> = p.solid_cells().collect();
                let at = cells.iter().fold(Vec3::ZERO, |a, c| a + p.to_world(c.0.as_vec3() + Vec3::splat(0.5))) / cells.len().max(1) as f32;
                let vel = p.linvel / crate::VOXEL_M;
                self.crumble(at, vel, cells.iter().map(|c| c.1));
            }
            self.fire.repartition(parent, &out[first..]);
        }
        out.sort_by_key(|b| b.id);
        self.bodies = out;
        self.counters.body_cells_dug - before
    }

    // Sample actual cut faces in storage order, including the ends of
    // long objects. Cosmetic events never count as detached bodies.
    fn fracture(&mut self, cells: &[(IVec3, MaterialId)], pose: impl Fn(Vec3) -> (Vec3, Vec3)) {
        let stride = cells.len().div_ceil(12).max(1);
        for batch in cells.chunks(stride) {
            let (p, material) = batch[batch.len() / 2];
            let (at, vel) = pose(p.as_vec3() + Vec3::splat(0.5));
            self.record_chips(at, vel + Vec3::Y * (1.15 / crate::VOXEL_M), material, batch.len() as u32);
        }
    }

    /// Note a tiny part that crumbled away at `at` (global cells).
    fn crumble(&mut self, at: Vec3, vel: Vec3, materials: impl Iterator<Item = MaterialId>) {
        let cells = self.chips(at, vel, materials);
        self.counters.crumbled_parts += 1;
        self.counters.crumbled_cells += cells as u64;
    }

    /// Chips of these materials fly off at `at`; returns how many cells.
    fn chips(&mut self, at: Vec3, vel: Vec3, materials: impl Iterator<Item = MaterialId>) -> u32 {
        let mut counts: Vec<(MaterialId, u32)> = vec![];
        for m in materials {
            match counts.iter_mut().find(|c| c.0 == m) {
                Some(c) => c.1 += 1,
                None => counts.push((m, 1)),
            }
        }
        let cells: u32 = counts.iter().map(|c| c.1).sum();
        let material = counts.iter().max_by_key(|c| c.1).map_or(AIR, |c| c.0);
        self.record_chips(at, vel, material, cells);
        cells
    }

    fn record_chips(&mut self, at: Vec3, vel: Vec3, material: MaterialId, cells: u32) {
        self.crumb_serial += 1;
        if self.crumbs.len() == MAX_CRUMBS {
            self.crumbs.remove(0);
        }
        self.crumbs.push(Crumb { serial: self.crumb_serial, at, vel, material, cells });
    }

    /// Crouch, or stand up when neither the grid nor a body is in the way.
    pub fn player_crouch(&self, pl: &mut crate::player::Player, want: bool) {
        self.player_crouch_in(&self.world, pl, want);
    }

    /// Crouch using the terrain currently loaded around the walker.
    pub fn player_crouch_in(&self, world: &World, pl: &mut crate::player::Player, want: bool) {
        pl.crouch(world, &|a, b| self.rigid.body_in_box(a, b).is_some(), want);
    }

    /// Move the walking player one frame: the grid and the moving bodies
    /// both block it, and a body it stands on carries it along (its velocity
    /// at the player's feet, rotation included). The player does not push
    /// bodies.
    pub fn player_step(&self, pl: &mut crate::player::Player, wish: Vec3, jump: bool, dt: f32) {
        self.player_step_in(&self.world, pl, self.current_on(pl), wish, jump, dt);
    }

    /// The current on a player who is in it to the waist or deeper, m/s. It
    /// waits for the water ([`Sim::water_ready`]).
    pub fn current_on(&self, pl: &crate::player::Player) -> Vec3 {
        let tall = crate::player::HEIGHT;
        let wet = [0.25, 0.5, 0.75]
            .map(|k| pl.pos + Vec3::Y * (k * tall))
            .into_iter()
            .filter(|p| crate::material::is_water(self.world.material(p.floor().as_ivec3())));
        wet.map(|p| self.water.current(&self.world, p)).sum::<Vec3>() / 3.0
    }

    /// Is the water back from the turn it has on other threads?
    pub fn water_ready(&mut self) -> bool {
        self.water.back()
    }

    /// Move against the walker's local terrain and the simulation's bodies,
    /// with the `current` on it.
    pub fn player_step_in(&self, world: &World, pl: &mut crate::player::Player, current: Vec3, wish: Vec3, jump: bool, dt: f32) {
        // the bodies a step can meet, wherever it ends
        let (a, b) = pl.body_box();
        let reach = Vec3::splat(b.y - a.y + ((pl.vel.abs() + wish.abs()) * dt).length() + 1.0 / crate::VOXEL_M);
        let near = self.rigid.bodies_near(a - reach, b + reach);
        let among = |a: Vec3, b: Vec3| self.rigid.which_in_box(near.iter().copied(), a, b);
        let extra = |a: Vec3, b: Vec3| among(a, b).is_some();
        let (fa, fb) = pl.feet_box();
        if let Some(b) = among(fa, fb).and_then(|id| self.bodies.iter().find(|b| b.id == id)) {
            let cm = crate::VOXEL_M;
            let r = (pl.pos - b.com_world()) * cm;
            let v = (b.linvel + b.angvel.cross(r)) / cm; // cells/s
            let np = pl.pos + v * dt;
            if !pl.collides_at(world, np) {
                pl.pos = np;
            }
        }
        if current.length_squared() > 1e-4 {
            let v = current.with_y(0.0) * (CURRENT_CARRY / crate::VOXEL_M);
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
        let r = crate::RES as f32;
        let (lo, hi) = pl.body_box();
        let reach = dir * 0.4 * r; // 4 cm ahead
        let probe = (lo + reach + Vec3::Y * (crate::player::STEP_UP_BODY as f32 + 0.1), hi + reach);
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
        let speed = wish.length() * crate::VOXEL_M;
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
            h = h.rotate_left(11) ^ j.digest();
        }
        h
    }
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

/// A deterministic sample: a quarry scene with digs and placements, at
/// heights round `base_y`.
pub fn sample_commands(seed: u64, n: usize, area: IVec3, base_y: i32) -> Vec<TimedCommand> {
    let mut rng = crate::rng::Rng::new(seed);
    (0..n)
        .map(|i| {
            let c = IVec3::new(rng.range_i32(8, area.x - 8), base_y + rng.range_i32(-10, 10) * crate::RES, rng.range_i32(8, area.z - 8));
            let dig = !rng.next_u32().is_multiple_of(3);
            TimedCommand {
                tick: (i as u64) * 3,
                seq: 0,
                cmd: Command::Edit {
                    op_id: i as u64 + 1,
                    shape: EditShape::Sphere { center: c, radius: (2.0 + rng.f32() * 4.0) * crate::RES as f32 },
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
    use crate::replay::{parse_replay, write_replay};
    use crate::scene::{block, dm};
    use crate::RES;

    /// Cells of a cubic decimetre.
    const DM3: usize = (RES * RES * RES) as usize;

    fn small() -> GenParams {
        GenParams { chunks: dm(3, 6, 3), ..Default::default() }
    }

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

    /// The same record gives the same integer digest.
    #[test]
    fn same_record_same_digest() {
        let p = small();
        let cmds = sample_commands(7, 150, p.chunks * 32, 110 * RES);
        let d: Vec<u64> = (0..2).map(|_| run_headless(generate_world(&p), &cmds, 600).digest()).collect();
        assert_eq!(d[0], d[1]);
    }

    /// 30 Hz vs 144 Hz presentation → same applied order and tick count.
    #[test]
    fn variable_presentation_same_ticks() {
        let p = small();
        let cmds = sample_commands(3, 40, p.chunks * 32, 110 * RES);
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
        let n = 8 * TINY_PART_CELLS;
        // three rows side by side, a twig in the middle one
        let mut world = World::with_chunks(IVec3::new(n as i32 / crate::world::CHUNK + 1, 1, 1));
        let row = |z: i32, n: usize| (0..n as i32).map(move |x| (IVec3::new(x, 0, z), LEAVES)).collect::<Vec<_>>();
        let mut rows = [row(0, n), row(2, n), row(4, n + 1)];
        rows[1][0].1 = LOG;
        rows.iter().for_each(|cells| drop(world.write_cells(cells)));
        let parts = rows.each_ref().map(|cells| CellSet::of_runs(&cells.iter().map(|c| (c.0, 1)).collect::<Vec<_>>()));
        let ready = Prepared::new(&world, &parts);
        assert_eq!(ready.crumbs, [rows[0].clone(), rows[2].clone()]);
        assert_eq!(ready.bodies.len(), 1);
        assert_eq!(ready.clear.iter().map(|c| c.len as usize).sum::<usize>(), 3 * n + 1);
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
        let mut w = World::with_chunks(dm(6, 6, 6));
        w.fill_box(IVec3::ZERO, dm(192, 8, 192), crate::material::ids::STONE);
        w.fill_box(dm(92, 8, 92), dm(100, 150, 100), crate::material::ids::LOG);
        let mut sim = Sim::new(w);
        sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: dm(90, 12, 90), max: dm(102, 14, 102) }, material: crate::world::AIR });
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
            let mut w = World::with_chunks(dm(2, 2, 2));
            w.fill_box(IVec3::ZERO, dm(64, 16, 64), WATER);
            w.fill_box(IVec3::ZERO, dm(64, 2, 64), STONE);
            w
        };
        let mut sim = Sim::new(make());
        let mut board = crate::prefab::Prefab::new(dm(12, 2, 6));
        board.cells.fill(PLANKS);
        let prefab = std::sync::Arc::new(board);
        for (op_id, y) in [(1, 0), (2, 19), (3, 19), (2, 19)] {
            sim.submit(Command::Launch { op_id, at: dm(22, y, 22), prefab: prefab.clone() });
        }
        for _ in 0..120 {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 1);
        assert_eq!(sim.counters.commands_rejected, 2);
        assert_eq!(sim.counters.commands_duplicate, 1);
        assert!(sim.water_forces[0].submerged > 0.0);
        let id = sim.bodies[0].id;
        sim.submit(Command::Crosscut { body: id, local: dm(5, 0, 2) });
        for _ in 0..30 {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 2);
        assert_eq!(
            sim.bodies.iter().map(|b| b.solid).sum::<usize>(),
            (12 * RES - 1) as usize * (2 * RES * 6 * RES) as usize,
            "a cut takes one cell of the length"
        );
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
            let mut w = World::with_chunks(dm(4, 4, 4));
            w.fill_box(IVec3::ZERO, dm(128, 8, 128), STONE);
            w.fill_box(dm(60, 8, 60), dm(64, 40, 64), LOG);
            w.fill_box(dm(50, 40, 50), dm(74, 42, 74), PLANKS);
            w
        };
        let mut sim = Sim::new(make());
        let crate_cells: Vec<(IVec3, MaterialId)> = block(dm(3, 3, 3), PLANKS).iter().map(|c| (c.0 + dm(70, 8, 61), PLANKS)).collect();
        let before = sim.world.content_hash();
        sim.submit(Command::Explode { op_id: 1, center: dm(62, 10, 62), radius: 6.0 * RES as f32 });
        sim.step();
        // the post is cut, so the deck and the post above the cut come loose
        assert_eq!(sim.world.material(dm(61, 10, 61)), AIR);
        assert_eq!(sim.world.material(dm(62, 2, 62)), STONE, "stone under a small blast stays");
        for _ in 0..30 {
            sim.step();
        }
        assert!(sim.bodies.iter().any(|b| b.solid > 600 * DM3), "the deck fell: {:?}", sim.bodies.iter().map(|b| b.solid).collect::<Vec<_>>());

        // replay from the log
        let again = run_headless(make(), &parse_replay(&write_replay(&sim.log)).unwrap(), sim.tick);
        assert_eq!(again.digest(), sim.digest());

        // undo puts the blown cells back
        let mut sim = Sim::new(make());
        sim.submit(Command::Explode { op_id: 1, center: dm(30, 7, 30), radius: 5.0 * RES as f32 });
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
        sim.submit(Command::Explode { op_id: 1, center: dm(66, 9, 62) + RES / 2, radius: 3.0 * RES as f32 });
        for _ in 0..20 {
            sim.step();
        }
        let b = sim.bodies.iter().find(|b| b.id == id).expect("the crate is still whole");
        assert!(b.pos.x > x0 + 2.0 * RES as f32, "crate moved from {x0} to {}", b.pos.x);
    }

    /// A cast larger than a prefab may be, at an angle to the grid: it digs
    /// and fills in one tick, one undo puts all of it back, taking it down
    /// leaves what was cut away since, and a log of it plays again.
    #[test]
    fn a_raised_cast_is_undone_razed_and_replayed() {
        use crate::cast::Cast;
        use crate::material::ids;
        use crate::world::{BRICK, CELLS_PER_BRICK};
        let flat = || {
            let mut w = World::with_chunks(IVec3::new(12, 2, 12) * RES);
            w.fill_box(IVec3::ZERO, dm(384, 20, 384), ids::DIRT);
            Sim::new(w)
        };
        let mut sim = flat();
        let before = sim.world.content_hash();
        // a wall 40 m long on a foundation 40 cm deep
        let bricks: Vec<IVec3> = (0..290).flat_map(|z| (16..44).flat_map(move |y| (z - 4..=z + 4).map(move |x| IVec3::new(x + 5, y, z)))).collect();
        let cast = std::sync::Arc::new(Cast::draw(&bricks, |b, out| {
            for i in 0..CELLS_PER_BRICK as i32 {
                let l = IVec3::new(i % BRICK, i / BRICK % BRICK, i / (BRICK * BRICK));
                let p = b * BRICK + l;
                let off = (p.x - p.z - 5 * RES).abs();
                if off < 2 * RES {
                    out.set(l, if p.y < 20 * RES { ids::STONE } else { ids::BRICK });
                } else if off < 3 * RES && p.y >= 16 * RES {
                    out.clear(l);
                }
            }
        }));
        let (filled, cut) = cast.count();
        let box_of = cast.bounds().1 - cast.bounds().0;
        assert!((box_of.x * box_of.y * box_of.z) as usize > 4 * crate::prefab::MAX_CELLS && filled > 0 && cut > 0);
        sim.submit(Command::Raise { op_id: 1, cast: cast.clone() });
        sim.step();
        let at = |x, y, z| dm(x, y, z) + IVec3::splat(RES / 2);
        assert_eq!([18, 30, 43].map(|y| sim.world.material(at(105, y, 100))), [ids::STONE, ids::BRICK, ids::BRICK]);
        assert_eq!(sim.world.material(at(107, 18, 100)), AIR, "a trench beside it");
        assert_eq!(sim.world.material(at(110, 18, 100)), ids::DIRT);
        sim.submit(Command::Raise { op_id: 1, cast: cast.clone() }); // duplicate id
        sim.submit(Command::Undo { op_id: 2, target: 1 });
        sim.step();
        assert_eq!(sim.world.content_hash(), before, "one undo puts all of it back");
        sim.submit(Command::Undo { op_id: 3, target: 2 });
        sim.submit(Command::Edit { op_id: 4, shape: EditShape::Box { min: dm(100, 30, 100), max: dm(110, 32, 102) }, material: ids::PLANKS });
        sim.submit(Command::Raze { op_id: 5, cast: cast.clone() });
        sim.step();
        assert_eq!(sim.world.material(at(105, 28, 100)), AIR);
        assert_eq!(sim.world.material(at(105, 30, 100)), ids::PLANKS, "what was put in its place stays");
        assert_eq!(sim.world.material(at(105, 18, 100)), AIR);

        let text = crate::replay::write_replay(&sim.log);
        let log = crate::replay::parse_replay(&text).unwrap();
        assert_eq!(log, sim.log);
        let casts: Vec<_> =
            log.iter().filter_map(|c| if let Command::Raise { cast, .. } | Command::Raze { cast, .. } = &c.cmd { Some(cast) } else { None }).collect();
        assert!(casts.len() == 3 && casts.windows(2).all(|w| std::sync::Arc::ptr_eq(w[0], w[1])), "written and kept once");
        let mut again = flat();
        for c in &log {
            while again.tick < c.tick {
                again.step();
            }
            again.submit(c.cmd.clone());
        }
        again.step();
        assert_eq!(again.world.content_hash(), sim.world.content_hash());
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
        // taken down: all of it but the cell that was changed since
        let foot = placed.iter().map(|p| p.0).min_by_key(|c| c.y).unwrap();
        sim.submit(Command::Edit { op_id: 3, shape: crate::world::EditShape::Cell(foot), material: BRICK });
        sim.submit(Command::Unstamp { op_id: 4, at, prefab: p.clone() });
        sim.step();
        assert!(placed.iter().all(|&(c, _)| sim.world.material(c) == if c == foot { BRICK } else { AIR }));
        let again = run_headless(make(), &parse_replay(&write_replay(&sim.log)).unwrap(), sim.tick);
        assert_eq!(again.digest(), sim.digest());
        // and back in three steps
        for (op_id, target) in [(5, 4), (6, 3), (7, 1)] {
            sim.submit(Command::Undo { op_id, target });
            sim.step();
            assert_eq!(sim.world.material(foot), [BRICK, LOG, AIR][op_id as usize - 5]);
        }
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
            let mut w = World::with_chunks(dm(4, 4, 4));
            w.fill_box(IVec3::ZERO, dm(128, 8, 128), DIRT);
            w
        };
        let mut sim = Sim::new(make());
        let mut sprout = Prefab::new(dm(3, 6, 3));
        sprout.fill_box(dm(1, 0, 1), dm(2, 4, 2), LOG);
        sprout.fill_box(dm(0, 4, 0), dm(3, 6, 3), LEAVES);
        let at = dm(40, 8, 40);
        sim.submit(Command::Stamp { op_id: 1, at, prefab: std::sync::Arc::new(sprout.clone()) });
        // a wall right beside it, and a leaf of it picked
        sim.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: dm(43, 8, 38), max: dm(44, 20, 46) }, material: STONE });
        sim.step();
        sim.submit(Command::Edit { op_id: 3, shape: EditShape::Box { min: at + dm(0, 5, 0), max: at + dm(1, 6, 1) }, material: AIR });
        sim.step();
        let mut tree = Prefab::new(dm(9, 14, 9));
        tree.fill_box(dm(4, 0, 4), dm(5, 9, 5), LOG);
        tree.fill_box(dm(0, 9, 0), dm(9, 14, 9), LEAVES);
        let into = Growth::Shape { at: at - dm(3, 0, 3), prefab: std::sync::Arc::new(tree) };
        sim.submit(Command::Grow { op_id: 4, at, from: std::sync::Arc::new(sprout), into });
        sim.step();
        assert!(sim.taken.is_empty(), "{:?}", sim.taken);
        let m = |p: IVec3| sim.world.material(p);
        assert_eq!(m(at + dm(1, 4, 1)), LOG, "the trunk thickened through the old crown");
        assert_eq!(m(at + dm(0, 5, 0)), AIR, "the old crown cleared");
        assert_eq!(m(at + dm(2, 4, 2)), AIR);
        assert_eq!(m(at + dm(1, 11, 1)), LEAVES, "the new crown");
        assert_eq!(m(dm(43, 18, 40)), STONE, "the wall stays");
        assert_eq!(m(dm(44, 18, 40)), LEAVES, "the crown goes round it");
        assert!(sim.bodies.is_empty());
        // and on into a grown birch, a slice of rows a tick from the roots up
        let base = at + dm(1, 0, 1) + dm(40, 0, 0);
        let tree = crate::flora::grown(crate::flora::Grown::Birch, 5);
        let mut op = 5;
        for y in (tree.lo.y..tree.hi.y).step_by(32) {
            let into = Growth::Tree { kind: crate::flora::Grown::Birch, seed: 5, base, rows: [y, y + 32] };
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
        let p = GenParams { chunks: dm(3, 6, 3), trees: false, bridge: false, ..Default::default() };
        let mut live = Sim::new(generate_world(&p));
        // a pillar standing on the ground with a deck on top; then cut the pillar
        let g = crate::gen::column(&p, 42 * RES, 42 * RES).0 / RES;
        live.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: dm(40, g, 40), max: dm(44, g + 40, 44) }, material: LOG });
        live.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: dm(30, g + 40, 30), max: dm(54, g + 43, 54) }, material: PLANKS });
        for _ in 0..5 {
            live.step();
        }
        assert_eq!(live.counters.detached_clusters, 0);
        live.submit(Command::Edit { op_id: 3, shape: EditShape::Box { min: dm(39, g + 10, 39), max: dm(45, g + 13, 45) }, material: AIR });
        // stop mid-fall: the body is still moving when we "save"
        while live.bodies.is_empty() {
            live.step();
            assert!(live.tick < 60, "the cut part should fall");
        }
        let text = write_replay(&live.log);
        let cmds = parse_replay(&text).unwrap();
        let loaded = run_headless(generate_world(&p), &cmds, live.tick);
        assert_eq!(loaded.tick, live.tick);
        assert_eq!(loaded.world.revision, live.world.revision);
        assert_eq!(loaded.digest(), live.digest());
        assert_eq!(loaded.bodies.len(), live.bodies.len());
    }

    /// The records of undo have the cells that changed, much smaller.
    #[test]
    fn undo_keeps_the_cells_in_little_room() {
        let mut w = World::new();
        w.ensure_chunk(IVec3::ZERO);
        w.ensure_chunk(IVec3::new(1, 0, 0));
        w.apply_edit(1, EditShape::Box { min: IVec3::new(0, 0, 0), max: IVec3::new(64, 20, 32) }, 1);
        let (_, cs) = w.apply_edit(2, EditShape::Sphere { center: IVec3::new(30, 15, 16), radius: 9.5 }, 0);
        let mut cells: Vec<_> = cs.cells().collect();
        assert!(cells.len() > 1000);
        let runs = UndoRecord::new(&cs);
        let swaps = runs.swaps();
        let mut found: Vec<_> = swaps.iter().flat_map(|s| crate::bits::cells(s.cells).map(|c| (s.brick * 8 + c, s.old, s.new)).collect::<Vec<_>>()).collect();
        cells.sort_unstable_by_key(|c| c.0.to_array());
        found.sort_unstable_by_key(|c| c.0.to_array());
        assert_eq!(found, cells);
        let cell_bytes = std::mem::size_of_val(&cells[..]);
        println!("undo: {} cells, {cell_bytes} bytes as cells, {} as runs", cells.len(), runs.bytes());
        for kept in [&runs, &UndoRecord::Bricks(swaps)] {
            assert!(kept.bytes() * 4 < cell_bytes);
        }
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
        let undo = UndoRecord::new(&cs);
        let cells: Vec<_> = cs.cells().filter(|(p, _, m)| w.material(*p) == *m).map(|(p, old, _)| (p, old)).collect();
        assert!(cells.len() < cs.cells().count() && cells.len() > 10000);
        let mut found: Vec<_> =
            undo.restorable(&w).iter().flat_map(|p| crate::bits::cells(p.cells).map(|c| (p.brick * 8 + c, p.material)).collect::<Vec<_>>()).collect();
        let mut cells = cells;
        found.sort_unstable_by_key(|c| c.0.to_array());
        cells.sort_unstable_by_key(|c| c.0.to_array());
        assert_eq!(found, cells);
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
        let p = GenParams { chunks: dm(3, 6, 3), trees: false, bridge: false, ..Default::default() };
        let mut sim = Sim::new(generate_world(&p));
        let before = sim.world.content_hash();
        // a dry spot well above the water level (water would flow into the hole and
        // legitimately keep the undo from restoring the exact old content)
        let (x, z, g) = (10..86)
            .flat_map(|x| (10..86).map(move |z| (x, z)))
            .map(|(x, z)| (x * RES, z * RES, crate::gen::column(&p, x * RES, z * RES).0))
            .find(|&(_, _, g)| g > p.wl() + 20 * RES)
            .expect("dry column");
        sim.submit(Command::Edit { op_id: 1, shape: EditShape::Sphere { center: IVec3::new(x, g, z), radius: 7.0 * RES as f32 }, material: 0 });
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

    /// Optional rule: unsupported placed builds fall; default keeps them (sandbox).
    #[test]
    fn support_on_place_option() {
        use crate::material::ids::*;
        let p = GenParams { chunks: dm(3, 8, 3), trees: false, bridge: false, ..Default::default() };
        let g = crate::gen::column(&p, 48 * RES, 48 * RES).0 / RES;
        let float = EditShape::Box { min: dm(46, g + 30, 46), max: dm(50, g + 33, 50) };
        for on in [false, true] {
            let mut sim = Sim::new(generate_world(&p));
            sim.support_on_place = on;
            sim.submit(Command::Edit { op_id: 1, shape: float, material: PLANKS });
            for _ in 0..240 {
                sim.step();
            }
            let still_up = sim.world.material(dm(47, g + 31, 47)) == PLANKS;
            assert_eq!(still_up, !on, "support_on_place = {on}");
        }
    }

    const TOP: i32 = 200;
    const DECK: u64 = 88 * 88 * 4;
    /// Cells of one 2 × 2 pillar between the cut and the deck.
    const STUB: u64 = 2 * 2 * 19;

    /// Where the ground of [`deck_scene`] ends.
    const GROUND: i32 = 8;

    /// An 88 × 88 plank deck on 2 × 2 log pillars: its support search needs
    /// about two ticks' worth of work.
    fn deck_scene(legs: &[(i32, i32)]) -> (GenParams, Sim) {
        use crate::material::ids::*;
        let p = GenParams { chunks: IVec3::new(3, 8, 3), scene: crate::gen::Scene::Stored, ..Default::default() };
        let mut w = World::with_chunks(p.chunks);
        w.fill_box(IVec3::ZERO, IVec3::new(96, GROUND, 96), STONE);
        for &(x, z) in legs {
            w.fill_box(IVec3::new(x, GROUND, z), IVec3::new(x + 2, TOP, z + 2), LOG);
        }
        w.fill_box(IVec3::new(4, TOP, 4), IVec3::new(92, TOP + 4, 92), PLANKS);
        let mut sim = Sim::new(w);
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
        let (_, mut sim) = deck_scene(&[(47, 47)]);
        cut(&mut sim, 200, (47, 47));
        sim.step();
        assert!(!sim.support_jobs().is_empty());
        sim.submit(Command::Edit { op_id: 201, shape: EditShape::Box { min: IVec3::new(80, GROUND, 20), max: IVec3::new(82, TOP, 22) }, material: LOG });
        for _ in 0..30 {
            sim.step();
        }
        assert_eq!(sim.counters.detached_clusters, 0);
        assert_eq!(deck_cell(&sim), PLANKS);
    }

    /// Blow after blow into what is coming loose does not keep it up: it
    /// falls when it would have, less what was taken out of it, and no cell
    /// is lost or there twice. The same if a save is made on the way.
    #[test]
    fn blows_do_not_hold_up_what_is_coming_loose() {
        use crate::material::ids::*;
        // `every`: a hole in the deck and in the stump so many ticks apart
        let run = |every: Option<u64>, wide: bool| {
            let (p, mut sim) = deck_scene(&[(47, 47)]);
            let mut whole = DECK + STUB;
            if wide {
                let more = EditShape::Box { min: IVec3::new(4, TOP + 4, 4), max: IVec3::new(92, TOP + 8, 92) };
                sim.submit(Command::Edit { op_id: 101, shape: more, material: PLANKS });
                sim.step();
                whole += DECK;
            }
            cut(&mut sim, 200, (47, 47));
            let (from, mut fell, mut holes) = (sim.tick, None, 0);
            let mut again: Option<Sim> = None;
            while sim.tick < from + 60 {
                let due = every.filter(|n| (sim.tick - from) % n == 1);
                if let Some(n) = due.map(|n| (sim.tick - from) / n).filter(|&n| n < 20 && fell.is_none()) {
                    let at = IVec3::new(8 + 4 * n as i32, TOP, 10);
                    for (k, min, max) in [(0, at, at + IVec3::new(2, 12, 2)), (1, IVec3::new(47, 60 - n as i32, 47), IVec3::new(49, 61 - n as i32, 49))] {
                        sim.submit(Command::Edit { op_id: 300 + 2 * n + k, shape: EditShape::Box { min, max }, material: crate::world::AIR });
                    }
                    holes += if wide { 32 } else { 16 };
                }
                if sim.tick == from + 4 {
                    again = Some(crate::save::read_checkpoint(&crate::save::write_checkpoint(&sim, &p)).unwrap().0);
                } else if let Some(again) = &mut again {
                    // (a save has no commands that are yet to come)
                    let coming: Vec<_> = sim.queue.iter().filter(|c| c.tick == sim.tick).cloned().collect();
                    coming.into_iter().for_each(|c| again.submit_timed(c));
                }
                sim.step();
                if let Some(again) = again.as_mut().filter(|a| a.tick < sim.tick) {
                    again.step();
                    assert_eq!((again.digest(), again.world.content_hash()), (sim.digest(), sim.world.content_hash()), "tick {}", sim.tick);
                }
                if sim.counters.detached_cells > 0 {
                    fell.get_or_insert(sim.tick - from);
                }
            }
            let (left, inside) = (sim.counters.detached_cells, sim.bodies.iter().map(|b| b.solid as u64).sum::<u64>());
            assert!(sim.support_jobs().is_empty(), "{every:?} {wide}");
            assert!(
                left >= whole - holes && inside + sim.counters.crumbled_cells >= whole - holes,
                "{every:?} {wide}: {left} of {whole} less {holes}, {inside} in bodies"
            );
            let solid = |y| (0..96 * 96).filter(|i| sim.world.is_solid(IVec3::new(i % 96, y, i / 96))).count();
            assert_eq!((TOP - 18..TOP + 12).map(solid).sum::<usize>(), 0, "{every:?} {wide}: still up there");
            assert!(left <= whole);
            fell.expect("it fell")
        };
        for wide in [false, true] {
            let quiet = run(None, wide);
            for every in [1, 2, 3, 7] {
                assert!(run(Some(every), wide) <= quiet + 1, "wide {wide}: a blow every {every} ticks, {quiet} without");
            }
        }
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
        // out of the world at the next tick ([`PUBLISH_DELAY`] ticks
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
