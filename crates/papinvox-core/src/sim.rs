//! Runtime: fixed timestep, ordered commands, replay, counters.
//!
//! The core update never touches the window. Commands are ordered by
//! (tick, seq) and can come from a file (replay) or live input.

mod disaster;
mod heap;
mod work;
pub use work::{Coming, WORK_SHARE};

use crate::crew::Task;
use crate::material::{is_empty, is_water};
use crate::support::parts::{Parts, Prepared, Ready};
use crate::support::search::{build, Flight, Past, Search};
use crate::support::CellSet;
use crate::world::{ChangeSet, EditShape, EditStatus, MaterialId, Patch, World, AIR};
use glam::{IVec3, Vec2, Vec3};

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
    /// that hard would (see [`crate::impact`]), and pushes the body, or
    /// what it parts from the land, as a hammer of 10 kg does.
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
    /// Hang up a cloth (see [`crate::cloth`]). Nothing happens where there is
    /// nothing within a hand's breadth to hang it on.
    Hang {
        op_id: u64,
        hanging: crate::cloth::Hanging,
    },
    /// Cut something out of the cloth that is there: a hole, or a slash. What
    /// that cuts off comes down ([`Sim::scraps`] are what is too small for it).
    Cut(crate::cloth::Cut),
    /// Take cloth `cloth` (an id of [`Sim::cloths`]) down and away.
    TakeDown {
        cloth: u64,
    },
    /// Somebody goes by in this tick who does not take part in the simulation
    /// otherwise: what hangs in the way is pushed aside.
    Brush(crate::cloth::Brush),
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
    /// Nature does something (see [`crate::nature`]).
    Nature(crate::nature::Event),
    /// From now on loads break what is built, or not (see [`crate::strain`]).
    Strain {
        on: bool,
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
            | Command::Hang { op_id, .. }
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
    /// The two sides of the cut touch: it was a crack before.
    Shut,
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
    /// What the solver took to move the bodies in the last tick that had
    /// some, µs, and in all ticks together. The host does not wait for it.
    pub solver_us: u64,
    pub solved_us: u64,
    /// What the cloths took in the last tick, µs.
    pub cloth_us: u64,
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

/// Something big that loses cells on its way out of the land is parted anew on
/// another thread so many times at most; then it has to go as it is.
pub(crate) const PARTED_MOST: usize = 2;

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
    pub(crate) since: Vec<crate::world::Swap>,
    /// How many of them were known each time its parts were parted anew.
    pub parted: Vec<u32>,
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
    pub rigid: crate::crew::Lent<crate::physics::Physics>,
    /// The tick that has begun and whose bodies the solver has.
    open: Option<Open>,
    /// Volumetric water. Its part of a tick may still be under way after
    /// [`Sim::step`]: what asks for it waits then. A frame finds in
    /// [`Sim::sight`] what it needs.
    pub water: crate::crew::Lent<crate::water::Water>,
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
    /// This tick's [`Command::Strike`]s, and what breaks like that by itself:
    /// where, which way, energy, and the push of what strikes there, N s.
    strikes: Vec<(Vec3, Vec3, f32, f32)>,
    /// The pushes of late ones that the land took.
    pub(crate) knocks: Vec<Knock>,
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
    /// Cloths hung up this tick: the operation, and the id of the cloth.
    pub hung: Vec<(u64, u64)>,
    /// What came off them in small pieces, the last [`SCRAPS`] of it.
    pub scraps: std::collections::VecDeque<crate::cloth::Scrap>,
    scrap_serial: u64,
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
    /// The wind, the quakes and all else that goes on by itself.
    pub nature: crate::nature::Nature,
    /// The leaves in the air.
    pub leaves: crate::leaves::Leaves,
    /// What came off in this tick: they let go at the end of it, all at once.
    shaken_off: Vec<crate::leaves::Tuft>,
    /// Curtains, flags and all else that hangs and sways.
    pub cloths: crate::cloth::Cloths,
    /// What crushes the crowns that lie on the ground, by body, while the
    /// solver has them ([`crate::body::VoxelBody::cushion`]).
    crushed: Vec<(u64, Vec<(Vec3, Vec3)>)>,
    /// How what is built bears its loads.
    pub strain: crate::strain::Strain,
    /// Big parts being cut out of the land, oldest first.
    loosening: Vec<disaster::Loosening>,
    /// Clods of a slide on their way back into the ground.
    heaping: Option<heap::Heaping>,
    /// What the wind sees of a revision of a body, m² along each of its axes.
    silhouettes: crate::fasthash::FastMap<u64, (u64, Vec3)>,
    /// The bodies were shaken in the last tick.
    shaken: bool,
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

/// So many scraps of cloth are remembered, for who shows them.
pub const SCRAPS: usize = 1024;
/// What a blast makes of cloth ([`crate::material::Material::hardness`]).
const CLOTH_HARDNESS: f32 = 0.3;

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

/// The same of a body. (A tree has millions of leaves before the first cell
/// of its wood; what it is made of is known.)
pub(crate) fn goes_to_crumbs(b: &crate::body::VoxelBody) -> bool {
    if b.solid > 8 * TINY_PART_CELLS {
        return !b.has_material(|m| !crate::material::is_foliage(m));
    }
    crumbles(b.solid, b.solid_cells().map(|c| c.1))
}

/// Parts of a finished search up to this many cells in all leave the world
/// in the same tick; bigger ones (a felled tree: millions) are built in one
/// tick and taken out of the world in the next.
pub const PUBLISH_AT_ONCE_CELLS: u64 = 50_000;

/// What an edit of more cells than this leaves loose is a question for the
/// other thread from the start.
const GONE_THROUGH: usize = 1_000_000;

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
    /// How the loads on what is built are borne.
    Strain,
    /// The solver, that moves the bodies.
    Bodies,
}

impl Wait {
    /// How many there are.
    pub const COUNT: usize = 6;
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
    /// What it took before `start`, µs.
    before: u64,
    start: std::time::Instant,
    lap: std::time::Instant,
    /// Microseconds per [`Part`].
    us: [u64; 5],
}

impl TickWork {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Self { changes: vec![], oars: vec![], before: 0, start: now, lap: now, us: [0; 5] }
    }

    /// The time since the last lap went to `part`.
    fn lap(&mut self, part: Part) {
        self.us[part as usize] += self.lap.elapsed().as_micros() as u64;
        self.lap = std::time::Instant::now();
    }

    /// Others have their turn now, for whom the host does not wait.
    fn rest(&mut self) {
        self.before = self.spent();
        self.start = std::time::Instant::now();
    }

    fn resume(&mut self) {
        self.start = std::time::Instant::now();
        self.lap = self.start;
    }

    /// The host's time so far, µs.
    fn spent(&self) -> u64 {
        self.before + self.start.elapsed().as_micros() as u64
    }
}

/// A tick half way through.
struct Open {
    work: TickWork,
    /// The solver has the bodies: what they are to who walks among them.
    away: Option<crate::physics::Shells>,
}

/// Who walks within this of the eye meets the bodies while the solver has
/// them, cells.
const SHELLS_REACH: f32 = 30.0 / crate::VOXEL_M;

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
        let runs = Self::Runs(cs.runs());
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

/// Some cells broken off together: where, how they fly, and what they are.
struct Chip {
    at: Vec3,
    vel: Vec3,
    material: MaterialId,
    cells: u32,
}

/// Sample actual cut faces in storage order, including the ends of long
/// objects. Cosmetic events never count as detached bodies.
fn chips_of(cells: &[(IVec3, MaterialId)], pose: impl Fn(Vec3) -> (Vec3, Vec3)) -> Vec<Chip> {
    let batches = cells.chunks(cells.len().div_ceil(12).max(1));
    let chip = |batch: &[(IVec3, MaterialId)]| {
        let (p, material) = batch[batch.len() / 2];
        let (at, vel) = pose(p.as_vec3() + Vec3::splat(0.5));
        Chip { at, vel: vel + Vec3::Y * (1.15 / crate::VOXEL_M), material, cells: batch.len() as u32 }
    };
    batches.map(chip).collect()
}

/// What strikes a blow weighs, kg: a heavy hammer.
const STRIKER_KG: f32 = 10.0;
/// It drives nothing before it faster than this, m/s: what there is more of
/// the blow goes into breaking.
const DRIVES_MS: f32 = 2.0;
/// It pushes so much of a piece that the cracks part from the land, metres to
/// each side of where that is nearest: a brick goes out of the wall straight,
/// and a wall above it is pushed at its foot.
const PUSHES_M: f32 = 0.2;
/// The land hands the push of a blow on to what that parts from it, if this
/// comes off within so many ticks (it takes some to find a large piece).
const HANDED_ON: u64 = 2 * TICK_HZ as u64;

/// The push of a blow that the land took.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Knock {
    pub tick: u64,
    pub at: Vec3,
    pub dir: Vec3,
    /// What is left of it, N s.
    pub push: f32,
}

/// What a blow does, worked out ahead.
struct Dent {
    /// The body it fell on.
    on: Option<u64>,
    cuts: smallvec::SmallVec<[Cut; 2]>,
    /// What it breaks out of the land, and how the chips fly, cells/s.
    cells: Vec<(IVec3, MaterialId)>,
    away: Vec3,
    /// The energy the breaking leaves, J, and of a body that struck where on
    /// it and which way, in its frame.
    left: f32,
    face: Vec3,
    axis: Vec3,
    blow: crate::impact::Blow,
}

/// The world as the blows of a tick find it.
#[derive(Clone, Copy)]
struct Struck<'a> {
    world: &'a World,
    bodies: &'a [crate::body::VoxelBody],
    tick: u64,
}

impl Struck<'_> {
    fn seed(&self, of: i32, k: i32) -> u32 {
        crate::rng::hash2(crate::rng::hash2(self.tick as u32, of, k), (self.tick >> 32) as i32, 0x1b0e)
    }

    /// [`Command::Strike`] `k` of this tick: it breaks the land where it falls
    /// on that, or the body there.
    fn strike(&self, k: i32, at: Vec3, dir: Vec3, energy: f32) -> Option<Dent> {
        use crate::impact::{Blow, Damage};
        let r = crate::RES;
        let dir = dir.try_normalize().unwrap_or(Vec3::NEG_Y);
        let seed = crate::rng::hash2(crate::rng::hash2(self.tick as u32, k, 0x57a1), (self.tick >> 32) as i32, 0x1b0e);
        // the body there, else the land
        let body = self.bodies.iter().filter(|b| !b.falls()).find_map(|b| {
            let (lo, hi) = b.world_aabb();
            (at.cmpge(lo - r as f32).all() && at.cmple(hi + r as f32).all()).then(|| b.material_near(at, r)).flatten().map(|m| (b.id, m))
        });
        let material = body.map(|b| b.1).or_else(|| self.land_near(at, r))?;
        let d = Damage::of(energy, material, dir);
        let centre = at + dir * (d.crush * 0.4);
        let cells = if body.is_some() || d.is_none() { vec![] } else { self.land_breaks(centre, &d, seed) };
        Some(Dent {
            on: body.map(|b| b.0),
            cuts: body.filter(|_| !d.is_none()).map(|(id, _)| (id, centre, d, seed)).into_iter().collect(),
            blow: Blow { at, energy, material, broken: cells.len() as u32 },
            cells,
            away: -dir * (2.0 / crate::VOXEL_M),
            left: 0.0,
            face: Vec3::ZERO,
            axis: Vec3::ZERO,
        })
    }

    /// What collision `k` of this tick breaks.
    fn collision(&self, k: i32, collision: &crate::physics::Collision) -> Option<Dent> {
        use crate::impact::{local_work, shares, spent, Blow, Damage};
        let r = crate::RES;
        let mut hit = collision.hit;
        let body = |id: u64| self.bodies.binary_search_by_key(&id, |b| b.id).ok().map(|i| &self.bodies[i]).filter(|b| !b.falls());
        let own = body(hit.body)?;
        let (face, axis, ma) = collision.on_body(own)?;
        let mut opposite = (hit.point, -hit.normal);
        let mb = match hit.other {
            Some(o) => {
                let (point, axis, m) = collision.on_body(body(o)?)?;
                opposite = (point, axis);
                m
            }
            // the nearest solid cell on the terrain's side of the contact
            None => {
                let near = |p| self.land_near(p - hit.normal * (0.5 * r as f32), r);
                near(hit.point).or_else(|| {
                    hit.point = collision.land_point();
                    near(hit.point)
                })?
            }
        };
        let (sa, sb) = shares(ma, mb);
        let seed = self.seed(hit.body as i32, k);
        let contact = |m, share, axis| Damage::of(local_work(hit.energy * share, m, hit.spread), m, axis);
        // The two fronts enter opposite sides of the contact.
        let (da, db) = (contact(ma, sa, axis), contact(mb, sb, opposite.1));
        let mut out = Dent {
            on: None,
            cuts: Default::default(),
            cells: vec![],
            away: hit.normal * (0.3 * hit.speed / crate::VOXEL_M),
            left: hit.energy,
            face,
            axis,
            blow: Blow { at: hit.point, energy: hit.energy, material: mb, broken: 0 },
        };
        if !da.is_none() {
            out.cuts.push((hit.body, face + axis * (da.crush * 0.4), da, seed));
        }
        match hit.other {
            Some(o) if !db.is_none() => out.cuts.push((o, opposite.0 + opposite.1 * (db.crush * 0.4), db, seed ^ 0x9E37)),
            None if !db.is_none() => {
                let centre = hit.point - hit.normal * (db.crush * 0.4);
                out.cells = self.land_breaks(centre, &db, seed ^ 0x9E37);
                let reach = (db.crush + 0.5) * (db.crush + 0.5);
                let crushed: Vec<_> = out.cells.iter().copied().filter(|c| (c.0.as_vec3() + 0.5 - centre).length_squared() <= reach).collect();
                let mut work = spent(&crushed);
                if work < hit.energy * sb {
                    let loaded = collision.loaded_cells(own, self.world);
                    work += db.spall(self.world, &loaded, collision.hit.point, hit.energy * sb - work, &mut out.cells);
                }
                out.left = (hit.energy - work).max(0.);
            }
            _ => {}
        }
        Some(out)
    }

    /// The material of the solid cell of the land nearest to `at` (global
    /// cells), looking `reach` cells each way.
    fn land_near(&self, at: Vec3, reach: i32) -> Option<MaterialId> {
        use crate::world::BRICK;
        let c = at.floor().as_ivec3();
        let (lo, hi) = ((c - reach).div_euclid(IVec3::splat(BRICK)), (c + reach).div_euclid(IVec3::splat(BRICK)));
        let mut best: Option<(i32, [i32; 3], MaterialId)> = None;
        for b in (lo.z..=hi.z).flat_map(|z| (lo.y..=hi.y).flat_map(move |y| (lo.x..=hi.x).map(move |x| IVec3::new(x, y, z)))) {
            let Some(brick) = self.world.brick(b) else { continue };
            for (z, row) in (0..).zip(brick.bits_where(&crate::material::blocks_ray)) {
                let mut row = row;
                while row != 0 {
                    let i = row.trailing_zeros() as i32;
                    row &= row - 1;
                    let d = b * BRICK + IVec3::new(i % BRICK, i / BRICK, z) - c;
                    let key = (d.length_squared(), [d.z, d.y, d.x]);
                    if d.abs().max_element() <= reach && best.is_none_or(|b| key < (b.0, b.1)) {
                        best = Some((key.0, key.1, brick.get((i + z * BRICK * BRICK) as usize)));
                    }
                }
            }
        }
        best.map(|b| b.2)
    }

    /// What a blow of damage `d` round `centre` breaks out of the land.
    fn land_breaks(&self, centre: Vec3, d: &crate::impact::Damage, seed: u32) -> Vec<(IVec3, MaterialId)> {
        crate::impact::broken_cells(crate::impact::Land::new(self.world), centre, d, seed, IVec3::MIN / 2, IVec3::MAX / 2)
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
            water: crate::crew::Lent::new(water),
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
            rigid: crate::crew::Lent::new(crate::physics::Physics::new()),
            open: None,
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
            knocks: vec![],
            crumbs: vec![],
            pumped: vec![],
            strokes: vec![],
            breaks: vec![],
            parted: vec![],
            taken: vec![],
            felled: None,
            launched: vec![],
            hung: vec![],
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
            nature: Default::default(),
            leaves: Default::default(),
            shaken_off: vec![],
            cloths: Default::default(),
            scraps: Default::default(),
            scrap_serial: 0,
            crushed: vec![],
            strain: Default::default(),
            loosening: vec![],
            heaping: None,
            silhouettes: Default::default(),
            shaken: false,
        }
    }

    /// Has the tick not come yet that carries out the command with this id?
    pub fn awaits(&self, op_id: u64) -> bool {
        self.queue.iter().any(|c| c.cmd.op_id() == Some(op_id))
    }

    /// The tick that a command given now belongs to.
    pub fn next_tick(&self) -> u64 {
        self.tick + u64::from(self.open.is_some())
    }

    /// Schedule a live command for the next tick.
    pub fn submit(&mut self, cmd: Command) {
        let tc = TimedCommand { tick: self.next_tick(), seq: self.next_seq, cmd };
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

    /// The work on other threads that the next tick, or the rest of the one
    /// that has begun, cannot do without and that is not back yet.
    pub fn waits_for(&mut self) -> Option<Wait> {
        if self.begun() {
            return (!self.rigid.back()).then_some(Wait::Bodies);
        }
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
        if !(built && self.loosening.iter_mut().all(|l| l.ready(self.tick)) && self.heaping.as_mut().is_none_or(|h| h.ready(self.tick))) {
            return Some(Wait::Parts);
        }
        self.strain.waits(self.tick).then_some(Wait::Strain)
    }

    /// Run one fixed tick: apply every command due at or before this tick in
    /// (tick, seq) order. Returns changed bricks for consumers.
    pub fn step(&mut self) -> Vec<ChangeSet> {
        self.begin();
        self.finish()
    }

    /// The first half of a tick, up to where the solver takes the bodies. It
    /// moves them on threads of its own, and the host can draw a frame
    /// meanwhile, however long it takes: until [`Sim::finish`] everything is
    /// where the tick before left it. What a tick comes to is the same.
    pub fn begin(&mut self) {
        assert!(!self.begun(), "the tick before is not over");
        let mut w = TickWork::new();
        self.water.wait();
        w.lap(Part::Water);
        self.open = Some(crate::crew::tick(|| self.first_half(w)));
        // (what is asked for from here on is for the next one)
        self.next_seq = 0;
    }

    /// What has changed so far in the tick that has begun.
    pub fn changes(&self) -> &[ChangeSet] {
        self.open.as_ref().map_or(&[], |o| &o.work.changes)
    }

    /// Has a tick begun that is not finished?
    pub fn begun(&self) -> bool {
        self.open.is_some()
    }

    /// The rest of the tick that has begun: the bodies are where the solver
    /// moved them, and break what they hit. Waits for the solver if it still
    /// has them ([`Sim::waits_for`]). Returns what changed in the whole tick.
    pub fn finish(&mut self) -> Vec<ChangeSet> {
        let Some(Open { mut work, away }) = self.open.take() else { return vec![] };
        work.resume();
        self.rigid.wait();
        work.lap(Part::Rigid);
        // (nobody else has the shapes any more, that may be cut now)
        let moved = away.map(drop).is_some();
        crate::crew::tick(|| self.second_half(work, moved))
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

    fn first_half(&mut self, mut w: TickWork) -> Open {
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
        // fire spreads and burns out; what burns away may leave parts
        // unsupported
        if !self.fire.is_empty() {
            let (nature, tick) = (&self.nature, self.tick);
            let wind = |at: Vec3| nature.air(at, tick).wind;
            let weather = crate::fire::Weather { wind: (!nature.still()).then_some(&wind), rain: nature.rain() };
            let cs = self.fire.turn(&mut self.world, tick, &weather);
            self.changed(cs, &mut w);
        }
        self.leaf_phase(&mut w);
        self.nature_phase(&mut w);
        let away = self.send_bodies(&w);
        w.lap(Part::Rigid);
        w.rest();
        Open { work: w, away }
    }

    /// `moved`: the solver had the bodies.
    fn second_half(&mut self, mut w: TickWork, moved: bool) -> Vec<ChangeSet> {
        self.matter_phase(moved, &mut w);
        self.note_changes(&w);
        let changed = w.changes.iter().any(ChangeSet::tells_cells);
        let began = std::time::Instant::now();
        self.cloths.step(&crate::cloth::Scene { world: &self.world, bodies: &self.bodies, nature: &self.nature, tick: self.tick, changed });
        self.counters.cloth_us = began.elapsed().as_micros() as u64;
        // the water is last: it has its turn while the host goes on
        let shake = self.nature.shake(self.tick).as_vec3();
        let scene = crate::water::Scene {
            land: self.world.snapshot(),
            bodies: self.bodies.clone(),
            tick: self.tick,
            eye: self.eye,
            shake: (shake != Vec3::ZERO).then(|| Vec2::new(shake.x, shake.z)),
            focus: self.stream.as_ref().and_then(|s| s.focus()),
        };
        self.water.lend(crate::crew::pour, move |water| {
            water.turn(&scene);
            // (the land and the bodies are the simulation's alone again)
            drop(scene);
        });
        w.lap(Part::Water);
        let c = &mut self.counters;
        for (max, us) in [&mut c.max_stream_us, &mut c.max_edit_us, &mut c.max_support_us, &mut c.max_water_us, &mut c.max_rigid_us].into_iter().zip(w.us) {
            *max = us.max(*max);
        }
        let all = w.spent();
        c.max_tick_us = c.max_tick_us.max(all);
        let [land, edits, support, water, bodies] = w.us;
        c.spent_us.iter_mut().zip([all, edits, support, water, bodies, land]).for_each(|(sum, us)| *sum += us);
        if moved {
            c.solver_us = self.rigid.stats.last_step_us;
            c.solved_us += c.solver_us;
        }
        c.ticks += 1;
        self.tick += 1;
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
        self.hung.clear();
        self.blows.clear();
        self.snapped.clear();
        self.fire.steam.clear();
        self.fire.brands.clear();
        self.nature.flashes.clear();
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
                self.strikes.push((*at, *dir, *energy, (2.0 * STRIKER_KG * energy.max(0.0)).sqrt()));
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
            Command::Hang { op_id, hanging: h } => {
                let reach = Vec3::splat(crate::RES as f32);
                let (a, b) = (h.corner, h.corner + h.along);
                if !(a.is_finite() && b.is_finite() && h.along.length() < 1e4) {
                    return Outcome::Rejected;
                }
                self.ensure((a.min(b) - reach).as_ivec3(), (a.max(b) + reach).as_ivec3(), w);
                if self.world.is_applied(*op_id) {
                    return Outcome::Duplicate;
                }
                let Some(id) = self.cloths.hang(h, &self.world, &self.bodies) else { return Outcome::Rejected };
                self.world.claim_op(*op_id);
                self.hung.push((*op_id, id));
            }
            Command::Cut(cut) => {
                if !cut.valid() {
                    return Outcome::Rejected;
                }
                return Outcome::done(self.cut_cloths(cut));
            }
            Command::TakeDown { cloth } => return Outcome::done(self.cloths.take_down(*cloth)),
            Command::Brush(b) => {
                if !b.valid() {
                    return Outcome::Rejected;
                }
                self.cloths.brushed(*b);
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
            Command::Nature(event) => return self.nature_event(event, w),
            Command::Strain { on } => self.strain.turn(*on),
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

    /// Cut the cloth that is there; did that take anything off it?
    fn cut_cloths(&mut self, cut: &crate::cloth::Cut) -> bool {
        let scraps = self.cloths.cut(cut, self.tick as u32 ^ self.scrap_serial as u32);
        let any = !scraps.is_empty();
        for s in scraps {
            self.scrap_serial += 1;
            self.scraps.push_back(crate::cloth::Scrap { serial: self.scrap_serial, ..s });
        }
        self.scraps.drain(..self.scraps.len().saturating_sub(SCRAPS));
        any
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
        // and cloth has a hole in it, and flies
        self.cut_cloths(&crate::cloth::Cut::ball(c, radius * blast_reach(CLOTH_HARDNESS)));
        self.cloths.blast(c, radius * 2.0, BLAST_SPEED_MS / crate::VOXEL_M);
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

    /// Everything that acts on the bodies in this tick, and off they go to
    /// the solver. None if there are none.
    fn send_bodies(&mut self, w: &TickWork) -> Option<crate::physics::Shells> {
        let edited = |changes: &[ChangeSet]| changes.iter().any(ChangeSet::tells_cells);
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
        if self.bodies.is_empty() {
            return None;
        }
        self.water_forces = self.rigid.apply_water(&self.water, &self.bodies);
        for &(id, throttle, turn, brake) in &w.oars {
            if let Ok(i) = self.bodies.binary_search_by_key(&id, |b| b.id) {
                self.rigid.row(&self.bodies[i], self.water_forces[i].fraction, throttle, turn, brake);
            }
        }
        self.push_falls();
        self.splash();
        self.stir_bodies();
        let falling: Vec<_> = self.bodies.iter().filter_map(|b| b.fall.filter(|f| f.falling()).map(|f| (b.id, f.stump, self.tick - f.since))).collect();
        // (what falls through a crown looks at its cells)
        let land = (!falling.is_empty() || !self.nature.flowing.is_empty()).then(|| self.world.snapshot());
        let shells = self.rigid.shells(self.eye, SHELLS_REACH);
        self.rigid.heed = self.strain.heeds(&self.bodies, |id| self.nature.flowing.iter().any(|c| c.id == id));
        self.rigid.frail = if self.shaken { self.strain.frail(&self.bodies) } else { vec![] };
        self.rigid.clock = self.tick;
        self.rigid.lend(crate::crew::have_solved, move |rigid| {
            rigid.step_falling(land.as_ref(), &falling);
            // (the land is the simulation's alone again)
            drop(land);
        });
        Some(shells)
    }

    /// What makes a tree topple, and the crown that it comes down on.
    fn push_falls(&mut self) {
        let trees: Vec<_> = self.bodies.iter().filter_map(|b| Some((b, b.fall?))).collect();
        let crowns = crate::crew::share(&trees, |(b, _)| if crate::fall::lies_on_crown(b) { b.cushion(&self.world) } else { vec![] });
        for ((b, f), crown) in trees.into_iter().zip(crowns) {
            let dw = if f.falling() { crate::fall::urge(b, &f) } else { Vec3::ZERO };
            if dw != Vec3::ZERO {
                self.rigid.urge(b.id, dw, b.to_world(f.foot));
            }
            if !crown.is_empty() {
                let of = |(f, t): (Vec3, Vec3), &(at, own): &(Vec3, Vec3)| (f + own, t + ((at - b.mass.com) * crate::VOXEL_M).cross(own));
                let (force, torque) = crown.iter().fold((Vec3::ZERO, Vec3::ZERO), of);
                self.rigid.press(b.id, b.rot * force, b.rot * torque);
                self.crushed.push((b.id, crown));
            }
        }
    }

    /// The bodies have moved, in the water as it was left by its last step;
    /// now their hard contacts and this tick's strikes break things.
    fn matter_phase(&mut self, moved: bool, w: &mut TickWork) {
        let edited = |changes: &[ChangeSet]| changes.iter().any(ChangeSet::tells_cells);
        let done = w.changes.len();
        let blows = if moved { self.take_bodies() } else { vec![] };
        w.lap(Part::Rigid);
        self.quench(w);
        w.lap(Part::Water);
        let snaps = if moved { self.break_loose() } else { false };
        let struck = !blows.is_empty() || !self.strikes.is_empty();
        if struck {
            self.break_on_impact(&blows, w);
        }
        let struck = struck || snaps;
        // the pieces and the dents are there for the next step
        self.land_changed = edited(&w.changes[done..]);
        if struck || self.land_changed {
            self.rigid.sync(&self.world, &w.changes[done..], &self.bodies);
            self.fire.note(&w.changes[done..]);
        }
        let shaken_off = std::mem::take(&mut self.shaken_off);
        self.let_leaves_go(&shaken_off);
        w.lap(Part::Rigid);
    }

    /// What has come loose cracks where its contacts ask too much of it.
    fn break_loose(&mut self) -> bool {
        let mut jolts = self.rigid.take_jolts();
        for b in self.bodies.iter_mut().filter(|b| !b.sleeping) {
            let Some(f) = &mut b.fall else { continue };
            let jolt = jolts.get_mut(&b.id);
            f.feel(jolt.as_ref().map_or_else(Default::default, |j| j.speeds));
            if let Some(j) = jolt {
                j.give(f.felt);
            }
        }
        for (id, crown) in std::mem::take(&mut self.crushed) {
            let b = self.bodies.binary_search_by_key(&id, |b| b.id).ok().map(|i| &self.bodies[i]);
            if let Some(b) = b.filter(|b| self.strain.asks_of(b)) {
                // (it may lie on its crown and on nothing else)
                let spin = b.rot.inverse() * b.angvel;
                jolts.entry(id).or_insert_with(|| crate::physics::Jolt { spin, ..Default::default() }).crush(b, &crown);
            }
        }
        self.strain.feel(self.tick, &self.world, &self.bodies, jolts);
        let snaps = self.strain.snaps(self.tick);
        self.snap_twigs();
        for s in &snaps {
            self.strikes.extend(s.strikes(&self.bodies).map(|(at, dir, energy)| (at, dir, energy, 0.0)));
            self.blows.extend(s.heard(&self.bodies));
            self.cut_bodies(|b| if s.ids.contains(&b.id) { s.cut(b) } else { vec![] }, if s.shut { Parting::Shut } else { Parting::Loose });
            s.set_free(&mut self.bodies);
        }
        self.strain.look_into(self.tick, &self.bodies);
        !snaps.is_empty()
    }

    /// The twigs of a tree that comes down snap where they go into the ground.
    fn snap_twigs(&mut self) {
        let tick = self.tick;
        let due = |b: &crate::body::VoxelBody| b.fall.is_some() && crate::fall::snaps(b, tick);
        let world = &self.world;
        let trees: Vec<_> = self.bodies.iter().filter(|b| due(b)).collect();
        let mut cuts: Vec<(u64, Vec<(IVec3, MaterialId)>)> = crate::crew::share(&trees, |b| (b.id, b.snapped_twigs(world)));
        cuts.retain(|c| !c.1.is_empty());
        if cuts.is_empty() {
            return;
        }
        let of = |b: &mut crate::body::VoxelBody| {
            let gone = cuts.iter().find(|c| c.0 == b.id).map_or(vec![], |c| c.1.clone());
            b.take_cells(&gone);
            gone
        };
        self.cut_bodies(of, Parting::Loose);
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

    /// The bodies are where the solver left them; returns their hard contacts.
    fn take_bodies(&mut self) -> Vec<crate::physics::Collision> {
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
        let (rigid, world) = (&self.rigid, &self.world);
        let crushed: Vec<_> = self.bodies.extract_if(.., |b| b.crushes() && rigid.sunk(world, b).is_some()).collect();
        if !crushed.is_empty() {
            crushed.iter().for_each(|b| self.crumble_body(b));
            self.fire.retain_bodies(&self.bodies);
        }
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
        use crate::joint::{tied, End, Tied};
        let mut lost = vec![];
        for j in &mut self.joints {
            for k in 0..2 {
                let Some(grip) = j.grips[k] else { continue };
                match tied(j.ends[k], grip, j.at[k], &self.world, &self.bodies, changed) {
                    Tied::Still => {}
                    Tied::To(end, grip, frame) => {
                        if matches!(j.ends[k], End::World(_)) {
                            j.frames[k] = frame;
                        }
                        (j.ends[k], j.grips[k]) = (end, Some(grip));
                    }
                    Tied::Lost => lost.push(j.id),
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
    ///
    /// What each of them breaks is worked out on the world as they all find
    /// it, on all threads.
    fn break_on_impact(&mut self, hits: &[crate::physics::Collision], w: &mut TickWork) {
        let strikes: Vec<_> = (0..).zip(std::mem::take(&mut self.strikes)).take(MAX_BLOWS).collect();
        let hits: Vec<_> = (0..).zip(hits.iter().copied()).take(MAX_BLOWS).collect();
        let scene = Struck { world: &self.world, bodies: &self.bodies, tick: self.tick };
        let struck = crate::crew::share(&strikes, |&(k, (at, dir, energy, _))| scene.strike(k, at, dir, energy));
        let hit = crate::crew::share(&hits, |(k, collision)| scene.collision(*k, collision));
        let mut cuts = vec![];
        // the strikes all together
        for (&(_, (at, dir, _, push)), dent) in strikes.iter().zip(&struck) {
            let (Some(dent), Some(dir)) = (dent, dir.try_normalize().filter(|_| push > 0.0)) else { continue };
            match dent.on.and_then(|id| self.bodies.binary_search_by_key(&id, |b| b.id).ok()) {
                Some(i) => {
                    self.bodies[i].knock(at, dir, push, STRIKER_KG, DRIVES_MS);
                    self.rigid.set_going(&self.bodies[i]);
                }
                None => self.knocks.push(Knock { tick: self.tick, at, dir, push }),
            }
        }
        let dents: Vec<Dent> = struck.into_iter().flatten().collect();
        for d in &dents {
            self.fracture(&d.cells, |p| (p, d.away));
            cuts.extend_from_slice(&d.cuts);
            self.blows.push(d.blow);
        }
        let broken: Vec<&[_]> = dents.iter().map(|d| &d.cells[..]).filter(|c| !c.is_empty()).collect();
        let after_strikes = !broken.is_empty();
        if after_strikes {
            self.take_out_broken(&broken, w);
        }
        let mut dents: Vec<_> = hits.iter().zip(hit).filter_map(|((_, collision), dent)| Some((collision, dent?))).collect();
        cuts.extend(dents.iter().flat_map(|(_, d)| &d.cuts).copied());
        self.break_through(&mut dents, after_strikes, w);
        self.blows.extend(dents.iter().map(|(_, d)| d.blow));
        if cuts.is_empty() {
            return;
        }
        let cut = self.cut_bodies(
            |b| {
                let id = b.id;
                let of = |(_, centre, d, seed): &Cut| b.shatter(*centre, d, *seed);
                cuts.iter().filter(|c| c.0 == id).flat_map(of).collect()
            },
            Parting::Loose,
        );
        if let Some(b) = self.blows.last_mut() {
            b.broken += cut as u32;
        }
    }

    /// The bodies that struck the land break out of it what their dents say,
    /// all at once, and go on.
    fn break_through(&mut self, dents: &mut [(&crate::physics::Collision, Dent)], after_strikes: bool, w: &mut TickWork) {
        use crate::bits::Bits;
        let struck: Vec<usize> = (0..dents.len()).filter(|&k| !dents[k].1.cells.is_empty()).collect();
        // (a strike may have been there before them)
        if after_strikes {
            for &k in &struck {
                let mut now = crate::world::Cells::new(&self.world);
                dents[k].1.cells.retain(|&(p, m)| now.material(p) == m);
            }
        }
        // (a cell that two of them break is the first one's)
        let mut taken: crate::fasthash::FastMap<IVec3, Bits> = Default::default();
        for &k in &struck {
            let dent = &mut dents[k].1;
            if struck.len() > 1 {
                // (one after the other they are in the same brick, mostly)
                let (mut at, mut own) = (IVec3::MAX, crate::bits::NONE);
                dent.cells.retain(|&(p, _)| {
                    let (b, l) = (p >> 3, p & 7);
                    if b != at {
                        if at != IVec3::MAX {
                            taken.insert(at, own);
                        }
                        (at, own) = (b, taken.get(&b).copied().unwrap_or(crate::bits::NONE));
                    }
                    let cell = 1 << (l.x + 8 * l.y);
                    let new = own[l.z as usize] & cell == 0;
                    own[l.z as usize] |= cell;
                    new
                });
                if at != IVec3::MAX {
                    taken.insert(at, own);
                }
            }
            dent.blow.broken = dent.cells.len() as u32;
        }
        let first = self.bodies.len();
        struck.iter().for_each(|&k| self.fracture(&dents[k].1.cells, |p| (p, dents[k].1.away)));
        let broken: Vec<&[_]> = struck.iter().map(|&k| &dents[k].1.cells[..]).filter(|c| !c.is_empty()).collect();
        if !broken.is_empty() {
            self.take_out_broken(&broken, w);
        }
        // the pieces they broke loose, each by whichever struck nearest to it
        let mut loose = vec![vec![]; dents.len()];
        for i in first..self.bodies.len() {
            let at = self.bodies[i].com_world();
            let off = |k: usize| dents[k].0.hit.point.distance_squared(at);
            let by = struck.iter().copied().min_by(|&a, &b| off(a).total_cmp(&off(b))).expect("something broke it loose");
            loose[by].push(i);
        }
        for k in struck {
            let (hit, dent) = (dents[k].0.hit, &dents[k].1);
            let Ok(i) = self.bodies.binary_search_by_key(&hit.body, |b| b.id) else { continue };
            // Of the energy the breaking left, the body keeps 81% (nine
            // tenths of its speed) and drives the pieces it broke loose ahead
            // of it with the rest.
            self.rigid.follow_through(&mut self.bodies[i], dent.face, -dent.axis, dent.left * 0.81);
            let ahead = self.bodies[i].linvel.dot(-hit.normal).max(0.);
            let weight: f32 = loose[k].iter().map(|&i| self.bodies[i].mass.mass_kg).sum();
            let speed = (2. * dent.left * 0.19 / weight.max(f32::EPSILON)).sqrt().min(ahead);
            loose[k].iter().for_each(|&i| self.bodies[i].linvel -= hit.normal * speed);
        }
    }

    /// Take the broken cells of each of `breaks` out of the land. The pieces
    /// the cracks part from it are loose from this tick on: whatever struck
    /// must push them aside, not stop at them until the support search has
    /// come round. (They are the last of the bodies then.)
    fn take_out_broken(&mut self, breaks: &[&[(IVec3, MaterialId)]], w: &mut TickWork) {
        let cs = match breaks {
            [cells] => self.clear_cells(cells),
            _ => {
                // (each is in this order: they are only put together)
                let mut all = breaks.concat();
                all.sort_by_key(|(p, _)| (p.z, p.y, p.x));
                all.dedup();
                self.clear_cells(&all)
            }
        };
        if self.physics {
            let world = &self.world;
            let solid = |b| world.brick(b).map_or(crate::bits::ALL, |brick| brick.bits_where(&crate::material::blocks_ray));
            // (two of them may free the same piece)
            let mut seen = crate::fasthash::FastSet::default();
            let parted = crate::crew::share(breaks, |cells| {
                let gone = CellSet::of_runs(&cells.iter().map(|c| (c.0, 1)).collect::<Vec<_>>());
                crate::support::freed(&gone, 2 * crate::RES, solid)
            });
            let parts: Vec<_> = parted.into_iter().flatten().filter(|p| seen.insert(p.start())).collect();
            let ready = Prepared::new(world, &parts);
            if let Some(cs) = self.publish(ready) {
                self.tell_searches(&cs);
                self.water.on_world_change(&cs);
                w.changes.push(cs);
            }
        }
        self.changed(cs, w);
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
        for r in cs.runs().iter() {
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
        if cs.cells_changed > GONE_THROUGH && blow.is_none() {
            // (that is much to go through: on the other thread too)
            let changes = crate::support::Change::of(cs).into_iter().collect();
            let seeds = crate::support::Seeds::Work { changes, on_place: self.support_on_place };
            self.searches.push(Search::new(crate::support::SupportJob::from_seeds(seeds), self.tick));
            return;
        }
        // (snow that falls is ten thousand rows in a tick, and none to look at)
        let runs = |of: &dyn Fn(MaterialId, MaterialId) -> bool| {
            let any = cs.turned().any(|(old, new)| of(old, new));
            let all = if any { cs.runs() } else { Default::default() };
            all.iter().filter(|r| of(r.old, r.new)).map(|r| (r.start, r.len)).collect::<Vec<_>>()
        };
        let solid = crate::material::blocks_ray;
        let removed = crate::support::merge_runs(runs(&|old, new| solid(old) && !solid(new)));
        let placed = if self.support_on_place { runs(&|old, new| !solid(old) && solid(new)) } else { vec![] };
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
            let swaps = cs.by_brick();
            flight.note(swaps.iter().copied().filter(crate::support::search::solid), &mut self.searches);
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
                s.ready = Some(Ready { at: self.tick, parts: Parts::Built(build(&land, &parts, blow)), parted: vec![] });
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
            s.ready = Some(Ready { at: self.tick + publish_delay(cells), parts: Parts::Building(task), parted: vec![] });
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
            let s = &mut self.searches[i];
            let was = s.ready.take().expect("ready");
            let mut parted = was.parted.clone();
            let mut ready = was.take();
            if let Some(past) = &s.past {
                let known = parted.last().map_or(0, |n| *n as usize);
                if parted.len() < PARTED_MOST && ready.is_to_be_parted(&past.since[known..]) {
                    // (what is left of something big is looked for on another
                    // thread too, and what changes meanwhile is minded again)
                    let at = self.tick + publish_delay(ready.cells);
                    parted.push(past.since.len() as u32);
                    let (land, since, encode) = (self.world.snapshot(), past.since[known..].to_vec(), self.encode_bodies);
                    s.ready = Some(Ready { at, parts: Parts::Building(Task::new(move || ready.after(&land, &since, encode))), parted });
                    i += 1;
                    continue;
                }
                ready.follow(&self.world, &past.since[known..]);
            }
            let Search { job, past, .. } = self.searches.remove(i);
            self.counters.support_budget_hits += job.budget_hits;
            let cuts: Vec<u64> = job.felled.iter().map(|f| f.op).collect();
            let lain = past.as_ref().map_or(vec![], |p| p.lies_on(job.loose()));
            // (letting go of all a big search has seen can take a while)
            crate::crew::spawn(move || drop((job, past)));
            let before = self.next_body;
            let loose = self.publish(ready);
            if !cuts.is_empty() {
                let down = self.bodies.iter().rev().take_while(|b| b.id >= before).any(|b| b.fall.is_some());
                self.parted.extend(cuts.into_iter().map(|op| (op, down)));
            }
            if let Some(cs) = loose {
                let swaps = cs.by_brick();
                // (only an older search starts one over, so each gets there)
                let (older, younger) = self.searches.split_at_mut(i);
                // (with none left, nobody asks what the land was)
                if !(older.is_empty() && younger.is_empty() && !self.flight.get_mut().unwrap().away()) {
                    self.flight.get_mut().unwrap().note(swaps.iter().copied(), older);
                }
                younger.iter_mut().for_each(|s| s.part_left(&swaps));
                out.push(cs);
            }
            // (rubble that came to lie on it meanwhile has lost its hold)
            if !lain.is_empty() {
                self.searches.push(Search::new(crate::support::SupportJob::from_seeds(crate::support::Seeds::Cells(lain)), self.tick));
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
            if part.iter().all(|c| crate::material::is_foliage(c.1)) {
                // a clump of leaves comes down from all over
                self.counters.crumbled_parts += 1;
                self.counters.crumbled_cells += part.len() as u64;
                let tuft = |batch: &[(IVec3, MaterialId)]| {
                    let (p, material) = batch[batch.len() / 2];
                    crate::leaves::Tuft { at: p.as_vec3() + 0.5, round: 2.0, material, cells: batch.len() as u32 }
                };
                let tufts: Vec<_> = part.chunks(part.len().div_ceil(512).max(64)).map(tuft).collect();
                self.shaken_off.extend(tufts);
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
                self.strain.came_off(self.tick, &body);
                self.bodies.push(body);
            }
        }
        let cs = self.world.apply_patches(ready.write);
        debug_assert_eq!(cs.cells_changed as u64, ready.cells);
        self.start_falls(first, ready.blow);
        self.hand_on(first);
        Some(cs)
    }

    /// The bodies from id `first` on have just come out of the land: those that
    /// blows struck off take the push of these.
    fn hand_on(&mut self, first: u64) {
        let now = self.tick;
        self.knocks.retain(|k| k.tick + HANDED_ON >= now);
        let new = self.bodies.partition_point(|b| b.id < first);
        for k in &mut self.knocks {
            // all of them go on together, the slower the further off they
            // are, and none where cracks do not get to
            let far = crate::impact::MAX_CRACK_M / crate::VOXEL_M;
            let of = |b: &crate::body::VoxelBody| {
                let (lo, hi) = b.world_aabb();
                let near = k.at.clamp(lo, hi);
                let round = Vec3::splat(PUSHES_M / crate::VOXEL_M);
                (1.0 - k.at.distance(near) / far, (lo.max(near - round) + hi.min(near + round)) * 0.5)
            };
            let some = self.bodies[new..].iter_mut().filter(|b| b.fall.is_none());
            let mut some: Vec<_> = some.map(|b| (of(b), b)).filter(|((part, _), _)| *part > 0.0).collect();
            let weight: f32 = some.iter().map(|((part, _), b)| part * b.mass.mass_kg).sum();
            let each = k.push / (STRIKER_KG + weight);
            for ((part, at), b) in &mut some {
                k.push -= b.knock(*at, k.dir, each * *part * b.mass.mass_kg, 0.0, DRIVES_MS * *part);
            }
        }
        self.knocks.retain(|k| k.push > 1.0);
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
        let mut parts = body.into_parts_round(&lost, motion, &mut self.next_body, crate::RES);
        if parts.len() == 1 && parts[0].only_cut_since(made.1) {
            // (in its old frame)
            let mut one = parts.remove(0);
            one.fall = fall;
            return vec![Loose { body: one, collider: Some(made), gpu }];
        }
        let mut out = vec![];
        for mut b in parts {
            if goes_to_crumbs(&b) {
                b.linvel = Vec3::ZERO;
                self.crumble_body(&b);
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
            (b.angvel, b.linvel) = b.tip(&crate::body::Stance { foot: f.foot, lean: f.dir }, f.dir);
        }
    }

    /// Falling trees get the push they need, fallen ones lose their leaves,
    /// and small twigs that lie about rot away.
    fn tend_falls(&mut self) {
        for b in &mut self.bodies {
            if let Some(mut f) = b.fall.filter(|f| f.falling()) {
                if crate::fall::landed(b, &f, self.tick) {
                    f.down = self.tick;
                    b.fall = Some(f);
                }
            }
        }
        let (world, tick) = (&self.world, self.tick);
        let trees: Vec<&mut crate::body::VoxelBody> = self.bodies.iter_mut().filter(|b| b.fall.is_some()).collect();
        let lost = crate::crew::hand_out(trees, |b| {
            let lost = b.lose(world, tick);
            let round = crate::world::BRICK as f32 * 0.5;
            lost.into_iter().map(|(p, material, cells)| crate::leaves::Tuft { at: b.to_world(p), round, material, cells }).collect::<Vec<_>>()
        });
        self.shaken_off.extend(lost.into_iter().flatten());
        let mut rotten = vec![];
        let rigid = &mut self.rigid;
        self.bodies.retain_mut(|b| {
            // (one that wilts for minutes lies there all the while, or the
            // whole heap under a tree would be solved until its last leaf is
            // down; it rots when that is)
            let gone = !b.falls() && crate::fall::rot(b) && b.fall.is_none();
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
            self.record_chips(Chip { at, vel: Vec3::ZERO, material: m, cells: n });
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
            parted: s.ready.as_ref().map_or(vec![], |r| r.parted.clone()),
            work: s.job.work(),
        };
        let mut all: Vec<_> = flight.landed.iter().chain(&self.searches).map(record).collect();
        if !self.hanging.is_empty() {
            let work = Some(crate::support::WorkRecord { changes: self.hanging.clone(), on_place: true, known: 0, going_on: true });
            all.push(SupportRecord { seeds: vec![], felled: vec![], units: 0, ready: false, publish_at: 0, since: vec![], parted: vec![], work });
        }
        all
    }

    /// Put back a search from a checkpoint: re-run its recorded units on the
    /// loaded world, as it was before the changes `since`, which rebuilds
    /// exactly the state it was saved in, and
    /// make its parts ready again if they were (to leave the world at the
    /// search turn of tick `publish_at` or the first after it).
    pub fn restore_support_job(&mut self, r: SupportRecord) {
        let SupportRecord { seeds, felled, units, ready, publish_at, since, parted, work } = r;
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
        land.write_patches(since.iter().rev().map(crate::world::Swap::back).collect());
        let mut job = crate::support::SupportJob::from_seeds(seeds);
        job.go_through(known);
        let blow = felled.last().map(|f| f.dir);
        job.felled = felled;
        job.run(&land, if ready { u64::MAX } else { units });
        let ready = (ready && job.done()).then(|| {
            let parts = job.take_parts();
            let built = crate::crew::run(|| {
                let mut built = build(&land, &parts, blow);
                let mut from = 0;
                for &known in &parted {
                    // (the land as it was then)
                    let (known, later) = since.split_at((known as usize).min(since.len()));
                    let mut then = self.world.snapshot();
                    then.write_patches(later.iter().rev().map(crate::world::Swap::back).collect());
                    built = built.after(&then, &known[from.min(known.len())..], false);
                    from = known.len();
                }
                built
            });
            Ready { at: publish_at, parts: Parts::Built(built), parted }
        });
        let past = (!since.is_empty()).then(|| Past::new(land.into(), since));
        self.searches.push(Search { job, since: self.tick, ready, past });
        self.flight.get_mut().unwrap().land.get_or_insert_with(|| self.world.snapshot().into());
    }

    /// A dig also removes body cells inside the brush; bodies that fall apart
    /// are split, each part inheriting the parent's motion at its own COM.
    fn carve_bodies(&mut self, shape: &EditShape) {
        self.cut_bodies(|b| b.carve(shape), Parting::Loose);
    }

    /// Take the cells `cut` picks out of each body; returns how many. (Where
    /// it is [`Parting::Shut`] they are still in it.)
    fn cut_bodies(&mut self, cut: impl Fn(&mut crate::body::VoxelBody) -> Vec<(IVec3, MaterialId)> + Sync + Send, parting: Parting) -> u64 {
        // Big bodies take their time to come apart, and each does so without
        // the others: their parts are only numbered in one row afterwards.
        enum After {
            Whole(Box<crate::body::VoxelBody>),
            Cut { parent: u64, removed: u64, chips: Vec<Chip>, parts: Vec<crate::body::VoxelBody>, new: u64 },
        }
        const UNNUMBERED: u64 = 1 << 63;
        let tick = self.tick;
        let after = crate::crew::hand_out(std::mem::take(&mut self.bodies), |mut b| {
            let motion = b.motion();
            let removed = cut(&mut b);
            if removed.is_empty() {
                return After::Whole(Box::new(b));
            }
            let (parent, fall, pos, rot) = (b.id, b.fall, b.pos, b.rot);
            let foot = fall.map(|f| b.to_world(f.foot));
            let mut next = UNNUMBERED;
            // the parts keep to the collider blocks of the whole
            let (mut parts, removed) = match parting {
                Parting::Shut => (b.into_parts_shut(&removed, motion, &mut next, crate::RES), vec![]),
                _ => (b.into_parts_on(&removed, motion, &mut next, crate::RES), removed),
            };
            if let Some((fall, foot)) = fall.zip(foot) {
                crate::fall::go_on(&mut parts, fall, foot, tick);
            }
            let chips = chips_of(&removed, |local| {
                let at = pos + rot * local;
                (at, motion.at(at) / crate::VOXEL_M)
            });
            After::Cut { parent, removed: removed.len() as u64, chips, parts, new: next - UNNUMBERED }
        });
        let mut out = Vec::with_capacity(after.len());
        let mut all = 0;
        for after in after {
            let (parent, removed, chips, mut parts, new) = match after {
                After::Whole(b) => {
                    out.push(*b);
                    continue;
                }
                After::Cut { parent, removed, chips, parts, new } => (parent, removed, chips, parts, new),
            };
            all += removed;
            for p in parts.iter_mut().filter(|p| p.id >= UNNUMBERED) {
                p.id = p.id - UNNUMBERED + self.next_body;
            }
            self.next_body += new;
            chips.into_iter().for_each(|c| self.record_chips(c));
            self.strain.parted(parent, parts.iter().map(|p| p.id));
            let first = out.len();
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
            parts.iter_mut().for_each(|p| p.still = 0);
            for p in parts {
                if !(goes_to_crumbs(&p) || p.crushed(&self.world)) {
                    out.push(p);
                    continue;
                }
                self.crumble_body(&p);
            }
            self.fire.repartition(parent, &out[first..]);
        }
        out.sort_by_key(|b| b.id);
        self.bodies = out;
        self.counters.body_cells_dug += all;
        self.counters.cells_changed += all;
        all
    }

    fn fracture(&mut self, cells: &[(IVec3, MaterialId)], pose: impl Fn(Vec3) -> (Vec3, Vec3)) {
        chips_of(cells, pose).into_iter().for_each(|c| self.record_chips(c));
    }

    /// A small piece goes to crumbs where it is, and its leaves go their way.
    fn crumble_body(&mut self, b: &crate::body::VoxelBody) {
        let round = crate::world::BRICK as f32 * 0.5;
        let tuft = |(p, material, cells): (Vec3, MaterialId, u32)| crate::leaves::Tuft { at: b.to_world(p), round, material, cells };
        self.shaken_off.extend(b.tufts(|_| true).0.into_iter().map(tuft));
        let mut wood: Vec<_> = b.material_counts().into_iter().filter(|c| !crate::material::is_foliage(c.0)).collect();
        wood.sort_unstable();
        self.counters.crumbled_parts += 1;
        self.counters.crumbled_cells += b.solid as u64;
        let cells = wood.iter().map(|c| c.1).sum::<u64>() as u32;
        if let Some(&(material, _)) = wood.iter().max_by_key(|c| c.1) {
            self.record_chips(Chip { at: b.com_world(), vel: b.linvel / crate::VOXEL_M, material, cells });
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
        self.record_chips(Chip { at, vel, material, cells });
        cells
    }

    /// These leaves let go and drift down.
    pub(crate) fn let_leaves_go(&mut self, tufts: &[crate::leaves::Tuft]) {
        if !tufts.is_empty() {
            let (nature, tick) = (&self.nature, self.tick);
            self.leaves.let_go(&self.world, tufts, |at| nature.breeze(at, tick), tick);
        }
    }

    /// The leaves that get to the ground now are a part of it.
    fn leaf_phase(&mut self, w: &mut TickWork) {
        let down = self.leaves.come_down(&self.world, self.tick);
        if !down.is_empty() {
            let cs = self.world.write_patches(down);
            self.changed(cs, w);
        }
    }

    fn record_chips(&mut self, Chip { at, vel, material, cells }: Chip) {
        if crate::material::is_foliage(material) {
            let round = (cells as f32).cbrt() * 0.5;
            self.shaken_off.push(crate::leaves::Tuft { at, round, material, cells });
        }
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
        pl.crouch(world, &|a, b| self.body_in_box(a, b).is_some(), want);
    }

    /// First body (by id) that collides with the box [`min`, `max`] (global
    /// cells), without waiting for the solver.
    pub fn body_in_box(&self, min: Vec3, max: Vec3) -> Option<u64> {
        match self.open.as_ref().and_then(|o| o.away.as_ref()) {
            Some(shells) => shells.body_in_box(min, max),
            None => self.rigid.body_in_box(min, max),
        }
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
        let shells = self.open.as_ref().and_then(|o| o.away.as_ref());
        let near = shells.map_or_else(|| self.rigid.bodies_near(a - reach, b + reach), |s| s.bodies_near(a - reach, b + reach));
        let among = |a: Vec3, b: Vec3| match shells {
            _ if near.is_empty() => None,
            Some(shells) => shells.body_in_box(a, b),
            None => self.rigid.which_in_box(near.iter().copied(), a, b),
        };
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
        let id = self.body_in_box(probe.0, probe.1)?;
        let (fa, fb) = pl.feet_box();
        if self.body_in_box(fa, fb) == Some(id) {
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
        // (it may be a copy of one that lay somewhere)
        b.is_put_down();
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
        h ^= self.leaves.digest().rotate_left(41);
        h ^= self.cloths.digest().rotate_left(23);
        h ^ self.nature.digest()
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
        let cs = world.apply_patches(ready.write);
        assert_eq!(cs.by_brick().iter().map(|s| crate::bits::count(&s.cells)).sum::<usize>(), 3 * n + 1, "all that leaves is told");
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
        use crate::nature::Event;
        let events = [
            Event::Wind { toward: Vec3::new(12.5, 0.0, -30.25), ramp: 4.5 },
            Event::Rain { mm_h: 45.5 },
            Event::Tornado { at: IVec3::new(-900, 3, 80), going: Vec3::new(3.5, 0.0, 0.0), speed: 71.5, radius: 9.0, seconds: 40.0 },
            Event::Quake { magnitude: 7.25, km: 12.5, along: 0.7, seed: 99, aftershocks: true },
            Event::Flood { a: IVec3::new(1, 2, 3), b: IVec3::new(-40, 5, 6), m3_s: 12.5, seconds: 30.0 },
            Event::Slide { at: IVec3::new(5, 6, 7), radius: 8.5, depth: 1.5, snow: true },
            Event::Snow { at: IVec3::new(5, 6, 7), radius: 30.0, depth: 0.75, seconds: 90.0 },
            Event::Lightning { at: IVec3::new(5, -6, 7) },
            Event::Calm,
        ];
        let weather: Vec<_> =
            [Command::Strain { on: true }, Command::Strain { on: false }].into_iter().chain(events.into_iter().map(Command::Nature)).collect();
        let weather: Vec<_> = weather.into_iter().enumerate().map(|(i, cmd)| TimedCommand { tick: 9, seq: i as u32, cmd }).collect();
        assert_eq!(parse_replay(&write_replay(&weather)).unwrap(), weather);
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
        deck_of(legs, 4)
    }

    fn deck_of(legs: &[(i32, i32)], thick: i32) -> (GenParams, Sim) {
        use crate::material::ids::*;
        let p = GenParams { chunks: IVec3::new(3, (TOP + thick) / 32 + 2, 3), scene: crate::gen::Scene::Stored, ..Default::default() };
        let mut w = World::with_chunks(p.chunks);
        w.fill_box(IVec3::ZERO, IVec3::new(96, GROUND, 96), STONE);
        for &(x, z) in legs {
            w.fill_box(IVec3::new(x, GROUND, z), IVec3::new(x + 2, TOP, z + 2), LOG);
        }
        w.fill_box(IVec3::new(4, TOP, 4), IVec3::new(92, TOP + thick, 92), PLANKS);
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

    /// What comes down all the time where the search looks, leaves or rubble,
    /// does not keep it from its end: nothing of that reaches from the deck to
    /// the ground. And what came to lie on the deck does not stay up there.
    #[test]
    fn what_comes_down_does_not_hold_up_what_is_coming_loose() {
        use crate::material::ids::*;
        let falls = |laid: Option<(MaterialId, i32)>| {
            let (_, mut sim) = deck_scene(&[(47, 47)]);
            cut(&mut sim, 200, (47, 47));
            let mut fell = None;
            for k in 0..40 {
                let at = |y| IVec3::new(8 + 2 * k, y, 10);
                if let Some((material, y)) = laid.filter(|_| fell.is_none()) {
                    sim.submit(Command::Edit { op_id: 300 + k as u64, shape: EditShape::Box { min: at(y), max: at(y) + IVec3::ONE }, material });
                }
                sim.step();
                if sim.counters.detached_cells > 0 {
                    fell.get_or_insert(k);
                }
            }
            let high = (GROUND + 20..TOP + 12).flat_map(|y| (0..96 * 96).map(move |i| IVec3::new(i % 96, y, i / 96)));
            let left = high.filter(|&c| sim.world.is_solid(c)).count();
            assert!(sim.support_jobs().is_empty());
            (fell, left)
        };
        // (but for the stump of the pillar)
        let (alone, stump) = falls(None);
        assert!(alone.expect("it falls") > 0, "more work than one tick");
        for laid in [(LEAVES_COPPER, GROUND), (DIRT, GROUND), (LEAVES_COPPER, TOP + 4), (STONE, TOP + 4)] {
            assert_eq!(falls(Some(laid)), (alone, stump), "{laid:?}");
        }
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

    /// What is found loose is on its way out: a blow to it asks nothing new,
    /// and does not have all of it gone over and built once more.
    #[test]
    fn a_blow_to_what_is_on_its_way_out_is_not_looked_into() {
        use crate::material::ids::*;
        let (_, mut sim) = deck_of(&[(47, 47), (10, 80)], 60);
        for at in [(47, 47), (10, 80)] {
            cut(&mut sim, 200 + at.0 as u64, at);
        }
        let mut ticks = 0;
        while !sim.support_jobs().iter().any(|j| j.ready) {
            sim.step();
            ticks += 1;
            assert!(ticks < 60, "never ready");
        }
        let mut waited = 0;
        for k in 0.. {
            if sim.counters.detached_cells > 0 {
                break;
            }
            let at = IVec3::new(6 + 4 * k, TOP + 50, 10);
            sim.submit(Command::Edit { op_id: 400 + k as u64, shape: EditShape::Box { min: at, max: at + IVec3::new(2, 12, 2) }, material: AIR });
            sim.step();
            let asked: Vec<_> = sim.support_jobs().into_iter().filter(|j| !j.ready).map(|j| j.units).collect();
            waited += asked.len();
            assert!(sim.counters.detached_cells > 0 || asked.iter().all(|&units| units == 0), "{asked:?} units after {k} blows");
        }
        assert!(waited > 2, "{waited} questions");
        for _ in 0..10 {
            sim.step();
        }
        assert!(sim.support_jobs().is_empty());
        assert_eq!(deck_cell(&sim), AIR);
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

    /// What is sawn through on its way out of the world comes out in two
    /// pieces. Those of something big are looked for on another thread, and a
    /// checkpoint taken meanwhile loads into the same future.
    #[test]
    fn sawn_through_on_its_way_out() {
        use crate::material::ids::*;
        for (thick, big) in [(8, false), (140, true)] {
            let (p, mut sim) = deck_of(&[(47, 47)], thick);
            cut(&mut sim, 200, (47, 47));
            let mut ticks = 0;
            while !sim.support_jobs().iter().any(|j| j.ready) {
                sim.step();
                ticks += 1;
                assert!(ticks < 60, "never ready");
            }
            sim.submit(Command::Edit {
                op_id: 201,
                shape: EditShape::Box { min: IVec3::new(30, TOP, 0), max: IVec3::new(32, TOP + thick, 96) },
                material: AIR,
            });
            while big && sim.support_jobs().iter().all(|j| j.parted.is_empty()) {
                assert_eq!(sim.counters.detached_cells, 0, "it left in one piece");
                sim.step();
            }
            assert_eq!(deck_cell(&sim), PLANKS, "still in the world");
            let bytes = crate::save::write_checkpoint(&sim, &p);
            let (mut back, _) = crate::save::read_checkpoint(&bytes).unwrap();
            assert_eq!(back.support_jobs().iter().any(|j| !j.parted.is_empty()), big);
            for _ in 0..20 {
                sim.step();
                back.step();
                assert_eq!(back.counters.detached_cells, sim.counters.detached_cells, "tick {}", sim.tick);
                assert_eq!(back.digest(), sim.digest(), "tick {}", sim.tick);
            }
            assert_eq!(deck_cell(&sim), AIR);
            assert_eq!(sim.bodies.len(), 2, "the two halves");
            assert_eq!(sim.bodies.iter().map(|b| b.solid as u64).sum::<u64>(), 86 * 88 * thick as u64 + STUB);
        }
    }
}
