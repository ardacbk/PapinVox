//! Loads and what they do to what is built.
//!
//! Support ([`crate::support`]) asks whether a thing is held at all. Here it
//! is asked whether what holds it is strong enough: under its own weight,
//! under what lies on it, in the wind, in water, and while the ground
//! shakes. A structure is a frame of stiff blocks, the lumps of cells in
//! every 40 cm of the land, held to each other by the faces between them;
//! how stiff and strong a face is follows from its cells and their materials
//! ([`crate::material::Strength`]). The equations of that frame are solved
//! exactly, once for each kind of load, on other threads whenever its shape
//! changes; a tick only adds up what each load does to each face.
//!
//! Where a face is asked for more than it stands, it cracks: cells leave the
//! world along the joints of the masonry or the grain of the wood, and the
//! next solution knows of them. Nothing else is remembered of the damage.
//! What a structure's own weight asks too much of gives a little and hands
//! that on, as mortar does while a wall goes up; a tree has grown so that it
//! carries itself.
//! Iron laid into brick, a buttress, a brace or a thicker wall carry what
//! they carry because of where their cells are. What is cut off falls by the
//! search for support and becomes a rigid body. That bears loads as well,
//! when it strikes something and where it comes to lie (`strain/loose.rs`).
//!
//! A structure sways at its own pace: an earthquake moves one that answers
//! to its rhythm more than one that is stiff.
//!
//! Off by default ([`Strain::on`]): what stands in a world was not built with
//! this in mind. Everything here follows from the world and the tick. A
//! loaded world is surveyed anew, so what was swaying when it was saved
//! stands still.

mod frame;
mod loose;
mod lumps;
mod rows;
mod section;
mod skin;
mod solve;

use crate::crew::Task;
use crate::fasthash::{FastMap, FastSet};
use crate::sim::DT;
use crate::support::CellSet;
use crate::world::{split_cell, ChangeSet, Chunk, MaterialId, World, BRICK, CHUNK};
use crate::VOXEL_M;
use frame::{Analysis, Around, Found, Frame, Seams, Survey, Tiles, CASES, G};
use glam::{DVec2, DVec3, IVec3, Vec3};
use lumps::Kinds;
use rows::Rows;
use section::Gives;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Ticks a survey takes at least, and chunks and lumps it gets through in
/// one: what the threads take does not change when it is done.
const SURVEY_TICKS: u64 = 3;
const CHUNKS_A_TICK: u64 = 60;
const LUMPS_A_TICK: u64 = 1200;
/// The same for solving a structure, by what it takes.
const SOLVE_TICKS: u64 = 3;
const FLOPS_A_TICK: u64 = 60_000_000;
const BONDS_A_TICK: u64 = 6_000;
/// Bricks of the air and the water round it that press on it.
const AIR_A_TICK: u64 = 150_000;
/// What a structure sways loses of its swing: masonry and timber 5 % of
/// what would stop it at once.
const DAMPING: f64 = 0.05;
/// Faces that crack in one tick in one structure, at most.
const CRACKS_A_TICK: usize = 24;
/// Of those within so many metres only those crack at once that are nearly as
/// badly off as the worst: the others are asked again once it is known what
/// the crack did to them. What is further off does not feel it at once and
/// goes on by what is known.
const FEELS_M: f64 = 0.7;
const NEARLY: f64 = 0.75;
/// When less than this much of it is left, what is known of a structure is no
/// good for the rest.
const LEFT: f64 = 0.6;
/// Wind under this pressure (pascals, 7 m/s) is not reckoned with.
const CALM_PA: f64 = 30.0;
/// How far a structure slides over the ground before it is loose, to its
/// breadth.
const SLID: f64 = 0.33;
/// How far it tips before it is, to where it does not fall back on its feet.
const TIPPED: f64 = 0.5;
/// What the earth beside a foot holds it with, pascals: against being
/// pulled out, and against being pushed aside.
const EARTH_HOLDS: f64 = 12e3;
const EARTH_STOPS: f64 = 50e3;
/// The blow that a pane bent past its strength breaks as if from, joules.
const PANE_J: f32 = 160.0;

/// What the weather and the ground do at this moment.
pub(crate) struct Moment<'a> {
    /// How the ground is thrown about, m/s².
    pub shake: DVec3,
    /// The wind at a place (metres) 10 m over the ground, m/s, and how much
    /// thinner the air is there, pascals.
    pub air: &'a dyn Fn(Vec3) -> (Vec3, f32),
}

/// Ticks between two looks at what lies on a structure and how the water
/// stands against it, and between two surveys of what only got snow or leaves.
const LOOKS: u64 = 24;
const SNOWS: u64 = 150;
/// For so many ticks it is known where something had cracked that no structure
/// has any more: it takes that long at most to find what is cut off and to
/// build it.
const LEFT_FOR: u64 = 300;
/// Trees round the player are looked at in a strong wind out to so many
/// chunks, so many columns of them a tick.
const TREES_ROUND: i32 = 90;
const COLUMNS_A_TICK: usize = 48;

/// A face that breaks this tick.
pub(crate) enum Break {
    /// These cells leave the world.
    Cells(Vec<(IVec3, MaterialId)>, Vec3),
    /// A pane breaks from here, struck this way.
    Pane(Vec3, Vec3, f32),
    /// The whole structure comes off the ground: how, and in how many ticks.
    Loose(Whole, Goes, u64),
}

/// All of a structure that has come off the ground.
#[derive(Clone)]
pub(crate) struct Whole {
    frame: Arc<Frame>,
    /// Which it is of all that did.
    which: u64,
}

impl Whole {
    /// Its cells that are left in the `world`.
    pub fn cells(&self, world: &World) -> CellSet {
        let mut out = CellSet::default();
        for n in &self.frame.nodes {
            for (slot, cells) in lumps::carrying(&n.lump().cells, world.chunk(n.chunk)) {
                out.add((n.chunk * CHUNK + lumps::slot_place(slot)).div_euclid(IVec3::splat(BRICK)), &cells);
            }
        }
        out
    }
}

/// How something goes that has stood on the ground: how fast it slides, m/s,
/// and tips, rad/s, over which place, global cells.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Goes {
    pub slides: Vec3,
    pub spin: Vec3,
    pub about: Vec3,
}

/// How a face is loaded, for a view of it.
#[derive(Clone, Copy, Debug)]
pub struct Loaded {
    /// Its middle, global cells, and the axis it lies across.
    pub at: Vec3,
    pub axis: usize,
    /// m²
    pub area: f32,
    /// The share of what it stands that is asked of it: at 1 it cracks.
    pub usage: f32,
}

/// A structure as a game or a test may ask after it.
#[derive(Clone, Copy, Debug)]
pub struct Standing {
    /// The middle of its feet and how high it goes, global cells.
    pub foot: Vec3,
    pub top: f32,
    pub mass_kg: f32,
    pub lumps: usize,
    pub faces: usize,
    /// How long one swing takes along x and along z, seconds.
    pub period: [f32; 2],
    /// The most that is asked of one of its faces now, to what it stands.
    pub usage: f32,
}

struct Structure {
    frame: Arc<Frame>,
    known: Option<Analysis>,
    work: Option<(u64, Task<Analysis>)>,
    /// It was looked at with the wind (`true`) or is to be.
    windy: bool,
    /// Where it had given under its own weight when it was looked at last,
    /// if it was.
    soft: Option<Arc<frame::Soft>>,
    /// Where it has cracked since, which what is known does not know of.
    cracks: Vec<Crack>,
    /// The bonds that have nothing left to break.
    spent: FastSet<u32>,
    /// The bonds that have cracked but are held shut by what lies on them.
    joints: Vec<Joint>,
    /// What was found at the faces that were looked at closely.
    cuts: FastMap<u32, Cut>,
    /// It came off the ground whole: nothing else happens to it until it is
    /// looked at again without what has left.
    leaves: Option<Leaves>,
    /// What it was before the last change, as long as this is not known: a
    /// wall that has cracked bears its loads while somebody works out how.
    before: Option<Box<Structure>>,
    /// How it is bent along x and z.
    swing: [Swing; 2],
    footing: Footing,
    /// How much there is of each load now.
    now: [f64; CASES],
    /// The faces that could be asked too much as long as there is no more of
    /// each load than this.
    watch: Option<([f64; CASES], Vec<u32>)>,
    /// What lies on it, or the water at it, is not what it was looked at
    /// with at this tick.
    stale: bool,
    looked: u64,
    /// Since when it has asked to be looked at.
    asks: Option<u64>,
    wet: bool,
    rests: (usize, i64),
    /// The face that was asked the most of when they were last gone over,
    /// global cells, and how much of its strength that was.
    tight: Option<(Vec3, f32)>,
}

/// Which it is of all that came off the ground, and the tick it leaves the
/// land.
#[derive(Clone, Copy)]
struct Leaves {
    which: u64,
    at: u64,
}

/// How far something is bent, how fast and how much faster: metres of a mass
/// on a spring that swings `pace` radians a second.
#[derive(Clone, Copy, Default)]
struct Swing {
    at: f64,
    speed: f64,
    push: f64,
    pace: f64,
}

/// A crack whose sides stand on one another. They do not hold on to each
/// other any more.
#[derive(Clone)]
struct Joint {
    bond: u32,
    /// How far they have slipped or tipped, metres, and how fast they do.
    slip: f64,
    speed: f64,
    open: Opened,
}

/// The place of such a crack, for what it goes through when that is no longer
/// a part of any structure: the axis and the plane it lies across, the corner
/// of the side of a chunk that it is in, and which columns of cells it parts
/// there, a row for each step along the third axis. (Not those of iron: that
/// goes on through it.)
#[derive(Clone)]
struct Opened {
    place: frame::Place,
    axis: usize,
    plane: i32,
    /// ([`frame::Bond::neck`])
    neck: bool,
    corner: (i32, i32),
    cols: Arc<[u32; CHUNK as usize]>,
}

impl Opened {
    fn new(b: &frame::Bond, cols: &[section::Column]) -> Self {
        let side = |c: i32| c.div_euclid(CHUNK) * CHUNK;
        let corner = cols.first().map_or((0, 0), |c| (side(c.u), side(c.v)));
        let mut rows = [0; CHUNK as usize];
        cols.iter().filter(|c| !c.grade.ductile).for_each(|c| rows[(c.v - corner.1) as usize] |= 1 << (c.u - corner.0));
        Self { place: b.place(), axis: b.section.axis, plane: b.section.plane, neck: b.neck, corner, cols: Arc::new(rows) }
    }

    fn columns(&self) -> impl Iterator<Item = (i32, i32)> + '_ {
        let there = |i: &i32| self.cols[(i / CHUNK) as usize] >> (i % CHUNK) & 1 != 0;
        (0..CHUNK * CHUNK).filter(there).map(|i| (self.corner.0 + i % CHUNK, self.corner.1 + i / CHUNK))
    }

    /// Does it reach into the box from `lo` to `hi`?
    fn meets(&self, lo: IVec3, hi: IVec3) -> bool {
        let (u, v) = ((self.axis + 1) % 3, (self.axis + 2) % 3);
        let along = |at: i32, a: usize| at < hi[a] && at + CHUNK > lo[a];
        (lo[self.axis] + 1..hi[self.axis]).contains(&self.plane) && along(self.corner.0, u) && along(self.corner.1, v)
    }
}

/// The cells of `world` that go to dust when all these cracks part it. The
/// faces of a bed are parted as one: each by itself, the two sides would hang
/// together by their teeth from one to the next.
fn part_along(world: &World, open: &[Opened]) -> Vec<(IVec3, MaterialId)> {
    let mut beds: BTreeMap<(usize, i32, bool), Vec<&Opened>> = BTreeMap::new();
    open.iter().for_each(|o| beds.entry((o.axis, o.plane, o.neck)).or_default().push(o));
    let there = |p: IVec3| Some(world.material(p)).filter(|&m| crate::support::carries(m));
    let gone = crate::crew::share(&beds.into_iter().collect::<Vec<_>>(), |&((axis, plane, neck), ref of)| {
        let whole = |&(u, v): &(i32, i32)| {
            let at = |a: i32| {
                let mut p = IVec3::ZERO;
                (p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]) = (a, u, v);
                p
            };
            there(at(plane - 1)).is_some() && (neck || there(at(plane)).is_some() && !parted(&there, &at, plane))
        };
        let mut cols: Vec<_> = of.iter().flat_map(|o| o.columns()).filter(whole).collect();
        cols.sort_unstable();
        cols.dedup();
        section::crack(axis, plane, &cols, neck, there)
    });
    let mut gone: Vec<_> = gone.concat().into_iter().filter_map(|p| Some((p, there(p)?))).collect();
    gone.sort_unstable_by_key(|(p, _)| (p.z, p.y, p.x));
    gone.dedup();
    gone
}

/// Of the cracks that there `were`, keep those that are not in what is there
/// `now`: what they go through is on its way out of the land.
fn leave_behind<'a>(left: &mut Vec<(u64, Opened)>, tick: u64, were: &[Joint], now: impl Iterator<Item = &'a Joint>) {
    let now: FastSet<_> = now.map(|j| Arc::as_ptr(&j.open.cols)).collect();
    left.extend(were.iter().filter(|j| !now.contains(&Arc::as_ptr(&j.open.cols))).map(|j| (tick, j.open.clone())));
}

/// How a structure has moved on the ground.
#[derive(Clone, Copy, Default)]
struct Footing {
    /// How far it has slid along x and z, metres, and how fast it does.
    slid: DVec2,
    slides: DVec2,
    /// How far it has tipped, radians, how fast it does and which way.
    tilt: f64,
    tips: f64,
    over: DVec2,
}

/// A place that gave way: when, metres, and how much was asked of it.
#[derive(Clone, Copy)]
struct Crack {
    tick: u64,
    at: DVec3,
    usage: f64,
}

/// What a survey of some chunks comes back with.
type Surveyed = (Found, Arc<Kinds>);

/// See the [module's notes](self).
#[derive(Default)]
pub struct Strain {
    on: bool,
    /// Everything is to be looked at.
    fresh: bool,
    kinds: Option<Arc<Kinds>>,
    tiles: Tiles,
    seams: Seams,
    dirty: FastSet<IVec3>,
    /// Chunks that only got snow or leaves, and those where water came or went.
    snowed: FastSet<IVec3>,
    washed: FastSet<IVec3>,
    /// The trees of the land that were looked at, and how far round where.
    minded: FastSet<IVec3>,
    round: (IVec3, usize),
    survey: Option<(u64, u64, Task<Surveyed>)>,
    /// The chunks it was sent to.
    asked: Vec<IVec3>,
    structures: Vec<Structure>,
    /// Cracks that no structure has any more, and since when.
    left: Vec<(u64, Opened)>,
    /// How many have come off the ground whole.
    gone: u64,
    rows: Rows,
    loose: loose::Loose,
}

impl Strain {
    /// Do loads break what is built?
    pub fn on(&self) -> bool {
        self.on
    }

    pub(crate) fn turn(&mut self, on: bool) {
        if self.on != on {
            *self = Self { on, fresh: on, ..Default::default() };
        }
    }

    /// The land changed there.
    pub(crate) fn hear(&mut self, changes: &[ChangeSet]) {
        if !self.on {
            return;
        }
        use crate::material::{ids::SNOW, is_foliage, is_water};
        use crate::support::carries;
        // (they lie on it or hang on it, and come and go all the time)
        let lies = |m: MaterialId| m == SNOW || is_foliage(m);
        let mut note = |old: MaterialId, new: MaterialId, chunks: &mut dyn Iterator<Item = IVec3>| {
            let set = if [old, new].iter().any(|&m| carries(m) && m != SNOW) {
                &mut self.dirty
            } else if lies(old) || lies(new) {
                &mut self.snowed
            } else if is_water(old) || is_water(new) {
                &mut self.washed
            } else {
                return;
            };
            set.extend(chunks);
        };
        for cs in changes {
            match &cs.swaps {
                Some(swaps) => swaps.iter().for_each(|s| note(s.old, s.new, &mut std::iter::once(split_cell(s.brick * BRICK).0))),
                None => cs.runs.iter().for_each(|r| note(r.old, r.new, &mut r.segments(CHUNK).map(|(a, _)| split_cell(a).0))),
            }
        }
    }

    /// These chunks have come into the world or left it.
    pub(crate) fn meet(&mut self, world: &World, chunks: &[IVec3]) {
        if self.on {
            self.dirty.extend(chunks.iter().filter(|c| world.chunk(**c).is_some_and(|k| k.revision > 0)));
        }
    }

    /// A strong wind blows: the trees the land came with, round the player
    /// at `at`, have to bear it too.
    pub(crate) fn mind_trees(&mut self, world: &World, at: IVec3) {
        let Some(kinds) = self.kinds.clone().filter(|_| self.on) else { return };
        let c = split_cell(at).0;
        if (c - self.round.0).with_y(0).abs().max_element() > 16 {
            self.round = (c, 0);
        }
        let side = 2 * TREES_ROUND + 1;
        let (from, all) = (self.round.1, (side * side) as usize);
        self.round.1 = (from + COLUMNS_A_TICK).min(all);
        for i in from..self.round.1 {
            // in a square spiral, the nearest first
            let d = spiral(i as i32);
            for y in -20..60 {
                let p = self.round.0 + IVec3::new(d.0, y, d.1);
                let Some(chunk) = world.chunk(p).filter(|k| k.revision == 0 && !k.is_collapsed()) else { continue };
                if kinds.wooded(chunk) && self.minded.insert(p) {
                    self.dirty.insert(p);
                }
            }
        }
    }

    /// Is the work the next tick needs still under way?
    pub(crate) fn waits(&mut self, tick: u64) -> bool {
        let survey = self.survey.as_mut().is_some_and(|(due, _, t)| *due <= tick && !t.done());
        survey || self.loose.waits(tick) || self.structures.iter_mut().any(|s| s.work.as_mut().is_some_and(|(due, t)| *due <= tick && !t.done()))
    }

    /// Is everything that has changed known by now?
    pub fn settled(&self) -> bool {
        !self.fresh && self.dirty.is_empty() && self.survey.is_none() && self.structures.iter().all(|s| s.work.is_none() && s.asks.is_none())
    }

    /// Take in what is due, send out what has changed.
    pub(crate) fn follow(
        &mut self,
        tick: u64,
        world: &World,
        natural: Option<&crate::gen::GenParams>,
        weights: impl Fn() -> Vec<(Vec3, f64)>,
        flow: impl Fn(Vec3, Vec3) -> Vec3,
        windy: impl Fn(Vec3) -> bool,
    ) {
        if !self.on {
            return;
        }
        if self.survey.as_ref().is_some_and(|s| s.0 <= tick) {
            let (_, since, task) = self.survey.take().expect("it is due");
            let (found, kinds) = task.wait();
            self.kinds = Some(kinds);
            self.take_in(found, since);
            self.left.retain(|l| l.0 + LEFT_FOR > tick);
        }
        for s in &mut self.structures {
            if s.work.as_ref().is_some_and(|w| w.0 <= tick) {
                let found = s.work.take().expect("it is due").1.wait();
                s.soft = Some(found.soft.clone());
                (s.known, s.watch) = (Some(found), None);
                // it swings on from where what it was has got to
                if let Some(was) = s.before.take() {
                    (s.swing, s.footing) = (was.swing, was.footing);
                    s.joints = s.frame.inherit(&was);
                    leave_behind(&mut self.left, tick, &was.joints, s.joints.iter());
                }
            }
        }

        if tick.is_multiple_of(SNOWS) {
            self.dirty.extend(self.snowed.drain());
        }
        if self.survey.is_none() && (self.fresh || !self.dirty.is_empty()) {
            self.send_out(tick, world, natural);
        }
        let mut rests = None;
        if tick.is_multiple_of(LOOKS) {
            let all = rests.insert(weights());
            for s in &mut self.structures {
                let lies = s.frame.lies_on(all);
                s.stale |= lies != s.rests;
                s.rests = lies;
                let washed = |c: &IVec3| [IVec3::ZERO, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z].iter().any(|d| self.washed.contains(&(*c + d)));
                if !self.washed.is_empty() && s.frame.chunks.iter().any(washed) {
                    (s.stale, s.wet) = (true, true);
                }
            }
            self.washed.clear();
        }
        // what stands anew, or in a wind that it was not looked at in, or
        // under something else, asks to be looked at; who has asked for longest
        // comes first
        let mut asking = vec![];
        for (i, s) in self.structures.iter_mut().enumerate() {
            if s.work.is_some() {
                continue;
            }
            let windy = s.windy || windy(s.frame.foot.as_vec3() / VOXEL_M);
            let known = s.known.is_some() && windy == s.windy && !(s.stale && tick >= s.looked + LOOKS);
            s.asks = (!known).then(|| s.asks.unwrap_or(tick));
            asking.extend(s.asks.map(|since| (since, i, windy)));
        }
        asking.sort_unstable();
        let lent = !self.loose.asks();
        for (_, i, windy) in asking {
            let s = &mut self.structures[i];
            let lo = s.frame.chunks[0];
            let (lo, hi) = s.frame.chunks.iter().fold((lo, lo), |(a, b), &c| (a.min(c), b.max(c)));
            let (lo, hi) = ((lo * CHUNK).as_vec3(), ((hi + 1) * CHUNK).as_vec3());
            let wet = s.wet || s.frame.wet;
            let size = (hi - lo) / crate::RES as f32;
            let bricks = if windy || wet { ((size.x + 60.0) * (size.y + 3.0) * (size.z + 60.0)) as u64 } else { 0 };
            let takes = (s.frame.flops() + s.frame.eases(s.soft.is_some())) / FLOPS_A_TICK + bricks / AIR_A_TICK + s.frame.bonds.len() as u64 / BONDS_A_TICK;
            let Some((row, due)) = self.rows.for_what_stands(tick, takes, lent) else { continue };
            (s.windy, s.stale, s.looked, s.asks) = (windy, false, tick, None);
            let all = rests.get_or_insert_with(&weights);
            let weights = all.iter().copied().filter(|(p, _)| p.cmpge(lo).all() && p.cmple(hi).all()).collect();
            let around = Around {
                weights,
                flow: if wet { flow(lo, hi) } else { Vec3::ZERO },
                windy,
                wet,
                soft: s.soft.clone(),
                cracked: s.frame.inherit(s.acting()).iter().map(|j| j.bond).collect(),
            };
            let (frame, land) = (s.frame.clone(), world.snapshot());
            s.work = Some((due + SOLVE_TICKS, Task::given(|job| crate::crew::queue(row, job), move || frame.analyse(&land, &around))));
        }
    }

    /// Everything that is built, or what stands where the land changed, is
    /// looked at on another thread.
    fn send_out(&mut self, tick: u64, world: &World, natural: Option<&crate::gen::GenParams>) {
        let kinds = Arc::new(Kinds::now(natural.is_some()));
        let mut seeds: Vec<IVec3> = if std::mem::take(&mut self.fresh) {
            world.chunk_coords().filter(|c| world.chunk(*c).is_some_and(|k| (natural.is_none() || k.revision > 0) && kinds.built(k))).collect()
        } else {
            let near = |c: IVec3| [IVec3::ZERO, IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z].map(|d| c + d);
            // (what is not known yet is not asked again before it is: under
            // a load that goes on breaking it, it never would be)
            let held: FastSet<IVec3> = self.structures.iter().filter(|s| s.known.is_none()).flat_map(|s| s.frame.chunks.iter().copied()).collect();
            let ready: Vec<IVec3> = self.dirty.iter().copied().filter(|&c| !near(c).iter().any(|c| held.contains(c))).collect();
            if ready.is_empty() {
                return;
            }
            ready.iter().for_each(|c| {
                self.dirty.remove(c);
            });
            ready.iter().flat_map(|&c| near(c)).collect()
        };
        seeds.sort_unstable_by_key(|c| c.to_array());
        seeds.dedup();
        let touched: usize = self.structures.iter().filter(|s| s.meets(&seeds)).map(|s| s.frame.nodes.len()).sum();
        let due = tick + SURVEY_TICKS + seeds.len() as u64 / CHUNKS_A_TICK + touched as u64 / LUMPS_A_TICK;
        self.asked = seeds.clone();
        let survey = Survey {
            world: world.snapshot(),
            natural: natural.cloned(),
            tiles: std::mem::take(&mut self.tiles),
            seams: std::mem::take(&mut self.seams),
            seeds,
            shut: Arc::default(),
        };
        self.survey = Some((due, tick, Task::new(move || (survey.run(&kinds), kinds))));
    }

    /// What a survey found takes the place of what was known there.
    fn take_in(&mut self, found: Found, since: u64) {
        (self.tiles, self.seams) = (found.tiles, found.seams);
        let asked = std::mem::take(&mut self.asked);
        let (old, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.structures).into_iter().partition(|s| s.meets(&asked));
        self.structures = kept;
        let mut old: Vec<Option<Structure>> = old.into_iter().map(Some).collect();
        // of each that was there, what is left of it
        let mut heirs: Vec<Vec<usize>> = vec![vec![]; old.len()];
        for frame in found.frames {
            // the very same: it goes on as it was
            if let Some(mut same) = old.iter_mut().find(|s| s.as_ref().is_some_and(|s| s.frame.same(&frame))).and_then(Option::take) {
                same.cracks.retain(|c| c.tick >= since);
                same.leaves = same.leaves.filter(|l| l.at > since);
                self.structures.push(Structure { stale: true, ..same });
                continue;
            }
            // it swings on as what it was part of did
            let met = |s: &Option<Structure>| s.as_ref().filter(|s| s.meets(&frame.chunks)).map(|s| s.frame.nodes.len());
            let was = (0..old.len()).filter(|&i| met(&old[i]).is_some()).max_by_key(|&i| met(&old[i]));
            was.inspect(|&i| heirs[i].push(self.structures.len()));
            let cracks = old.iter().flatten().flat_map(|s| &s.cracks).filter(|c| c.tick >= since && frame.near(c.at)).copied().collect();
            let was = was.and_then(|i| old[i].as_ref());
            let joints = was.map_or(vec![], |w| frame.inherit(w.acting()));
            self.structures.push(Structure {
                known: None,
                work: None,
                windy: was.is_some_and(|w| w.windy),
                soft: was.and_then(|w| w.soft.clone()),
                cracks,
                spent: FastSet::default(),
                cuts: FastMap::default(),
                joints,
                leaves: was.and_then(|w| w.acting().leaves).filter(|l| l.at > since),
                before: None,
                swing: was.map_or(Default::default(), |w| w.acting().swing),
                footing: Footing::default(),
                now: [0.0; CASES],
                watch: None,
                stale: false,
                looked: since,
                asks: was.and_then(|w| w.asks),
                wet: was.is_some_and(|w| w.wet),
                rests: (0, 0),
                tight: None,
                frame: Arc::new(frame),
            });
        }
        // the largest part of each acts as the whole did until it is known
        for (was, heirs) in old.into_iter().zip(heirs) {
            let Some(mut was) = was.and_then(Structure::into_acting) else { continue };
            leave_behind(&mut self.left, since, &was.joints, heirs.iter().flat_map(|&i| &self.structures[i].joints));
            was.leaves = was.leaves.filter(|l| l.at > since);
            let left: f64 = heirs.iter().map(|&i| self.structures[i].frame.mass).sum();
            let heir = heirs.into_iter().max_by_key(|&i| self.structures[i].frame.nodes.len());
            if let Some(i) = heir.filter(|_| left >= LEFT * was.frame.mass) {
                self.structures[i].before = Some(Box::new(was));
            }
        }
        let key = |s: &Structure| (s.frame.nodes[0].chunk.to_array(), s.frame.nodes[0].lump);
        self.structures.sort_by_key(key);
    }

    /// It takes until this tick for `whole` to leave the land.
    pub(crate) fn put_off(&mut self, whole: &Whole, until: u64) {
        let acting = self.structures.iter_mut().map(Structure::acting_mut);
        acting.filter_map(|s| s.leaves.as_mut()).filter(|l| l.which == whole.which).for_each(|l| l.at = until);
    }

    /// `b` has just come out of the land. The cracks in it come along: for as
    /// long as it stood, its parts only stood on one another there. (If that
    /// was forgotten, a house that a quake had cracked all over would be as
    /// good as new the moment that it lost its foot.)
    pub(crate) fn came_off(&mut self, tick: u64, b: &crate::body::VoxelBody) {
        if !self.on {
            return;
        }
        let lo = b.pos.as_ivec3();
        let (own, lost) = (self.structures.iter().flat_map(|s| &s.acting().joints).map(|j| &j.open), self.left.iter().map(|l| &l.1));
        let open: Vec<Opened> = own.chain(lost).filter(|o| o.meets(lo, lo + b.dims)).cloned().collect();
        self.loose.came_off(tick, b, open);
    }

    /// `whole` has left the land. What was built onto it meanwhile, or was
    /// all that was left of it, is looked at without it.
    pub(crate) fn has_left(&mut self, whole: &Whole) {
        let own = self.structures.iter().filter(|s| s.acting().leaves.is_some_and(|l| l.which == whole.which));
        self.dirty.extend(own.flat_map(|s| &s.frame.chunks).copied());
    }

    /// A tick of the loads. What breaks under them is for the caller to
    /// break.
    pub(crate) fn load(&mut self, tick: u64, world: &World, moment: &Moment) -> Vec<Break> {
        let mut out = vec![];
        let Some(kinds) = self.kinds.clone().filter(|_| self.on) else { return out };
        // How each is loaded is soon told. What that breaks takes far longer,
        // and is another matter for every one of them.
        let mut strained: Vec<&mut Structure> = vec![];
        for s in self.structures.iter_mut().map(Structure::acting_mut) {
            let Some(known) = s.known.as_ref().filter(|_| s.leaves.is_none()) else { continue };
            s.now = s.frame.moment(known, moment, &mut s.swing);
            if let Some(goes) = if s.frame.rooted { None } else { s.frame.moves(known, &mut s.now, &mut s.footing) } {
                let after = crate::sim::publish_delay(s.frame.solid);
                self.gone += 1;
                (s.leaves, s.footing) = (Some(Leaves { which: self.gone, at: tick + after }), Footing::default());
                out.push(Break::Loose(Whole { frame: s.frame.clone(), which: self.gone }, goes, after));
                continue;
            }
            let most: f64 = s.now.iter().zip(known.top).map(|(c, t)| c.abs() * f64::from(t)).sum();
            s.tight = None;
            if most >= 1.0 || !s.joints.is_empty() {
                strained.push(s);
            }
        }
        let broken = crate::crew::hand_out(strained, |s| s.crack(tick, world, &kinds));
        let mut cracks: Vec<Crack> = vec![];
        for (new, mut breaks) in broken {
            cracks.extend(new);
            out.append(&mut breaks);
        }
        if !cracks.is_empty() {
            for s in
                self.structures.iter_mut().flat_map(|s| [s.before.as_deref_mut().map(|b| (&b.frame, &mut b.cracks)), Some((&s.frame, &mut s.cracks))]).flatten()
            {
                s.1.extend(cracks.iter().filter(|c| s.0.near(c.at)));
            }
        }
        out
    }

    /// How the faces of every structure are loaded now, those that bear at
    /// least `from` of what they stand.
    pub fn loaded(&self, from: f32) -> Vec<Loaded> {
        let mut out = vec![];
        for s in self.structures.iter().map(Structure::acting) {
            let Some(known) = &s.known else { continue };
            for (i, b) in (0..).zip(&s.frame.bonds) {
                let usage = s.asked(known, i) as f32;
                if usage >= from {
                    out.push(Loaded { at: (b.section.centre / f64::from(VOXEL_M)).as_vec3(), axis: b.section.axis, area: b.section.area as f32, usage });
                }
            }
        }
        out
    }

    /// Where something is closest to giving way in this tick, if it is asked
    /// at least `from` of its strength: global cells, how much, of what.
    pub fn strained(&self, world: &World, from: f32) -> Option<(Vec3, f32, MaterialId)> {
        let (at, usage) = self.structures.iter().filter_map(|s| s.acting().tight).filter(|t| t.1 >= from).max_by(|a, b| a.1.total_cmp(&b.1))?;
        let near = [IVec3::ZERO, IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
        let material = near.iter().map(|d| world.material(at.floor().as_ivec3() + *d)).find(|&m| crate::support::carries(m));
        Some((at, usage, material.unwrap_or(crate::material::ids::STONE)))
    }

    /// Everything that stands and is known.
    pub fn standing(&self) -> Vec<Standing> {
        let of = |s: &Structure| {
            let s = s.acting();
            let known = s.known.as_ref()?;
            let usage = (0..known.forces.len() as u32).map(|i| s.asked(known, i)).fold(0.0, f64::max);
            Some(Standing {
                foot: (s.frame.foot / f64::from(VOXEL_M)).as_vec3(),
                top: (s.frame.top() / f64::from(VOXEL_M)) as f32,
                mass_kg: s.frame.mass as f32,
                lumps: s.frame.nodes.len(),
                faces: s.frame.bonds.len(),
                period: known.sway.map(|w| (std::f64::consts::TAU / w) as f32),
                usage: usage as f32,
            })
        };
        self.structures.iter().filter_map(of).collect()
    }
}

impl Structure {
    /// Is it in one of these chunks (sorted)?
    fn meets(&self, chunks: &[IVec3]) -> bool {
        self.frame.chunks.iter().any(|c| chunks.binary_search_by_key(&c.to_array(), |c| c.to_array()).is_ok())
    }

    /// Its faces that are asked too much now crack: where, and what comes of
    /// that.
    fn crack(&mut self, tick: u64, world: &World, kinds: &Kinds) -> (Vec<Crack>, Vec<Break>) {
        let mut out = vec![];
        let Some(known) = &self.known else { return (vec![], out) };
        if !self.watch.as_ref().is_some_and(|w| self.now.iter().zip(w.0).all(|(c, most)| c.abs() <= most)) {
            self.watch = Some(known.suspects(&self.now));
        }
        let suspects = &self.watch.as_ref().expect("just looked for").1;
        let open = self.joints.len();
        let mut found =
            Cracking { tick, old: &self.cracks, new: vec![], spent: &mut self.spent, joints: &mut self.joints, cuts: &mut self.cuts, out: &mut out };
        self.tight = self.frame.crack(known, suspects, &self.now, world, kinds, &mut found);
        let new = found.new;
        // (a crack inside of it changes nothing in the world, and yet it does
        // not bear what it did)
        self.stale |= self.joints.len() > open && out.is_empty();
        (new, out)
    }

    /// Has this bond cracked and stands on itself?
    fn open(&self, bond: u32) -> bool {
        self.joints.binary_search_by_key(&bond, |j| j.bond).is_ok()
    }

    /// How much is asked of it now, to what it stands: nothing of what has
    /// given way, though the forces are known only for when it still held.
    fn asked(&self, known: &Analysis, bond: u32) -> f64 {
        if self.spent.contains(&bond) {
            return 0.0;
        }
        self.frame.asked(known, &self.now, bond, |b| self.open(b))
    }

    /// Itself if it is known, else what it was before.
    fn acting(&self) -> &Self {
        self.before.as_deref().filter(|_| self.known.is_none()).unwrap_or(self)
    }

    fn acting_mut(&mut self) -> &mut Self {
        if self.known.is_none() && self.before.is_some() {
            return self.before.as_mut().expect("just looked");
        }
        self
    }

    /// The one of them that is known.
    fn into_acting(self) -> Option<Self> {
        if self.known.is_some() {
            Some(self)
        } else {
            self.before.map(|b| *b)
        }
    }
}

/// The cracks of one structure in one tick.
struct Cracking<'a> {
    tick: u64,
    /// Those that what is known does not know of, and those of this tick.
    old: &'a [Crack],
    new: Vec<Crack>,
    spent: &'a mut FastSet<u32>,
    joints: &'a mut Vec<Joint>,
    cuts: &'a mut FastMap<u32, Cut>,
    out: &'a mut Vec<Break>,
}

/// The columns of cells that a bond holds by, in the chunks as they were at
/// these revisions. In a quake hundreds of faces are asked too much at every
/// tick and give nowhere yet: they are gone over once, and again when
/// something there has changed.
struct Cut {
    of: [Option<u64>; 4],
    columns: Vec<section::Column>,
    /// The tick it was asked for last.
    asked: u64,
}

/// So many of them are kept, besides those of this tick.
const CUTS_KEPT: usize = 512;

impl Cracking<'_> {
    /// Is it to wait until it is known what a crack beside it did?
    fn waits(&self, at: DVec3, usage: f64) -> bool {
        let near = |c: &&Crack| c.at.distance(at) < FEELS_M;
        self.old.iter().filter(near).any(|c| usage < c.usage) || self.new.iter().filter(near).any(|c| usage < NEARLY * c.usage)
    }
}

impl Frame {
    /// What has cracked in `was` and is in this one too.
    fn inherit(&self, was: &Structure) -> Vec<Joint> {
        if std::ptr::eq(self, &*was.frame) || was.joints.is_empty() {
            return was.joints.clone();
        }
        let places: Vec<_> = was.joints.iter().map(|j| was.frame.place(j.bond)).collect();
        let found = self.at_places(places.iter());
        // (where it has come apart only rags are left of it)
        let there = found.into_iter().map(|b| b.filter(|&b| !(self.bonds[b as usize].rag || self.bonds[b as usize].section.of_iron())));
        let mut out: Vec<Joint> = there.zip(&was.joints).filter_map(|(bond, j)| Some(Joint { bond: bond?, ..j.clone() })).collect();
        out.sort_by(|a, b| a.bond.cmp(&b.bond).then(b.slip.total_cmp(&a.slip)));
        out.dedup_by_key(|j| j.bond);
        out
    }

    /// Is it the same structure, cell for cell?
    fn same(&self, o: &Self) -> bool {
        self.nodes.len() == o.nodes.len()
            && self.nodes.iter().zip(&o.nodes).all(|(a, b)| a.chunk == b.chunk && a.lump == b.lump && Arc::ptr_eq(&a.tile, &b.tile))
    }

    /// How much there is of each load at this moment.
    fn moment(&self, known: &Analysis, m: &Moment, swing: &mut [Swing; 2]) -> [f64; CASES] {
        let mut c = [0.0; CASES];
        c[frame::WEIGHT] = 1.0 + m.shake.y / G;
        c[frame::LOAD] = c[frame::WEIGHT];
        for k in 0..2 {
            let ground = m.shake[2 * k];
            let bent = sway(&mut swing[k], known.sway[k], ground);
            // the shape it sways in goes its own way, the rest with the ground
            c[frame::SHAKE + k] = -ground;
            c[frame::SWAY + k] = bent + ground;
        }
        c[frame::WATER] = 1.0;
        if known.windy {
            let middle = self.foot.with_y((self.foot.y + self.top()) * 0.5).as_vec3() / VOXEL_M;
            let (wind, drop) = (m.air)(middle);
            let speed = f64::from(wind.length());
            let q = frame::pressure(speed, self.living);
            if q > 0.0 {
                let d = wind.as_dvec3() / speed;
                for (w, way) in skin::WINDS.iter().enumerate() {
                    let along = d.dot(way.as_dvec3()).max(0.0);
                    c[frame::WIND + w] = q * along * along;
                }
            }
            c[frame::BURST] = drop.into();
        }
        c
    }

    /// The share of what a bond stands that is asked of it `now`, where those
    /// that `open` tells of have cracked. The sides of a crack are crushed one
    /// by one, but they slide and tip with all of the bed beside it: while some
    /// of that holds, so does the rest.
    fn asked(&self, known: &Analysis, now: &[f64; CASES], bond: u32, open: impl Fn(u32) -> bool) -> f64 {
        let f = |i: u32| frame::sum(&known.forces[i as usize], now);
        self.asks_of(bond, f, |i| self.at_rest(known, i as usize), open)
    }

    /// The same for the forces `f` on the bonds, where there are those of
    /// `rest` in calm weather.
    fn asks_of(&self, bond: u32, f: impl Fn(u32) -> section::Force, rest: impl Fn(u32) -> section::Force, open: impl Fn(u32) -> bool) -> f64 {
        let section = |i: u32| &self.bonds[i as usize].section;
        if !open(bond) {
            return section(bond).usage(&f(bond));
        }
        let (bed, crushed) = (self.bed(bond), section(bond).crushed(&f(bond)));
        if bed.of.iter().all(|&b| open(b)) {
            crushed.max(bed.asked(section, f, rest))
        } else {
            crushed
        }
    }

    /// What a bond bears in calm weather.
    fn at_rest(&self, known: &Analysis, bond: usize) -> section::Force {
        let f = &known.forces[bond];
        std::array::from_fn(|a| f64::from(f[frame::WEIGHT][a]) + f64::from(f[frame::LOAD][a]))
    }

    /// The faces that give way now.
    fn crack(&self, known: &Analysis, suspects: &[u32], now: &[f64; CASES], world: &World, kinds: &Kinds, to: &mut Cracking) -> Option<(Vec3, f32)> {
        let mut tight: Option<(f64, usize)> = None;
        // (how much is asked of it, and has it cracked before?)
        let mut weak: Vec<(f64, usize, bool)> = vec![];
        let mut most = |usage: f64, i: usize| {
            if tight.is_none_or(|t| usage > t.0) {
                tight = Some((usage, i));
            }
        };
        for i in suspects.iter().filter(|i| !to.spent.contains(i) && to.joints.binary_search_by_key(*i, |j| j.bond).is_err()).map(|&i| i as usize) {
            let b = &self.bonds[i];
            let usage = b.section.usage(&frame::sum(&known.forces[i], now));
            most(usage, i);
            if usage > 1.0 && !b.section.ground {
                weak.push((usage, i, false));
            }
        }
        let open: Vec<u32> = to.joints.iter().map(|j| j.bond).collect();
        for j in to.joints.iter_mut().filter(|j| !to.spent.contains(&j.bond)) {
            let i = j.bond as usize;
            let s = &self.bonds[i].section;
            let f = frame::sum(&known.forces[i], now);
            let usage = self.asked(known, now, j.bond, |b| open.binary_search(&b).is_ok());
            most(usage, i);
            // it moves when all of the bed beside it is loose
            let bed = self.bed(j.bond);
            let loose = bed.of.iter().all(|b| open.binary_search(b).is_ok());
            let all = |i: u32| frame::sum(&known.forces[i as usize], now);
            let shoved = if loose { bed.shoved(|i| &self.bonds[i as usize].section, all, |i| self.at_rest(known, i as usize)) } else { -G };
            j.speed = (j.speed + shoved * DT).max(0.0);
            j.slip = if j.speed > 0.0 { j.slip + j.speed * DT } else { j.slip * (1.0 - DT) };
            if j.slip > bed.parts_at() || s.crushed(&f) > 1.0 {
                weak.push((usage.max(j.slip / bed.parts_at()), i, true));
            }
        }
        weak.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut panes: Vec<Vec3> = vec![];
        let mut lines = 0;
        let land_at = |b: &frame::Bond| Beside::new(world, &b.section, self.nodes[b.a.min(b.b) as usize].chunk);
        let mut cuts = std::mem::take(to.cuts);
        // (several faces at a time, of those whose turn it is)
        let look = |cuts: &mut FastMap<u32, Cut>, k: usize, to: &Cracking| {
            let i = weak[k].1;
            if cuts.get(&(i as u32)).is_none_or(|c| c.of != land_at(&self.bonds[i]).revisions(&self.bonds[i].section)) {
                let turn = |w: &&(f64, usize, bool)| {
                    let s = &self.bonds[w.1].section;
                    w.2 || s.stays_shut(&self.at_rest(known, w.1)) || !to.waits(s.centre, w.0)
                };
                let new = |w: &&(f64, usize, bool)| {
                    let b = &self.bonds[w.1];
                    cuts.get(&(w.1 as u32)).is_none_or(|c| c.of != land_at(b).revisions(&b.section))
                };
                let some: Vec<usize> = weak[k..].iter().filter(turn).filter(new).map(|w| w.1).take(CRACKS_A_TICK).collect();
                let found = crate::crew::share(&some, |&i| {
                    let (b, land) = (&self.bonds[i], land_at(&self.bonds[i]));
                    Cut { of: land.revisions(&b.section), columns: self.columns(b, &land, kinds, false), asked: to.tick }
                });
                cuts.extend(some.iter().map(|&i| i as u32).zip(found));
            }
            cuts.get_mut(&(i as u32)).expect("its turn has come").asked = to.tick;
        };
        for (k, &(usage, i, slipped)) in weak.iter().enumerate() {
            let b = &self.bonds[i];
            if to.new.len() >= CRACKS_A_TICK {
                break;
            }
            let f = frame::sum(&known.forces[i], now);
            let land = land_at(b);
            // what lies on it holds it shut: a crack shows, and that is all
            if !slipped && b.section.stays_shut(&self.at_rest(known, i)) {
                look(&mut cuts, k, to);
                let cols = &cuts[&(i as u32)].columns;
                let at = to.joints.partition_point(|j| j.bond < i as u32);
                to.joints.insert(at, Joint { bond: i as u32, slip: 0.0, speed: 0.0, open: Opened::new(b, cols) });
                let seen = section::rim(b.section.axis, b.section.plane, cols, |p| land.material(p) == crate::material::ids::AIR);
                let line = self.parting(b, &seen, &land, kinds, false);
                if !line.is_empty() {
                    to.out.push(Break::Cells(line, Vec3::ZERO));
                }
                lines += 1;
                if lines >= CRACKS_A_TICK {
                    break;
                }
                continue;
            }
            if to.waits(b.section.centre, usage) && !slipped {
                continue;
            }
            let crack = Crack { tick: to.tick, at: b.section.centre, usage };
            if let Some(pane) = [b.a, b.b].into_iter().find(|&n| self.nodes.get(n as usize).is_some_and(|n| n.lump().pane)) {
                let n = &self.nodes[pane as usize];
                let at = (n.at() / f64::from(VOXEL_M)).as_vec3();
                // (a pane breaks once, not once for every lump of it)
                if panes.iter().all(|p| p.distance(at) > 1.0 / VOXEL_M) {
                    panes.push(at);
                    let thin = (0..3).min_by_key(|&a| n.lump().layers[a].iter().filter(|l| **l > 0).count()).expect("three axes");
                    let mut way = Vec3::ZERO;
                    way[thin] = if f[thin] < 0.0 { -1.0 } else { 1.0 };
                    to.out.push(Break::Pane(n.cell_near(at).as_vec3() + 0.5, way, PANE_J));
                    to.new.push(crack);
                }
                to.spent.insert(i as u32);
                continue;
            }
            look(&mut cuts, k, to);
            let cols = &cuts[&(i as u32)].columns;
            let how = if slipped { Gives::All } else { section::gives(b.section.axis, b.section.plane, cols, b.section.centre, &f) };
            let gone = match how {
                Gives::Nothing => continue,
                Gives::Some(which) => self.parting(b, &which.iter().map(|&i| (cols[i].u, cols[i].v)).collect::<Vec<_>>(), &land, kinds, false),
                Gives::All => self.parting(b, &cols.iter().map(|c| (c.u, c.v)).collect::<Vec<_>>(), &land, kinds, true),
            };
            // (what it does next is seen when it is known what this did)
            to.spent.insert(i as u32);
            if !gone.is_empty() {
                // chips fly off the side that is pressed
                let mut away = Vec3::ZERO;
                away[(b.section.axis + 1) % 3] = -(f[3 + (b.section.axis + 2) % 3].signum() as f32) * 0.6 / VOXEL_M;
                to.out.push(Break::Cells(gone, away));
                to.new.push(crack);
            }
        }
        if cuts.len() > CUTS_KEPT {
            cuts.retain(|_, c| c.asked == to.tick);
        }
        *to.cuts = cuts;
        tight.map(|(usage, i)| ((self.bonds[i].section.centre / f64::from(VOXEL_M)).as_vec3(), usage as f32))
    }

    /// The columns of cells that a bond still holds by; with `all`, those
    /// too that a crack goes through beside the face.
    fn columns(&self, b: &frame::Bond, land: &Beside, kinds: &Kinds, all: bool) -> Vec<section::Column> {
        let (axis, plane) = (b.section.axis, b.section.plane);
        let ends: Vec<&frame::Node> = [b.a, b.b].iter().filter_map(|&n| self.nodes.get(n as usize)).collect();
        // the chunk that the layer below the plane is in
        let mut low = IVec3::ZERO;
        let home = ends[0].chunk;
        for a in [(axis + 1) % 3, (axis + 2) % 3] {
            low[a] = home[a] * CHUNK;
        }
        let there = |p: IVec3| {
            let m = land.material(p);
            crate::support::carries(m).then_some(m)
        };
        let own = |p: IVec3| ends.iter().any(|n| n.holds(p));
        let mut out = vec![];
        for v in 0..CHUNK {
            for u in 0..CHUNK {
                let at = |a: i32| {
                    let mut p = low;
                    p[axis] = a;
                    p[(axis + 1) % 3] += u;
                    p[(axis + 2) % 3] += v;
                    p
                };
                let (p, q) = (at(plane - 1), at(plane));
                let c = at(plane);
                let (u, v) = (c[(axis + 1) % 3], c[(axis + 2) % 3]);
                if b.neck {
                    // all of the layer under the plane, wherever it goes on
                    if let Some(m) = there(p).filter(|_| own(p)) {
                        out.push(section::Column { u, v, grade: kinds.grade[m as usize].across(axis) });
                    }
                    continue;
                }
                let (Some(m), Some(n)) = (there(p), there(q)) else { continue };
                // (roots are held by the ground on the other side)
                let held = if ends.len() < 2 { own(p) || own(q) } else { own(p) && own(q) };
                if !held || (!all && parted(&there, &at, plane)) {
                    continue;
                }
                let of = |m: MaterialId, p: IVec3| own(p).then(|| kinds.grade[m as usize]);
                let grade = match (of(m, p), of(n, q)) {
                    (Some(a), Some(b)) => a.with(&b),
                    (a, b) => a.or(b).expect("one is ours"),
                };
                out.push(section::Column { u, v, grade: grade.across(axis) });
            }
        }
        out
    }

    /// The cells to take out to part these columns of a bond. When it is to
    /// break right `through`, it is made sure that nothing hangs on.
    fn parting(&self, b: &frame::Bond, cols: &[(i32, i32)], land: &Beside, kinds: &Kinds, through: bool) -> Vec<(IVec3, MaterialId)> {
        let ends: Vec<&frame::Node> = [b.a, b.b].iter().filter_map(|&n| self.nodes.get(n as usize)).collect();
        let own = |p: IVec3| ends.iter().any(|n| n.holds(p)).then(|| land.material(p)).filter(|&m| crate::support::carries(m));
        let (axis, plane) = (b.section.axis, b.section.plane);
        let mut gone = section::crack(axis, plane, cols, b.neck, own);
        if through && !b.neck && self.hangs_on(b, &gone, land.world) {
            // straight through all of it: earlier cracks may hang together
            // by their teeth
            let all: Vec<_> = self.columns(b, land, kinds, true).iter().map(|c| (c.u, c.v)).collect();
            gone = section::crack(axis, plane, &all, true, own);
        }
        gone.sort_unstable_by_key(|p| (p.z, p.y, p.x));
        gone.dedup();
        gone.into_iter().filter_map(|p| Some((p, own(p)?))).collect()
    }

    /// Do the two sides of a bond still hold on to one another without the
    /// cells that are `gone`?
    fn hangs_on(&self, b: &frame::Bond, gone: &[IVec3], world: &World) -> bool {
        let (axis, plane) = (b.section.axis, b.section.plane);
        let (Some(low), Some(high)) = (self.nodes.get(b.a as usize), self.nodes.get(b.b as usize)) else { return true };
        let left = |n: &frame::Node| {
            let mut rows = lumps::left_of(&n.lump().cells, world.chunk(n.chunk));
            for (c, local) in gone.iter().map(|&p| split_cell(p)) {
                if c == n.chunk {
                    lumps::take(&mut rows, local);
                }
            }
            rows
        };
        let pieces = |n: &frame::Node| {
            let mut left = left(n);
            std::iter::from_fn(move || lumps::take_piece(&mut left)).collect::<Vec<_>>()
        };
        let (below, above) = (pieces(low), pieces(high));
        // pieces that touch across the face are one
        let touch = |a: &lumps::Rows, b: &lumps::Rows| {
            let (a, b) = (lumps::layer(a, axis, lumps::N - 1), lumps::layer(b, axis, 0));
            a.iter().zip(b).any(|(a, b)| a & b != 0)
        };
        let far = lumps::RAGGED as i32 + 1;
        let deep = |piece: &lumps::Rows, n: &frame::Node, low: bool| {
            let face = plane - n.chunk[axis] * CHUNK;
            (0..CHUNK).filter(|&l| if low { l < face - far } else { l >= face + far }).any(|l| lumps::layer(piece, axis, l as usize).iter().any(|w| *w != 0))
        };
        // (one that does not reach far enough in to tell is as good as deep)
        let any_below = below.iter().any(|p| deep(p, low, true));
        let any_above = above.iter().any(|p| deep(p, high, false));
        let mut group: Vec<usize> = (0..below.len() + above.len()).collect();
        for (i, a) in below.iter().enumerate() {
            for (j, _) in above.iter().enumerate().filter(|(_, b)| touch(a, b)) {
                let (x, y) = (group[i], group[below.len() + j]);
                group.iter_mut().filter(|g| **g == y).for_each(|g| *g = x);
            }
        }
        let down = |i: usize| !any_below || deep(&below[i], low, true);
        let up = |j: usize| !any_above || deep(&above[j], high, false);
        (0..below.len()).filter(|&i| down(i)).any(|i| (0..above.len()).any(|j| up(j) && group[i] == group[below.len() + j]))
    }

    /// Let it slip and rock on the ground under all that pushes it, and tell
    /// when it goes for good. What does so on shaking ground is shaken no
    /// more than the ground can hold it: that much is left of `now`.
    fn moves(&self, known: &Analysis, now: &mut [f64; CASES], on: &mut Footing) -> Option<Goes> {
        const SHAKEN: [usize; 4] = [frame::SHAKE, frame::SHAKE + 1, frame::SWAY, frame::SWAY + 1];
        // all of it on the ground, with so much of what the ground does to it
        // and of what it sways: how it is pushed along, what holds it, which
        // way it presses, and how far outside its feet
        let push = |now: &[f64; CASES], shaken: f64, swayed: f64| {
            let (f, m) = known.total.iter().zip(now).enumerate().fold((DVec3::ZERO, DVec3::ZERO), |(f, m), (i, (t, c))| {
                let c = c * if i >= frame::SWAY {
                    shaken * swayed
                } else if SHAKEN.contains(&i) {
                    shaken
                } else {
                    1.0
                };
                (f + t.0 * c, m + t.1 * c)
            });
            let press = -f.y + EARTH_HOLDS * self.sunk;
            let holds = section::SOIL_FRICTION * press.max(0.0) + EARTH_STOPS * self.sunk;
            let to = DVec2::new(-m.z, m.x) / press.max(1.0);
            (DVec2::new(f.x, f.z), holds, to, outside(&self.feet, (self.foot.x + to.x, self.foot.z + to.y)))
        };
        let dt = DT;
        let (along, holds, to, out) = push(now, 1.0, 1.0);
        // it slides against what holds it, and stops
        if along.length() > holds || on.slides != DVec2::ZERO {
            let way = if on.slides == DVec2::ZERO { along } else { on.slides }.normalize_or_zero();
            let next = on.slides + (along - way * holds) / self.mass * dt;
            // (what brakes it does not send it back)
            on.slides = if next.dot(way) <= 0.0 && along.length() <= holds { DVec2::ZERO } else { next };
            on.slid += on.slides * dt;
        } else {
            on.slid *= 1.0 - dt;
        }
        // it tips over an edge like a block, once it has come off the ground:
        // then only what the ground does moves it, and not what it had swung
        let high = (-known.total[frame::SHAKE].1.z / known.total[frame::SHAKE].0.x).max(0.1);
        let half = (-outside(&self.feet, (self.foot.x, self.foot.z))).max(0.01);
        let slow = 4.0 / 3.0 * (high * high + half * half) / G;
        if on.tilt > 0.0 {
            on.tips += (push(now, 1.0, 0.0).3.min(high) + on.tilt * high) / slow * dt;
        } else if out > 0.0 {
            (on.tips, on.over) = (out.min(high) / slow * dt, to.normalize_or_zero());
        }
        on.tilt += on.tips * dt;
        if on.tilt <= 0.0 {
            (on.tilt, on.tips) = (0.0, 0.0);
        }
        if along.length() > holds || out > 0.0 {
            let held = |share: f64| {
                let (along, holds, _, out) = push(now, share, 1.0);
                along.length() <= holds && out <= 0.0
            };
            let (mut low, mut high) = (0.0, 1.0);
            for _ in 0..10 {
                let middle = 0.5 * (low + high);
                *if held(middle) { &mut low } else { &mut high } = middle;
            }
            SHAKEN.iter().for_each(|&i| now[i] *= low);
        }
        (on.slid.length() > SLID * 2.0 * half || on.tilt * high > TIPPED * half).then(|| {
            // (it begins upright again, with what it took to get there)
            let rose = half * on.tilt - 0.5 * high * on.tilt * on.tilt;
            let spin = (on.tips * on.tips + 2.0 * rose.max(0.0) / slow).sqrt();
            let edge = self.foot + DVec3::new(on.over.x, 0.0, on.over.y) * half;
            Goes {
                slides: DVec3::new(on.slides.x, 0.0, on.slides.y).as_vec3(),
                spin: (DVec3::new(on.over.y, 0.0, -on.over.x) * spin).as_vec3(),
                about: (edge / f64::from(VOXEL_M)).as_vec3(),
            }
        })
    }
}

impl frame::Node {
    /// Its cell nearest to a place.
    fn cell_near(&self, at: Vec3) -> IVec3 {
        let corner = self.chunk * CHUNK;
        let cells = self
            .lump()
            .cells
            .iter()
            .enumerate()
            .flat_map(|(i, &row)| (0..CHUNK).filter(move |x| row >> x & 1 != 0).map(move |x| corner + IVec3::new(x, i as i32 % CHUNK, i as i32 / CHUNK)));
        cells.min_by(|a, b| (a.as_vec3() + 0.5).distance_squared(at).total_cmp(&(b.as_vec3() + 0.5).distance_squared(at))).expect("a lump has cells")
    }
}

/// The land at a face: most that is asked is of the chunks on its two sides.
struct Beside<'a> {
    world: &'a World,
    chunks: [(IVec3, Option<&'a Chunk>); 2],
}

impl<'a> Beside<'a> {
    fn new(world: &'a World, section: &section::Section, home: IVec3) -> Self {
        let mut chunks = [home; 2];
        for (c, layer) in chunks.iter_mut().zip([section.plane - 1, section.plane]) {
            c[section.axis] = layer.div_euclid(CHUNK);
        }
        Self { world, chunks: chunks.map(|c| (c, world.chunk(c))) }
    }

    /// How the chunks were changed last that [`Frame::columns`] looks at for
    /// this face.
    fn revisions(&self, section: &section::Section) -> [Option<u64>; 4] {
        const DEEP: i32 = lumps::RAGGED as i32 + 3;
        let of = |c: IVec3| self.chunks.iter().find(|k| k.0 == c).map_or_else(|| self.world.chunk(c), |k| k.1).map(|k| k.revision);
        [section.plane - 1 - DEEP, section.plane - 1, section.plane, section.plane + DEEP].map(|layer| {
            let mut c = self.chunks[0].0;
            c[section.axis] = layer.div_euclid(CHUNK);
            of(c)
        })
    }

    fn material(&self, p: IVec3) -> MaterialId {
        let (c, local) = split_cell(p);
        match self.chunks.iter().find(|k| k.0 == c) {
            Some((_, chunk)) => chunk.map_or(crate::material::ids::AIR, |k| k.get(local)),
            None => self.world.material(p),
        }
    }
}

/// Does a crack go through this column beside the plane?
fn parted(there: &dyn Fn(IVec3) -> Option<MaterialId>, at: &dyn Fn(i32) -> IVec3, plane: i32) -> bool {
    let through = |first: i32, step: i32| {
        let solid = |k: i32| there(at(first + step * k)).is_some();
        for k in 1..=lumps::RAGGED as i32 {
            if !solid(k) {
                return solid(k + 1) || solid(k + 2);
            }
        }
        false
    };
    through(plane - 1, -1) || through(plane, 1)
}

/// How far a point is outside an outline (counter-clockwise), or inside it
/// (negative).
fn outside(outline: &[(f64, f64)], p: (f64, f64)) -> f64 {
    match outline {
        [] => 0.0,
        [a] => (p.0 - a.0).hypot(p.1 - a.1),
        _ => (0..outline.len())
            .map(|i| {
                let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                ((p.0 - a.0) * dy - (p.1 - a.1) * dx) / dx.hypot(dy).max(1e-9)
            })
            .fold(f64::MIN, f64::max),
    }
}

/// A tick of a mass on a spring that swings `pace` radians a second by
/// itself, on ground that speeds up by `ground` m/s²: returns the pull of the
/// spring for each kilogram. (By the trapezium rule, which no step is too
/// long for.)
fn sway(s: &mut Swing, pace: f64, ground: f64) -> f64 {
    let (h, w) = (DT, pace);
    if s.pace != pace {
        // what is left of a house bends no further than it did, and no
        // harder: a stiff piece that came off it has not that far to go
        let less = (s.pace / pace).min(1.0);
        (s.at, s.speed, s.pace) = (s.at * less * less, s.speed * less, pace);
    }
    let Swing { at: x, speed: v, push: a, .. } = *s;
    let (x1, v1) = (x + h * v + h * h / 4.0 * a, v + h / 2.0 * a);
    let next = (-ground - 2.0 * DAMPING * w * v1 - w * w * x1) / (1.0 + DAMPING * w * h + w * w * h * h / 4.0);
    *s = Swing { at: x1 + h * h / 4.0 * next, speed: v1 + h / 2.0 * next, push: next, pace };
    w * w * s.at
}

/// The `i`th place of a square spiral round (0, 0).
fn spiral(i: i32) -> (i32, i32) {
    let ring = ((f64::from(i).sqrt() + 1.0) / 2.0) as i32;
    if ring == 0 {
        return (0, 0);
    }
    let (first, side) = ((2 * ring - 1).pow(2), 2 * ring);
    let (k, along) = ((i - first) / side, (i - first) % side);
    match k {
        0 => (ring, along - ring + 1),
        1 => (ring - along - 1, ring),
        2 => (-ring, ring - along - 1),
        _ => (along - ring + 1, -ring),
    }
}

/// Is a wind of this speed (m/s) worth reckoning with?
pub(crate) fn blows(speed: f32) -> bool {
    0.6125 * f64::from(speed * speed) > CALM_PA
}

#[cfg(test)]
mod tests;
