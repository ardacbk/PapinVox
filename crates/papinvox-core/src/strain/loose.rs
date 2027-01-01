//! What has come loose bears loads as well as what stands.
//!
//! A house that tips over, or a tower that falls, is one body on its way
//! down. When it strikes, the ground stops it where the two touch, and all
//! the rest of it only by what holds it to that place. A blow breaks what is
//! round the place where it lands ([`crate::impact`]). Here it is asked
//! whether the body as a whole stands being stopped, and lying as it lies.
//!
//! It is the same frame of stiff blocks as that of what stands, in the cells
//! of the body's pattern. What it touches gives a little and pushes, but does
//! not pull, like the ground under a wall; every block of it resists being
//! stopped by its mass. A face that is asked for more than it stands cracks.
//! Then what is left is looked through again, and asked again, a round of
//! cracks at a time, until everything holds. A part that the cracks cut off
//! from what it struck was not stopped by more than they could pass on: it
//! goes on with the rest of the speed it had.

use super::frame::{stretch, Frame, Group, Node, Place, Survey, BRANCH_M2, GROWN, SOIL_M};
use super::lumps::{self, Kinds};
use super::section::{gives, Force, Gives, Section, SOIL_STIFFNESS};
use super::solve::{Block, Factor};
use super::{part_along, Beside, Opened, Strain, FEELS_M, NEARLY};
use crate::body::VoxelBody;
use crate::crew::Task;
use crate::fasthash::{FastMap, FastSet};
use crate::physics::{body_fills, land_fills, Face, Jolt, Tie, Ties};
use crate::world::{split_cell, Brick, MaterialId, World, AIR, BRICK, CHUNK};
use crate::VOXEL_M;
use glam::{DVec3, IVec3, Vec3};
use std::collections::BTreeMap;
use std::sync::Arc;

/// What is no longer than this, cells, a blow goes all through anyway.
const LONG: i32 = (crate::impact::MAX_CRACK_M / VOXEL_M) as i32;
/// And what is lighter is too small to go to pieces under itself.
const HEAVY_KG: f32 = 150.0;
/// (Not the limbs of a tree that comes down: those are long and thin.)
const LIMB_KG: f32 = 12.0;
/// Blocks that a body is taken for, at most: larger ones are taken for larger
/// blocks, and their pieces for smaller ones when they strike in their turn.
const BLOCKS: usize = 420;
/// A body is asked again when it is pushed this many times as hard as when it
/// held, or after so many ticks: by then it lies on something else.
const HARDER: f32 = 1.25;
/// Less than this along what it lies on, to its weight, is not worth asking.
const FAINT: f32 = 0.1;
const AGAIN: u64 = 30;
/// A blow is forgotten when it could not be looked at for so many ticks and
/// the body has moved so far since, cells, or turned so far, radians: it would
/// be held in other places now. (What the ground shakes stands there and is
/// pushed on and on. The hardest of that is what it has to bear, however long
/// it has to wait for its turn.)
const PAST: u64 = 60;
const MOVED: f32 = 0.1 / VOXEL_M;
const TURNED: f32 = 0.05;
/// What is known of a body that has gone to sleep is forgotten after so many:
/// ground that shakes stops it and lets it go again all the time.
const KEPT: u64 = 600;
/// How much of a body may be gone before it is another one.
const LESS: f32 = 0.97;
/// Microseconds it takes to look through a body, however small it is, and
/// cells it gets through in one.
const LOOK_US: u64 = 2_000;
const CELLS_A_US: usize = 50;
/// The same when it only comes apart where it had cracked before, and what it
/// takes for each of those faces.
const OPENS_A_US: usize = 500;
const OPEN_US: u64 = 300;
/// Faces that are asked this many times what they stand crack whatever the
/// worse ones beside them do: the blow is far from its hardest by then.
const OVER: f64 = 3.0;
/// Cracks run through a body faster than anything moves: they are worked out
/// for so long, microseconds, before it is taken apart along them.
const RUN_US: f64 = 50_000.0;
/// What that takes, microseconds: to take a matrix apart, for so many
/// multiplications; for each lump that is looked through again; for each
/// crack. (Measured; and a tick that needs the answer sooner than it is there
/// has to wait, so that it is given this many times as long.)
const FLOPS_A_US: f64 = 1_100.0;
const LUMP_US: f64 = 10.0;
const CRACK_US: f64 = 150.0;
const SLOWER: f64 = 1.6;
/// Its matrix is taken apart about so many times in a round: once more for
/// each time that something it was held by turns out to pull.
const ASKED: f64 = 4.0;
/// Rounds of cracks from one blow, and faces that crack in one, at most.
const ROUNDS: u32 = 40;
const CRACKS: usize = 96;
/// The blow that a pane breaks from, joules, and how far apart, metres.
const PANE_J: f32 = 160.0;
const PANES_M: f32 = 1.0;
/// A cube turns about its middle as if all of it were this far off, squared,
/// to the square of its side.
const CUBE: f64 = 1.0 / 6.0;

/// One cell in so many is looked at to see where two things touch.
const THIRD: f64 = 3.0;
/// What is this near to a face, cells, is at it.
const NEAR: f32 = 0.3;
/// What a place that nothing presses on any more still holds with, so that
/// there is an answer; and the share of what stops a part that may rest on
/// such places before it is not held at all.
const LOST: f64 = 1e-5;
const UNHELD: f64 = 0.1;
/// Times that it is asked which places press.
const LETS_GO: usize = 6;

/// So far off, bricks, a crushed part of a crown has a twig that bears it.
const CRUSHED: i32 = 3;

/// How stiff such a part is, newtons a metre.
const BED: f64 = 4e3;

/// So far round where a joint is tied it holds a body, cells.
const GRIPS: i32 = 4;

const CELL: f64 = VOXEL_M as f64;

/// From the cells of a body to those of its pattern, by whole bricks: the
/// same for all its parts.
fn offset(b: &VoxelBody) -> IVec3 {
    b.pattern.div_euclid(IVec3::splat(BRICK)) * BRICK
}

/// How a rigid thing speeds up: its middle, all of it, about that, and how it
/// turns already.
#[derive(Clone, Copy, Debug, Default)]
struct Moves {
    com: DVec3,
    along: DVec3,
    about: DVec3,
    spin: DVec3,
}

impl Moves {
    /// m/s² at a place.
    fn at(&self, p: DVec3) -> DVec3 {
        let r = p - self.com;
        self.along + self.about.cross(r) + self.spin.cross(self.spin.cross(r))
    }
}

/// The middle of these nodes.
fn middle(nodes: &[Node]) -> DVec3 {
    let (mass, sum) = nodes.iter().fold((0.0, DVec3::ZERO), |(m, s), n| (m + n.lump().mass, s + n.lump().mass * n.at()));
    sum / mass
}

/// How long a lump is that weighs so much, squared, for how it turns.
fn side2() -> f64 {
    (f64::from(CHUNK) * CELL).powi(2)
}

/// A body as it was struck, and what its contacts were with.
struct Rest {
    body: VoxelBody,
    land: Arc<World>,
    others: Vec<VoxelBody>,
    jolt: Jolt,
}

impl Rest {
    /// The cells of the body that touch what pushes on this face of it, one of
    /// three.
    ///
    /// To the solver both are made of pcells, and one that is half full is as
    /// good as a full one: a wall that was sawn through stands on the cut with
    /// all of its foot. So it is asked which pcells meet, and the outermost
    /// cells of each are what the push gets into.
    fn touch(&self, face: &Face) -> Vec<IVec3> {
        let n = face.normal;
        let wide = n.abs().element_sum();
        // (a tree has thousands of bricks, and touches a hundred sprigs)
        let mut within = (Vec3::ZERO, self.body.dims.as_vec3());
        let there: Box<dyn Fn(Vec3) -> bool + '_> = match face.other {
            None => {
                let fills = land_fills(&self.land);
                Box::new(move |p| fills((self.body.to_world(p) / BRICK as f32).floor().as_ivec3()))
            }
            Some(id) => match self.others.iter().find(|o| o.id == id) {
                None => return vec![],
                Some(o) => {
                    let corner = |i: i32| self.body.to_local(o.to_world((o.dims * IVec3::new(i & 1, i >> 1 & 1, i >> 2)).as_vec3()));
                    within = (1..8).map(corner).fold((corner(0), corner(0)), |(lo, hi), p| (lo.min(p), hi.max(p)));
                    let fills = body_fills(o);
                    Box::new(move |p| fills((o.to_local(self.body.to_world(p)) / BRICK as f32).floor().as_ivec3()))
                }
            },
        };
        // (it may stand on steps)
        let mut heights: Vec<f32> = face.spots.iter().map(|s| s.0.dot(n)).collect();
        heights.sort_unstable_by(f32::total_cmp);
        let steps = heights.chunk_by(|a, b| b - a < NEAR).map(|s| s.iter().sum::<f32>() / s.len() as f32);
        let planes: Vec<f32> = steps.collect();
        let main = (0..3).max_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs())).expect("three axes");
        let (u, v) = ((main + 1) % 3, (main + 2) % 3);
        let mut out = vec![];
        for at in self.body.cells.places() {
            let corner = at * BRICK;
            if corner.as_vec3().cmpgt(within.1 + 1.0).any() || (corner + BRICK).as_vec3().cmplt(within.0 - 1.0).any() {
                continue;
            }
            let near = (corner.as_vec3() + 0.5 * BRICK as f32).dot(n) - 0.5 * BRICK as f32 * wide;
            // (its cells may begin further in)
            if !planes.iter().any(|p| near < p + NEAR && near > p - BRICK as f32 * wide) {
                continue;
            }
            let bits = self.body.cells.mask(at);
            let has = |c: IVec3| bits[c.z as usize] >> (c.x + BRICK * c.y) & 1 != 0;
            let first = |i: i32| {
                let mut c = IVec3::ZERO;
                (c[u], c[v]) = (i % BRICK, i / BRICK);
                if (corner[u] + c[u] + corner[v] + c[v]) % THIRD as i32 != 0 {
                    return None;
                }
                let up = |k: i32| if n[main] > 0.0 { k } else { BRICK - 1 - k };
                (0..BRICK).find_map(|k| {
                    c[main] = up(k);
                    has(c).then_some(c)
                })
            };
            let outer: Vec<IVec3> = (0..BRICK * BRICK).filter_map(first).map(|c| corner + c).collect();
            let low = |c: &IVec3| (c.as_vec3() + 0.5).dot(n) - 0.5 * wide;
            let begins = outer.iter().map(low).fold(f32::MAX, f32::min);
            // (it begins at the plane or behind it, its pcell at it or before)
            let Some(plane) = planes.iter().find(|p| near < **p + NEAR && begins > **p - NEAR) else { continue };
            out.extend(outer.into_iter().filter(|c| {
                let p = c.as_vec3() + 0.5;
                there(p - n * (p.dot(n) - plane + 0.5))
            }));
        }
        if out.is_empty() {
            // (an edge or a corner: the cells that it is of)
            let near = |p: Vec3| {
                let c = (p + n * 0.5).floor().as_ivec3();
                let round = (-BRICK..=BRICK).flat_map(|z| (-BRICK..=BRICK).flat_map(move |y| (-BRICK..=BRICK).map(move |x| c + IVec3::new(x, y, z))));
                round.filter(|&c| self.body.get(c) != AIR).min_by_key(|&q| ((q - c).length_squared(), q.to_array()))
            };
            out.extend(face.spots.iter().filter_map(|s| near(s.0)));
            out.sort_unstable_by_key(|c| c.to_array());
            out.dedup();
        }
        out
    }

    /// Everything it touched, and what holds it, where that is in its pattern.
    fn touched(&self) -> Vec<Touch> {
        let from = offset(&self.body);
        let of = |normal: Vec3, by: By, bears: bool, at: Vec<IVec3>| {
            let mut cells: BTreeMap<[i32; 3], Vec<IVec3>> = BTreeMap::new();
            for c in at {
                let (chunk, local) = split_cell(c + from);
                cells.entry(chunk.to_array()).or_default().push(local);
            }
            Touch { normal: normal.as_dvec3(), by, bears, cells: cells.into_iter().map(|(c, of)| (IVec3::from_array(c), of)).collect() }
        };
        let faces = self.jolt.faces.iter().map(|f| of(f.normal, By::Face, f.bears(), self.touch(f)));
        let ties = self.jolt.ties.iter().filter_map(|t| {
            let Ties::Holds(line) = t.does else { return None };
            let c = self.gripped(t)?;
            let round = (-GRIPS..=GRIPS).flat_map(|z| (-GRIPS..=GRIPS).flat_map(move |y| (-GRIPS..=GRIPS).map(move |x| IVec3::new(x, y, z))));
            let cells = round.filter(|d| d.length_squared() <= GRIPS * GRIPS).map(|d| c + d).filter(|&c| self.body.get(c) != AIR);
            Some(of(line.unwrap_or_default(), if line.is_some() { By::Cord } else { By::Joint }, true, cells.collect()))
        });
        faces.chain(ties).collect()
    }

    /// The cell of the body that a joint is tied to.
    fn gripped(&self, t: &Tie) -> Option<IVec3> {
        let p = t.grip.map_or(t.at, |g| g - self.body.pattern.as_vec3());
        let c = p.floor().as_ivec3();
        let round = (-BRICK..=BRICK).flat_map(|z| (-BRICK..=BRICK).flat_map(move |y| (-BRICK..=BRICK).map(move |x| c + IVec3::new(x, y, z))));
        round.filter(|&c| self.body.get(c) != AIR).min_by_key(|&q| ((q - c).length_squared(), q.to_array()))
    }

    /// What hangs on it.
    fn pulls(&self) -> Vec<Pull> {
        let from = offset(&self.body);
        let of = |t: &Tie| {
            let Ties::Bears(force, turn) = t.does else { return None };
            let at = (t.at + from.as_vec3()).as_dvec3() * CELL;
            Some(Pull { cell: self.gripped(t)? + from, at, force: force.as_dvec3(), turn: turn.as_dvec3(), bed: false })
        };
        // (leaves bear nothing: the nearest twig has what presses on them)
        let wood = |at: Vec3| {
            let c = (at / BRICK as f32).floor().as_ivec3();
            let round = (-CRUSHED..=CRUSHED).flat_map(|z| (-CRUSHED..=CRUSHED).flat_map(move |y| (-CRUSHED..=CRUSHED).map(move |x| IVec3::new(x, y, z))));
            let holds = |b: IVec3| {
                let inside = b.cmpge(IVec3::ZERO).all() && b.cmplt(self.body.cells.extent()).all();
                let cells = inside.then(|| self.body.cells.brick(b * BRICK)).flatten()?;
                let i = cells.iter().position(|&m| m != AIR && !crate::material::is_foliage(m))? as i32;
                Some(b * BRICK + IVec3::new(i % BRICK, i / BRICK % BRICK, i / BRICK / BRICK))
            };
            round.filter_map(|d| Some((d.length_squared(), holds(c + d)?))).min_by_key(|&(far, c)| (far, c.to_array())).map(|n| n.1)
        };
        let crushed = self.jolt.crushed.iter().filter_map(|&(at, force)| {
            let cell = wood(at)? + from;
            Some(Pull { cell, at: (at + from.as_vec3()).as_dvec3() * CELL, force: force.as_dvec3(), turn: DVec3::ZERO, bed: true })
        });
        self.jolt.ties.iter().filter_map(of).chain(crushed).collect()
    }

    /// How it was stopped, if it is made of these nodes. The solver knows: it
    /// is how the body moved, but for its weight. (To add up what pushed it is
    /// not the same. What rubs is told as one force for all of the body; in a
    /// heap that is many times its weight, one way on this side and the other
    /// way on that, and nothing that turns it.)
    fn stopped(&self, nodes: &[Node]) -> Moves {
        let (along, about) = self.jolt.speeds;
        Moves { com: middle(nodes), along: along.as_dvec3(), about: about.as_dvec3(), spin: self.jolt.spin.as_dvec3() }
    }
}

/// Something that hangs on a body: the cell of its pattern that it hangs on,
/// where it pulls, metres, and how, N and N m.
#[derive(Clone, Copy, Debug)]
struct Pull {
    cell: IVec3,
    at: DVec3,
    force: DVec3,
    turn: DVec3,
    /// The crushed part of a crown does, that lies on the ground there.
    bed: bool,
}

/// What it is that holds a body at a place.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum By {
    /// Something it touches: that pushes, and rubs.
    Face,
    /// A cord, along its line.
    Cord,
    Joint,
    /// Twigs and leaves that are crushed between it and the ground. How hard
    /// those push is known ([`Pull`]); they only take up what is left over
    /// when a part of it has broken off.
    Bed,
}

/// The cells of a body that rest against something, by the chunk of its
/// pattern, which way that pushes them, and whether it did ([`Face::bears`]).
struct Touch {
    normal: DVec3,
    by: By,
    bears: bool,
    cells: Vec<(IVec3, Vec<IVec3>)>,
}

/// A place where a body touches something that gives: which way that pushes
/// it, how hard when the two have come so far into each other, newtons a
/// metre, and whether they press on one another at all.
#[derive(Clone, Copy, Debug)]
struct Hold {
    at: DVec3,
    normal: DVec3,
    by: By,
    stiffness: f64,
    bears: bool,
    /// Which of the things it touches, and in which chunk.
    of: (usize, IVec3),
}

impl Hold {
    /// What it does to a block with its middle at `middle` that has moved, by
    /// column.
    fn on(&self, middle: DVec3) -> Block {
        let r = self.at - middle;
        let k = self.stiffness * if self.bears { 1.0 } else { LOST };
        std::array::from_fn(|j| {
            let e = |i: usize| if i == j { 1.0 } else { 0.0 };
            let (along, turn) = (DVec3::new(e(0), e(1), e(2)), DVec3::new(e(3), e(4), e(5)));
            let f = self.pushes(along + turn.cross(r), k);
            let m = r.cross(f) + turn * k * side2() / 12.0 * if self.by == By::Cord { LOST } else { 1.0 };
            [f.x, f.y, f.z, m.x, m.y, m.z]
        })
    }

    /// What holds it when it has moved by `far`: along a face half as much as
    /// across it. (A body may swing on a cord, and does so as the solver had
    /// it: nothing is left over that would have to hold it there, but there
    /// has to be an answer.)
    fn pushes(&self, far: DVec3, k: f64) -> DVec3 {
        let across = self.normal * self.normal.dot(far);
        k * match self.by {
            By::Face => across + (far - across) * 0.5,
            By::Cord => across + (far - across) * LOST,
            By::Joint | By::Bed => far,
        }
    }
}

/// What the wood of a felled tree is asked, to what the same timber would be if
/// it were sawn and dry, at each face that it could break along. It is as green
/// as on the root, and a branch has grown as thick as it had to be for what it
/// bore there: as in [`Frame::analyse`], for what stands.
struct Growth(FastMap<(usize, i32), Vec<(DVec3, f64)>>);

impl Growth {
    /// So stiff is it held where it grew from, newtons a metre: it does not
    /// give.
    const ROOTED: f64 = 1e10;

    fn of(frame: &Frame) -> Self {
        let mut out: FastMap<(usize, i32), Vec<(DVec3, f64)>> = FastMap::default();
        // (it grew out of its thickest part, and upwards: a body keeps the
        // pattern that it had when it stood)
        let thickest = frame.bonds.iter().max_by(|a, b| a.section.area.total_cmp(&b.section.area));
        let ends = thickest.into_iter().flat_map(|b| [b.a, b.b]).filter(|&n| (n as usize) < frame.nodes.len());
        let Some(foot) = ends.min_by(|&a, &b| frame.nodes[a as usize].at().y.total_cmp(&frame.nodes[b as usize].at().y)) else { return Self(out) };
        let at = frame.nodes[foot as usize].at();
        let root = Hold { at, normal: DVec3::Y, by: By::Joint, stiffness: Self::ROOTED, bears: true, of: (usize::MAX, IVec3::ZERO) };
        let along = DVec3::Y * f64::from(crate::physics::GRAVITY_MS2);
        let stands = Moves { com: middle(&frame.nodes), along, ..Moves::default() };
        let weight = forces(frame, &mut [(frame.block[foot as usize], root)], &[], &stands).0.unwrap_or_default();
        for (i, b) in frame.bonds.iter().enumerate() {
            let usage = weight.get(i).copied().flatten().map_or(0.0, |f| b.section.usage(&f));
            let grown = if b.section.area < BRANCH_M2 { (GROWN / usage).min(1.0) } else { 1.0 };
            out.entry((b.section.axis, b.section.plane)).or_default().push((b.section.centre, b.section.greener() * grown));
        }
        Self(out)
    }

    /// (What is left of a face that cracked in part is still the same wood.)
    fn asks(&self, face: &Section) -> f64 {
        let near = self.0.get(&(face.axis, face.plane)).into_iter().flatten();
        near.min_by(|a, b| a.0.distance_squared(face.centre).total_cmp(&b.0.distance_squared(face.centre))).map_or(1.0, |n| n.1)
    }
}

/// Which lump of which chunk.
type Key = (IVec3, u16);

/// A loose body looked through, in the cells of its pattern.
struct Look {
    survey: Survey,
    kinds: Arc<Kinds>,
    /// The frame that it makes; None if there is nothing in it that could
    /// break.
    frame: Option<Arc<Frame>>,
    /// Of a tree and what comes off it.
    growth: Option<Arc<Growth>>,
}

/// Put the cells of a body where they are in its pattern.
fn lay_out(world: &mut World, cells: &crate::body_cells::BodyCells, offset: IVec3) {
    for at in cells.places() {
        if let Some(brick) = cells.brick(at * BRICK) {
            world.put_brick(at + offset / BRICK, Brick::of(brick));
        }
    }
}

impl Look {
    /// `was`: how the body that this one was part of looked. `shut`: where it
    /// has cracked and only stands on itself. `felled`: it is a tree.
    fn new(was: Option<&Look>, cells: &crate::body_cells::BodyCells, offset: IVec3, shut: Arc<[Place]>, felled: bool) -> Self {
        // (a limb is in a few of the thousands of chunks of its tree)
        let mut survey = was.map_or_else(Survey::default, |w| w.survey.within(offset, offset + cells.dims()));
        survey.shut = shut;
        let kinds = Arc::new(Kinds::loose());
        let from = offset / BRICK;
        let old: Vec<IVec3> = survey.world.chunk_coords().collect();
        for c in old {
            for slot in 0..crate::world::BRICKS_PER_CHUNK {
                let at = c * (CHUNK / BRICK) + lumps::slot_place(slot) / BRICK;
                let own = (at - from).cmpge(IVec3::ZERO).all() && ((at - from) * BRICK).cmplt(cells.dims()).all();
                if !own || cells.brick((at - from) * BRICK).is_none() {
                    survey.world.put_brick(at, Brick::Empty);
                }
            }
        }
        lay_out(&mut survey.world, cells, offset);
        survey.seeds = survey.world.chunk_coords().collect();
        survey.seeds.sort_unstable_by_key(|c| c.to_array());
        let mass = |g: &Group| g.nodes.iter().map(|n| n.lump().mass).sum::<f64>();
        let groups = survey.groups(&kinds);
        let most = groups.into_iter().filter(|g| g.nodes.len() > 1).max_by(|a, b| mass(a).total_cmp(&mass(b)));
        let frame = most.map(|g| Arc::new(survey.frame(g, BLOCKS, &kinds)));
        survey.forget();
        let grew = || frame.as_ref().filter(|_| felled).map(|f| Arc::new(Growth::of(f)));
        let growth = was.and_then(|w| w.growth.clone()).or_else(grew);
        Self { survey, kinds, frame, growth }
    }
}

/// What cracks do to a body.
#[derive(Default)]
struct Broken {
    /// They go all through it: it is not one any more.
    apart: bool,
    /// Those that it had already: their sides touch, and `cells` only tells
    /// where they are.
    shut: bool,
    cells: Vec<(IVec3, MaterialId)>,
    /// A cell of each part that is cut off, and how much of its momentum of
    /// before it keeps: kilograms.
    freed: Vec<(IVec3, f64)>,
    /// Panes that break: where, and which way they are pushed.
    panes: Vec<(Vec3, Vec3)>,
}

/// A crack: the lumps that it went between, how much of what they stood was
/// asked of them, and how large it is, m².
struct Crack {
    ends: [Node; 2],
    usage: f64,
    area: f64,
}

/// The cracks that one blow sends through a body.
struct Run {
    survey: Survey,
    kinds: Arc<Kinds>,
    growth: Option<Arc<Growth>>,
    /// What has not been asked yet, of all that something holds.
    parts: Vec<Arc<Frame>>,
    touches: Vec<Touch>,
    pulls: Vec<Pull>,
    /// How it was stopped.
    whole: Moves,
    cracks: Vec<Crack>,
    /// What they did that the body has not been told yet.
    out: Broken,
    /// A cell of each part that will not crack any more: it holds, or it was
    /// cut off and flies.
    done: Vec<IVec3>,
    panes: Vec<Vec3>,
    /// Where nothing presses on it any more ([`Hold::of`]).
    lifted: FastSet<(usize, IVec3)>,
    rounds: u32,
    /// What that took so far, microseconds.
    spent: f64,
}

/// The force on every bond of what is stopped like `whole` where it is held;
/// None if nothing there could stop it. Tells the holds which of them press,
/// and how often that was asked.
fn forces(frame: &Frame, holds: &mut [(u32, Hold)], pulls: &[(u32, Pull)], whole: &Moves) -> (Option<Vec<Option<Force>>>, usize) {
    let mut load = vec![[[0.0; 1]; 6]; frame.blocks.len()];
    let mut stops = 0.0;
    for (node, &b) in frame.nodes.iter().zip(&frame.block) {
        let (m, at) = (node.lump().mass, node.at());
        let f = -m * whole.at(at);
        let turn = (at - frame.blocks[b as usize].1).cross(f) - m * CUBE * side2() * whole.about;
        for a in 0..3 {
            load[b as usize][a][0] += f[a];
            load[b as usize][3 + a][0] += turn[a];
        }
        stops += f.length();
    }
    for (b, p) in pulls {
        let turn = (p.at - frame.blocks[*b as usize].1).cross(p.force) + p.turn;
        for a in 0..3 {
            load[*b as usize][a][0] += p.force[a];
            load[*b as usize][3 + a][0] += turn[a];
        }
        stops += p.force.length();
    }
    let free = frame.held_by(frame.bonds.iter());
    let solve = |holds: &[(u32, Hold)]| {
        let mut on = free.0.clone();
        for (b, h) in holds {
            let k = h.on(frame.blocks[*b as usize].1);
            on[*b as usize].iter_mut().flatten().zip(k.iter().flatten()).for_each(|(a, k)| *a += k);
        }
        let mut x = load.clone();
        Factor::new(&frame.plan, &on, &free.1).solve(&mut x);
        x
    };
    let far = |x: &[[[f64; 1]; 6]], (b, h): &(u32, Hold)| {
        let x = x[*b as usize];
        DVec3::new(x[0][0], x[1][0], x[2][0]) + DVec3::new(x[3][0], x[4][0], x[5][0]).cross(h.at - frame.blocks[*b as usize].1)
    };
    let mut asked = 1;
    let mut x = solve(holds);
    while asked < LETS_GO {
        // what would have to pull lets go, and what comes down again bears
        let mut same = true;
        for h in &mut *holds {
            let bears = h.1.by != By::Face || far(&x, h).dot(h.1.normal) < 0.0;
            same &= bears == h.1.bears;
            h.1.bears = bears;
        }
        if same {
            break;
        }
        x = solve(holds);
        asked += 1;
    }
    // what rests on nothing that could stop it falls over and is not stopped
    let hangs: f64 = holds.iter().filter(|h| !h.1.bears).map(|h| h.1.pushes(far(&x, h), h.1.stiffness * LOST).length()).sum();
    let on = |b| Some(frame.spring(b).on(&stretch(&frame.ends(b)?, |b, a| x[b][a][0])));
    ((hangs <= UNHELD * stops).then(|| frame.bonds.iter().map(on).collect()), asked)
}

/// The lump that has most of what is left of `node`.
fn left_of(survey: &Survey, node: &Node) -> Option<Key> {
    let common = |l: &lumps::Lump| l.cells.iter().zip(node.lump().cells.iter()).map(|(a, b)| (a & b).count_ones()).sum::<u32>();
    let of = (0..).zip(&survey.tiles.get(&node.chunk)?.lumps).map(|(i, l)| (common(l), i)).filter(|l| l.0 > 0);
    of.max_by_key(|&(n, i)| (n, std::cmp::Reverse(i))).map(|(_, i)| (node.chunk, i))
}

fn a_cell_of(node: &Node) -> IVec3 {
    node.cell_near((node.at() / CELL).as_vec3())
}

/// What a round through this takes, microseconds, if it is asked so often what
/// holds it.
fn cost(f: &Frame, asked: f64) -> f64 {
    asked * f.flops() as f64 / FLOPS_A_US + f.nodes.len() as f64 * LUMP_US
}

impl Run {
    fn new(look: &Look, rest: &Rest) -> Option<Self> {
        let frame = look.frame.clone()?;
        let (touches, pulls) = (rest.touched(), rest.pulls());
        let whole = rest.stopped(&frame.nodes);
        let growth = look.growth.clone();
        // (what only touches it bears when it comes down on that)
        let idle = (0..).zip(&touches).filter(|(_, t)| !t.bears);
        let lifted = idle.flat_map(|(i, t)| t.cells.iter().map(move |c| (i, c.0))).collect();
        Some(Self { parts: vec![frame], growth, touches, pulls, whole, lifted, ..Self::over(look.survey.fork(), look.kinds.clone()) })
    }

    /// One that has nothing to ask.
    fn over(survey: Survey, kinds: Arc<Kinds>) -> Self {
        Self {
            survey,
            kinds,
            growth: None,
            parts: vec![],
            touches: vec![],
            pulls: vec![],
            whole: Moves::default(),
            cracks: vec![],
            out: Broken::default(),
            done: vec![],
            panes: vec![],
            lifted: FastSet::default(),
            rounds: 0,
            spent: 0.0,
        }
    }

    /// What a body falls into that had cracked while it stood.
    fn along(open: &[Opened], cells: &crate::body_cells::BodyCells, offset: IVec3) -> Gone {
        let mut survey = Survey::default();
        lay_out(&mut survey.world, cells, offset);
        let cells = part_along(&survey.world, open);
        (Self::over(survey, Arc::new(Kinds::loose())), Some(Broken { apart: true, shut: true, cells, ..Broken::default() }))
    }

    /// Where each lump rests against something.
    fn holds(&self) -> BTreeMap<([i32; 3], u16), Vec<Hold>> {
        let mut out: BTreeMap<([i32; 3], u16), Vec<Hold>> = BTreeMap::new();
        for (i, t) in self.touches.iter().enumerate() {
            for (c, cells) in &t.cells {
                let Some(tile) = self.survey.tiles.get(c) else { continue };
                let mut on: BTreeMap<u16, (IVec3, i32)> = BTreeMap::new();
                for &local in cells {
                    if let Some(l) = tile.lump_at(local) {
                        let of = on.entry(l).or_default();
                        *of = (of.0 + local, of.1 + 1);
                    }
                }
                for (l, (sum, n)) in on {
                    let at = ((*c * CHUNK).as_dvec3() + sum.as_dvec3() / f64::from(n) + 0.5) * CELL;
                    let stiffness = SOIL_STIFFNESS / SOIL_M * f64::from(n) * THIRD * CELL * CELL;
                    out.entry((c.to_array(), l)).or_default().push(Hold {
                        at,
                        normal: t.normal,
                        by: t.by,
                        stiffness,
                        bears: !self.lifted.contains(&(i, *c)),
                        of: (i, *c),
                    });
                }
            }
        }
        for p in self.pulls.iter().filter(|p| p.bed) {
            let (c, local) = split_cell(p.cell);
            let Some(l) = self.survey.tiles.get(&c).and_then(|t| t.lump_at(local)) else { continue };
            let bed = Hold { at: p.at, normal: DVec3::Y, by: By::Bed, stiffness: BED, bears: true, of: (usize::MAX, c) };
            out.entry((c.to_array(), l)).or_default().push(bed);
        }
        out
    }

    /// What a round takes at least, microseconds.
    fn cost(&self) -> f64 {
        self.parts.iter().map(|f| cost(f, 1.0)).sum()
    }

    /// And what it may take.
    fn reckoned(&self) -> f64 {
        self.parts.iter().map(|f| cost(f, ASKED)).sum()
    }

    /// The next cracks; there is nothing left to ask when no `parts` are.
    fn round(&mut self) {
        let mut out = std::mem::take(&mut self.out);
        self.crack_on(&mut out);
        self.out = out;
    }

    fn crack_on(&mut self, out: &mut Broken) {
        self.rounds += 1;
        let holds = self.holds();
        let mut seeds: Vec<IVec3> = vec![];
        let (mut cells, mut were) = (vec![], 0);
        for frame in std::mem::take(&mut self.parts) {
            let on = |(key, h): (&([i32; 3], u16), &Vec<Hold>)| {
                let node = *frame.index.get(&(IVec3::from_array(key.0), key.1))?;
                Some(h.iter().map(|h| (frame.block[node as usize], *h)).collect::<Vec<_>>())
            };
            let mut own: Vec<_> = holds.iter().filter_map(on).flatten().collect();
            let before = (self.cracks.len(), out.panes.len());
            let pulls = self.pulls.iter().filter_map(|p| {
                let (c, local) = split_cell(p.cell);
                let node = *frame.index.get(&(c, self.survey.tiles.get(&c)?.lump_at(local)?))?;
                Some((frame.block[node as usize], *p))
            });
            let (forces, asked) = forces(&frame, &mut own, &pulls.collect::<Vec<_>>(), &self.whole);
            self.spent += (asked - 1) as f64 * frame.flops() as f64 / FLOPS_A_US;
            for (_, h) in &own {
                _ = if h.bears { self.lifted.remove(&h.of) } else { self.lifted.insert(h.of) };
            }
            if let Some(mut forces) = forces {
                if let Some(growth) = &self.growth {
                    for (f, b) in forces.iter_mut().zip(&frame.bonds).filter_map(|(f, b)| Some((f.as_mut()?, b))) {
                        let asks = growth.asks(&b.section);
                        f.iter_mut().for_each(|f| *f *= asks);
                    }
                }
                self.crack(&frame, &forces, &mut cells, &mut out.panes);
            }
            self.spent += (self.cracks.len() - before.0) as f64 * CRACK_US;
            if before == (self.cracks.len(), out.panes.len()) {
                self.done.push(a_cell_of(&frame.nodes[0]));
            } else {
                seeds.extend(&frame.chunks);
                were += 1;
            }
        }
        for (p, _) in &cells {
            self.survey.world.set_raw(*p, AIR);
        }
        out.cells.append(&mut cells);
        if seeds.is_empty() {
            return;
        }
        // what is left of what cracked, but for what is done with
        seeds.sort_unstable_by_key(|c| c.to_array());
        seeds.dedup();
        self.survey.seeds = seeds;
        let groups = self.survey.groups(&self.kinds);
        self.survey.forget();
        let done: Vec<Key> = self.done.iter().map(|&p| split_cell(p)).filter_map(|(c, local)| Some((c, self.survey.tiles.get(&c)?.lump_at(local)?))).collect();
        let holds = self.holds();
        let groups: Vec<Group> = groups.into_iter().filter(|g| !done.iter().any(|k| g.index.contains_key(k))).collect();
        out.apart |= groups.len() > were;
        for g in groups {
            let held = holds.keys().any(|k| g.index.contains_key(&(IVec3::from_array(k.0), k.1)));
            if held && g.nodes.len() > 1 {
                let frame = self.survey.frame(g, BLOCKS, &self.kinds);
                self.parts.push(Arc::new(frame));
                continue;
            }
            let cell = a_cell_of(&g.nodes[0]);
            self.done.push(cell);
            if !held {
                out.freed.push((cell, g.nodes.iter().map(|n| n.lump().mass).sum::<f64>() * self.keeps(&g)));
            }
        }
    }

    /// The faces of a part that crack under these forces.
    fn crack(&mut self, frame: &Frame, forces: &[Option<Force>], cells: &mut Vec<(IVec3, MaterialId)>, panes: &mut Vec<(Vec3, Vec3)>) {
        // (what cracked before has nothing left but what holds it shut)
        let shut = |i: u32| frame.shut.binary_search(&i).is_ok();
        let on = |i: u32| forces[i as usize].unwrap_or_default();
        let mut weak: Vec<(f64, usize)> =
            (0..).zip(forces).filter(|(_, f)| f.is_some()).map(|(i, _)| (frame.asks_of(i as u32, on, on, shut), i)).filter(|(usage, _)| *usage > 1.0).collect();
        weak.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        // the worst of each neighbourhood, and what is nearly as badly off:
        // the rest is asked again when it is known what those did to it
        let feels = FEELS_M / f64::from(CHUNK) / CELL * frame.grain;
        let mut now: Vec<(f64, usize)> = vec![];
        for &(usage, i) in &weak {
            let at = frame.bonds[i].section.centre;
            let waits = |&(worse, j): &(f64, usize)| usage < OVER && usage < NEARLY * worse && frame.bonds[j].section.centre.distance(at) < feels;
            if !now.iter().any(waits) {
                now.push((usage, i));
                if now.len() == CRACKS {
                    break;
                }
            }
        }
        // a pane goes to splinters by itself
        now.retain(|&(_, i)| {
            let b = &frame.bonds[i];
            let Some(node) = [b.a, b.b].into_iter().filter_map(|n| frame.nodes.get(n as usize)).find(|n| n.lump().pane) else { return true };
            let at = (node.at() / CELL).as_vec3();
            if self.panes.iter().all(|p| p.distance(at) > PANES_M / VOXEL_M) {
                let thin = (0..3).min_by_key(|&a| node.lump().layers[a].iter().filter(|l| **l > 0).count()).expect("three axes");
                let mut way = Vec3::ZERO;
                way[thin] = if forces[i].expect("it was asked")[thin] < 0.0 { -1.0 } else { 1.0 };
                panes.push((node.cell_near(at).as_vec3() + 0.5, way));
                self.panes.push(at);
            }
            // (and is no longer there)
            for (slot, bits) in lumps::carrying(&node.lump().cells, self.survey.world.chunk(node.chunk)).collect::<Vec<_>>() {
                let corner = node.chunk * CHUNK + lumps::slot_place(slot);
                crate::bits::cells(bits).for_each(|c| _ = self.survey.world.set_raw(corner + c, AIR));
            }
            false
        });
        let (land, kinds) = (&self.survey.world, &self.kinds);
        let found = crate::crew::share(&now, |&(_, i)| {
            let (b, f) = (&frame.bonds[i], forces[i].expect("it was asked"));
            let land = Beside::new(land, &b.section, frame.nodes[b.a.min(b.b) as usize].chunk);
            let cols = frame.columns(b, &land, kinds, false);
            let how = if shut(i as u32) { Gives::All } else { gives(b.section.axis, b.section.plane, &cols, b.section.centre, &f) };
            let (which, through) = match how {
                Gives::Some(which) => (which.iter().map(|&i| (cols[i].u, cols[i].v)).collect(), false),
                // (the frame says it does not hold, its cells that they do:
                // nothing is left of it to tell the two apart)
                Gives::Nothing | Gives::All => (cols.iter().map(|c| (c.u, c.v)).collect::<Vec<_>>(), true),
            };
            let gone = frame.parting(b, &which, &land, kinds, through);
            (gone, which.len() as f64 * CELL * CELL)
        });
        for (&(usage, i), (gone, area)) in now.iter().zip(found) {
            cells.extend(gone);
            let b = &frame.bonds[i];
            if let (Some(low), Some(high)) = (frame.nodes.get(b.a as usize), frame.nodes.get(b.b as usize)) {
                self.cracks.push(Crack { ends: [low.clone(), high.clone()], usage, area });
            }
        }
        cells.sort_unstable_by_key(|(p, _)| (p.z, p.y, p.x));
        cells.dedup();
    }

    /// The share of its speed that a part keeps that was cut off from all that
    /// pushes: what got through to it was what the cracks stood, and not what
    /// it would have taken to stop it.
    fn keeps(&self, g: &Group) -> f64 {
        let mut chunks: Vec<IVec3> = g.nodes.iter().map(|n| n.chunk).collect();
        chunks.sort_unstable_by_key(|c| c.to_array());
        let mut stood = (0.0, 0.0);
        for c in &self.cracks {
            if c.ends.iter().all(|n| chunks.binary_search_by_key(&n.chunk.to_array(), |c| c.to_array()).is_err()) {
                continue;
            }
            let [a, b] = [0, 1].map(|k| left_of(&self.survey, &c.ends[k]).is_some_and(|k| g.index.contains_key(&k)));
            if a != b {
                stood = (stood.0 + c.area / c.usage, stood.1 + c.area);
            }
        }
        if stood.1 > 0.0 {
            1.0 - stood.0 / stood.1
        } else {
            0.0
        }
    }

    /// After how many microseconds it is certain to have come to something, if a
    /// round costs so much and there are so many faces that could crack. (A
    /// small one is through with all of its rounds long before the time for a
    /// run is over: if it had that all the same, the few hundred pieces of what
    /// came down first would keep a house waiting for minutes.)
    fn takes(round: f64, faces: usize) -> u64 {
        let all = f64::from(ROUNDS) * round + faces as f64 * CRACK_US;
        (all.min(RUN_US).max(round) * SLOWER).ceil() as u64
    }

    /// So many rounds as there is time for. What they come to, if it is to be
    /// told: it takes as long to cut a crack into a large body as to take it
    /// apart, and one that does not go through changes nothing about how it
    /// moves.
    fn go(mut self) -> Gone {
        self.spent = 0.0;
        while self.goes_on() && (self.spent == 0.0 || self.spent + self.cost() < RUN_US) {
            self.spent += self.cost();
            self.round();
        }
        let told = (self.out.apart || !self.goes_on()).then(|| std::mem::take(&mut self.out));
        (self, told)
    }

    fn goes_on(&self) -> bool {
        !self.parts.is_empty() && self.rounds < ROUNDS
    }
}

/// What is known of a loose body.
#[derive(Default)]
struct Known {
    /// Where it had cracked already when it came off the land: its sides only
    /// stand on one another there.
    shut: Vec<Opened>,
    /// It may be that those go all through it, and then it is no longer one:
    /// that is what is found out first.
    joined: bool,
    /// What it weighed when it was looked through, kg, and whether it has
    /// cracked since. (A tree that loses its leaves is the same as before.)
    kg: f32,
    stale: bool,
    look: Option<Arc<Look>>,
    work: Option<(u64, Task<Look>)>,
    /// The hardest blow that it has not been asked about, and when it was.
    next: Option<(u64, Pushed, Rest)>,
    /// Since when it has asked about one, and whether it still waits for an
    /// answer. (A blow goes out of date when the body moves on. The next one
    /// takes its place in the queue: what slides all the time would never have
    /// its turn.)
    since: u64,
    waits: bool,
    /// How hard it was pushed when it held, and when that was asked. It says
    /// nothing any more once the body has cracked.
    borne: Pushed,
    asked: u64,
    /// When it was awake last.
    awake: u64,
}

impl Known {
    /// How hard the ground may shake it, to its weight, before it has to be
    /// asked whether it bears that.
    fn bears(&self) -> f32 {
        if self.stale {
            FAINT
        } else {
            FAINT.max(HARDER * self.borne.along)
        }
    }

    /// Does it ask for its turn, and may it wait because it is not pushed any
    /// harder than it bore?
    fn mild(&self) -> Option<bool> {
        if self.joined {
            return Some(false);
        }
        self.next.as_ref().map(|n| n.1.over(&self.borne) <= HARDER)
    }
}

/// A run after some rounds, with what is to be told of them.
type Gone = (Run, Option<Broken>);

/// A body that cracks, with all the parts it has become since.
struct Cracking {
    ids: Vec<u64>,
    lost: crate::body::Motion,
    /// When it began. What came later waits until it is through: if every
    /// round of a house had to queue up anew behind all that lies about, the
    /// cracks of a blow would take half a minute to run through it.
    since: u64,
    /// It asks to be gone on with, or is worked out until this tick.
    asks: Option<Run>,
    work: Option<(u64, Task<Option<Gone>>)>,
}

/// What has come loose, and what is known of it.
#[derive(Default)]
pub(super) struct Loose {
    known: BTreeMap<u64, Known>,
    cracking: Vec<Cracking>,
}

/// A round of cracks through the bodies `ids`, that were one.
pub(crate) struct Snap {
    pub ids: Vec<u64>,
    /// The bodies had these cracks before: their sides touch.
    pub shut: bool,
    /// These cells of their patterns leave them, or are where those run.
    cells: Vec<(IVec3, MaterialId)>,
    freed: Vec<(IVec3, f64)>,
    panes: Vec<(Vec3, Vec3)>,
    /// The motion that the blow took from the body.
    lost: crate::body::Motion,
}

impl Snap {
    /// The cells of a body that is a part of it. They are taken out, but for
    /// those of cracks that it had before.
    pub fn cut(&self, b: &mut VoxelBody) -> Vec<(IVec3, MaterialId)> {
        let from = offset(b);
        let gone: Vec<_> = self.cells.iter().map(|&(p, m)| (p - from, m)).filter(|&(p, m)| b.get(p) == m).collect();
        if !self.shut {
            b.take_cells(&gone);
        }
        gone
    }

    /// What is cut off goes on.
    pub fn set_free(&self, bodies: &mut [VoxelBody]) {
        let mut kept: BTreeMap<usize, f64> = BTreeMap::new();
        for &(cell, kg) in &self.freed {
            let holds = |i: &usize| bodies[*i].get(cell - offset(&bodies[*i])) != AIR;
            let of = self.ids.iter().filter_map(|id| bodies.binary_search_by_key(id, |b| b.id).ok()).find(holds);
            of.into_iter().for_each(|i| *kept.entry(i).or_default() += kg);
        }
        for (i, kg) in kept {
            let b = &mut bodies[i];
            let share = (kg as f32 / b.mass.mass_kg).min(1.0);
            b.linvel += self.lost.at(b.com_world()) * share;
            b.angvel += self.lost.angvel * share;
        }
    }

    /// The panes that break, as strikes: where, which way, how hard.
    pub fn strikes<'a>(&'a self, bodies: &'a [VoxelBody]) -> impl Iterator<Item = (Vec3, Vec3, f32)> + 'a {
        self.panes.iter().filter_map(|&(at, way)| {
            let of = self.ids.iter().filter_map(|id| bodies.binary_search_by_key(id, |b| b.id).ok()).map(|i| &bodies[i]);
            let b = of.into_iter().find(|b| b.get(at.floor().as_ivec3() - offset(b)) != AIR)?;
            Some((b.to_world(at - offset(b).as_vec3()), b.rot * way, PANE_J))
        })
    }

    /// A place in the middle of the cracks, the material there and what they
    /// took, joules.
    pub fn heard(&self, bodies: &[VoxelBody]) -> Option<crate::impact::Blow> {
        let &(p, material) = self.cells.get(self.cells.len() / 2).filter(|_| !self.shut)?;
        let b = &bodies[bodies.binary_search_by_key(self.ids.first()?, |b| b.id).ok()?];
        let at = b.to_world((p - offset(b)).as_vec3() + 0.5);
        Some(crate::impact::Blow { at, energy: crate::impact::spent(&self.cells), material, broken: self.cells.len() as u32 })
    }
}

/// How hard a body was pushed: by all that stopped it, at its ends, and along
/// what it lies on, both to its weight. A wall bears ten times its weight from
/// below and falls to pieces when a tenth of that goes along its foot, so the
/// one says nothing about the other.
///
/// It is how it was stopped that it is asked about ([`Rest::stopped`]), so that
/// is what it bore, and not all that presses on it added up: in a heap that is
/// many times as much, one way on this side and the other way on that. (A house
/// that was squeezed with 85 times its weight and lay still was taken to have
/// borne a blow as hard. None of those that did hit it was worth a question any
/// more.)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Pushed {
    stopped: f32,
    along: f32,
}

impl Pushed {
    fn by(j: &Jolt, b: &VoxelBody) -> Self {
        let ends = b.dims.as_vec3().length() * 0.5 * VOXEL_M;
        let stopped = j.speeds.0.length() + j.speeds.1.length() * ends;
        Self { stopped: stopped / crate::physics::GRAVITY_MS2, along: j.rubs.length() / (b.mass.mass_kg * crate::physics::GRAVITY_MS2) }
    }

    /// How many times as hard as when `borne` it is, one way or the other.
    fn over(&self, borne: &Self) -> f32 {
        (self.stopped / borne.stopped.max(f32::MIN_POSITIVE)).max(self.along / borne.along.max(FAINT))
    }
}

/// Is a body no longer where it `was`? (It may have lost cells since.)
fn has_moved(was: &VoxelBody, b: &VoxelBody) -> bool {
    let there = was.mass.com + (offset(was) - offset(b)).as_vec3();
    b.to_world(there).distance(was.com_world()) > MOVED || b.rot.angle_between(was.rot) > TURNED
}

/// What it takes to find what a body of so many cells falls into along so many
/// cracks, microseconds.
fn opens(solid: usize, faces: usize) -> u64 {
    LOOK_US + (solid / OPENS_A_US) as u64 + faces as u64 * OPEN_US
}

/// Is it something that could go to pieces under what stops it?
fn bears(b: &VoxelBody) -> bool {
    b.mass.mass_kg >= if b.fall.is_some() { LIMB_KG } else { HEAVY_KG } && b.dims.max_element() > LONG
}

impl Strain {
    /// The bodies whose contacts are of interest, sorted; none that `flows`.
    pub(crate) fn heeds(&self, bodies: &[VoxelBody], flows: impl Fn(u64) -> bool) -> Vec<u64> {
        bodies.iter().filter(|b| !b.sleeping && self.asks_of(b) && !flows(b.id)).map(|b| b.id).collect()
    }

    /// Is this body asked what it bears? A tree that was felled always is,
    /// whether or not loads break what is built: its limbs give way under it.
    pub(crate) fn asks_of(&self, b: &VoxelBody) -> bool {
        (self.on || b.fall.is_some()) && bears(b)
    }

    /// The bodies that could go to pieces, sorted, and how hard the ground may
    /// shake each of them, to its weight, before it has to be asked about that.
    pub(crate) fn frail(&self, bodies: &[VoxelBody]) -> Vec<(u64, f32)> {
        let known = |b: &VoxelBody| self.loose.known.get(&b.id).map_or(FAINT, Known::bears);
        bodies.iter().filter(|b| self.asks_of(b)).map(|b| (b.id, known(b))).collect()
    }

    /// The bodies have moved, and were pushed like this meanwhile.
    pub(crate) fn feel(&mut self, tick: u64, world: &World, bodies: &[VoxelBody], jolts: BTreeMap<u64, Jolt>) {
        let on = self.on;
        let of = |id: u64| bodies.binary_search_by_key(&id, |b| b.id).ok().map(|i| &bodies[i]);
        // (a tree as it was has thousands of pages of cells that nobody else
        // has any more: to free those took 8 ms of a tick)
        let (mut gone, mut past) = (vec![], vec![]);
        self.loose.known.retain(|&id, k| {
            let b = of(id).filter(|b| (on || b.fall.is_some()) && bears(b));
            if b.is_some_and(|b| !b.sleeping) {
                k.awake = tick;
            }
            let stays = k.work.is_some() || b.is_some() && tick < k.awake + KEPT;
            if !stays {
                gone.push(std::mem::take(k));
            }
            stays
        });
        let mut land = None;
        for (id, jolt) in jolts {
            let Some(b) = of(id) else { continue };
            let k = self.loose.known.entry(id).or_default();
            let pushed = Pushed::by(&jolt, b);
            let harder = pushed.over(&k.borne);
            if (harder > HARDER || tick >= k.asked + AGAIN) && k.next.as_ref().is_none_or(|n| harder > n.1.over(&k.borne)) {
                let land = land.get_or_insert_with(|| Arc::new(world.snapshot())).clone();
                let others = jolt.faces.iter().filter_map(|f| of(f.other?).cloned()).collect();
                if !k.waits {
                    (k.since, k.waits) = (tick, true);
                }
                past.extend(k.next.replace((tick, pushed, Rest { body: b.clone(), land, others, jolt })));
            }
        }
        for (&id, k) in &mut self.loose.known {
            past.extend(k.next.take_if(|n| n.0 + PAST < tick && of(id).is_none_or(|b| has_moved(&n.2.body, b))));
        }
        if !(gone.is_empty() && past.is_empty()) {
            crate::crew::discard((gone, past));
        }
    }

    /// The cracks that are due.
    pub(crate) fn snaps(&mut self, tick: u64) -> Vec<Snap> {
        let mut out = vec![];
        for mut c in std::mem::take(&mut self.loose.cracking) {
            let Some((_, task)) = c.work.take_if(|w| w.0 <= tick) else {
                self.loose.cracking.push(c);
                continue;
            };
            let Cracking { ids, lost, since, .. } = c;
            let Some((run, told)) = task.wait() else { continue };
            if let Some(Broken { shut, cells, freed, panes, .. }) = told.filter(|b| !(b.cells.is_empty() && b.panes.is_empty())) {
                for id in &ids {
                    self.loose.known.entry(*id).and_modify(|k| (k.stale, k.borne) = (true, Pushed::default()));
                }
                out.push(Snap { ids: ids.clone(), shut, cells, freed, panes, lost });
            }
            if run.goes_on() {
                self.loose.cracking.push(Cracking { ids, lost, since, asks: Some(run), work: None });
            }
        }
        out
    }

    /// Set to work on what is asked about the bodies, as far as there are
    /// threads for it. First comes who has asked for longest, and the heavier he
    /// is the more that counts: two tonnes that waited for a second go before
    /// one that did. (A house that comes down lies among hundreds of pieces that
    /// it lost. Behind all of those it waited for eight seconds, and the blow
    /// that was to break it was forgotten by then. It takes a twentieth of the
    /// time that they do.)
    pub(crate) fn look_into(&mut self, tick: u64, bodies: &[VoxelBody]) {
        let Loose { known, cracking } = &mut self.loose;
        for k in known.values_mut() {
            if let Some((_, task)) = k.work.take_if(|w| w.0 <= tick) {
                k.look = Some(Arc::new(task.wait()));
            }
        }
        let kg = |id: u64| bodies.binary_search_by_key(&id, |b| b.id).map_or(0.0, |i| bodies[i].mass.mass_kg);
        let urgent = |since: u64, kg: f32| std::cmp::Reverse((tick - since + 1) * (kg as u64 + 1));
        // (may it wait, how urgent is it, for which body, and in which of the
        // runs: what is not pushed any harder than it bore has the time)
        let runs = cracking.iter().enumerate().filter(|(_, c)| c.asks.is_some());
        let runs = runs.map(|(i, c)| (false, urgent(c.since, c.ids.iter().map(|&id| kg(id)).sum()), c.ids[0], Some(i)));
        let mut asking: Vec<_> = runs.collect();
        let busy: FastSet<u64> = cracking.iter().flat_map(|c| &c.ids).copied().collect();
        let ask = known.iter().filter(|(id, k)| k.work.is_none() && !busy.contains(id));
        asking.extend(ask.filter_map(|(&id, k)| Some((k.mild()?, urgent(k.since, kg(id)), id, None))));
        asking.sort_unstable_by_key(|a| (a.0, a.1, a.2));
        for (_, _, id, run) in asking {
            if let Some(i) = run {
                let c = &mut cracking[i];
                let row =
                    c.asks.as_ref().and_then(|a| self.rows.for_what_is_loose(tick, Run::takes(a.reckoned(), a.parts.iter().map(|f| f.bonds.len()).sum())));
                if let Some(((row, due), run)) = row.and_then(|r| Some((r, c.asks.take()?))) {
                    c.work = Some((due, Task::given(|job| crate::crew::queue(row, job), move || Some(run.go()))));
                }
                continue;
            }
            let Some(b) = bodies.binary_search_by_key(&id, |b| b.id).ok().map(|i| &bodies[i]) else { continue };
            let k = known.get_mut(&id).expect("it asks");
            if k.joined {
                let Some((row, due)) = self.rows.for_what_is_loose(tick, opens(b.solid, k.shut.len())) else { continue };
                k.joined = false;
                let (open, cells, offset) = (k.shut.clone(), b.cells.clone(), offset(b));
                let work = Some((due, Task::given(|job| crate::crew::queue(row, job), move || Some(Run::along(&open, &cells, offset)))));
                cracking.push(Cracking { ids: vec![id], lost: crate::body::Motion::default(), since: k.since, asks: None, work });
                continue;
            }
            if k.stale || b.mass.mass_kg < LESS * k.kg || k.kg == 0.0 {
                // it is another one than it was
                let Some((row, due)) = self.rows.for_what_is_loose(tick, LOOK_US + (b.solid / CELLS_A_US) as u64) else { continue };
                let (cells, offset, was) = (b.cells.clone(), offset(b), k.look.clone());
                k.shut.retain(|o| o.meets(offset, offset + b.dims));
                let shut = k.shut.iter().map(|o| o.place).collect();
                let felled = b.fall.is_some();
                let look = move || Look::new(was.as_deref(), &cells, offset, shut, felled);
                (k.kg, k.stale, k.borne) = (b.mass.mass_kg, false, Pushed::default());
                k.work = Some((due, Task::given(|job| crate::crew::queue(row, job), look)));
                continue;
            }
            let frame = k.look.as_ref().and_then(|l| l.frame.as_ref());
            let Some(frame) = frame else {
                (k.next, k.waits) = (None, false);
                continue;
            };
            let Some((row, due)) = self.rows.for_what_is_loose(tick, Run::takes(cost(frame, ASKED), frame.bonds.len())) else { continue };
            let (_, pushed, rest) = k.next.take().expect("just looked");
            (k.borne, k.asked, k.waits) = (pushed, tick, false);
            let (look, lost) = (k.look.clone().expect("it has a frame"), rest.jolt.lost);
            let first = move || Run::new(&look, &rest).map(Run::go);
            let work = Some((due, Task::given(|job| crate::crew::queue(row, job), first)));
            cracking.push(Cracking { ids: vec![id], lost, since: k.since, asks: None, work });
        }
    }

    /// Body `parent` came apart: these are parts of it.
    pub(crate) fn parted(&mut self, parent: u64, parts: impl Iterator<Item = u64> + Clone) {
        for c in self.loose.cracking.iter_mut().filter(|c| c.ids.contains(&parent)) {
            let new: Vec<u64> = parts.clone().filter(|id| !c.ids.contains(id)).collect();
            c.ids.extend(new);
        }
        // (they look like it did, for the most part)
        let Some(k) = self.loose.known.get(&parent) else { return };
        let (look, shut, joined, since, waits, awake) = (k.look.clone(), k.shut.clone(), k.joined, k.since, k.waits, k.awake);
        if look.is_none() && shut.is_empty() {
            return;
        }
        for id in parts.filter(|id| *id != parent) {
            let new = || Known { look: look.clone(), shut: shut.clone(), joined, since, waits, awake, stale: true, ..Known::default() };
            self.loose.known.entry(id).or_insert_with(new);
        }
    }
}

impl Loose {
    /// Body `b` has come out of the land, and had cracked there before.
    pub fn came_off(&mut self, tick: u64, b: &VoxelBody, shut: Vec<Opened>) {
        if !shut.is_empty() && bears(b) {
            self.known.insert(b.id, Known { shut, joined: true, since: tick, waits: true, awake: tick, ..Known::default() });
        }
    }

    /// Is work that this tick needs still under way?
    pub fn waits(&mut self, tick: u64) -> bool {
        let looks = self.known.values_mut().any(|k| k.work.as_mut().is_some_and(|(due, t)| *due <= tick && !t.done()));
        looks || self.cracking.iter_mut().any(|c| c.work.as_mut().is_some_and(|(due, t)| *due <= tick && !t.done()))
    }

    /// When a body was asked last how it bears what pushes it.
    #[cfg(test)]
    pub fn asked(&self, id: u64) -> Option<u64> {
        self.known.get(&id).map(|k| k.asked).filter(|t| *t > 0)
    }

    /// Is there something that a row of threads is wanted for?
    pub fn asks(&self) -> bool {
        let cracks = |id| self.cracking.iter().any(|c| c.ids.contains(id));
        self.cracking.iter().any(|c| c.asks.is_some()) || self.known.iter().any(|(id, k)| (k.next.is_some() || k.joined) && k.work.is_none() && !cracks(id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A beam that is held up at its two ends is bent like the book says.
    #[test]
    fn a_loose_beam_is_bent_between_what_holds_it() {
        use crate::material::ids::BRICK as M;
        let cells: Vec<_> = (0..320 * 32 * 32).map(|i| (IVec3::new(i % 320, i / 320 % 32, i / 320 / 32), M)).collect();
        let b = VoxelBody::from_world_cells(1, &cells);
        let frame = Look::new(None, &b.cells, offset(&b), Arc::default(), false).frame.expect("ten blocks");
        assert_eq!(frame.blocks.len(), 10);
        let weight = f64::from(b.mass.mass_kg) * 9.81;
        let at = |x: f64| DVec3::new(x, 0.0, 0.2);
        let hold = |x: f64| Hold { at: at(x), normal: DVec3::Y, by: By::Face, stiffness: 1e7, bears: true, of: (0, IVec3::ZERO) };
        // (and something in the middle that has sunk away from it)
        let mut away = hold(2.0);
        away.normal = DVec3::NEG_Y;
        let whole = Moves { com: middle(&frame.nodes), along: DVec3::Y * 9.81, ..Moves::default() };
        let on = |x: f64| frame.block[frame.node_at(IVec3::new((x / CELL) as i32, 0, 16)).expect("solid") as usize];
        let bent = |pulls: &[(u32, Pull)]| {
            let holds = &mut [(on(0.0), hold(0.0)), (on(3.99), hold(4.0)), (on(2.01), away)];
            let forces = forces(&frame, holds, pulls, &whole).0.expect("it is held");
            let middle = frame.bonds.iter().position(|b| (b.section.centre.x - 2.0).abs() < 1e-6).expect("a face half way");
            forces[middle].expect("between two blocks")
        };
        let f: Force = bent(&[]);
        // In the middle it is bent by an eighth of its weight times its
        // length, less what its ends rub on what holds them half of its
        // height further down (and they are not quite free to turn).
        let bends = |f: &Force| (f[5].abs() + f[0].abs() * 0.2) / (weight * 4.0 / 8.0);
        assert!((0.93..1.0).contains(&bends(&f)), "{} of the book's: {f:?}", bends(&f));
        assert!(f[1].abs() < 0.02 * weight, "{f:?}");
        // and by a quarter of what hangs in the middle, as heavy as itself
        let pull = Pull { cell: IVec3::ZERO, at: at(1.99), force: DVec3::NEG_Y * weight, turn: DVec3::ZERO, bed: false };
        let more = bent(&[(on(1.99), pull)]);
        assert!((2.7..3.0).contains(&bends(&more)), "{} of the book's: {more:?}", bends(&more));
        // Hung up in the middle by one cord both of its halves pull it down
        // there, as hard as its feet push it up when it lies on them.
        let cord = Hold { by: By::Cord, ..hold(2.0) };
        let hung = forces(&frame, &mut [(on(2.01), cord)], &[], &whole).0.expect("it hangs");
        let near = frame.bonds.iter().position(|b| (b.section.centre.x - 2.0).abs() < 1e-6).expect("a face half way");
        let f: Force = hung[near].expect("between two blocks");
        assert!((0.9..1.1).contains(&(f[5].abs() / (weight * 4.0 / 8.0))), "{f:?}");
    }

    /// The ground that is pulled along under a house does not press on it any
    /// harder. It is asked about that at its worst all the same, and not
    /// whenever its turn comes round again.
    #[test]
    fn a_body_is_asked_when_it_is_dragged_harder() {
        use crate::material::ids::BRICK as M;
        let (size, all) = (IVec3::new(160, 160, 16), 160 * 160 * 16);
        let cells: Vec<_> = (0..all).map(|i| (IVec3::new(i % size.x, i / size.x % size.y, i / size.x / size.y), M)).collect();
        let bodies = [VoxelBody::from_world_cells(1, &cells)];
        let mut world = World::new();
        world.fill_box(IVec3::new(-32, -32, -32), IVec3::new(192, 0, 48), M);
        let weight = bodies[0].mass.mass_kg * crate::physics::GRAVITY_MS2;
        let mut strain = Strain { on: true, ..Default::default() };
        let mut tick = 0;
        let mut push = |ticks: u64, press: f32, along: f32| {
            for _ in 0..ticks {
                let spots = [0.0, 160.0].iter().flat_map(|&x| [0.0, 16.0].map(|z| (Vec3::new(x, 0.0, z), press * weight / 4.0))).collect();
                let face = Face { normal: Vec3::Y, other: None, spots };
                let speeds = (Vec3::new(along, press, 0.0) * crate::physics::GRAVITY_MS2, Vec3::ZERO);
                let jolt = Jolt { faces: vec![face], rubs: Vec3::X * along * weight, speeds, ..Default::default() };
                tick += 1;
                strain.feel(tick, &world, &bodies, BTreeMap::from([(1, jolt)]));
                strain.snaps(tick);
                strain.look_into(tick, &bodies);
            }
            strain.loose.known[&1].asked
        };
        // looked through, asked, and asked again after a while
        let first = push(AGAIN + 20, 1.0, 0.0);
        assert!(first > AGAIN, "asked at {first}");
        let calm = push(3, 1.1, 0.05);
        assert_eq!(calm, first, "that is much the same as before");
        let worse = push(1, 1.0, 0.4);
        assert!(worse > calm, "dragged along by 0.4 of its weight");
        assert_eq!(push(3, 1.0, 0.4), worse, "it is known that it stands that");
        assert!(push(3, 1.0, 0.8) > worse, "and it is dragged harder still");
    }

    /// What a body bore before it cracked says nothing of what is left of it: a
    /// blow a tenth as hard is as urgent as the first one was.
    #[test]
    fn what_has_cracked_is_not_known_to_hold() {
        use crate::material::ids::BRICK as M;
        // a slab, 3 m long and 10 cm thick, that is thrown on two ledges
        let (long, thick, wide) = (240, 8, 80);
        let cells: Vec<_> = (0..long * thick * wide).map(|i| (IVec3::new(i % long, i / long % thick, i / long / thick), M)).collect();
        let bodies = [VoxelBody::from_world_cells(1, &cells)];
        let mut land = World::new();
        land.fill_box(IVec3::new(-32, -32, 0), IVec3::new(8, 0, wide), M);
        land.fill_box(IVec3::new(long - 8, -32, 0), IVec3::new(long + 32, 0, wide), M);
        let weight = bodies[0].mass.mass_kg * crate::physics::GRAVITY_MS2;
        let blow = |hard: f32| {
            let spots = [2.0, long as f32 - 2.0].iter().flat_map(|&x| [2.0, 78.0].map(|z| (Vec3::new(x, 0.0, z), hard * weight / 4.0))).collect();
            let speeds = (Vec3::Y * hard * crate::physics::GRAVITY_MS2, Vec3::ZERO);
            BTreeMap::from([(1, Jolt { faces: vec![Face { normal: Vec3::Y, other: None, spots }], speeds, ..Default::default() })])
        };
        let mut strain = Strain { on: true, ..Default::default() };
        let cracked = (1..200).find(|&tick| {
            strain.feel(tick, &land, &bodies, blow(20.0));
            let snaps = strain.snaps(tick);
            strain.look_into(tick, &bodies);
            !snaps.is_empty()
        });
        let tick = cracked.expect("it is thrown twenty times as hard as it lies") + 1;
        strain.loose.known.get_mut(&1).expect("it cracked").next = None;
        strain.feel(tick, &land, &bodies, blow(2.0));
        assert_eq!(strain.loose.known[&1].mild(), Some(false));
    }

    /// What lies still between two others bears nothing but its weight, however
    /// hard they squeeze it. It is not known to hold then when something hits
    /// it.
    #[test]
    fn what_was_squeezed_is_not_known_to_bear_a_blow() {
        use crate::material::ids::BRICK as M;
        let cells: Vec<_> = (0..160 * 160 * 32).map(|i| (IVec3::new(i % 160, i / 160 % 160, i / 160 / 160), M)).collect();
        let bodies = [VoxelBody::from_world_cells(1, &cells)];
        let mut world = World::new();
        world.fill_box(IVec3::new(-32, -32, -32), IVec3::new(192, 0, 64), M);
        let weight = bodies[0].mass.mass_kg * crate::physics::GRAVITY_MS2;
        let pushed = |squeezed: f32, stopped: f32| {
            let on = |normal: Vec3, x: [f32; 2], y: [f32; 2], force: f32| {
                let spots = [(x[0], y[0]), (x[1], y[1])].iter().flat_map(|&(x, y)| [0.0, 32.0].map(|z| (Vec3::new(x, y, z), force * weight / 4.0))).collect();
                Face { normal, other: None, spots }
            };
            let sides = [(Vec3::X, 0.0), (Vec3::NEG_X, 160.0)].map(|(n, x)| on(n, [x; 2], [0.0, 160.0], squeezed));
            let faces = sides.into_iter().filter(|_| squeezed > 0.0).chain([on(Vec3::Y, [0.0, 160.0], [0.0; 2], stopped)]).collect();
            let speeds = (Vec3::Y * stopped * crate::physics::GRAVITY_MS2, Vec3::ZERO);
            BTreeMap::from([(1, Jolt { faces, speeds, ..Default::default() })])
        };
        let mut strain = Strain { on: true, ..Default::default() };
        let held = (1..200).find(|&tick| {
            strain.feel(tick, &world, &bodies, pushed(40.0, 1.0));
            assert!(strain.snaps(tick).is_empty(), "it stands on its whole foot");
            strain.look_into(tick, &bodies);
            strain.loose.asked(1).is_some_and(|at| tick > at + AGAIN / 2)
        });
        let tick = held.expect("it has its turn") + 1;
        strain.feel(tick, &world, &bodies, pushed(0.0, 4.0));
        assert_eq!(strain.loose.known[&1].mild(), Some(false), "four times as hard as it lay there");
    }

    /// Who waits for his turn keeps his place in the queue, also if he moves
    /// and what he asks about is another blow each time.
    #[test]
    fn what_slides_keeps_its_place() {
        use crate::material::ids::BRICK as M;
        let cells: Vec<_> = (0..160 * 160 * 16).map(|i| (IVec3::new(i % 160, i / 160 % 160, i / 160 / 160), M)).collect();
        let mut bodies = [VoxelBody::from_world_cells(1, &cells)];
        let mut world = World::new();
        world.fill_box(IVec3::new(-32, -32, -32), IVec3::new(320, 0, 48), M);
        let weight = bodies[0].mass.mass_kg * crate::physics::GRAVITY_MS2;
        let mut strain = Strain { on: true, ..Default::default() };
        // (nobody has a row for it)
        let long = 1_000;
        while strain.rows.for_what_stands(0, long, false).is_some() {}
        while strain.rows.for_what_is_loose(0, long * crate::strain::rows::TICK_US).is_some() {}
        let mut asked_about = vec![];
        for tick in 1..=4 * PAST {
            bodies[0].pos.x += 0.2;
            let spots = [0.0, 160.0].iter().flat_map(|&x| [0.0, 16.0].map(|z| (Vec3::new(x, 0.0, z), weight / 4.0))).collect();
            let speeds = (Vec3::Y * crate::physics::GRAVITY_MS2, Vec3::ZERO);
            let jolt = Jolt { faces: vec![Face { normal: Vec3::Y, other: None, spots }], speeds, ..Default::default() };
            strain.feel(tick, &world, &bodies, BTreeMap::from([(1, jolt)]));
            strain.look_into(tick, &bodies);
            asked_about.extend(strain.loose.known[&1].next.as_ref().map(|n| n.0));
        }
        asked_about.dedup();
        assert!(asked_about.len() > 2, "it was never pushed anew: {asked_about:?}");
        assert_eq!(strain.loose.known[&1].since, asked_about[0]);
    }

    /// What is heavy does not wait for all that is light, and that has its turn
    /// too.
    #[test]
    fn a_house_goes_before_its_bricks() {
        use crate::material::ids::BRICK as M;
        let block = |id: u64, size: IVec3| {
            let cells = (0..size.element_product()).map(|i| (IVec3::new(i % size.x, i / size.x % size.y, i / size.x / size.y), M));
            VoxelBody::from_world_cells(id, &cells.collect::<Vec<_>>())
        };
        let (small, one) = (600, block(1, IVec3::new(160, 16, 16)));
        let mut bodies = vec![one; small as usize];
        bodies.iter_mut().zip(1..).for_each(|(b, id)| b.id = id);
        bodies.push(block(small + 1, IVec3::new(320, 160, 32)));
        assert!(bears(&bodies[0]) && bodies[small as usize].mass.mass_kg > 30.0 * bodies[0].mass.mass_kg);
        let world = World::new();
        let mut strain = Strain { on: true, ..Default::default() };
        let mut first = BTreeMap::new();
        for tick in 1..2_000 {
            // (the large one comes down when all the others have asked already)
            let jolts = bodies.iter().filter(|b| b.id <= small || tick > 10).map(|b| {
                let (size, weight) = (b.dims.as_vec3(), b.mass.mass_kg * crate::physics::GRAVITY_MS2);
                let spots = [0.0, size.x].iter().flat_map(|&x| [0.0, size.z].map(|z| (Vec3::new(x, 0.0, z), weight / 4.0))).collect();
                let speeds = (Vec3::Y * crate::physics::GRAVITY_MS2, Vec3::ZERO);
                (b.id, Jolt { faces: vec![Face { normal: Vec3::Y, other: None, spots }], speeds, ..Default::default() })
            });
            strain.feel(tick, &world, &bodies, jolts.collect());
            strain.snaps(tick);
            strain.look_into(tick, &bodies);
            for b in &bodies {
                strain.loose.asked(b.id).map(|at| *first.entry(b.id).or_insert(at));
            }
            if first.len() == bodies.len() {
                break;
            }
        }
        let others = (1..=small).map(|id| first.get(&id).copied().expect("everybody has his turn"));
        let (house, last) = (first[&(small + 1)], others.max().expect("there are some"));
        assert!(house < 30 && last > 3 * house, "the large one in tick {house}, the last of the others in {last}");
    }

    /// What comes off something large is looked through by itself, and is what
    /// it would be if nothing had been known of it. (Every limb took all of its
    /// tree along: 30 ms for what was to be there in 3.)
    #[test]
    fn a_part_is_looked_through_without_the_whole() {
        use crate::material::ids::BRICK as M;
        let (long, thick) = (640, 16);
        let cells: Vec<_> = (0..long * thick * thick).map(|i| (IVec3::new(i % long, i / long % thick, i / long / thick), M)).collect();
        let b = VoxelBody::from_world_cells(1, &cells);
        let whole = Look::new(None, &b.cells, offset(&b), Arc::default(), false);
        let saw: Vec<_> = cells.iter().filter(|c| c.0.x == 100).copied().collect();
        let mut left = b.clone();
        left.take_cells(&saw);
        let parts = left.into_parts_on(&saw, b.motion(), &mut 2, crate::RES);
        let part = parts.iter().min_by_key(|p| p.solid).expect("two parts");
        let known = Look::new(Some(&whole), &part.cells, offset(part), Arc::default(), false);
        assert!(whole.survey.world.chunk_coords().count() == 20 && known.survey.world.chunk_coords().count() <= 4);
        let new = Look::new(None, &part.cells, offset(part), Arc::default(), false);
        let told = |l: &Look| {
            let f = l.frame.as_ref().expect("lumps");
            (
                f.nodes.iter().map(|n| (n.chunk, n.lump, n.lump().mass)).collect::<Vec<_>>(),
                f.bonds.iter().map(|b| (b.a, b.b, b.section.area)).collect::<Vec<_>>(),
            )
        };
        assert_eq!(told(&known), told(&new));
    }

    /// What a bond is asked to stand is what a crack in it takes, also where it
    /// is a narrow place with other cracks beside it.
    #[test]
    fn a_neck_breaks_with_all_that_it_is_made_of() {
        use crate::material::ids::BRICK as M;
        // two slits one after the other, open at opposite sides
        let there = |c: IVec3| !(c.x == 20 && c.y >= 2 || c.x == 18 && c.y < 14);
        let cells: Vec<_> = (0..64 * 16 * 16).map(|i| IVec3::new(i % 64, i / 64 % 16, i / 1024)).filter(|c| there(*c)).map(|c| (c, M)).collect();
        let b = VoxelBody::from_world_cells(1, &cells);
        let look = Look::new(None, &b.cells, offset(&b), Arc::default(), false);
        let frame = look.frame.expect("two lumps");
        let bond = &frame.bonds[0];
        assert!(bond.neck && frame.bonds.len() == 1);
        let land = Beside::new(&look.survey.world, &bond.section, frame.nodes[bond.a as usize].chunk);
        let cols = frame.columns(bond, &land, &look.kinds, false);
        assert!((cols.len() as f64 * CELL * CELL - bond.section.area).abs() < 1e-9, "{} columns, {} m2", cols.len(), bond.section.area);
        let gone = frame.parting(bond, &cols.iter().map(|c| (c.u, c.v)).collect::<Vec<_>>(), &land, &look.kinds, true);
        assert_eq!(gone.len(), 2 * 16);
        let mut left = b.clone();
        left.take_cells(&gone);
        assert_eq!(left.into_parts_on(&gone, b.motion(), &mut 2, crate::RES).len(), 2);
    }

    /// The solver takes a pcell for solid that is half full. What it holds up
    /// all along is held all along here too, not only at the corners that the
    /// contacts are at.
    #[test]
    fn it_stands_with_all_of_its_foot() {
        use crate::material::ids::BRICK as M;
        let touched = |has: &dyn Fn(IVec3) -> bool, land: &dyn Fn(&mut World), spots: &[[f32; 3]]| {
            let (size, all) = (IVec3::new(160, 64, 16), 160 * 64 * 16);
            let cells = (0..all).map(|i| IVec3::new(i % size.x, i / size.x % size.y, i / size.x / size.y)).filter(|c| has(*c));
            let body = VoxelBody::from_world_cells_on(1, &cells.map(|c| (c, M)).collect::<Vec<_>>(), BRICK);
            let mut world = World::new();
            land(&mut world);
            let spots: Vec<_> = spots.iter().map(|&s| (Vec3::from(s), 100.0)).collect();
            let face = Face { normal: Vec3::Y, other: None, spots };
            Rest { body, land: Arc::new(world), others: vec![], jolt: Jolt::default() }.touch(&face)
        };
        let ends = [[0.0, 0.0, 0.0], [160.0, 0.0, 0.0], [0.0, 0.0, 16.0], [160.0, 0.0, 16.0]];
        let flat = |w: &mut World| w.fill_box(IVec3::new(-32, -32, -32), IVec3::new(192, 0, 48), M);
        // a wall that a saw went under, two cells high, and a cell more here
        // and there
        let sawn = touched(&|c| c.y >= 2 + i32::from(c.x % 7 == 0), &flat, &ends);
        let foot = 160 * 16;
        assert!(sawn.len().abs_diff(foot / 3) < foot / 50, "{} of {foot}", sawn.len());
        assert!(sawn.iter().all(|c| c.y == 2 + i32::from(c.x % 7 == 0)));
        // one that stands on two steps, with nothing below its middle
        let steps = |w: &mut World| {
            w.fill_box(IVec3::new(-32, -32, -32), IVec3::new(48, 0, 48), M);
            w.fill_box(IVec3::new(112, -32, -32), IVec3::new(192, 16, 48), M);
        };
        let spots = [[0.0, 0.0, 0.0], [48.0, 0.0, 16.0], [112.0, 16.0, 0.0], [160.0, 16.0, 16.0]];
        let on_both = touched(&|c| c.y >= 16 || c.x < 80, &steps, &spots);
        let at = |low: i32, x: std::ops::Range<i32>| on_both.iter().filter(|c| c.y == low && x.contains(&c.x)).count();
        assert!(at(0, 0..48).abs_diff(48 * 16 / 3) < 16 && at(16, 112..160).abs_diff(48 * 16 / 3) < 16, "{} and {}", at(0, 0..48), at(16, 112..160));
        assert_eq!(on_both.len(), at(0, 0..48) + at(16, 112..160), "and with nothing else");
    }

    /// A slab on three piers, which the solver has lie on two of them, as it
    /// may: it lies on the third all the same. (A box of 3 kg that was fixed
    /// to a column of a house woke it up; its floor was found to lie on three
    /// of its six columns in the next tick, and broke.)
    #[test]
    fn what_it_only_touches_bears_it_too() {
        use crate::material::ids::BRICK as M;
        let (long, thick, wide) = (240, 8, 80);
        let bar = |id: u64, lo: IVec3, hi: IVec3| {
            let d = hi - lo;
            let cells: Vec<_> = (0..d.element_product()).map(|i| (lo + IVec3::new(i % d.x, i / d.x % d.y, i / d.x / d.y), M)).collect();
            VoxelBody::from_world_cells(id, &cells)
        };
        let b = bar(1, IVec3::ZERO, IVec3::new(long, thick, wide));
        let look = Look::new(None, &b.cells, offset(&b), Arc::default(), false);
        let weight = b.mass.mass_kg * 9.81;
        let at = [0, 112, 224];
        // (it is set down that hard, in g)
        let g = 2.5;
        let others: Vec<_> = (2..).zip(at).map(|(id, x)| bar(id, IVec3::new(x, -32, 0), IVec3::new(x + 16, 0, wide))).collect();
        let broken = |bears: [Option<f32>; 3]| {
            let faces = (2..).zip(at).zip(bears).filter_map(|((id, x), share)| {
                let spot = |z: f32| (Vec3::new(x as f32 + 8.0, 0.0, z), share.unwrap_or_default() * 0.5 * weight * g);
                share.map(|_| Face { normal: Vec3::Y, other: Some(id), spots: vec![spot(2.0), spot(78.0)] })
            });
            let jolt = Jolt { faces: faces.collect(), speeds: (Vec3::Y * 9.81 * g, Vec3::ZERO), ..Default::default() };
            let rest = Rest { body: b.clone(), land: Arc::new(World::new()), others: others.clone(), jolt };
            let mut run = Run::new(&look, &rest).expect("it could break");
            while run.goes_on() {
                run.round();
            }
            !run.out.cells.is_empty()
        };
        assert!(!broken([Some(0.2), Some(0.6), Some(0.2)]), "it stands on all three");
        assert!(broken([Some(0.5), None, Some(0.5)]), "there is nothing under its middle");
        assert!(!broken([Some(0.5), Some(0.0), Some(0.5)]), "there is a pier under its middle");
        assert!(!broken([Some(0.0), Some(1.0), Some(0.0)]), "nor does it hang over the one in the middle");
    }

    /// Cracks run ragged, and so what they part is told by the cells that are
    /// left: a box that they went all through comes apart, and its parts are
    /// the same in the cells as in the frame.
    #[test]
    fn what_cracks_is_looked_through_again() {
        use crate::material::ids::BRICK as M;
        // a slab, 3 m long and 10 cm thick, that is thrown on two ledges
        let (long, thick, wide) = (240, 8, 80);
        let cells: Vec<_> = (0..long * thick * wide).map(|i| (IVec3::new(i % long, i / long % thick, i / long / thick), M)).collect();
        let b = VoxelBody::from_world_cells(1, &cells);
        let look = Look::new(None, &b.cells, offset(&b), Arc::default(), false);
        let mut land = World::new();
        land.fill_box(IVec3::new(-32, -32, 0), IVec3::new(8, 0, wide), M);
        land.fill_box(IVec3::new(long - 8, -32, 0), IVec3::new(long + 32, 0, wide), M);
        let weight = b.mass.mass_kg * 9.81;
        let spots = [2.0, long as f32 - 2.0].iter().flat_map(|&x| [(Vec3::new(x, 0.0, 2.0), 5.0 * weight), (Vec3::new(x, 0.0, 78.0), 5.0 * weight)]).collect();
        let jolt = Jolt { faces: vec![Face { normal: Vec3::Y, other: None, spots }], speeds: (Vec3::Y * 20.0 * 9.81, Vec3::ZERO), ..Default::default() };
        let rest = Rest { body: b.clone(), land: Arc::new(land), others: vec![], jolt };
        // a third of the 1280 that lie on something
        assert_eq!(rest.touched()[0].cells.iter().map(|c| c.1.len()).sum::<usize>(), 1280 / 3);
        let mut run = Run::new(&look, &rest).expect("it could break");
        while run.goes_on() {
            run.round();
        }
        let broken = &run.out;
        assert!(run.parts.is_empty() && !broken.freed.is_empty(), "{} rounds", run.rounds);
        // (what is cut off keeps some of its speed, and not all of it)
        assert!(broken.freed.iter().all(|f| f.1 > 0.0 && f.1 < f64::from(b.mass.mass_kg)));
        let mut left = b.clone();
        left.take_cells(&broken.cells);
        let mut next = 2;
        let parts = left.into_parts_on(&broken.cells, b.motion(), &mut next, crate::RES);
        let large = parts.iter().filter(|p| p.solid > 5_000).count();
        assert!(large >= 3 && run.done.len() >= large, "{large} parts, {} in the frame", run.done.len());
        assert!(run.done.len() == parts.len(), "{} parts, {} in the frame", parts.len(), run.done.len());
    }
}
