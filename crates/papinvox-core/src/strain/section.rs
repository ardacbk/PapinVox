//! A face between two lumps as an engineer looks at it: how stiff it is,
//! what a force on it does to its fibres, and where it gives way.
//!
//! A section lies across an axis `n`. Places on it are (u, v), the two axes
//! after `n` in the order x, y, z, x, …, so that u, v and n are right-handed.
//! Forces and moments are those of the side further along `n` on the other,
//! at the section's centre: a positive force along `n` pulls the two apart.

use super::frame::G;
use crate::material::{Fracture, Strength};
use crate::rng;
use crate::world::MaterialId;
use crate::{RES, VOXEL_M};
use glam::{DVec3, IVec3};
use smallvec::SmallVec;

/// Force (newtons) and moment (newton metres), three numbers each.
pub(super) type Force = [f64; 6];

/// What two cells that touch stand, pascals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Grade {
    pub tension: f64,
    pub compression: f64,
    pub shear: f64,
    pub friction: f64,
    pub stiffness: f64,
    pub ductile: bool,
    pub bonded: f64,
    /// One of them is the ground.
    pub ground: bool,
}

/// The ground under a wall gives as much as half a metre of firm soil does,
/// and takes this much on it.
pub(super) const SOIL_STIFFNESS: f64 = 120e6;
pub(super) const SOIL_BEARS: f64 = 0.5e6;
/// What presses on the ground slides on it with this much friction.
pub(super) const SOIL_FRICTION: f64 = 0.55;
/// A bent bar of rectangular section takes half as much again after its
/// outer fibres have begun to yield.
const PLASTIC: f64 = 1.5;
/// Shear of what is of one piece, to Young's modulus.
const SHEAR_MODULUS: f64 = 0.4;

impl Grade {
    pub fn of(s: &Strength) -> Self {
        Self {
            tension: s.tension.into(),
            compression: s.compression.into(),
            shear: s.shear.into(),
            friction: s.friction.into(),
            stiffness: s.stiffness.into(),
            ductile: s.ductile,
            bonded: s.bonded.into(),
            ground: false,
        }
    }

    /// The weaker of the two, in every way.
    pub fn with(&self, o: &Self) -> Self {
        Self {
            tension: self.tension.min(o.tension),
            compression: self.compression.min(o.compression),
            shear: self.shear.min(o.shear),
            friction: self.friction.max(o.friction),
            stiffness: self.stiffness.min(o.stiffness),
            ductile: self.ductile && o.ductile,
            bonded: self.bonded.min(o.bonded),
            ground: self.ground || o.ground,
        }
    }

    /// In a face across this axis.
    pub fn across(&self, axis: usize) -> Self {
        let more = if axis == 1 { 1.0 } else { self.bonded };
        Self { tension: self.tension * more, shear: self.shear * more, ..*self }
    }

    /// It stands on the ground.
    pub fn on_ground(&self) -> Self {
        Self { compression: self.compression.min(SOIL_BEARS), stiffness: self.stiffness.min(SOIL_STIFFNESS), ductile: false, ground: true, ..*self }
    }

    /// The share of what it stands that a stress (positive pulls) is.
    fn usage(&self, stress: f64) -> f64 {
        let limit = if self.ductile { PLASTIC } else { 1.0 };
        if stress < 0.0 {
            -stress / (self.compression * limit)
        } else if self.ground {
            0.0
        } else {
            stress / (self.tension * limit)
        }
    }
}

/// A pair of cells that touch across the section, by global cells.
#[derive(Clone, Copy, Debug)]
pub(super) struct Column {
    pub u: i32,
    pub v: i32,
    pub grade: Grade,
}

/// An outer cell of the section, from its centre in metres.
#[derive(Clone, Copy, Debug)]
struct Fibre {
    u: f64,
    v: f64,
    grade: Grade,
}

#[derive(Clone, Debug)]
pub(super) struct Section {
    pub axis: usize,
    /// It lies between the cells `plane - 1` and `plane`.
    pub plane: i32,
    /// Where it is held on the average, metres.
    pub centre: DVec3,
    pub area: f64,
    /// Young's modulus times area, and times the second moments uu, vv, uv.
    pub ea: f64,
    pub ei: [f64; 3],
    /// The second moment against twisting, times Young's modulus.
    pub ej: f64,
    /// How thick it is, for what twisting does to it.
    thick: f64,
    /// All the shear it takes, and the friction in it.
    shear: f64,
    pub friction: f64,
    /// What the iron in it takes when it is pulled, newtons. That goes on
    /// holding the two sides together where the brick round it has cracked.
    tie: f64,
    pub ground: bool,
    /// Its outermost cells of each material.
    fibres: SmallVec<[Fibre; 8]>,
}

const CELL: f64 = VOXEL_M as f64;

/// The outer cells of a material are looked for these ways.
const WAYS: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

impl Section {
    pub fn new(axis: usize, plane: i32, cols: &[Column]) -> Option<Self> {
        if cols.is_empty() {
            return None;
        }
        // about the first cell, so that nothing gets lost in big numbers
        let (u0, v0) = (cols[0].u, cols[0].v);
        let da = CELL * CELL;
        let (mut ea, mut eu, mut ev) = (0.0, 0.0, 0.0);
        let mut ei = [0.0; 3];
        let (mut shear, mut friction, mut tie) = (0.0, 0.0, 0.0);
        /// Of eight sides, how far out the furthest column is, and which.
        type Rim = [(i32, usize); 8];
        let mut grades: SmallVec<[(Grade, Rim); 4]> = SmallVec::new();
        for (i, c) in cols.iter().enumerate() {
            let (u, v) = (f64::from(c.u - u0) * CELL, f64::from(c.v - v0) * CELL);
            let e = c.grade.stiffness * da;
            ea += e;
            eu += e * u;
            ev += e * v;
            ei[0] += e * u * u;
            ei[1] += e * v * v;
            ei[2] += e * u * v;
            shear += c.grade.shear * da;
            friction += c.grade.friction;
            tie += if c.grade.ductile { c.grade.tension * da } else { 0.0 };
            let far = WAYS.map(|(a, b)| a * (c.u - u0) + b * (c.v - v0));
            match grades.iter_mut().find(|g| g.0 == c.grade) {
                Some((_, ends)) => ends.iter_mut().zip(far).for_each(|(end, far)| {
                    if far > end.0 {
                        *end = (far, i);
                    }
                }),
                None => grades.push((c.grade, far.map(|far| (far, i)))),
            }
        }
        let (cu, cv) = (eu / ea, ev / ea);
        // (a cell is as wide as it is)
        let own = ea * CELL * CELL / 12.0;
        let ei = [ei[0] - ea * cu * cu + own, ei[1] - ea * cv * cv + own, ei[2] - ea * cu * cv];
        let mut fibres: SmallVec<[Fibre; 8]> = SmallVec::new();
        for (grade, ends) in &grades {
            let mut seen: SmallVec<[usize; 8]> = SmallVec::new();
            for &(_, i) in ends {
                if !seen.contains(&i) {
                    seen.push(i);
                    let c = &cols[i];
                    fibres.push(Fibre { u: f64::from(c.u - u0) * CELL - cu, v: f64::from(c.v - v0) * CELL - cv, grade: *grade });
                }
            }
        }
        let mut centre = DVec3::ZERO;
        centre[axis] = f64::from(plane) * CELL;
        centre[(axis + 1) % 3] = (f64::from(u0) + 0.5) * CELL + cu;
        centre[(axis + 2) % 3] = (f64::from(v0) + 0.5) * CELL + cv;
        let area = cols.len() as f64 * da;
        // Saint-Venant's guess, right for a disc and for a thin plate
        let ej = 4.0 * ei[0] * ei[1] / (ei[0] + ei[1]);
        let thick = (12.0 * ei[0].min(ei[1]) / ea).sqrt();
        let friction = friction / cols.len() as f64;
        let ground = cols.iter().any(|c| c.grade.ground);
        Some(Self { axis, plane, centre, area, ea, ei, ej, thick, shear, friction, tie, ground, fibres })
    }

    /// The other two axes.
    fn across(&self) -> (usize, usize) {
        ((self.axis + 1) % 3, (self.axis + 2) % 3)
    }

    /// How it holds against being pulled along x, y and z and turned about
    /// them, between two lumps whose centres are `length` apart: newtons a
    /// metre and newton metres a radian. The last is what turning about one
    /// of the two axes across does to the other.
    pub fn stiffness(&self, length: f64) -> ([f64; 6], f64) {
        let (u, v) = self.across();
        let mut k = [0.0; 6];
        k[self.axis] = self.ea / length;
        k[u] = SHEAR_MODULUS * self.ea / 1.2 / length;
        k[v] = k[u];
        k[3 + self.axis] = SHEAR_MODULUS * self.ej / length;
        k[3 + u] = self.ei[1] / length;
        k[3 + v] = self.ei[0] / length;
        (k, -self.ei[2] / length)
    }

    /// The strain at its centre and how it changes along v and along -u.
    fn strain(&self, f: &Force) -> [f64; 3] {
        let (u, v) = self.across();
        let [uu, vv, uv] = self.ei;
        let det = vv * uu - uv * uv;
        let (mu, mv) = (f[3 + u], f[3 + v]);
        [f[self.axis] / self.ea, (uu * mu + uv * mv) / det, (uv * mu + vv * mv) / det]
    }

    /// The largest share of what it stands that `f` asks of any of it.
    pub fn usage(&self, f: &Force) -> f64 {
        most(self.shares(f))
    }

    /// The same for each way it can give: what presses or pulls it by
    /// itself, what bends it besides, and what moves its sides on one another.
    pub fn shares(&self, f: &Force) -> [f64; 3] {
        let [e, ku, kv] = self.strain(f);
        let (mut along, mut pressed, mut pulled) = (0f64, 0f64, 0f64);
        for p in &self.fibres {
            along = along.max(p.grade.usage(p.grade.stiffness * e));
            let stress = p.grade.stiffness * (e + ku * p.v - kv * p.u);
            let most = if stress < 0.0 { &mut pressed } else { &mut pulled };
            *most = most.max(p.grade.usage(stress));
        }
        if pulled > pressed && f[self.axis] < 0.0 {
            pulled = pulled.min(self.tips(f));
        }
        [along, pressed.max(pulled), self.slides(f)]
    }

    /// What is left of `f` where each of those ways has become so `soft`.
    pub fn eased(&self, f: &Force, soft: &[f64; 3]) -> Force {
        std::array::from_fn(|a| {
            f[a] * soft[if a == self.axis {
                0
            } else if a < 3 || a == 3 + self.axis {
                2
            } else {
                1
            }]
        })
    }

    /// The share of what tips it over its edge, for one that is pressed
    /// together: where it is pulled at one side its joint opens by a hair and
    /// it stands on the rest, as long as what presses goes through it.
    fn tips(&self, f: &Force) -> f64 {
        let (u, v) = self.across();
        let press = -f[self.axis];
        // where it presses, from the centre
        let (at_u, at_v) = (f[3 + v] / press, -f[3 + u] / press);
        let out = at_u.hypot(at_v);
        let edge = self.fibres.iter().map(|p| (p.u * at_u + p.v * at_v) / out).fold(0.0, f64::max);
        // (the edge is crushed as far in as it takes to bear that)
        let bears = self.fibres.iter().map(|p| p.grade.compression).fold(f64::MAX, f64::min) * self.area;
        out / (edge * (1.0 - press / bears)).max(1e-9)
    }

    /// [`Self::usage`] of `f` at most, whichever way it goes and whatever
    /// else goes with it.
    pub fn reach(&self, f: &Force) -> f64 {
        let [e, ku, kv] = self.strain(f);
        let either = |p: &Fibre| {
            let s = p.grade.stiffness * (e + ku * p.v - kv * p.u);
            p.grade.usage(s).max(p.grade.usage(-s))
        };
        // (nothing may press on it, so there is no friction to count on)
        let mut free = *f;
        free[self.axis] = 0.0;
        self.fibres.iter().map(either).fold(self.slides(&free), f64::max)
    }

    /// Wood on the root is tougher than a beam that was cut from it: what a
    /// force does to living logs, to what it does to dry ones.
    pub fn greener(&self) -> f64 {
        let (dry, green) = (f64::from(Strength::TIMBER.tension), f64::from(Strength::GREENWOOD.tension));
        let logs = self.fibres.iter().all(|f| f.grade.tension == dry);
        if logs {
            dry / green
        } else {
            1.0
        }
    }

    /// Its outermost cells, metres.
    pub fn rim(&self) -> impl Iterator<Item = DVec3> + '_ {
        let (u, v) = self.across();
        self.fibres.iter().map(move |f| {
            let mut p = self.centre;
            p[u] += f.u;
            p[v] += f.v;
            p
        })
    }

    /// The share of the shear it takes.
    fn slides(&self, f: &Force) -> f64 {
        if self.ground {
            return 0.0;
        }
        let (u, v) = self.across();
        let twist = f[3 + self.axis].abs() * self.thick / (self.ej / self.ea * self.area);
        let along = 1.2 * f[u].hypot(f[v]) / self.area + twist;
        let pressed = (-f[self.axis] / self.area).max(0.0);
        along / (self.shear / self.area + self.friction * pressed)
    }

    /// Is it masonry that `f` presses together? Then its two sides stay on one
    /// another when it cracks. (Wood that snaps has nothing left to stand on.)
    pub fn stays_shut(&self, f: &Force) -> bool {
        self.friction > 0.0 && !self.ground && f[self.axis] < 0.0
    }

    /// The share of the pressure it stands.
    pub fn crushed(&self, f: &Force) -> f64 {
        let [e, ku, kv] = self.strain(f);
        self.fibres.iter().map(|p| p.grade.usage((p.grade.stiffness * (e + ku * p.v - kv * p.u)).min(0.0))).fold(0.0, f64::max)
    }

    /// Is it all of iron? A crack in what was round it is none of it.
    pub fn of_iron(&self) -> bool {
        self.fibres.iter().all(|f| f.grade.ductile)
    }

    /// [`Self::shares`] of a crack whose sides stand on one another: they are
    /// crushed, tip over their edge or slide. (Iron that goes through it pulls
    /// them together as hard as it takes, until it yields.)
    pub fn rub_shares(&self, f: &Force) -> [f64; 3] {
        let mut shut = *f;
        shut[self.axis] -= self.tie;
        if shut[self.axis] >= 0.0 {
            return [APART; 3];
        }
        let (u, v) = self.across();
        let holds = -shut[self.axis] * self.friction;
        let twist = f[3 + self.axis].abs() / self.thick.max(CELL);
        let mut alone = [0.0; 6];
        alone[self.axis] = f[self.axis];
        [self.crushed(&alone), self.crushed(f).max(self.tips(&shut)), (f[u].hypot(f[v]) + twist) / holds].map(|s| s.min(APART))
    }

    /// `f` at another place, metres.
    fn moved(&self, f: &Force, to: DVec3) -> Force {
        let (force, moment) = (DVec3::new(f[0], f[1], f[2]), DVec3::new(f[3], f[4], f[5]));
        let m = moment + (self.centre - to).cross(force);
        [f[0], f[1], f[2], m.x, m.y, m.z]
    }
}

/// The part of a bed that a crack in it moves on: the faces beside it in the
/// same plane, as far as the wall is thick. One of them cannot slide alone.
#[derive(Clone, Debug)]
pub(super) struct Bed {
    /// The bonds it is made of, sorted.
    pub of: Vec<u32>,
    axis: usize,
    centre: DVec3,
    /// Its outline from there along u and v, metres, and its lesser breadth.
    rim: Vec<(f64, f64)>,
    thick: f64,
    friction: f64,
    /// What the iron in it takes ([`Section::tie`]).
    tie: f64,
}

/// The sides of a crack come apart when they have moved this share of the
/// thickness of the wall on one another; nothing throws them about with more
/// than so many times what they weigh.
const PARTS: f64 = 0.33;
const MOST_G: f64 = 3.0;

impl Bed {
    pub fn new<'a>(of: Vec<u32>, section: impl Fn(u32) -> &'a Section) -> Self {
        let all: Vec<&Section> = of.iter().map(|&i| section(i)).collect();
        let area: f64 = all.iter().map(|s| s.area).sum();
        let centre = all.iter().map(|s| s.centre * s.area).sum::<DVec3>() / area;
        let (axis, (u, v)) = (all[0].axis, all[0].across());
        let rim: Vec<(f64, f64)> = all.iter().flat_map(|s| s.rim()).map(|p| (p[u] - centre[u], p[v] - centre[v])).collect();
        let broad = |(a, b): (f64, f64)| {
            let far = rim.iter().map(|p| p.0 * a + p.1 * b).fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
            far.1 - far.0 + CELL
        };
        let slant = std::f64::consts::FRAC_1_SQRT_2;
        let thick = [(1.0, 0.0), (0.0, 1.0), (slant, slant), (slant, -slant)].map(broad).into_iter().fold(f64::MAX, f64::min);
        let friction = all.iter().map(|s| s.friction * s.area).sum::<f64>() / area;
        Self { of, axis, centre, rim, thick, friction, tie: all.iter().map(|s| s.tie).sum() }
    }

    /// How fast what stands on it begins to move under the forces `f` on its
    /// bonds, m/s², or slows down if that is less than nothing. What they
    /// carry at `rest` is the mass that has to be moved.
    pub fn shoved<'a>(&self, section: impl Fn(u32) -> &'a Section, f: impl Fn(u32) -> Force, rest: impl Fn(u32) -> Force) -> f64 {
        let weight = -self.bears(&section, rest)[self.axis];
        let now = self.tied(self.bears(&section, f));
        let press = -now[self.axis];
        if press <= 0.0 {
            // shaken open, it shuts again with the next swing: where all that
            // stands on it goes, that shows where it still presses
            return if weight > 0.0 { 0.0 } else { G };
        }
        let [slides, tips] = self.shares(&now);
        let more = ((slides - 1.0) * self.friction).max(tips - 1.0) * press;
        (more / weight.max(1e-3 * press) * G).clamp(-MOST_G * G, MOST_G * G)
    }

    /// The share of what holds it in its place, by its weight and as it is
    /// rough, that the forces `f` on its bonds ask of that. Open for a moment
    /// it bears nothing; what hangs by it at `rest` too is about to go.
    pub fn asked<'a>(&self, section: impl Fn(u32) -> &'a Section, f: impl Fn(u32) -> Force, rest: impl Fn(u32) -> Force) -> f64 {
        let now = self.tied(self.bears(&section, f));
        if now[self.axis] >= 0.0 {
            return if self.bears(&section, rest)[self.axis] < 0.0 { 0.0 } else { APART };
        }
        let [slides, tips] = self.shares(&now);
        slides.max(tips).min(APART)
    }

    /// The same with its iron, that keeps it shut until it yields.
    fn tied(&self, mut f: Force) -> Force {
        f[self.axis] -= self.tie;
        f
    }

    /// All that goes across it, about its middle.
    fn bears<'a>(&self, section: &impl Fn(u32) -> &'a Section, f: impl Fn(u32) -> Force) -> Force {
        let mut all = [0.0; 6];
        for &i in &self.of {
            all.iter_mut().zip(section(i).moved(&f(i), self.centre)).for_each(|(a, b)| *a += b);
        }
        all
    }

    /// How much of its friction what presses it `now` asks to keep it from
    /// sliding, and how far to its edge that leans.
    fn shares(&self, now: &Force) -> [f64; 2] {
        let press = -now[self.axis];
        let (u, v) = ((self.axis + 1) % 3, (self.axis + 2) % 3);
        let (at_u, at_v) = (now[3 + v] / press, -now[3 + u] / press);
        let out = at_u.hypot(at_v);
        let edge = self.rim.iter().map(|p| (p.0 * at_u + p.1 * at_v) / out).fold(0.0, f64::max).max(CELL);
        [(now[u].hypot(now[v]) + now[3 + self.axis].abs() / self.thick) / (press * self.friction), out / edge]
    }

    /// How far its sides move on one another before they are apart, metres.
    pub fn parts_at(&self) -> f64 {
        PARTS * self.thick
    }
}

fn most(of: [f64; 3]) -> f64 {
    of.into_iter().fold(0.0, f64::max)
}

/// What a force does to a section.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Gives {
    /// It holds.
    Nothing,
    /// These of its columns crack, the rest holds.
    Some(Vec<usize>),
    /// It breaks through.
    All,
}

/// Once something cracks, what is this near to it cracks along.
const ALONG: f64 = 0.85;
/// What is asked of a crack that is pulled open, to what it stands.
pub(super) const APART: f64 = 20.0;
/// With less than this left of a section it is through.
const LEAST: f64 = 0.08;
/// Follow a section through its breaking under `f`, which acts at `at`:
/// where a fibre is asked too much it cracks, what is left has to carry the
/// same with less, and so on until it holds or nothing is left. Iron that is
/// laid in goes on carrying where the brick round it has cracked.
pub(super) fn gives(axis: usize, plane: i32, cols: &[Column], at: DVec3, f: &Force) -> Gives {
    let mut left: Vec<usize> = (0..cols.len()).collect();
    let mut some: Vec<Column> = cols.to_vec();
    loop {
        let Some(s) = Section::new(axis, plane, &some) else { return Gives::All };
        let here = Section { centre: at, ..s.clone() }.moved(f, s.centre);
        if s.slides(&here) > 1.0 || (left.len() as f64) < LEAST * cols.len() as f64 {
            return Gives::All;
        }
        if s.usage(&here) <= 1.0 {
            break;
        }
        let [e, ku, kv] = s.strain(&here);
        let (u, v) = s.across();
        let stays = |c: &Column| {
            let (pu, pv) = ((f64::from(c.u) + 0.5) * CELL - s.centre[u], (f64::from(c.v) + 0.5) * CELL - s.centre[v]);
            c.grade.usage(c.grade.stiffness * (e + ku * pv - kv * pu)) <= ALONG
        };
        let keep: Vec<bool> = some.iter().map(stays).collect();
        // (iron yields all through at last, and then it goes at once)
        if some.iter().zip(&keep).all(|(c, k)| *k || c.grade.ductile) {
            return Gives::All;
        }
        let mut k = keep.iter().zip(&some).map(|(k, c)| *k || c.grade.ductile).collect::<Vec<_>>().into_iter();
        left.retain(|_| k.next().expect("one each"));
        some = left.iter().map(|&i| cols[i]).collect();
    }
    if left.len() == cols.len() {
        return Gives::Nothing;
    }
    let mut kept = left.into_iter().peekable();
    Gives::Some((0..cols.len()).filter(|i| kept.next_if_eq(i).is_none()).collect())
}

/// How far a crack across `axis` runs beside its plane in the column (`u`,
/// `v`), cells, at most [`super::lumps::RAGGED`] - 1 either way: along the
/// joints of brickwork, round the lumps of stone, along the grain of wood.
/// Told by the place alone, so that cracks that meet go on in one another.
pub(super) fn ragged(axis: usize, plane: i32, (u, v): (i32, i32), style: Fracture) -> i32 {
    let far = super::lumps::RAGGED as f32 - 1.0;
    let seed = rng::hash2(0xC4AC, plane, axis as i32);
    let noise = |salt: u32, size: f32| rng::value_noise(seed ^ salt, u as f32 / size, v as f32 / size) * 2.0 - 1.0;
    let off = match style {
        Fracture::Courses if axis == 1 => {
            // along a bed joint; here and there half a brick stays below
            let brick = rng::hash2(seed, u.div_euclid(RES), v.div_euclid(RES));
            [0.0, 0.0, 0.0, 0.0, -0.8, 0.8][brick as usize % 6] * far
        }
        Fracture::Courses => {
            // the bond: every other course goes past the joint
            let up = if axis == 0 { u } else { v };
            let course = up.div_euclid(RES);
            let side = if course.rem_euclid(2) == 0 { 0.8 } else { -0.8 };
            side * far + noise(1, 3.0)
        }
        Fracture::Chunks => 0.8 * far * noise(2, 1.4 * RES as f32) + 0.4 * far * noise(3, 0.5 * RES as f32),
        Fracture::Splinter => {
            let w = (RES / 4).max(1);
            let fibre = rng::hash2(seed, u.div_euclid(w), v.div_euclid(w));
            0.6 * far * noise(4, 0.8 * RES as f32) + (rng::unit(fibre) * 2.0 - 1.0) * 0.8 * far
        }
        _ => 0.0,
    };
    off.clamp(-far, far).round() as i32
}

/// The columns of a section that are seen from outside: with air beside them.
pub(super) fn rim(axis: usize, plane: i32, cols: &[Column], air: impl Fn(IVec3) -> bool) -> Vec<(i32, i32)> {
    let open = |c: &&Column| {
        [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|d| {
            let mut p = IVec3::ZERO;
            (p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]) = (plane, c.u + d.0, c.v + d.1);
            let mut below = p;
            below[axis] -= 1;
            air(p) && air(below)
        })
    };
    cols.iter().filter(open).map(|c| (c.u, c.v)).collect()
}

/// The cells to take out so that the columns `cols` of a section are parted,
/// one cell wide, along their [`ragged`] line, or straight if it is to be
/// `flat`. `own` tells which cells are of the two lumps.
pub(super) fn crack(axis: usize, plane: i32, cols: &[(i32, i32)], flat: bool, own: impl Fn(IVec3) -> Option<MaterialId>) -> Vec<IVec3> {
    let cell = |a: i32, (u, v): (i32, i32)| {
        let mut p = IVec3::ZERO;
        (p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]) = (a, u, v);
        p
    };
    let style = |c: (i32, i32)| own(cell(plane - 1, c)).map_or(Fracture::Dent, crate::material::fracture);
    // (where neither lump is any more it does not part them: there it runs as
    // near to that as they go, and at the least takes the cell on one side)
    let runs = |c: (i32, i32)| {
        let ours = |l: i32| own(cell(plane - 1 + l, c)).is_some();
        let far = if flat { 0 } else { ragged(axis, plane, c, style(c)) };
        let nearer = std::iter::successors(Some(far), |l| (*l != 0).then(|| l - l.signum()));
        nearer.chain([1]).find(|&l| ours(l)).unwrap_or(0)
    };
    let line: crate::fasthash::FastMap<(i32, i32), i32> = cols.iter().map(|&c| (c, runs(c))).collect();
    let mut out = vec![];
    for &c in cols {
        let at = line[&c];
        // down to the lowest line beside it: what is over that one here
        // would still hold on to what is over it there
        let beside = [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().filter_map(|d| line.get(&(c.0 + d.0, c.1 + d.1)));
        let low = beside.map(|&l| l + 1).fold(at, i32::min);
        out.extend((low..=at).map(|a| cell(plane - 1 + a, c)).filter(|&p| own(p).is_some()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall(size: (i32, i32), s: Strength) -> Vec<Column> {
        (0..size.0 * size.1).map(|i| Column { u: i % size.0, v: i / size.0, grade: Grade::of(&s) }).collect()
    }

    /// The numbers of a beam of 10 x 20 cm.
    #[test]
    fn a_section_bends_as_the_book_says() {
        let cols = wall((8, 16), Strength::TIMBER);
        let s = Section::new(2, 40, &cols).unwrap();
        assert!((s.area - 128.0 * CELL * CELL).abs() < 1e-12);
        assert!((s.ei[1] / 10e9 - 0.1 * 0.2_f64.powi(3) / 12.0).abs() < 1e-9, "{:?}", s.ei);
        assert!((s.ei[0] / 10e9 - 0.2 * 0.1_f64.powi(3) / 12.0).abs() < 1e-9);
        // M / W, at the middle of the outer cells (a sixteenth further in)
        let m = 4000.0;
        let stress = m / (0.1 * 0.2_f64.powi(2) / 6.0) * 15.0 / 16.0;
        assert!((s.usage(&[0.0, 0.0, 0.0, m, 0.0, 0.0]) - stress / 14e6).abs() < 1e-6);
        // pressed at the same time its pulled side has less to bear
        assert!(s.usage(&[0.0, 0.0, -20e3, m, 0.0, 0.0]) < 1.05 * stress / 14e6);
        assert!((s.usage(&[0.0, 0.0, 28e3, 0.0, 0.0, 0.0]) - 0.1).abs() < 1e-6);
    }

    /// A wall that is pressed hard enough stands on one edge.
    #[test]
    fn a_pressed_joint_opens_before_it_tips() {
        // 80 cm long and 20 cm thick, under 60 kN, bent out of its plane
        let brick = wall((64, 16), Strength::BRICKWORK);
        let s = Section::new(1, 0, &brick).unwrap();
        let bent = |press: f64, m: f64| s.usage(&[0.0, -press, 0.0, 0.0, 0.0, m]);
        // either way: 6 cm off its middle one side is pulled, and it stands
        let elastic = (3600.0 / (0.8 * 0.2_f64.powi(2) / 6.0) - 60e3 / 0.16) / 0.15e6;
        for m in [3600.0, -3600.0] {
            assert!(elastic > 1.9 && (0.55..0.8).contains(&bent(60e3, m)), "{elastic} {}", bent(60e3, m));
            assert_eq!(gives(1, 0, &brick, s.centre, &[0.0, -60e3, 0.0, 0.0, 0.0, m]), Gives::Nothing);
        }
        // 10 cm off, over the edge
        assert!(bent(60e3, 6000.0) > 1.0);
        let f = |m: f64| [0.0, -60e3, 0.0, 0.0, 0.0, m];
        assert_eq!(gives(1, 0, &brick, s.centre, &f(6200.0)), Gives::All);
        // a crack in it stands on itself until then, or until it slides
        assert!(s.stays_shut(&f(5000.0)));
        let rubs = |f: &Force| most(s.rub_shares(f));
        assert!(rubs(&f(5000.0)) < 1.0 && rubs(&f(6200.0)) > 1.0);
        let pushed = |along: f64| rubs(&[along, -60e3, 0.0, 0.0, 0.0, 0.0]);
        assert!((pushed(30e3) - 1.0).abs() < 1e-3 && (pushed(15e3) - 0.5).abs() < 1e-3, "{}", pushed(30e3));
        assert!(rubs(&[0.0, 10.0, 0.0, 0.0, 0.0, 0.0]) > 1.0);
    }

    /// The units of a wall are laid across the joints that run up it: those
    /// stand more than the level ones, in brick as much more as is measured.
    #[test]
    fn a_wall_is_stronger_along_its_courses() {
        let across = |axis: usize, s: Strength| {
            let cols: Vec<_> = wall((16, 16), s).into_iter().map(|c| Column { grade: c.grade.across(axis), ..c }).collect();
            let s = Section::new(axis, 0, &cols).unwrap();
            // bent about its u
            let mut f = [0.0; 6];
            f[3 + (axis + 1) % 3] = 200.0;
            s.usage(&f)
        };
        let brick = Strength::BRICKWORK;
        for axis in [0, 2] {
            let ratio = across(1, brick) / across(axis, brick);
            assert!((ratio - f64::from(brick.bonded)).abs() < 0.01, "{ratio}");
            assert!((across(1, Strength::TIMBER) / across(axis, Strength::TIMBER) - 1.0).abs() < 1e-9);
        }
    }

    /// A crack moves with all of the wall that stands on it: what pushes one
    /// face of it harder than its friction holds is held by those beside it.
    #[test]
    fn a_crack_does_not_slide_face_by_face() {
        // two faces of 80 cm in the bed joint of a wall 20 cm thick
        let face = |k: i32| {
            let cols: Vec<_> = wall((64, 16), Strength::BRICKWORK).into_iter().map(|c| Column { u: c.u + 64 * k, ..c }).collect();
            Section::new(1, 0, &cols).unwrap()
        };
        let faces = [face(0), face(1)];
        let bed = Bed::new(vec![0, 1], |i| &faces[i as usize]);
        assert!((bed.parts_at() - PARTS * 0.2).abs() < 0.02, "{}", bed.parts_at());
        // under 60 kN each, which hold as much as they rub: u is z here
        let rest = [0.0, -60e3, 0.0, 0.0, 0.0, 0.0];
        let shoved = |along: [f64; 2], press: f64| {
            let f = |i: u32| [0.0, -press, along[i as usize], 0.0, 0.0, 0.0];
            bed.shoved(|i| &faces[i as usize], f, |_| rest)
        };
        let holds = 60e3 * f64::from(Strength::BRICKWORK.friction);
        assert!(shoved([1.3 * holds, 0.0], 60e3) < 0.0, "one of them went alone");
        let both = shoved([1.3 * holds; 2], 60e3);
        assert!((both - 0.3 * holds / 60e3 * G).abs() < 0.01, "{both}");
        // lifted off for a moment it comes down where it was
        assert_eq!(shoved([holds; 2], -1e3), 0.0);
        // and what is said of it is the share that all of it is asked for
        let asked = |along: [f64; 2], press: f64| {
            let f = |i: u32| [0.0, -press, along[i as usize], 0.0, 0.0, 0.0];
            bed.asked(|i| &faces[i as usize], f, |_| rest)
        };
        assert!((asked([1.3 * holds, 0.0], 60e3) - 0.65).abs() < 0.01 && (asked([1.3 * holds; 2], 60e3) - 1.3).abs() < 0.01);
        assert_eq!(asked([0.0; 2], -1e3), 0.0);
        let hangs = |_| [0.0, 1e3, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(bed.asked(|i| &faces[i as usize], hangs, hangs), APART);
    }

    #[test]
    fn brick_cracks_and_iron_in_it_holds() {
        // a wall 20 cm thick and 80 cm long, pressed by what is on it and
        // bent out of its plane: about u, which is z for a bed joint
        let brick = wall((64, 16), Strength::BRICKWORK);
        let at = Section::new(1, 0, &brick).unwrap().centre;
        let bent = |cols: &[Column], m: f64| gives(1, 0, cols, at, &[0.0, -4e3, 0.0, 0.0, 0.0, m]);
        assert_eq!(bent(&brick, 600.0), Gives::Nothing);
        assert_eq!(bent(&brick, 6e3), Gives::All);
        // two bars near each face
        let mut iron = brick.clone();
        for c in iron.iter_mut().filter(|c| [1, 2, 13, 14].contains(&c.v) && [4, 5, 58, 59].contains(&c.u)) {
            c.grade = Grade::of(&Strength::IRON);
        }
        let Gives::Some(cracked) = bent(&iron, 6e3) else { panic!("{:?}", bent(&iron, 6e3)) };
        assert!(!cracked.is_empty() && cracked.iter().all(|&i| !iron[i].grade.ductile));
        assert_eq!(bent(&iron, 200e3), Gives::All);
    }

    #[test]
    fn a_crack_goes_all_the_way_through_what_it_parts() {
        for (axis, m) in
            [(0, crate::material::ids::BRICK), (1, crate::material::ids::BRICK), (2, crate::material::ids::PLANKS), (0, crate::material::ids::STONE)]
        {
            let hi = IVec3::splat(24);
            let own = |c: IVec3| (c.cmpge(IVec3::ZERO).all() && c.cmplt(hi).all()).then_some(m);
            let cols: Vec<(i32, i32)> = (0..24 * 24).map(|i| (i % 24, i / 24)).collect();
            let gone = crack(axis, 12, &cols, false, own);
            let mut open = vec![IVec3::ZERO];
            let mut seen: std::collections::HashSet<IVec3> = open.iter().copied().collect();
            while let Some(p) = open.pop() {
                for d in IVec3::AXES.into_iter().flat_map(|d| [d, -d]) {
                    if own(p + d).is_some() && !gone.contains(&(p + d)) && seen.insert(p + d) {
                        open.push(p + d);
                    }
                }
            }
            assert!(!seen.contains(&(hi - 1)), "{m} across {axis}: still in one piece");
            assert!(gone.len() < 24 * 24 * 6, "{} cells", gone.len());
        }
    }
}
