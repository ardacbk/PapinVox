//! Cloth: curtains on a rod, flags, awnings, washing on a line.
//!
//! A [`Cloth`] is made of cells like all else, as small as those of the land.
//! They go with a net of threads every 10 cm, each with the knot it is next to,
//! 64 to a knot. Each knot has a mass and is pulled at by its neighbours, the
//! air goes at every mesh of it the harder the more it stands across the wind,
//! and what walks or falls into it pushes it aside.
//!
//! Any of the cells can be cut out ([`Cut`]) or blown away. Two knots pull at
//! each other for as long as there are cells from the one to the other, so a
//! slash opens, and what is cut off all round is a cloth of its own that comes
//! down. What is too small for that is a [`Scrap`].
//!
//! It hangs on [`Pin`]s. Each is tied to material of the land or of a body, as
//! the end of a joint is ([`crate::joint`]): it goes with the pole that falls
//! over, and lets go when what it is tied to is gone. A cloth that nothing
//! holds any more comes down and lies over what is there.
//!
//! Cloth is simulation state: it is hung and taken down by commands, moves
//! with the fixed tick, and is part of a save.

use crate::body::VoxelBody;
use crate::joint::{tied, End, Tied};
use crate::material::{blocks_player, blocks_ray};
use crate::nature::Nature;
use crate::rng::value_noise3;
use crate::sim::{DT, TICK_HZ};
use crate::world::{Near, World};
use crate::{RES, VOXEL_M};
use glam::{IVec3, Vec3};

/// Cells of the cloth from knot to knot. Those of a knot are the bits of a
/// word, row after row; it is in the middle of them.
pub const CELLS: usize = 8;
/// The first and the last of each row, and the first and the last row.
const LEFT: u64 = 0x0101_0101_0101_0101;
const RIGHT: u64 = LEFT << 7;
const TOP: u64 = 0xFF;
const BOTTOM: u64 = TOP << 56;
/// What comes off with fewer cells than this is a scrap.
const SCRAP: u32 = 24;
/// A way from thread to thread is so much longer than the straight one at
/// most, the other way round.
const STRAIGHT: f32 = 0.924;
/// A cut goes as far as this to its radius, one thread and another.
const FRAYS: (f32, f32) = (0.82, 1.12);
/// What the air does to a rag that has no mesh left, to a mesh.
const RAG: f32 = 0.6;
/// From knot to knot, cells, and at most so many of them.
const MESH: f32 = RES as f32;
const MOST_ACROSS: usize = 128;
const MOST_KNOTS: usize = 4096;
/// So many cloths hang at once at most.
const MOST: usize = 512;
/// The tick goes in so many steps, each of which goes over the net once: that
/// is stiffer than one step that goes over it as many times.
const STEPS: usize = 4;
const H: f32 = DT as f32 / STEPS as f32;
/// Cells/s².
const GRAVITY: f32 = crate::physics::GRAVITY_MS2 / VOXEL_M;
/// What the air does to a square metre that stands across it, N at 1 m/s, and
/// along it, to that.
const DRAG: f32 = 0.5 * 1.2 * 1.25;
const ALONG: f32 = 0.06;
/// How much of itself a mesh gives back of being pulled askew, of being folded
/// (in two steps) and of being pushed together, in a step.
const SHEAR: f32 = 0.23;
const BEND: f32 = 0.07;
const SQUEEZE: f32 = 0.45;
/// It stretches so far and no further.
const STRETCH: f32 = 1.006;
/// The threads rub on each other: so much of the speed is gone in a second.
const RUBS: f32 = 0.5;
/// What it keeps of a step along what it lies on.
const SLIDES: f32 = 0.45;
/// Cells/s: nothing goes faster, and what is in the way of a cloth pushes it
/// out no faster than this, so that it slips by where it is held too tight.
const FASTEST: f32 = 25.0 / VOXEL_M;
const PUSHED: f32 = 7.0 / VOXEL_M;
/// How far a pin may be from what it is tied to, cells.
const REACH: i32 = RES * 3 / 4;
/// It looks so far up the wind for what shelters it, cells, every so many
/// ticks.
const LEE: f32 = 4.0 / VOXEL_M;
const LEE_EVERY: u64 = 12;
/// What lies still for so long is left alone, and how still that is, cells/s.
const RESTS: u32 = 2 * TICK_HZ;
const STILL: f32 = 0.05 / VOXEL_M;

/// Where a cloth is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Hung {
    /// Along its upper edge on rings, and in folds between them: a curtain.
    Rings = 0,
    /// Along the edge where it begins: a flag on its pole.
    Pole = 1,
    /// Along its upper edge here and there: washing on a line.
    Pegs = 2,
    /// Along its upper and its lower edge: an awning.
    Edges = 3,
    /// At its four corners: a sail against the sun.
    Corners = 4,
}

impl Hung {
    pub const ALL: [Self; 5] = [Self::Rings, Self::Pole, Self::Pegs, Self::Edges, Self::Corners];

    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.get(v as usize).copied()
    }

    fn holds(self, i: usize, j: usize, (w, h): (usize, usize)) -> bool {
        match self {
            Self::Rings => j == 0 && (i.is_multiple_of(2) || i + 1 == w),
            Self::Pole => i == 0,
            Self::Pegs => j == 0 && (i.is_multiple_of(4) && i + 2 < w || i + 1 == w),
            Self::Edges => j == 0 || j + 1 == h,
            Self::Corners => (i == 0 || i + 1 == w) && (j == 0 || j + 1 == h),
        }
    }
}

/// What a cloth is woven like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Weave {
    Plain = 0,
    /// Broad stripes from the upper edge down.
    Striped = 1,
    /// Squares of both colours and of half and half.
    Checked = 2,
    /// A border of the second colour, and a thin line of it further in.
    Bordered = 3,
}

impl Weave {
    pub const ALL: [Self; 4] = [Self::Plain, Self::Striped, Self::Checked, Self::Bordered];

    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.get(v as usize).copied()
    }
}

/// A cloth as it is hung up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hanging {
    pub hung: Hung,
    /// Where it begins, global cells.
    pub corner: Vec3,
    /// From there along the edge it is held by (for a flag: away from the
    /// pole), and down from that edge, cells.
    pub along: Vec3,
    pub down: Vec3,
    /// How much wider it is than the room it has: the folds of a curtain.
    pub full: f32,
    /// Kilograms a square metre.
    pub weight: f32,
    pub weave: Weave,
    /// 0xRRGGBB.
    pub colours: [u32; 2],
}

impl Hanging {
    fn knots(&self) -> Option<(usize, usize)> {
        let of = |cells: f32| (cells / MESH).round().max(1.0) as usize + 1;
        let fits = self.corner.is_finite() && self.along.is_finite() && self.down.is_finite() && self.corner.abs().max_element() < 1e7;
        let fits = fits && (1.0..=4.0).contains(&self.full) && (0.02..=5.0).contains(&self.weight);
        let (wide, high) = (self.along.length() * self.full, self.down.length());
        let fits = fits && wide.min(high) >= MESH && wide.max(high) <= MESH * MOST_ACROSS as f32;
        // (as long as the two are not the same way)
        let fits = fits && self.along.cross(self.down).length() > 0.3 * self.along.length() * high;
        let size = (of(wide.min(1e6)), of(high.min(1e6)));
        (fits && size.0 <= MOST_ACROSS && size.1 <= MOST_ACROSS && size.0 * size.1 <= MOST_KNOTS).then_some(size)
    }
}

/// A knot that is held: which, by what, and the material that it is tied to
/// (in the same frame as the end).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pin {
    pub knot: u16,
    pub end: End,
    pub grip: Vec3,
}

/// Somebody who goes by: where the feet are and how fast that goes, global
/// cells and cells a second, and how wide, to each side, and high.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brush {
    pub at: Vec3,
    pub vel: Vec3,
    pub radius: f32,
    pub height: f32,
}

impl Brush {
    pub(crate) fn valid(&self) -> bool {
        let size = |v: f32| (0.0..=10.0 / VOXEL_M).contains(&v);
        self.at.is_finite() && self.vel.is_finite() && self.vel.length() <= 200.0 / VOXEL_M && size(self.radius) && size(self.height)
    }
}

/// What is cut out of the cloth that is there: all within `radius` of a line
/// through `at`, `along` to both of its sides, seen the way `into` goes, and as
/// far as that before and behind it (global cells). With no `into` it is round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    pub at: Vec3,
    pub along: Vec3,
    pub into: Vec3,
    pub radius: f32,
}

impl Cut {
    /// All within `radius` cells of `at`.
    pub fn ball(at: Vec3, radius: f32) -> Self {
        Self { at, along: Vec3::ZERO, into: Vec3::ZERO, radius }
    }

    pub(crate) fn valid(&self) -> bool {
        let size = |v: f32| (0.0..=20.0 / VOXEL_M).contains(&v);
        self.at.is_finite() && size(self.along.length()) && size(self.into.length()) && size(self.radius)
    }

    /// How far off its line a place is.
    fn far(&self, p: Vec3) -> f32 {
        let (mut off, deep) = (p - self.at, self.into.length());
        if deep > 0.0 {
            let way = self.into / deep;
            let d = off.dot(way);
            if d.abs() > deep {
                return f32::INFINITY;
            }
            off -= way * d;
        }
        let long2 = self.along.length_squared();
        let on = if long2 > 0.0 { (off.dot(self.along) / long2).clamp(-1.0, 1.0) } else { 0.0 };
        (off - self.along * on).length()
    }

    /// Could it take anything that is as `near` as that to `p`?
    fn close(&self, p: Vec3, near: f32) -> bool {
        let wider = Self { into: self.into + self.into.normalize_or_zero() * near, ..*self };
        wider.far(p) < self.radius * FRAYS.1 + near
    }

    /// And how far from `at` it reaches.
    fn reach(&self) -> f32 {
        self.along.length() + self.into.length() + self.radius * FRAYS.1
    }
}

/// Cells that came off a cloth and are none: where, how fast they go (cells/s),
/// what colour they are (0xRRGGBB) and how many.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scrap {
    /// Counts up from 1 over the run.
    pub serial: u64,
    pub at: Vec3,
    pub vel: Vec3,
    pub colour: u32,
    pub cells: u32,
}

/// What still holds of the threads: 1 for each that does, by the knot that it
/// begins at, and 0 for each that is cut. Follows from the cells.
#[derive(Clone, Debug, Default)]
struct Threads {
    /// All of them do.
    whole: bool,
    /// To the next knot of the row, and to the one after that (by columns: that
    /// is how they are pulled at), and the same down from there.
    across: [Vec<f32>; 2],
    down: [Vec<f32>; 2],
    /// The mesh that begins there has all of its sides.
    mesh: Vec<f32>,
    /// So many of those are round a knot.
    round: Vec<f32>,
    /// The cloth does not go on as it does elsewhere within two knots of it.
    torn: Vec<bool>,
}

/// A cloth, hanging or not.
#[derive(Clone, Debug)]
pub struct Cloth {
    pub id: u64,
    pub weave: Weave,
    pub colours: [u32; 2],
    pub weight: f32,
    /// Knots along the edge it was hung by, and down from there.
    size: (usize, usize),
    /// The same of the whole that it is a piece of, and where in that it began.
    woven: (usize, usize),
    from: (usize, usize),
    /// The cells there are round each knot.
    cells: Vec<u64>,
    threads: Threads,
    /// From one to the next, cells, either way.
    mesh: (f32, f32),
    /// The knots, row after row, global cells; where they were a tick ago; and
    /// how fast they go, cells/s.
    at: Vec<Vec3>,
    before: Vec<Vec3>,
    vel: Vec<Vec3>,
    pins: Vec<Pin>,
    /// The next pin of each knot, and how far that is along the cloth. Follows
    /// from the pins.
    tethers: Vec<(u16, f32)>,
    /// How much of the wind gets to it.
    lee: f32,
    /// Ticks that it has been still for.
    still: u32,
    /// The box round it.
    span: (Vec3, Vec3),
}

/// (Where it was a tick ago is for who draws it.)
impl PartialEq for Cloth {
    fn eq(&self, o: &Self) -> bool {
        let of = |c: &Self| (c.id, c.weave, c.colours, c.size, c.woven, c.from, c.still);
        of(self) == of(o)
            && (self.weight, self.mesh, self.lee) == (o.weight, o.mesh, o.lee)
            && self.at == o.at
            && self.vel == o.vel
            && self.pins == o.pins
            && self.cells == o.cells
    }
}

/// Points with each of their coordinates by itself: what is done to all of them
/// alike is done to several at a time that way.
struct Apart([Vec<f32>; 3]);

impl Apart {
    fn of(points: &[Vec3]) -> Self {
        Self(std::array::from_fn(|a| points.iter().map(|p| p[a]).collect()))
    }

    fn put(&self, points: &mut [Vec3]) {
        let [x, y, z] = &self.0;
        points.iter_mut().zip(x).zip(y).zip(z).for_each(|(((p, x), y), z)| *p = Vec3::new(*x, *y, *z));
    }

    /// Its columns for rows, which are so long.
    fn turned(&self, w: usize) -> Self {
        Self(self.0.each_ref().map(|v| turned(v, w)))
    }

    /// Pull every row of `w` towards what it is linked to: so many rows
    /// further on, and as many places to the side. A link is so `long`, and is
    /// drawn together by that much of what it is too long, or too short, as far
    /// as it `holds`.
    fn link(&mut self, (free, holds): (&[f32], &[f32]), w: usize, (over, aside): (usize, i32), long: f32, gives: (f32, f32), back: bool) {
        let rows = (free.len() / w).saturating_sub(over);
        let (from, to, n) = match aside {
            0 => (0, 0, w),
            1 => (0, 1, w - 1),
            _ => (1, 0, w - 1),
        };
        for k in 0..rows {
            let j = if back { rows - 1 - k } else { k };
            let (a, b) = (j * w + from, (j + over) * w + to);
            let cut = (j + over) * w;
            let [x, y, z] = self.0.each_mut().map(|v| {
                let (head, tail) = v.split_at_mut(cut);
                (&mut head[a..a + n], &mut tail[to..to + n])
            });
            // (those that go aside hold with the mesh they are in)
            let of = j * w;
            links(x.0, y.0, z.0, x.1, y.1, z.1, &free[a..a + n], &free[b..b + n], &holds[of..of + n], long, gives);
        }
    }
}

fn turned(v: &[f32], w: usize) -> Vec<f32> {
    let h = v.len() / w;
    let mut out = vec![0.0; v.len()];
    for (j, row) in v.chunks_exact(w).enumerate() {
        row.iter().enumerate().for_each(|(i, v)| out[i * h + j] = *v);
    }
    out
}

/// Draw knots together two by two, `a` with `b`.
// (one by one the compiler knows that the slices lie apart, and takes several
// links at a time)
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn links(
    ax: &mut [f32],
    ay: &mut [f32],
    az: &mut [f32],
    bx: &mut [f32],
    by: &mut [f32],
    bz: &mut [f32],
    of_a: &[f32],
    of_b: &[f32],
    holds: &[f32],
    long: f32,
    (pulls, pushes): (f32, f32),
) {
    let n = ax.len();
    let (ay, az, bx, by, bz) = (&mut ay[..n], &mut az[..n], &mut bx[..n], &mut by[..n], &mut bz[..n]);
    let (of_a, of_b, holds) = (&of_a[..n], &of_b[..n], &holds[..n]);
    for i in 0..n {
        let (x, y, z) = (bx[i] - ax[i], by[i] - ay[i], bz[i] - az[i]);
        let far = (x * x + y * y + z * z).sqrt();
        let gives = if far > long { pulls } else { pushes };
        // (two that are held do not move, and two in one place have no way to go)
        let s = holds[i] * gives * (far - long) / (far * (of_a[i] + of_b[i])).max(0.01);
        let (a, b) = (s * of_a[i], s * of_b[i]);
        ax[i] += x * a;
        ay[i] += y * a;
        az[i] += z * a;
        bx[i] -= x * b;
        by[i] -= y * b;
        bz[i] -= z * b;
    }
}

/// Something of the corners of each mesh between two rows, one after the other
/// in `rows`: its own knot, the next one, and those below them.
#[inline(always)]
fn corners(rows: &[f32], one: &mut [f32], two: &mut [f32], f: impl Fn(f32, f32, f32, f32) -> f32, g: impl Fn(f32, f32, f32, f32) -> f32) {
    let (up, down) = rows.split_at(rows.len() / 2);
    let n = up.len() - 1;
    let (a, b, c, d) = (&up[..n], &up[1..=n], &down[..n], &down[1..=n]);
    let (one, two) = (&mut one[..n], &mut two[..n]);
    for i in 0..n {
        one[i] = f(a[i], b[i], c[i], d[i]);
        two[i] = g(a[i], b[i], c[i], d[i]);
    }
}

/// What air that goes past meshes with these diagonals does to them: across
/// them it pushes, along them it rubs.
#[inline(never)]
fn drags(p: [&[f32]; 3], q: [&[f32]; 3], past: [&[f32]; 3], push: f32, x: &mut [f32], y: &mut [f32], z: &mut [f32]) {
    let n = x.len();
    let (y, z) = (&mut y[..n], &mut z[..n]);
    let [[px, py, pz], [qx, qy, qz], [vx, vy, vz]] = [p, q, past].map(|v| v.map(|v| &v[..n]));
    // (no more than takes it along with the air)
    let share = |k: f32| k / (1.0 + k);
    for i in 0..n {
        let normal = (py[i] * qz[i] - pz[i] * qy[i], pz[i] * qx[i] - px[i] * qz[i], px[i] * qy[i] - py[i] * qx[i]);
        let long2 = (normal.0 * normal.0 + normal.1 * normal.1 + normal.2 * normal.2).max(1e-6);
        let on = normal.0 * vx[i] + normal.1 * vy[i] + normal.2 * vz[i];
        let speed = (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]).sqrt();
        let (across, along) = (share(push * (on * on / long2).sqrt()), share(push * ALONG * speed));
        let out = on / long2 * (across - along);
        x[i] = normal.0 * out + vx[i] * along;
        y[i] = normal.1 * out + vy[i] * along;
        z[i] = normal.2 * out + vz[i] * along;
    }
}

/// The cell that a place is in. (Rounding down as such is a call into the
/// library for every coordinate.)
fn cell(p: Vec3) -> IVec3 {
    let c = p.as_ivec3();
    let low = p.cmplt(c.as_vec3());
    c - IVec3::new(low.x.into(), low.y.into(), low.z.into())
}

/// What there is round the cloths in a tick.
pub(crate) struct Scene<'a> {
    pub world: &'a World,
    pub bodies: &'a [VoxelBody],
    pub nature: &'a Nature,
    pub tick: u64,
    /// Did the land change?
    pub changed: bool,
}

/// Does a knot stop at this?
fn stops(near: &mut Near, p: Vec3) -> bool {
    blocks_player(near.material(cell(p)))
}

impl Cloth {
    /// Hang one up, tied to what is there.
    fn hang(id: u64, h: &Hanging, world: &World, bodies: &[VoxelBody]) -> Option<Self> {
        let size @ (wide, high) = h.knots()?;
        let mesh = (h.along.length() * h.full / (wide - 1) as f32, h.down.length() / (high - 1) as f32);
        let out = h.along.cross(h.down).normalize();
        // on rings it goes to and fro between them: that takes up its width
        let step = h.along / (wide - 1) as f32;
        let fold = (mesh.0 * mesh.0 - step.length_squared()).max(0.0).sqrt();
        let fold = if h.hung == Hung::Rings { fold } else { 0.0 };
        let knot = |i: usize, j: usize| {
            let side = if i.is_multiple_of(2) { 0.0 } else { 1.0 - (i % 4) as f32 + 1.0 };
            h.corner + step * i as f32 + h.down * (j as f32 / (high - 1) as f32) + out * (side * fold)
        };
        let at: Vec<Vec3> = (0..high).flat_map(|j| (0..wide).map(move |i| knot(i, j))).collect();
        let held = (0..high).flat_map(|j| (0..wide).map(move |i| (i, j))).filter(|&(i, j)| h.hung.holds(i, j, size));
        let pins: Vec<Pin> = held.filter_map(|(i, j)| Pin::to((i + wide * j) as u16, at[i + wide * j], world, bodies)).collect();
        if pins.is_empty() {
            return None;
        }
        let mut cloth = Self {
            id,
            weave: h.weave,
            colours: h.colours,
            weight: h.weight,
            size,
            woven: size,
            from: (0, 0),
            cells: woven(size),
            threads: Threads::default(),
            mesh,
            before: at.clone(),
            vel: vec![Vec3::ZERO; at.len()],
            at,
            pins,
            tethers: vec![],
            lee: 1.0,
            still: 0,
            span: (Vec3::ZERO, Vec3::ZERO),
        };
        cloth.lee = cloth.sheltered(world, Vec3::X);
        cloth.thread();
        cloth.tether();
        cloth.measure();
        Some(cloth)
    }

    /// Knots along the edge it was hung by, and down from there.
    pub fn size(&self) -> (usize, usize) {
        self.size
    }

    /// From one knot to the next along each of those, cells.
    pub fn mesh(&self) -> (f32, f32) {
        self.mesh
    }

    /// The knots, row after row, global cells.
    pub fn knots(&self) -> &[Vec3] {
        &self.at
    }

    /// Where they were a tick ago.
    pub fn before(&self) -> &[Vec3] {
        &self.before
    }

    pub fn pins(&self) -> &[Pin] {
        &self.pins
    }

    /// The box round it, global cells.
    pub fn span(&self) -> (Vec3, Vec3) {
        self.span
    }

    /// The cells there are round knot `k`, from `-4, -4` from it on.
    pub fn cells(&self, k: usize) -> u64 {
        self.cells[k]
    }

    /// Of how many knots either way the cloth is, or was, that this is or was a
    /// part of, and which of those the first of these is.
    pub fn woven(&self) -> ((usize, usize), (usize, usize)) {
        (self.woven, self.from)
    }

    /// Is it cut within two knots of `k`, so that it does not go on from there
    /// as the knots do ([`Self::round`])?
    pub fn torn(&self, k: usize) -> bool {
        self.threads.torn[k]
    }

    /// The knots round `k`, two to every side, row after row, as the cloth goes
    /// on from there: those that threads lead to are where `at` has them, and
    /// the others where they would be if it were whole.
    pub fn round(&self, k: usize, at: impl Fn(usize) -> Vec3) -> [Vec3; 25] {
        const MIDDLE: usize = 12;
        let (w, h) = self.size;
        let (i, j) = (k % w, k / w);
        let mut out = [Vec3::ZERO; 25];
        let mut has = [false; 25];
        (out[MIDDLE], has[MIDDLE]) = (at(k), true);
        // along the threads, and always further away from it (what it comes to
        // round the end of a cut is on the other side of that)
        let mut next = [MIDDLE; 25];
        let (mut read, mut seen) = (0, 1);
        while read < seen {
            let c = next[read];
            read += 1;
            let (x, y) = (i + c % 5, j + c / 5);
            let knot = x - 2 + w * (y - 2);
            let (right, down) = (x - 2 + 1 < w && self.links(knot, false), y - 2 + 1 < h && self.links(knot, true));
            let (left, up) = (x > 2 && self.links(knot - 1, false), y > 2 && self.links(knot - w, true));
            let (x, y) = (c % 5, c / 5);
            let ways = [(right && (2..4).contains(&x), c + 1, knot + 1), (left && (1..=2).contains(&x), c.wrapping_sub(1), knot.wrapping_sub(1))];
            let ways =
                ways.into_iter().chain([(down && (2..4).contains(&y), c + 5, knot + w), (up && (1..=2).contains(&y), c.wrapping_sub(5), knot.wrapping_sub(w))]);
            for (_, c, knot) in ways.filter(|w| w.0) {
                if !has[c] {
                    (out[c], has[c], next[seen]) = (at(knot), true, c);
                    seen += 1;
                }
            }
        }
        // the four next to it
        let o = out[MIDDLE];
        for (step, other, long) in [(1, 5, self.mesh.0), (5, 1, self.mesh.1)] {
            let way = match (has[MIDDLE + step], has[MIDDLE - step]) {
                (true, true) => continue,
                (true, false) => out[MIDDLE + step] - o,
                (false, true) => o - out[MIDDLE - step],
                // as beside it, or else straight across what it hangs on
                _ => {
                    let side = |c: usize| {
                        let (on, back) = (has[c + step], has[c - step]);
                        has[c].then(|| if on { Some(out[c + step] - out[c]) } else { back.then(|| out[c] - out[c - step]) }).flatten()
                    };
                    side(MIDDLE - other).or_else(|| side(MIDDLE + other)).unwrap_or_else(|| {
                        let hangs = match (has[MIDDLE + other], has[MIDDLE - other]) {
                            (true, _) => out[MIDDLE + other] - o,
                            (_, true) => o - out[MIDDLE - other],
                            _ => Vec3::X,
                        };
                        let across = hangs.cross(Vec3::Z);
                        let across = if across.length() > 0.3 * hangs.length() { across } else { hangs.cross(Vec3::X) };
                        across.normalize_or(Vec3::Z) * long
                    })
                }
            };
            for (c, p) in [(MIDDLE + step, o + way), (MIDDLE - step, o - way)] {
                if !has[c] {
                    (out[c], has[c]) = (p, true);
                }
            }
        }
        // and the rest as those nearer to it have it
        const REST: [(i32, i32); 20] = [
            (1, 1),
            (-1, 1),
            (1, -1),
            (-1, -1),
            (2, 0),
            (-2, 0),
            (0, 2),
            (0, -2),
            (2, 1),
            (2, -1),
            (-2, 1),
            (-2, -1),
            (1, 2),
            (-1, 2),
            (1, -2),
            (-1, -2),
            (2, 2),
            (-2, 2),
            (2, -2),
            (-2, -2),
        ];
        let place = |x: i32, y: i32| (x + 2 + 5 * (y + 2)) as usize;
        for (x, y) in REST.into_iter().filter(|&(x, y)| !has[place(x, y)]) {
            let (a, b) = (x - x.signum(), y - y.signum());
            out[place(x, y)] = match (x, y) {
                (_, 0) => out[place(a, 0)] * 2.0 - o,
                (0, _) => out[place(0, b)] * 2.0 - o,
                _ => out[place(a, y)] + out[place(x, b)] - out[place(a, b)],
            };
        }
        out
    }

    /// Does the thread from `k` to the next one in its row hold, or the one
    /// `down` from it? (There is a knot there.)
    fn links(&self, k: usize, down: bool) -> bool {
        if down {
            (self.cells[k] >> 56) & self.cells[k + self.size.0] & TOP != 0
        } else {
            (self.cells[k] >> 7) & self.cells[k + 1] & LEFT != 0
        }
    }

    /// The cells round a knot, and where each of them is: between the knots
    /// that are `round` it.
    fn places(cells: u64, round: &[Vec3; 25]) -> impl Iterator<Item = (usize, Vec3)> + '_ {
        let on = |c: usize| {
            let f = (c as f32 + 0.5) / CELLS as f32 + 1.5;
            (f as usize, f.fract())
        };
        (0..64).filter(move |b| cells >> b & 1 == 1).map(move |b| {
            let ((i, x), (j, y)) = (on(b % CELLS), on(b / CELLS));
            let at = |di: usize, dj: usize| round[i + di + 5 * (j + dj)];
            (b, at(0, 0).lerp(at(1, 0), x).lerp(at(0, 1).lerp(at(1, 1), x), y))
        })
    }

    /// The colour of cell `b` of knot `k`, 0xRRGGBB (cloth.wgsl `weave_colour`).
    fn colour(&self, k: usize, b: usize) -> u32 {
        let (w, _) = self.size;
        let at = |knot: usize, c: usize| (CELLS * knot + c) as i32 - CELLS as i32 / 2;
        let (x, y) = (at(k % w + self.from.0, b % CELLS), at(k / w + self.from.1, b / CELLS));
        let last = |n: usize| (CELLS * (n - 1)) as i32 - 1;
        let edge = x.min(y).min(last(self.woven.0) - x).min(last(self.woven.1) - y);
        let [one, two] = self.colours;
        let half = (one & 0xFE_FEFE) / 2 + (two & 0xFE_FEFE) / 2;
        match self.weave {
            Weave::Plain => one,
            Weave::Striped => [one, two][(x / 12 % 2) as usize],
            Weave::Checked => [one, half, two][(x / 6 % 2 + y / 6 % 2) as usize],
            Weave::Bordered if (4..9).contains(&edge) || edge == 11 => two,
            Weave::Bordered => one,
        }
    }

    /// How far off a ray from `from` along `dir` (unit length) meets a cell of
    /// it, no further than `reach`, cells.
    pub fn hit(&self, from: Vec3, dir: Vec3, reach: f32) -> Option<f32> {
        let (lo, hi) = self.span;
        let (a, b) = ((lo - 1.0 - from) / dir, (hi + 1.0 - from) / dir);
        let (near, far) = (a.min(b).max_element().max(0.0), a.max(b).min_element().min(reach));
        if near > far {
            return None;
        }
        // (half of a mesh and a little, as a knot has it round it)
        let wide = 0.6 * self.mesh.0.hypot(self.mesh.1) + 1.0;
        let by = |k: &usize| {
            let off = self.at[*k] - from;
            self.cells[*k] != 0 && (off - dir * off.dot(dir)).length_squared() < wide * wide
        };
        let met = (0..self.at.len()).filter(by).flat_map(|k| {
            let round = self.round(k, |k| self.at[k]);
            let quarter = move |q: usize| {
                let (i, j) = (q % 2, q / 2);
                let c = 6 + i + 5 * j;
                let meet = |[a, b, c]: [usize; 3], back: bool| {
                    let (o, u, v) = (round[a], round[b] - round[a], round[c] - round[a]);
                    let (p, s) = (dir.cross(v), from - o);
                    let det = u.dot(p);
                    let q = s.cross(u);
                    let (x, y, t) = (s.dot(p) / det, dir.dot(q) / det, v.dot(q) / det);
                    let on = det.abs() > 1e-6 && x >= 0.0 && y >= 0.0 && x + y <= 1.0 && (0.0..=reach).contains(&t);
                    // (which of the cells of this knot that is, if it is one)
                    let (x, y) = if back { (1.0 - x, 1.0 - y) } else { (x, y) };
                    let cell = |at: f32, k: usize| ((at + k as f32 - 0.5) * CELLS as f32).floor();
                    let (x, y) = (cell(x, i), cell(y, j));
                    let here = on && (0.0..8.0).contains(&x) && (0.0..8.0).contains(&y);
                    (here && self.cells[k] >> (x as usize + CELLS * y as usize) & 1 == 1).then_some(t)
                };
                [meet([c, c + 1, c + 5], false), meet([c + 6, c + 5, c + 1], true)]
            };
            (0..4).flat_map(quarter).flatten().min_by(f32::total_cmp)
        });
        met.min_by(f32::total_cmp)
    }

    fn measure(&mut self) {
        let there = self.at.iter().zip(&self.cells).filter(|k| *k.1 != 0);
        let (lo, hi) = there.fold((Vec3::MAX, Vec3::MIN), |(lo, hi), (p, _)| (lo.min(*p), hi.max(*p)));
        self.span = (lo, hi);
    }

    /// Which of the threads there are, by the cells.
    fn thread(&mut self) {
        let (w, h) = self.size;
        let holds = |on: bool| f32::from(u8::from(on));
        let across = |i: usize, j: usize| i + 1 < w && self.links(i + w * j, false);
        let down = |i: usize, j: usize| j + 1 < h && self.links(i + w * j, true);
        let rows = |f: &dyn Fn(usize, usize) -> bool| (0..w * h).map(|k| holds(f(k % w, k / w))).collect::<Vec<f32>>();
        let columns = |f: &dyn Fn(usize, usize) -> bool| (0..w * h).map(|k| holds(f(k / h, k % h))).collect::<Vec<f32>>();
        let meshed = |i: usize, j: usize| across(i, j) && down(i, j) && across(i, j + 1) && down(i + 1, j);
        let mesh = rows(&|i, j| i + 1 < w && j + 1 < h && meshed(i, j));
        let at = |i: usize, j: usize| if i < w && j < h { mesh[i + w * j] } else { 0.0 };
        let round = (0..w * h).map(|k| (k % w, k / w)).map(|(i, j)| {
            let before = |i: usize| i.wrapping_sub(1);
            at(i, j) + at(before(i), j) + at(i, before(j)) + at(before(i), before(j))
        });
        // (a thread that is cut is seen two knots from both of its ends)
        let mut torn = vec![false; w * h];
        let mut whole = true;
        for (i, j) in (0..h).flat_map(|j| (0..w).map(move |i| (i, j))) {
            for (cut, (x, y)) in [(i + 1 < w && !across(i, j), (i + 1, j)), (j + 1 < h && !down(i, j), (i, j + 1))] {
                if cut {
                    whole = false;
                    for b in j.saturating_sub(2)..(y + 3).min(h) {
                        torn[w * b + i.saturating_sub(2)..w * b + (x + 3).min(w)].fill(true);
                    }
                }
            }
        }
        self.threads = Threads {
            whole,
            across: [columns(&across), columns(&|i, j| across(i, j) && across(i + 1, j))],
            down: [rows(&down), rows(&|i, j| down(i, j) && down(i, j + 1))],
            round: round.collect(),
            mesh,
            torn,
        };
    }

    /// Which pin each knot hangs on.
    fn tether(&mut self) {
        let w = self.size.0;
        let place = |k: usize| ((k % w) as f32 * self.mesh.0, (k / w) as f32 * self.mesh.1);
        let far = |k: usize, p: &Pin| {
            let ((x, y), (u, v)) = (place(k), place(p.knot.into()));
            (x - u).hypot(y - v)
        };
        if self.threads.whole || self.pins.is_empty() {
            let next = |k: usize| (0u16..).zip(&self.pins).map(|(i, p)| (i, far(k, p))).min_by(|a, b| a.1.total_cmp(&b.1));
            self.tethers = (0..self.at.len()).map_while(next).collect();
            return;
        }
        // as far as it is along the threads that are left, from pin to knot
        let mut on = vec![(u16::MAX, f32::INFINITY); self.at.len()];
        let mut open = std::collections::BinaryHeap::new();
        for (i, p) in (0u16..).zip(&self.pins) {
            open.push(std::cmp::Reverse((0u32, p.knot, i)));
        }
        let h = self.size.1;
        while let Some(std::cmp::Reverse((gone, knot, pin))) = open.pop() {
            let (k, gone) = (usize::from(knot), f32::from_bits(gone));
            if gone >= on[k].1 {
                continue;
            }
            on[k] = (pin, gone);
            let (i, j) = (k % w, k / w);
            let (left, up) = (i > 0, j > 0);
            let mesh = |k: usize| self.threads.mesh[k] > 0.0;
            let askew = self.mesh.0.hypot(self.mesh.1);
            let ways = [
                (i + 1 < w && self.links(k, false), 1, self.mesh.0),
                (left && self.links(k - 1, false), -1, self.mesh.0),
                (j + 1 < h && self.links(k, true), w as isize, self.mesh.1),
                (up && self.links(k - w, true), -(w as isize), self.mesh.1),
                (mesh(k), w as isize + 1, askew),
                (left && mesh(k - 1), w as isize - 1, askew),
                (up && mesh(k - w), 1 - w as isize, askew),
                (left && up && mesh(k - w - 1), -(w as isize) - 1, askew),
            ];
            for (_, way, long) in ways.into_iter().filter(|w| w.0) {
                let (to, gone) = (k.wrapping_add_signed(way), gone + long);
                if gone < on[to].1 {
                    open.push(std::cmp::Reverse((gone.to_bits(), to as u16, pin)));
                }
            }
        }
        let straight = |(k, (pin, gone)): (usize, (u16, f32))| {
            let on = self.pins.get(usize::from(pin));
            (pin, on.map_or(f32::INFINITY, |p| far(k, p).max(gone * STRAIGHT)))
        };
        self.tethers = on.into_iter().enumerate().map(straight).collect();
    }

    /// Take out of it what is in the way of `cut`, ragged at its edge; has that
    /// taken anything?
    fn cut(&mut self, cut: &Cut, seed: u32, scraps: &mut Vec<Scrap>) -> bool {
        // (its cells are no further from a knot than that, slack as it may be)
        let wide = 1.2 * self.mesh.0.hypot(self.mesh.1) + 1.0;
        let mut any = false;
        for k in 0..self.at.len() {
            if self.cells[k] == 0 || !cut.close(self.at[k], wide) {
                continue;
            }
            let round = self.round(k, |k| self.at[k]);
            let frays = |b: usize| FRAYS.0 + (FRAYS.1 - FRAYS.0) * (crate::rng::hash2(seed, k as i32, b as i32) >> 16) as f32 / 65536.0;
            let gone = Self::places(self.cells[k], &round).filter(|&(b, p)| cut.far(p) < cut.radius * frays(b)).fold(0, |m, (b, _)| m | 1u64 << b);
            any |= gone != 0;
            self.drop_cells(k, gone, scraps);
        }
        any
    }

    /// These cells of a knot come off.
    fn drop_cells(&mut self, k: usize, cells: u64, scraps: &mut Vec<Scrap>) {
        if cells == 0 {
            return;
        }
        let round = self.round(k, |k| self.at[k]);
        let mut of: Vec<(u32, Vec3, u32)> = vec![];
        for (b, p) in Self::places(cells, &round) {
            let colour = self.colour(k, b);
            match of.iter_mut().find(|o| o.0 == colour) {
                Some(o) => (o.1, o.2) = (o.1 + p, o.2 + 1),
                None => of.push((colour, p, 1)),
            }
        }
        scraps.extend(of.into_iter().map(|(colour, sum, n)| Scrap { serial: 0, at: sum / n as f32, vel: self.vel[k], colour, cells: n }));
        self.cells[k] &= !cells;
    }

    /// After something was cut out of it: what it has come to, this one first
    /// if there is anything left of it. The others have its number until they
    /// get one.
    fn apart(mut self, scraps: &mut Vec<Scrap>) -> Vec<Self> {
        let (w, h) = self.size;
        // what is round a knot holds together there, or the rest comes off
        for k in 0..self.at.len() {
            let (mut left, mut most) = (self.cells[k], 0u64);
            if left == !0 {
                continue;
            }
            while left != 0 {
                let one = spread(left & left.wrapping_neg(), left);
                most = if one.count_ones() > most.count_ones() { one } else { most };
                left &= !one;
            }
            self.drop_cells(k, self.cells[k] & !most, scraps);
        }
        // what hangs together by its threads
        let mut part = vec![usize::MAX; self.at.len()];
        let mut parts: Vec<Vec<usize>> = vec![];
        for k in 0..self.at.len() {
            if self.cells[k] == 0 || part[k] != usize::MAX {
                continue;
            }
            let (n, mut all, mut read) = (parts.len(), vec![k], 0);
            part[k] = n;
            while let Some(&k) = all.get(read) {
                read += 1;
                let (i, j) = (k % w, k / w);
                let ways = [(i + 1 < w, k, false, k + 1), (i > 0, k.wrapping_sub(1), false, k.wrapping_sub(1))];
                let ways = ways.into_iter().chain([(j + 1 < h, k, true, k + w), (j > 0, k.wrapping_sub(w), true, k.wrapping_sub(w))]);
                for (_, from, down, to) in ways.filter(|w| w.0) {
                    if part[to] == usize::MAX && self.links(from, down) {
                        part[to] = n;
                        all.push(to);
                    }
                }
            }
            parts.push(all);
        }
        let count = |cells: &[u64], all: &[usize]| all.iter().map(|&k| cells[k].count_ones()).sum::<u32>();
        let (small, large): (Vec<_>, Vec<_>) = parts.into_iter().partition(|all| all.len() < 2 || count(&self.cells, all) < SCRAP);
        for k in small.into_iter().flatten() {
            self.drop_cells(k, self.cells[k], scraps);
        }
        let pins = |all: &[usize]| self.pins.iter().filter(|p| all.contains(&usize::from(p.knot))).count();
        let mut large: Vec<_> = large.into_iter().map(|all| (std::cmp::Reverse((pins(&all), count(&self.cells, &all))), all)).collect();
        large.sort_by_key(|(size, all)| (*size, all[0]));
        large.into_iter().map(|(_, all)| self.piece(&all)).collect()
    }

    /// These knots of it, by themselves.
    fn piece(&self, knots: &[usize]) -> Self {
        let w = self.size.0;
        // (it is two knots wide at least)
        let of = |n: usize, f: &dyn Fn(usize) -> usize| {
            let (lo, hi) = knots.iter().fold((usize::MAX, 0), |(lo, hi), &k| (lo.min(f(k)), hi.max(f(k))));
            let lo = lo.min(n - 2);
            (lo, hi.max(lo + 1) - lo + 1)
        };
        let ((i0, wide), (j0, high)) = (of(w, &|k| k % w), of(self.size.1, &|k| k / w));
        let from = |k: usize| i0 + k % wide + w * (j0 + k / wide);
        fn take<T: Copy>(v: &[T], n: usize, from: impl Fn(usize) -> usize) -> Vec<T> {
            (0..n).map(|k| v[from(k)]).collect()
        }
        let n = wide * high;
        let mut cells = vec![0; n];
        let to = |k: usize| k % w - i0 + wide * (k / w - j0);
        knots.iter().for_each(|&k| cells[to(k)] = self.cells[k]);
        let held = self.pins.iter().filter(|p| knots.contains(&usize::from(p.knot)));
        let mut out = Self {
            size: (wide, high),
            from: (self.from.0 + i0, self.from.1 + j0),
            cells,
            at: take(&self.at, n, from),
            before: take(&self.before, n, from),
            vel: take(&self.vel, n, from),
            pins: held.map(|p| Pin { knot: to(p.knot.into()) as u16, ..*p }).collect(),
            threads: Threads::default(),
            tethers: vec![],
            still: 0,
            ..*self
        };
        out.thread();
        out.tether();
        out.measure();
        out
    }

    /// A blast at `at` throws it, by so many cells/s where that is, and by less
    /// as far as it reaches.
    fn blow_away(&mut self, at: Vec3, reach: f32, speed: f32) {
        for (p, v) in self.at.iter().zip(&mut self.vel) {
            let off = *p - at;
            let near = (1.0 - off.length() / reach).max(0.0);
            *v = (*v + off.normalize_or(Vec3::Y) * (speed * near)).clamp_length_max(FASTEST);
        }
        self.still = 0;
    }

    /// How much of a wind that goes `way` gets to it: what stands close by on
    /// that side keeps it off.
    fn sheltered(&self, world: &World, way: Vec3) -> f32 {
        let way = way.with_y(0.0).normalize_or(Vec3::X);
        let (w, h) = self.size;
        let mut near = Near::new(world);
        let from = [(w / 2, h / 2), (0, h / 4), (w - 1, h / 4), (w / 4, h - 1), (3 * w / 4, h - 1)].map(|(i, j)| i.min(w - 1) + w * j.min(h - 1));
        // (where it has a hole, the next knot that there is)
        let there = |k: usize| (k..self.at.len()).chain(0..k).find(|&k| self.cells[k] != 0).unwrap_or(k);
        let from = from.map(|k| self.at[there(k)]);
        let open = |p: Vec3| {
            let mut s = 3.0;
            while s < LEE {
                let c = (p - way * s + Vec3::Y * (0.12 * s)).floor().as_ivec3();
                if blocks_ray(near.material(c)) {
                    return 0.0;
                }
                s += 3.0;
            }
            1.0
        };
        let all = from.map(open).iter().sum::<f32>() / from.len() as f32;
        0.12 + 0.88 * all
    }

    /// The pins are where what they are tied to is now.
    fn tend(&mut self, scene: &Scene) {
        let n = self.pins.len();
        let at = &self.at;
        self.pins.retain_mut(|p| match tied(p.end, p.grip, at[usize::from(p.knot)], scene.world, scene.bodies, scene.changed) {
            Tied::Still => true,
            Tied::To(end, grip, _) => {
                (p.end, p.grip) = (end, grip);
                true
            }
            Tied::Lost => false,
        });
        if self.pins.len() < n {
            self.tether();
            self.still = 0;
        }
    }

    /// One tick.
    fn step(&mut self, scene: &Scene, brushes: &[Brush]) {
        self.tend(scene);
        self.before.copy_from_slice(&self.at);
        let (lo, hi) = (self.span.0 - 6.0, self.span.1 + 6.0);
        let meets = |(a, b): (Vec3, Vec3)| a.cmple(hi).all() && b.cmpge(lo).all();
        let bodies: Vec<&VoxelBody> = scene.bodies.iter().filter(|b| meets(b.world_aabb())).collect();
        let reach = |b: &&Brush| meets((b.at - Vec3::new(b.radius, 0.0, b.radius), b.at + Vec3::new(b.radius, b.height, b.radius)));
        let brushes: Vec<Brush> = brushes.iter().filter(reach).copied().collect();
        let middle = (lo + hi) * 0.5;
        let wind = scene.nature.breeze(middle, scene.tick);
        if (scene.tick + self.id).is_multiple_of(LEE_EVERY) {
            self.lee += (self.sheltered(scene.world, wind) - self.lee) * 0.5;
        }
        let stirred = !brushes.is_empty() || scene.changed || bodies.iter().any(|b| !b.sleeping) || wind.length() * self.lee > 5.0;
        if self.pins.is_empty() && self.still >= RESTS && !stirred {
            return;
        }
        let air = self.air(scene);
        let goes: Vec<(usize, Vec3, Vec3)> = {
            let to = |p: &Pin| match p.end {
                End::World(at) => at,
                End::Body { id, at } => {
                    let of = scene.bodies.binary_search_by_key(&id, |b| b.id).map(|i| scene.bodies[i].from_pattern(at));
                    of.unwrap_or(self.at[usize::from(p.knot)])
                }
            };
            self.pins.iter().map(|p| (usize::from(p.knot), self.at[usize::from(p.knot)], to(p))).collect()
        };
        let mut free = vec![1.0f32; self.at.len()];
        goes.iter().for_each(|g| free[g.0] = 0.0);
        // (and where there is nothing left of it, nothing moves)
        free.iter_mut().zip(&self.cells).filter(|k| *k.1 == 0).for_each(|(f, _)| *f = 0.0);
        let turned = turned(&free, self.size.0);
        // (from one step to the next a knot is mostly in the same brick)
        let mut near: Vec<Near> = self.at.iter().map(|_| Near::new(scene.world)).collect();
        for k in 0..STEPS {
            self.blow(&air, &free);
            let old = self.at.clone();
            for ((p, v), w) in self.at.iter_mut().zip(&self.vel).zip(&free) {
                *p += *v * (H * w);
            }
            let share = (k + 1) as f32 / STEPS as f32;
            for &(i, from, to) in &goes {
                self.at[i] = from.lerp(to, share);
            }
            self.pull(&free, &turned, k % 2 == 1);
            for b in &brushes {
                let at = b.at - b.vel * (DT as f32 * (1.0 - share));
                self.brush(&Brush { at, ..*b }, &old, &free);
            }
            for b in &bodies {
                self.meet(b, &free);
            }
            for (i, from) in old.iter().enumerate().filter(|(i, _)| free[*i] > 0.0) {
                self.at[i] = lands(&mut near[i], *from, self.at[i]);
            }
            for ((v, p), from) in self.vel.iter_mut().zip(&self.at).zip(&old) {
                *v = ((*p - *from) * ((1.0 - RUBS * H) / H)).clamp_length_max(FASTEST);
            }
        }
        self.measure();
        let moves = self.vel.iter().zip(&free).any(|(v, w)| *w > 0.0 && v.length_squared() > STILL * STILL);
        self.still = if moves { 0 } else { self.still.saturating_add(1) };
    }

    /// The air at every mesh, m/s, by the knot it begins with: the wind with its gusts, what shelters the
    /// cloth, and the eddies that run along it.
    fn air(&self, scene: &Scene) -> Apart {
        const EVERY: usize = 4;
        let (w, h) = self.size;
        let coarse = ((w - 1).div_ceil(EVERY) + 1, (h - 1).div_ceil(EVERY) + 1);
        let t = scene.tick as f32 * DT as f32;
        let of = |i: usize, j: usize| {
            let p = self.at[(i * EVERY).min(w - 1) + w * (j * EVERY).min(h - 1)];
            let wind = scene.nature.breeze(p, scene.tick) * self.lee;
            let q = p * VOXEL_M - wind * (0.7 * t);
            let eddy = |salt: u32| value_noise3(salt, q.x / 0.62, q.y / 0.62 + 0.9 * t, q.z / 0.62) * 2.0 - 1.0;
            wind + Vec3::new(eddy(0xC107), 0.4 * eddy(0xC108), eddy(0xC109)) * (0.42 * wind.length())
        };
        let all: Vec<Vec3> = (0..coarse.1).flat_map(|j| (0..coarse.0).map(move |i| (i, j))).map(|(i, j)| of(i, j)).collect();
        let between = |k: usize, most: usize| {
            let f = (k as f32 + 0.5) / EVERY as f32;
            let low = (f as usize).min(most - 2);
            (low, f - low as f32)
        };
        let (along, down): (Vec<_>, Vec<_>) = ((0..w).map(|i| between(i, coarse.0)).collect(), (0..h).map(|j| between(j, coarse.1)).collect());
        let at = |i: usize, j: usize| {
            let ((a, x), (b, y)) = (along[i], down[j]);
            let c = |i: usize, j: usize| all[a + i + coarse.0 * (b + j)];
            c(0, 0).lerp(c(1, 0), x.min(1.0)).lerp(c(0, 1).lerp(c(1, 1), x.min(1.0)), y.min(1.0))
        };
        Apart::of(&(0..h).flat_map(|j| (0..w).map(move |i| (i, j))).map(|(i, j)| at(i, j)).collect::<Vec<_>>())
    }

    /// Its weight and the air speed the knots up.
    fn blow(&mut self, air: &Apart, free: &[f32]) {
        let (w, h) = self.size;
        let push = DRAG / self.weight * H;
        let (at, vel) = (Apart::of(&self.at), Apart::of(&self.vel));
        // (all that the air does to the meshes round a knot)
        let mut dv = Apart(std::array::from_fn(|_| vec![0.0; self.at.len()]));
        let row = || -> [Vec<f32>; 3] { std::array::from_fn(|_| vec![0.0; w - 1]) };
        let (mut p, mut q, mut past, mut gets) = (row(), row(), row(), row());
        for j in 0..h - 1 {
            let here = w * j;
            for a in 0..3 {
                corners(&at.0[a][here..here + 2 * w], &mut p[a], &mut q[a], |a, _, _, d| d - a, |_, b, c, _| c - b);
                corners(&vel.0[a][here..here + 2 * w], &mut past[a], &mut gets[a], |a, b, c, d| (a + b + c + d) * (-0.25 * VOXEL_M), |_, _, _, _| 0.0);
                past[a].iter_mut().zip(&air.0[a][here..]).for_each(|(v, air)| *v += air);
            }
            let [x, y, z] = &mut gets;
            drags([&p[0], &p[1], &p[2]], [&q[0], &q[1], &q[2]], [&past[0], &past[1], &past[2]], push, x, y, z);
            if !self.threads.whole {
                [x, y, z].into_iter().for_each(|v| v.iter_mut().zip(&self.threads.mesh[here..]).for_each(|(v, holds)| *v *= holds));
            }
            for (dv, gets) in dv.0.iter_mut().zip(&gets) {
                for corner in [here, here + 1, here + w, here + w + 1] {
                    dv[corner..corner + w - 1].iter_mut().zip(gets).for_each(|(v, g)| *v += g);
                }
            }
        }
        for (k, (v, free)) in self.vel.iter_mut().zip(free).enumerate() {
            // (so many meshes are round it; a strip has none)
            let n = self.threads.round[k];
            let gets = if n > 0.0 {
                Vec3::new(dv.0[0][k], dv.0[1][k], dv.0[2][k]) / (n * VOXEL_M)
            } else {
                let past = Vec3::new(air.0[0][k], air.0[1][k], air.0[2][k]) - *v * VOXEL_M;
                let k = push * RAG * past.length();
                past * (k / (1.0 + k) / VOXEL_M)
            };
            *v = if *free > 0.0 { *v + gets - Vec3::Y * (GRAVITY * H) } else { Vec3::ZERO };
        }
    }

    /// The threads pull the knots back to where they may be.
    fn pull(&mut self, free: &[f32], turned: &[f32], back: bool) {
        let (w, h) = self.size;
        let (du, dv) = self.mesh;
        let askew = du.hypot(dv);
        // (what gives way easily is seen to half as often)
        let mut at = Apart::of(&self.at);
        if back {
            at.link((free, &self.threads.down[1]), w, (2, 0), 2.0 * dv, (0.0, BEND), back);
            at.link((free, &self.threads.mesh), w, (1, 1), askew, (SHEAR, SHEAR), back);
            at.link((free, &self.threads.mesh), w, (1, -1), askew, (SHEAR, SHEAR), back);
        }
        let mut across = at.turned(w);
        if back {
            across.link((turned, &self.threads.across[1]), h, (2, 0), 2.0 * du, (0.0, BEND), back);
        }
        across.link((turned, &self.threads.across[0]), h, (1, 0), du, (1.0, SQUEEZE), back);
        let mut at = across.turned(h);
        at.link((free, &self.threads.down[0]), w, (1, 0), dv, (1.0, SQUEEZE), back);
        at.put(&mut self.at);
        let at = &mut self.at;
        for (k, &(pin, far)) in self.tethers.iter().enumerate().filter(|(k, t)| free[*k] > 0.0 && t.0 != u16::MAX) {
            let on = at[usize::from(self.pins[usize::from(pin)].knot)];
            let (off, most) = (at[k] - on, far * STRETCH);
            if off.length_squared() > most * most {
                at[k] = on + off.clamp_length_max(most);
            }
        }
    }

    /// Somebody goes by and takes it along.
    fn brush(&mut self, b: &Brush, old: &[Vec3], free: &[f32]) {
        let (low, high) = (b.at.y + b.radius, b.at.y + (b.height - b.radius).max(b.radius));
        let wide = b.radius + 1.0;
        for ((p, from), _) in self.at.iter_mut().zip(old).zip(free).filter(|(_, w)| **w > 0.0) {
            let axis = b.at.with_y(p.y.clamp(low, high));
            let off = *p - axis;
            let far = off.length();
            if far >= wide {
                continue;
            }
            // (from right in the middle it goes ahead)
            let way = if far > 0.05 * wide { off / far } else { b.vel.with_y(0.0).normalize_or(Vec3::X) };
            let past = (*p - *from).lerp(b.vel * H, 0.35);
            *p = *from + past;
            let deep = wide - (*p - axis).dot(way).max(0.0);
            *p += way * deep.clamp(0.0, PUSHED * H);
        }
    }

    /// It does not go through `b`.
    fn meet(&mut self, b: &VoxelBody, free: &[f32]) {
        let solid = |c: IVec3| blocks_player(b.get(c));
        for (p, _) in self.at.iter_mut().zip(free).filter(|(_, w)| **w > 0.0) {
            let local = b.to_local(*p);
            let c = local.floor().as_ivec3();
            if !solid(c) {
                continue;
            }
            let way = |a: usize, s: i32| {
                let mut d = IVec3::ZERO;
                d[a] = s;
                let k = (1..=2 * RES).find(|k| !solid(c + d * *k))?;
                let inside = if s > 0 { 1.0 - (local[a] - c[a] as f32) } else { local[a] - c[a] as f32 };
                Some(((k - 1) as f32 + inside + 0.02, d.as_vec3()))
            };
            let out = (0..3).flat_map(|a| [way(a, 1), way(a, -1)]).flatten().min_by(|x, y| x.0.total_cmp(&y.0));
            if let Some((far, d)) = out {
                *p = b.to_world(local + d * far.min(PUSHED * H * 2.0));
            }
        }
    }

    fn digest(&self) -> u64 {
        let points = self.at.iter().chain(&self.vel).flat_map(|p| p.to_array());
        let h = points.fold(self.id, |h, v| h.rotate_left(9) ^ u64::from(v.to_bits()).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let h = self.cells.iter().fold(h, |h, c| h.rotate_left(7) ^ c.wrapping_mul(0xC2B2_AE3D_27D4_EB4F));
        h ^ (self.pins.len() as u64) << 40 ^ u64::from(self.lee.to_bits())
    }

    fn put(&self, o: &mut crate::save::Out) {
        o.u64(self.id);
        o.u8(self.weave as u8);
        self.colours.iter().for_each(|c| o.u32(*c));
        for v in [self.weight, self.mesh.0, self.mesh.1, self.lee] {
            o.f32(v);
        }
        o.u32(self.still);
        o.u16(self.size.0 as u16);
        o.u16(self.size.1 as u16);
        for (whole, from) in [(self.woven.0, self.from.0), (self.woven.1, self.from.1)] {
            o.u16(whole as u16);
            o.u16(from as u16);
        }
        for ((p, v), cells) in self.at.iter().zip(&self.vel).zip(&self.cells) {
            o.vec3(*p);
            o.vec3(*v);
            o.u64(*cells);
        }
        o.list(&self.pins, |o, p| {
            o.u16(p.knot);
            match p.end {
                End::World(at) => {
                    o.option(None::<u64>, |o, id| o.u64(id));
                    o.vec3(at);
                }
                End::Body { id, at } => {
                    o.option(Some(id), |o, id| o.u64(id));
                    o.vec3(at);
                }
            }
            o.vec3(p.grip);
        });
    }

    fn get(i: &mut crate::save::In) -> Result<Self, String> {
        let corrupt = || "corrupt cloth in save".to_string();
        let (id, weave) = (i.u64()?, Weave::from_u8(i.u8()?).ok_or_else(corrupt)?);
        let colours = [i.u32()?, i.u32()?];
        let (weight, mesh, lee, still) = (i.f32()?, (i.f32()?, i.f32()?), i.f32()?, i.u32()?);
        let size = (usize::from(i.u16()?), usize::from(i.u16()?));
        let fits = (2..=MOST_ACROSS).contains(&size.0) && (2..=MOST_ACROSS).contains(&size.1) && size.0 * size.1 <= MOST_KNOTS;
        let fits = fits && weight > 0.0 && weight.is_finite() && lee.is_finite() && [mesh.0, mesh.1].iter().all(|m| m.is_finite() && *m > 0.0);
        if !fits {
            return Err(corrupt());
        }
        let (across, down) = ((usize::from(i.u16()?), usize::from(i.u16()?)), (usize::from(i.u16()?), usize::from(i.u16()?)));
        let (whole, from) = ((across.0, down.0), (across.1, down.1));
        if whole.0 > MOST_ACROSS || whole.1 > MOST_ACROSS || from.0 + size.0 > whole.0 || from.1 + size.1 > whole.1 {
            return Err(corrupt());
        }
        let (mut at, mut vel, mut cells) = (vec![], vec![], vec![]);
        for _ in 0..size.0 * size.1 {
            at.push(i.vec3()?);
            vel.push(i.vec3()?);
            cells.push(i.u64()?);
        }
        // (none of them past the edge of the cloth)
        let all = woven(whole);
        let could = |k: usize| all[from.0 + k % size.0 + whole.0 * (from.1 + k / size.0)];
        if cells.iter().enumerate().any(|(k, c)| c & !could(k) != 0) || cells.iter().all(|c| *c == 0) {
            return Err(corrupt());
        }
        let pins = i.list(27, |i| {
            let knot = i.u16()?;
            let (body, at, grip) = (i.option(crate::save::In::u64)?, i.vec3()?, i.vec3()?);
            Ok(Pin { knot, end: body.map_or(End::World(at), |id| End::Body { id, at }), grip })
        })?;
        let places = |p: &Pin| {
            let (End::World(at) | End::Body { at, .. }) = p.end;
            usize::from(p.knot) < at_most(&size) && at.is_finite() && p.grip.is_finite()
        };
        if !(at.iter().chain(&vel).all(|p| p.is_finite()) && pins.iter().all(places)) {
            return Err(corrupt());
        }
        let span = (Vec3::ZERO, Vec3::ZERO);
        let (before, threads, tethers) = (at.clone(), Threads::default(), vec![]);
        let mut cloth = Self { id, weave, colours, weight, size, woven: whole, from, cells, threads, mesh, before, at, vel, pins, tethers, lee, still, span };
        cloth.thread();
        cloth.tether();
        cloth.measure();
        Ok(cloth)
    }
}

/// The cells round each of so many knots, before any is cut: half as many at
/// the edges, which go through the knots there.
fn woven((w, h): (usize, usize)) -> Vec<u64> {
    const FIRST: u64 = LEFT * 0x0F;
    const UPPER: u64 = 0xFFFF_FFFF;
    let of = |k: usize, n: usize, first: u64| match k {
        0 => !first,
        k if k + 1 == n => first,
        _ => !0,
    };
    (0..w * h).map(|k| of(k % w, w, FIRST) & of(k / w, h, UPPER)).collect()
}

/// All of the cells `within` that are next to these, and next to those.
fn spread(from: u64, within: u64) -> u64 {
    let mut all = from & within;
    loop {
        let next = (all | (all & !RIGHT) << 1 | (all & !LEFT) >> 1 | (all & !BOTTOM) << 8 | (all & !TOP) >> 8) & within;
        if next == all {
            return all;
        }
        all = next;
    }
}

fn at_most(size: &(usize, usize)) -> usize {
    size.0 * size.1
}

/// Where a knot gets to on its way from `from` to `to`: not into anything. It
/// slides along what is in its way.
fn lands(near: &mut Near, from: Vec3, to: Vec3) -> Vec3 {
    if cell(from) == cell(to) && !stops(near, to) {
        return to;
    }
    if stops(near, from) {
        // something was put where it is: out of it the shortest way
        let ways = [Vec3::Y, Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z, Vec3::NEG_Y];
        let out = (1..=2 * RES).flat_map(|k| ways.map(|d| from + d * k as f32)).find(|p| !stops(near, *p));
        return out.unwrap_or(from);
    }
    let (mut at, mut hit) = (from, [false; 3]);
    for a in [1, 0, 2] {
        // (no further in one go than there is to see)
        let whole = to[a] - from[a];
        let n = whole.abs().ceil().max(1.0);
        for _ in 0..n as i32 {
            let mut next = at;
            next[a] += whole / n;
            if stops(near, next) {
                hit[a] = true;
                break;
            }
            at = next;
        }
    }
    for a in 0..3 {
        if (0..3).any(|b| b != a && hit[b]) && !hit[a] {
            let mut slid = at;
            slid[a] = from[a] + (at[a] - from[a]) * SLIDES;
            if !stops(near, slid) {
                at = slid;
            }
        }
    }
    at
}

impl Pin {
    /// Tie a knot at `at` to the nearest material; None if there is none.
    fn to(knot: u16, at: Vec3, world: &World, bodies: &[VoxelBody]) -> Option<Self> {
        let round = |solid: &mut dyn FnMut(IVec3) -> bool, p: Vec3| {
            let c = p.floor().as_ivec3();
            (0..=REACH).find_map(|r| {
                let side = -r..=r;
                let all = side.clone().flat_map(|z| side.clone().flat_map(move |y| (-r..=r).map(move |x| IVec3::new(x, y, z))));
                let shell = all.filter(|d| d.abs().max_element() == r && solid(c + *d));
                shell.min_by_key(|d| (d.length_squared(), d.to_array())).map(|d| (c + d).as_vec3() + 0.5)
            })
        };
        let mut near = Near::new(world);
        if let Some(grip) = round(&mut |c| blocks_ray(near.material(c)), at) {
            return Some(Self { knot, end: End::World(at), grip });
        }
        let close = |b: &&VoxelBody| {
            let (lo, hi) = b.world_aabb();
            at.cmpge(lo - REACH as f32).all() && at.cmple(hi + REACH as f32).all()
        };
        bodies.iter().filter(close).find_map(|b| {
            let grip = round(&mut |c| blocks_ray(b.get(c)), b.to_local(at))?;
            Some(Self { knot, end: End::Body { id: b.id, at: b.to_pattern(at) }, grip: grip + b.pattern.as_vec3() })
        })
    }
}

/// All the cloth there is, by id.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cloths {
    all: Vec<Cloth>,
    next: u64,
    /// Who went by since the last tick.
    brushes: Vec<Brush>,
}

impl Cloths {
    pub fn iter(&self) -> std::slice::Iter<'_, Cloth> {
        self.all.iter()
    }

    pub fn len(&self) -> usize {
        self.all.len()
    }

    pub fn is_empty(&self) -> bool {
        self.all.is_empty()
    }

    pub fn get(&self, id: u64) -> Option<&Cloth> {
        self.all.binary_search_by_key(&id, |c| c.id).ok().map(|i| &self.all[i])
    }

    /// The first one on the way from `from` along `dir` (unit length) within
    /// `reach` cells, and how far off it is.
    pub fn hit(&self, from: Vec3, dir: Vec3, reach: f32) -> Option<(u64, f32)> {
        self.all.iter().filter_map(|c| Some((c.id, c.hit(from, dir, reach)?))).min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Is any of it within `far` cells of `at`? Then whoever is there has to
    /// tell ([`crate::sim::Command::Brush`]).
    pub fn near(&self, at: Vec3, far: f32) -> bool {
        let out = |(lo, hi): (Vec3, Vec3)| (at.clamp(lo, hi) - at).length_squared() <= far * far;
        self.all.iter().any(|c| out(c.span))
    }

    /// Hang it up; its id, or none where there is nothing to hang it on.
    pub(crate) fn hang(&mut self, h: &Hanging, world: &World, bodies: &[VoxelBody]) -> Option<u64> {
        if self.all.len() >= MOST {
            return None;
        }
        let cloth = Cloth::hang(self.next, h, world, bodies)?;
        self.next += 1;
        self.all.push(cloth);
        Some(self.next - 1)
    }

    pub(crate) fn take_down(&mut self, id: u64) -> bool {
        let n = self.all.len();
        self.all.retain(|c| c.id != id);
        self.all.len() < n
    }

    /// Cut this out of all that are there; what came off and is none.
    pub(crate) fn cut(&mut self, cut: &Cut, seed: u32) -> Vec<Scrap> {
        let mut scraps = vec![];
        let reach = cut.reach() + 2.0;
        let mut i = 0;
        // (what comes off one is not cut again)
        for _ in 0..self.all.len() {
            let (lo, hi) = self.all[i].span;
            let id = self.all[i].id;
            let near = (cut.at.clamp(lo, hi) - cut.at).length_squared() <= reach * reach;
            if !(near && self.all[i].cut(cut, seed ^ (id as u32).wrapping_mul(0x9E37_79B9), &mut scraps)) {
                i += 1;
                continue;
            }
            for (n, mut piece) in self.all.remove(i).apart(&mut scraps).into_iter().enumerate() {
                if n == 0 {
                    self.all.insert(i, piece);
                    i += 1;
                } else if self.all.len() < MOST {
                    piece.id = self.next;
                    self.next += 1;
                    self.all.push(piece);
                } else {
                    (0..piece.at.len()).for_each(|k| piece.drop_cells(k, piece.cells[k], &mut scraps));
                }
            }
        }
        scraps
    }

    /// A blast throws them.
    pub(crate) fn blast(&mut self, at: Vec3, reach: f32, speed: f32) {
        self.all.iter_mut().filter(|c| (at.clamp(c.span.0, c.span.1) - at).length() < reach).for_each(|c| c.blow_away(at, reach, speed));
    }

    pub(crate) fn brushed(&mut self, b: Brush) {
        self.brushes.push(b);
    }

    /// One tick of all of them.
    pub(crate) fn step(&mut self, scene: &Scene) {
        let brushes = std::mem::take(&mut self.brushes);
        if self.all.is_empty() {
            return;
        }
        self.all = crate::crew::hand_out(std::mem::take(&mut self.all), |mut c| {
            c.step(scene, &brushes);
            c
        });
        // (what falls out of the world is gone)
        self.all.retain(|c| c.span.1.y > crate::physics::KILL_Y_CELLS);
    }

    pub(crate) fn digest(&self) -> u64 {
        self.all.iter().fold(self.next, |h, c| h.rotate_left(13) ^ c.digest())
    }

    pub(crate) fn put(&self, o: &mut crate::save::Out) {
        o.u64(self.next);
        o.list(&self.all, |o, c| c.put(o));
    }

    pub(crate) fn read(i: &mut crate::save::In) -> Result<Self, String> {
        let next = i.u64()?;
        let all = i.list(40, Cloth::get)?;
        if all.len() > MOST || all.iter().any(|c| c.id >= next) || !all.windows(2).all(|c| c[0].id < c[1].id) {
            return Err("cloths out of order in save".into());
        }
        Ok(Self { all, next, brushes: vec![] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{LOG, STONE};
    use crate::scene::dm;
    use crate::sim::{Command, Sim};
    use crate::world::{EditShape, AIR};

    const M: f32 = 1.0 / VOXEL_M;

    /// A floor 40 cm thick, and a rod 2.4 m over it on two posts, 2 m apart.
    fn stand() -> World {
        let mut w = World::with_chunks(dm(5, 5, 5));
        w.fill_box(IVec3::ZERO, dm(160, 4, 160), STONE);
        for x in [58, 80] {
            w.fill_box(dm(x, 4, 70), dm(x + 1, 29, 71), LOG);
        }
        w.fill_box(dm(58, 28, 70), dm(81, 29, 71), LOG);
        w
    }

    fn curtain() -> Hanging {
        Hanging {
            hung: Hung::Rings,
            corner: dm(60, 28, 70).as_vec3() + Vec3::new(0.0, -1.0, 4.0),
            along: Vec3::X * (1.9 * M),
            down: Vec3::NEG_Y * (2.2 * M),
            full: 1.5,
            weight: 0.3,
            weave: Weave::Striped,
            colours: [0xB03030, 0xF0E0C0],
        }
    }

    fn hung(h: Hanging) -> Sim {
        let mut sim = Sim::new(stand());
        sim.submit(Command::Hang { op_id: 1, hanging: h });
        sim.step();
        assert_eq!(sim.cloths.len(), 1);
        sim
    }

    fn middle(sim: &Sim) -> Vec3 {
        let c = sim.cloths.iter().next().unwrap();
        c.knots().iter().sum::<Vec3>() / c.knots().len() as f32
    }

    fn in_something(sim: &Sim) -> usize {
        sim.cloths.iter().flat_map(|c| c.knots()).filter(|p| blocks_player(sim.world.material(p.floor().as_ivec3()))).count()
    }

    #[test]
    fn a_curtain_hangs_in_folds_and_stirs() {
        let mut sim = hung(curtain());
        let c = sim.cloths.iter().next().unwrap();
        assert!(c.pins().len() > 10, "{} pins", c.pins().len());
        let mut moved = 0.0f32;
        for _ in 0..600 {
            sim.step();
            let c = sim.cloths.iter().next().unwrap();
            moved = moved.max(c.knots().iter().zip(c.before()).map(|(a, b)| a.distance(*b)).fold(0.0, f32::max));
            assert!(c.knots().iter().all(|p| p.is_finite()));
        }
        let c = sim.cloths.iter().next().unwrap();
        let (w, h) = c.size();
        let (top, hem) = (&c.knots()[..w], &c.knots()[w * (h - 1)..]);
        let long = (top.iter().map(|p| p.y).sum::<f32>() - hem.iter().map(|p| p.y).sum::<f32>()) / w as f32 * VOXEL_M;
        assert!((2.0..2.24).contains(&long), "it hangs {long:.3} m down");
        // the folds are still there near the hem: it goes to and fro
        let out: Vec<f32> = hem.iter().map(|p| p.z).collect();
        let (lo, hi) = (out.iter().copied().fold(f32::MAX, f32::min), out.iter().copied().fold(f32::MIN, f32::max));
        assert!((hi - lo) * VOXEL_M > 0.05, "folds {:.3} m deep", (hi - lo) * VOXEL_M);
        assert!(moved > 0.01, "the breeze stirs it");
        assert_eq!(in_something(&sim), 0);
    }

    #[test]
    fn the_wind_carries_a_flag_out() {
        let flag = Hanging {
            hung: Hung::Pole,
            corner: dm(81, 27, 70).as_vec3() + Vec3::new(1.0, 0.0, 4.0),
            along: Vec3::X * (1.5 * M),
            down: Vec3::NEG_Y * M,
            full: 1.0,
            weight: 0.12,
            ..curtain()
        };
        let out = |speed: f32| {
            let mut sim = hung(flag);
            sim.submit(Command::Nature(crate::nature::Event::Wind { toward: Vec3::X * speed, ramp: 0.0 }));
            let (mut out, mut beats) = (0.0, 0.0f32);
            for k in 0..480 {
                sim.step();
                if k >= 240 {
                    let c = sim.cloths.iter().next().unwrap();
                    let (w, h) = c.size();
                    let (from, to) = (c.knots()[w * (h / 2)], c.knots()[w - 1 + w * (h / 2)]);
                    out += (to.x - from.x) * VOXEL_M / 240.0;
                    beats = beats.max(to.distance(c.before()[w - 1 + w * (h / 2)]) * VOXEL_M * TICK_HZ as f32);
                }
            }
            (out, beats)
        };
        let (calm, blown) = (out(0.0), out(11.0));
        assert!(calm.0 < 0.9 && blown.0 > 1.2, "{calm:?} {blown:?}");
        assert!(blown.1 > 0.8, "it beats: {blown:?}");
    }

    #[test]
    fn who_walks_through_a_curtain_takes_it_along() {
        // (and next to it one in the same breeze that nobody walks through)
        let (mut sim, mut other) = (hung(curtain()), hung(curtain()));
        (0..240).for_each(|_| _ = sim.step());
        (0..960).for_each(|_| _ = other.step());
        let (still, mut far) = (middle(&sim), 0.0f32);
        let mut at = dm(70, 4, 55).as_vec3();
        let vel = Vec3::Z * (1.8 * M);
        for _ in 0..120 {
            at += vel * DT as f32;
            sim.submit(Command::Brush(Brush { at, vel, radius: 0.3 * M, height: 1.8 * M }));
            sim.step();
            let c = sim.cloths.iter().next().unwrap();
            far = far.max(c.knots().iter().map(|p| p.z - still.z).fold(0.0, f32::max) * VOXEL_M);
            let (w, _) = c.size();
            let long = c.knots().iter().zip(&c.knots()[w..]).map(|(a, b)| a.distance(*b) / c.mesh().1).fold(0.0, f32::max);
            assert!(long < 1.6, "it does not tear: {long:.2}");
        }
        assert!(far > 0.45, "pushed {far:.2} m");
        (0..600).for_each(|_| _ = sim.step());
        let back = (middle(&sim) - middle(&other)).length() * VOXEL_M;
        assert!(back < 0.2, "it swings back: {back:.2} m off");
    }

    #[test]
    fn it_comes_down_with_its_rod_gone() {
        let mut sim = hung(curtain());
        (0..60).for_each(|_| _ = sim.step());
        sim.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: dm(59, 27, 69), max: dm(80, 30, 72) }, material: AIR });
        (0..600).for_each(|_| _ = sim.step());
        let c = sim.cloths.iter().next().unwrap();
        assert!(c.pins().is_empty());
        let top = c.knots().iter().map(|p| p.y).fold(0.0, f32::max) * VOXEL_M - 0.4;
        assert!(top < 0.5, "it lies {top:.2} m high");
        assert_eq!(in_something(&sim), 0);
    }

    #[test]
    fn it_goes_with_the_pole_that_falls() {
        let mut sim = hung(curtain());
        for x in [58, 80] {
            sim.submit(Command::Edit { op_id: 1 + x as u64, shape: EditShape::Box { min: dm(x, 6, 70), max: dm(x + 1, 16, 71) }, material: AIR });
        }
        (0..30).for_each(|_| _ = sim.step());
        let c = sim.cloths.iter().next().unwrap();
        assert!(!c.pins().is_empty() && c.pins().iter().all(|p| matches!(p.end, End::Body { .. })), "{:?}", c.pins().first());
        (0..300).for_each(|_| _ = sim.step());
        assert!(sim.cloths.iter().next().unwrap().span().1.y * VOXEL_M < 2.1);
    }

    #[test]
    fn a_save_and_a_replay_have_the_same_cloth() {
        let p = crate::gen::GenParams { chunks: dm(5, 5, 5), scene: crate::gen::Scene::Stored, ..Default::default() };
        let mut sim = hung(curtain());
        (0..50).for_each(|_| _ = sim.step());
        let (mut back, _) = crate::save::read_checkpoint(&crate::save::write_checkpoint(&sim, &p)).unwrap();
        assert_eq!(back.cloths, sim.cloths);
        let log = vec![
            crate::sim::TimedCommand { tick: 3, seq: 0, cmd: Command::Hang { op_id: 7, hanging: curtain() } },
            crate::sim::TimedCommand { tick: 4, seq: 1, cmd: Command::Brush(Brush { at: Vec3::ONE, vel: Vec3::X, radius: 20.0, height: 140.0 }) },
            crate::sim::TimedCommand { tick: 5, seq: 2, cmd: Command::TakeDown { cloth: 7 } },
            crate::sim::TimedCommand { tick: 6, seq: 3, cmd: Command::Cut(Cut { at: Vec3::ONE, along: Vec3::X, into: Vec3::Z, radius: 2.5 }) },
        ];
        assert_eq!(crate::replay::parse_replay(&crate::replay::write_replay(&log)).unwrap(), log);
        for _ in 0..50 {
            sim.step();
            back.step();
        }
        assert_eq!(sim.digest(), back.digest());
        sim.submit(Command::TakeDown { cloth: 0 });
        sim.step();
        assert!(sim.cloths.is_empty());
    }

    #[test]
    fn a_ray_meets_it() {
        let sim = hung(curtain());
        let from = dm(70, 20, 40).as_vec3();
        let (id, far) = sim.cloths.hit(from, Vec3::Z, 5.0 * M).expect("it hangs there");
        assert!(id == 0 && (2.5..3.4).contains(&(far * VOXEL_M)), "{far}");
        assert!(sim.cloths.hit(from, Vec3::NEG_Z, 5.0 * M).is_none() && sim.cloths.near(from, 3.2 * M) && !sim.cloths.near(from, 2.0 * M));
    }

    fn count(c: &Cloth) -> u32 {
        (0..c.at.len()).map(|k| c.cells[k].count_ones()).sum()
    }

    /// Whatever is left of it holds together, goes on from knot to knot, and
    /// none of it is where nothing is.
    fn holds_together(c: &Cloth) {
        let (w, h) = c.size;
        let (long, high) = c.mesh;
        for k in (0..w * h).filter(|&k| c.cells[k] != 0) {
            assert!(c.at[k].is_finite() && c.vel[k].is_finite());
            assert_eq!(spread(c.cells[k] & c.cells[k].wrapping_neg(), c.cells[k]), c.cells[k], "the cells of a knot hang together");
            let round = c.round(k, |k| c.at[k]);
            for (b, p) in Cloth::places(c.cells[k], &round) {
                assert!(p.distance(c.at[k]) < 1.3 * long.max(high), "cell {b} of knot {k} is {} away from it", p.distance(c.at[k]));
            }
            for (on, next, most) in [(k % w + 1 < w, k + 1, long), (k / w + 1 < h, k + w, high)] {
                if on && c.links(k, next == k + w) {
                    assert!(c.at[k].distance(c.at[next]) < 1.6 * most, "a thread from {k} to {next} is torn");
                }
            }
        }
    }

    /// A hole is cut out of it cell by cell: one sees through it, all that is
    /// missing came off as scraps, and the rest hangs as it did.
    #[test]
    fn a_hole_is_cut_out_of_it() {
        let p = crate::gen::GenParams { chunks: dm(5, 5, 5), scene: crate::gen::Scene::Stored, ..Default::default() };
        let mut sim = hung(curtain());
        (0..60).for_each(|_| _ = sim.step());
        let from = dm(70, 18, 40).as_vec3();
        let see = |sim: &Sim, aside: f32| sim.cloths.hit(from + Vec3::X * aside, Vec3::Z, 5.0 * M).map(|h| h.1);
        let far = see(&sim, 0.0).expect("it hangs there");
        let whole = count(sim.cloths.iter().next().unwrap());
        sim.submit(Command::Cut(Cut { at: from + Vec3::Z * far, along: Vec3::ZERO, into: Vec3::Z * 20.0, radius: 9.0 }));
        sim.step();
        assert!(see(&sim, 0.0).is_none() && see(&sim, 5.0).is_none(), "one sees through it");
        assert!(see(&sim, 20.0).is_some() && see(&sim, -20.0).is_some());
        let c = sim.cloths.iter().next().unwrap();
        let gone = whole - count(c);
        assert!((200..700).contains(&gone), "{gone} cells");
        assert_eq!(sim.scraps.iter().map(|s| s.cells).sum::<u32>(), gone);
        assert!(!c.threads.whole && c.pins.len() > 10 && sim.cloths.len() == 1);
        for _ in 0..240 {
            sim.step();
            holds_together(sim.cloths.iter().next().unwrap());
        }
        let (mut back, _) = crate::save::read_checkpoint(&crate::save::write_checkpoint(&sim, &p)).unwrap();
        assert_eq!(back.cloths, sim.cloths);
        (0..50).for_each(|_| _ = (sim.step(), back.step()));
        assert_eq!(sim.digest(), back.digest());
    }

    /// What is cut off all along comes down as a cloth of its own, and nothing
    /// pulls at what is left any more.
    #[test]
    fn what_is_cut_off_comes_down() {
        let mut sim = hung(curtain());
        (0..60).for_each(|_| _ = sim.step());
        let whole = count(sim.cloths.iter().next().unwrap());
        let middle = sim.cloths.iter().next().unwrap().span();
        let at = (middle.0 + middle.1) * 0.5;
        sim.submit(Command::Cut(Cut { at, along: Vec3::X * 1.4 * M, into: Vec3::Z * 0.6 * M, radius: 1.4 }));
        sim.step();
        let all: Vec<u32> = sim.cloths.iter().map(count).collect();
        assert_eq!(all.len(), 2, "{all:?}");
        assert_eq!(all.iter().sum::<u32>() + sim.scraps.iter().map(|s| s.cells).sum::<u32>(), whole);
        let (upper, lower) = (sim.cloths.get(0).unwrap(), sim.cloths.get(1).unwrap());
        assert!(upper.pins.len() > 10 && lower.pins.is_empty() && lower.from.1 > 5 && lower.woven == upper.woven);
        for _ in 0..600 {
            sim.step();
            sim.cloths.iter().for_each(holds_together);
        }
        let high = |id: u64| sim.cloths.get(id).unwrap().span();
        assert!(high(1).1.y * VOXEL_M - 0.4 < 0.4, "the lower half lies {:.2} m high", high(1).1.y * VOXEL_M - 0.4);
        assert!((high(0).1.y - middle.1.y).abs() * VOXEL_M < 0.05 && high(0).0.y > at.y - 0.2 * M, "the upper one still hangs");
        assert_eq!(in_something(&sim), 0);
    }

    /// Cut to ribbons it is still a cloth, and all of its cells are somewhere.
    #[test]
    fn it_can_be_cut_to_ribbons() {
        let mut sim = hung(curtain());
        let whole = count(sim.cloths.iter().next().unwrap());
        let mut rng = crate::rng::Rng::new(7);
        for _ in 0..40 {
            let (lo, hi) = sim.cloths.iter().next().unwrap().span();
            let mut any = || rng.f32();
            let at = lo + (hi - lo) * Vec3::new(any(), any(), any());
            let along = Vec3::new(any() - 0.5, any() - 0.5, 0.0) * M;
            sim.submit(Command::Cut(Cut { at, along, into: Vec3::Z * 0.4 * M, radius: 1.3 + 3.0 * any() }));
            (0..10).for_each(|_| _ = sim.step());
            sim.cloths.iter().for_each(holds_together);
        }
        let left: u32 = sim.cloths.iter().map(count).sum();
        assert_eq!(left + sim.scraps.iter().map(|s| s.cells).sum::<u32>(), whole);
        assert!(sim.cloths.len() > 2 && left < whole, "{} pieces", sim.cloths.len());
    }

    /// A blast beside it blows a hole into it and throws it aside.
    #[test]
    fn a_blast_goes_through_it() {
        let mut sim = hung(curtain());
        (0..60).for_each(|_| _ = sim.step());
        let (whole, before) = (count(sim.cloths.iter().next().unwrap()), middle(&sim));
        sim.submit(Command::Explode { op_id: 9, center: dm(70, 18, 67), radius: 0.6 * M });
        (0..6).for_each(|_| _ = sim.step());
        let c = sim.cloths.iter().next().unwrap();
        assert!(count(c) < whole - 100, "{} of {whole} cells", count(c));
        assert!(middle(&sim).z > before.z + 0.05 * M, "it is thrown away from that");
        holds_together(c);
    }

    /// What a tick of it costs (printed).
    #[test]
    fn what_a_curtain_costs() {
        let sim = hung(curtain());
        let c = sim.cloths.iter().next().unwrap();
        let (knots, mut cloths) = (c.knots().len(), sim.cloths.clone());
        let t = std::time::Instant::now();
        for tick in 0..600 {
            cloths.step(&Scene { world: &sim.world, bodies: &sim.bodies, nature: &sim.nature, tick, changed: false });
        }
        eprintln!("cloth: {knots} knots, {:.0} us a tick", t.elapsed().as_secs_f64() * 1e6 / 600.0);
        let at = middle(&sim);
        let t = std::time::Instant::now();
        let scraps = cloths.cut(&Cut { at, along: Vec3::Y * 0.5 * M, into: Vec3::Z * 0.3 * M, radius: 2.0 }, 1);
        eprintln!("a slash: {} scraps, {:.0} us", scraps.len(), t.elapsed().as_secs_f64() * 1e6);
    }
}
