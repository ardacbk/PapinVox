//! The river of the landscapes: its course, its bed, the pools it stands
//! in, the falls between them and the current that runs through it all.
//!
//! The river comes down along −x. Its pools are level; between two of them
//! it goes over a ledge of rock, a [`Fall`]. The box a world begins in
//! stands by the pool at [`GenParams::water_level`], the first fall is just
//! upstream of it, more follow up the valley, and two lead further down.
//!
//! How much runs from one 10 cm column to the next comes from a stream
//! function on the columns' corners: what goes into a column comes out of
//! it, to the unit. Everything here is a function of the seed and the
//! place, so the land, the distance and the simulation agree on it.

use crate::gen::{ease, small_world, GenParams};
use crate::rng::hash2;
use crate::sim::DT;
use crate::water::{landing, Nappe, River, Veil, FRINGE, UNITS_PER_M3};
use crate::world::{BRICK, CHUNK};
use crate::{RES, VOXEL_M};
use std::sync::{Arc, Mutex};

/// The way between two falls, 10 cm units, and how much that varies.
const REACH: f32 = 1150.0;
const VARIES: f32 = 420.0;
/// How far outside the world's box the nearest falls are.
const FIRST: f32 = 170.0;
/// Falls up the valley, and down it.
const UP: i32 = 40;
const DOWN: i32 = 2;
/// Half the width of the ledges the river goes over.
const LEDGE: f32 = 30.0;
/// How far below a fall the land comes down to the lower pool.
const SLOPE: f32 = 200.0;
/// How far from a fall the river runs straight, and how long it takes from
/// there to be back on its course.
const STRAIGHT: f32 = 20.0;
const BENDS: f32 = 200.0;
/// How far from a fall the river's bed shows it.
const NEAR: f32 = 90.0;
/// Half the width the river has at least.
const NARROW: f32 = 12.0;
/// The shallowest the running river is, and how much deeper its middle.
const SHALLOW: f32 = 3.0;
const DEEP: f32 = 7.0;
/// How far a fall leaps before it is down, 10 cm units, at most.
const LEAP: i32 = 26;
/// The least depth of the water at the sides of a ledge, cells, and how
/// much of the river's half width stands still there.
const THIN: i32 = 2;
const STILL: f32 = 2.0;
const G: f32 = crate::physics::GRAVITY_MS2;

/// A fall: the river goes over a ledge across its course.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fall {
    /// Where the ledge crosses the middle of the river: x, 10 cm units.
    pub x: f32,
    /// Levels of the pools over and under it, 10 cm units.
    pub over: i32,
    pub under: i32,
}

/// Smooth 1D noise in -1..1 (Catmull-Rom through a value per integer).
fn noise1(seed: u32, x: f32) -> f32 {
    let i = x.floor() as i32;
    let t = x - i as f32;
    let v = |k: i32| (hash2(seed, i + k, 0x51DE) >> 8) as f32 / (1u32 << 23) as f32 - 1.0;
    let (a, b, c, d) = (v(-1), v(0), v(1), v(2));
    let t2 = t * t;
    0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2 + (3.0 * (b - c) + d - a) * t2 * t).clamp(-2.0, 2.0) * 0.8
}

/// Centre line of the stream (z in cells) as a function of x: drawn from
/// the seed, a wide meander and a smaller one on it, kept clear of the
/// world's edges. See `small_world` for the test scenes.
pub fn stream_center_z(p: &GenParams, x: f32) -> f32 {
    let r = RES as f32;
    centre(p, x / r) * r
}

/// The same in 10 cm units. By a fall the river runs straight on to it.
fn centre(p: &GenParams, x: f32) -> f32 {
    if !runs(p) {
        return course(p, x);
    }
    let f = nearest(p, x);
    let d = x - f.x;
    let t = (d.abs() - STRAIGHT) / BENDS;
    if t >= 1.0 {
        return course(p, x);
    }
    // from standing still at the fall to the pace of x
    let t = t.max(0.0);
    let along = t * t * ((3.0 - 2.0 * t) * (STRAIGHT + BENDS) + (t - 1.0) * BENDS);
    course(p, f.x + along.copysign(d))
}

fn course(p: &GenParams, x: f32) -> f32 {
    let size_z = (p.chunks.z * CHUNK) as f32 / RES as f32;
    if small_world(p) {
        return size_z * 0.5 + 55.0 * (x / 110.0).sin() + 20.0 * (x / 47.0 + 1.3).sin();
    }
    if p.scene.woodland() {
        let bend = 53.0 * ((x - 214.0) / 64.0).sin() + 29.0 * noise1(p.seed ^ 0x5c1, x / 72.0);
        return size_z * 0.5 + bend + far_meander(p, x);
    }
    let z = size_z * 0.5 + 170.0 * noise1(p.seed ^ 0x5C0, x / 320.0) + 45.0 * noise1(p.seed ^ 0x5C1, x / 110.0);
    let margin = (size_z * 0.5 - 40.0).clamp(0.0, 170.0);
    z.clamp(size_z * 0.5 - margin, size_z * 0.5 + margin) + far_meander(p, x)
}

/// The middle of the valley the stream winds in: its course without the
/// small bends, all in 10 cm units.
pub(crate) fn valley_center_z(p: &GenParams, x: f32) -> f32 {
    (p.chunks.z * CHUNK) as f32 / RES as f32 * 0.5 + far_meander(p, x)
}

/// Beyond the world's ends (the distant land, see [`crate::far`]) the
/// stream swings wider. Exactly zero inside the world and for 5 m past its
/// ends, so the world's own terrain does not change.
fn far_meander(p: &GenParams, x: f32) -> f32 {
    let size_x = (p.chunks.x * CHUNK) as f32 / RES as f32;
    let out = (-x).max(x - size_x);
    if out <= 50.0 {
        return 0.0;
    }
    900.0 * ease((out - 50.0) / 1500.0) * noise1(p.seed ^ 0x5C5, x / 2200.0)
}

/// The stream's cross-section at `x` (10 cm units): bed half-width, and how
/// far the valley reaches on the −z and on the +z side. Both change slowly
/// along the stream and apart from each other: a shallow meadow bank on one
/// side, a steep one on the other.
fn section(p: &GenParams, x: f32) -> (f32, f32, f32) {
    if small_world(p) {
        return (26.0, 70.0, 70.0);
    }
    let u = |salt: u32, scale: f32| noise1(p.seed ^ salt, x / scale) * 0.5 + 0.5;
    if p.scene.woodland() {
        // Spring pools taper into shallow runs. Vary spacing without
        // introducing discontinuities where adjacent reaches meet.
        let phase = (x - 247.0) / 69.0 + 0.35 * noise1(p.seed ^ 0xbee, x / 130.0);
        let width = 7.0 + 4.0 * u(0x5c2, 42.0) + (27.0 + 14.0 * u(0x5c3, 173.0)) * phase.cos().powi(6);
        return (width, width + 45.0, width + 54.0);
    }
    let width = 26.0 * (0.8 + 0.4 * u(0x5C2, 250.0));
    let bank = |salt: u32| 42.0 + 70.0 * u(salt, 280.0);
    (width, bank(0x5C3), bank(0x5C4))
}

/// Has the river of this land a current and falls? The test scenes' stream
/// stands still.
pub(crate) fn runs(p: &GenParams) -> bool {
    p.scene.is_landscape() && !small_world(p)
}

/// What comes down the river, m³/s.
pub(crate) fn discharge(p: &GenParams) -> f32 {
    if p.scene.woodland() {
        2.2
    } else {
        3.2
    }
}

/// The level of pool `i`, 10 cm units: pool 0 is the one the world begins
/// by, the ones above it count up. Every third fall is a high one.
fn pool(p: &GenParams, i: i32) -> i32 {
    if i == 0 {
        return p.water_level;
    }
    let uneven = (hash2(p.seed ^ 0xFA11, i, 7) % 7) as i32 - 3;
    p.water_level + 20 * i + 24 * (i + 1).div_euclid(3).max(0) + uneven
}

/// Fall `k`, between the pools `k` and `k + 1`.
fn fall(p: &GenParams, k: i32) -> Fall {
    let vary = (hash2(p.seed ^ 0xFA11, k, 3) % 1024) as f32 / 1024.0 * VARIES;
    let x = if k >= 0 {
        (p.chunks.x * CHUNK / RES) as f32 + FIRST + k as f32 * REACH + if k == 0 { vary * 0.2 } else { vary }
    } else {
        -(FIRST + (-k - 1) as f32 * REACH + vary)
    };
    Fall { x, over: pool(p, k + 1), under: pool(p, k) }
}

/// The fall next to `x` (10 cm units).
fn nearest(p: &GenParams, x: f32) -> Fall {
    let size = (p.chunks.x * CHUNK / RES) as f32;
    let guess = if x > size * 0.5 { ((x - size - FIRST) / REACH).floor() as i32 } else { -1 - ((-x - FIRST) / REACH).floor() as i32 };
    let k = guess.clamp(-DOWN - 1, UP);
    let near = |k: &i32| (fall(p, *k).x - x).abs();
    let best = (k - 1..=k + 1).filter(|k| (-DOWN..UP).contains(k)).min_by(|a, b| near(a).total_cmp(&near(b)));
    fall(p, best.unwrap_or(k.clamp(-DOWN, UP - 1)))
}

/// The falls between `lo` and `hi` (x, 10 cm units).
pub fn falls(p: &GenParams, lo: f32, hi: f32) -> Vec<Fall> {
    if !runs(p) {
        return vec![];
    }
    let size = (p.chunks.x * CHUNK / RES) as f32;
    let first = ((lo - size - FIRST) / REACH).floor().max(-1.0) as i32 - DOWN;
    (first.max(-DOWN)..UP).map(|k| fall(p, k)).skip_while(|f| f.x < lo).take_while(|f| f.x <= hi).collect()
}

/// The river across one x (10 cm units).
#[derive(Clone, Copy, Debug)]
struct Course {
    zc: f32,
    /// How much a z distance shrinks across the river.
    across: f32,
    width: f32,
    bank_lo: f32,
    bank_hi: f32,
    /// Half the width of the water that runs.
    run: f32,
}

impl Course {
    fn new(p: &GenParams, x: f32, fall: Option<&Fall>) -> Self {
        // the distance taken across the stream (where it runs aslant, z
        // alone overstates it)
        let slope = if small_world(p) { 0.0 } else { (centre(p, x + 1.0) - centre(p, x - 1.0)) / 2.0 };
        let (width, bank_lo, bank_hi) = section(p, x);
        let mut run = (width * 0.8).max(NARROW);
        if p.scene.meadows() {
            // it leaves the landing its ground
            run += (NARROW - run) * (1.0 - ease(((x - crate::gen::LANDING_X).abs() - 50.0) / 60.0));
        }
        if let Some(f) = fall {
            run += (LEDGE - run) * ease(1.6 - (x - f.x).abs() / NEAR);
        }
        Self { zc: centre(p, x), across: 1.0 / (1.0 + slope * slope).sqrt(), width, bank_lo, bank_hi, run }
    }

    /// Where row `z` lies in the current: 0 in the middle, 1 and -1 at its
    /// sides. The water along the banks stands still.
    fn t(&self, z: f32) -> f32 {
        (z - self.zc) * self.across / (self.run - STILL)
    }
}

/// The 10 cm column at some x near a fall, and the river across its middle.
#[derive(Clone, Copy, Debug)]
struct Near {
    x: i32,
    middle: Course,
}

/// The stream across one x (all it takes from x alone, so a chunk works it
/// out once per row of columns): centre (10 cm units), how much a z
/// distance shrinks across the stream, bed half-width and both banks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamAt {
    pub(crate) zc: f32,
    pub(crate) across: f32,
    pub(crate) width: f32,
    pub(crate) bank_lo: f32,
    pub(crate) bank_hi: f32,
    seed: u32,
    /// What comes down the river, m³/s.
    discharge: f32,
    nominal: f32,
    /// None where the stream stands still.
    fall: Option<Fall>,
    /// x from the fall.
    x: f32,
    own: Course,
    near: Option<Near>,
}

/// The stream at `x` cells (the distant land samples between them).
pub(crate) fn stream_at(p: &GenParams, x: f32) -> StreamAt {
    let x = x / RES as f32;
    let fall = runs(p).then(|| nearest(p, x));
    let course = |x: f32| Course::new(p, x, fall.as_ref());
    let own = course(x);
    let near = fall.filter(|f| (x - f.x).abs() < NEAR).map(|_| {
        let c = x.floor();
        Near { x: c as i32, middle: course(c + 0.5) }
    });
    StreamAt {
        zc: own.zc,
        across: own.across,
        width: own.width,
        bank_lo: own.bank_lo,
        bank_hi: own.bank_hi,
        seed: p.seed,
        discharge: discharge(p),
        nominal: p.water_level as f32,
        fall,
        x: fall.map_or(0.0, |f| x - f.x),
        own,
        near,
    }
}

impl StreamAt {
    /// How far the ledge winds from its place at row `z`.
    fn winds(&self, z: f32) -> f32 {
        2.2 * noise1(self.seed ^ 0xFA12, z / 7.0)
    }

    /// How far the place is upstream of the fall.
    fn past(&self, z: f32) -> f32 {
        self.x + if self.x.abs() > SLOPE + 5.0 { 0.0 } else { self.winds(z) }
    }

    /// The first column upstream of the ledge in row `z`, all of it.
    fn ledge_at(&self, f: &Fall, z: f32) -> i32 {
        let z = z.floor();
        (f.x - self.winds(z).min(self.winds(z + 1.0))).ceil() as i32
    }

    /// Does the 10 cm column at row `z` lie upstream of the fall?
    fn column_over(&self, z: f32) -> bool {
        match (&self.near, &self.fall) {
            (Some(n), Some(f)) => n.x >= self.ledge_at(f, z),
            _ => self.x >= 0.0,
        }
    }

    /// The water's level in the column at row `z`, 10 cm units.
    pub(crate) fn level(&self, z: f32) -> f32 {
        match &self.fall {
            Some(f) => (if self.column_over(z) { f.over } else { f.under }) as f32,
            None => self.nominal,
        }
    }

    /// Is the ground at row `z` the rock of a ledge?
    pub(crate) fn ledge(&self, z: f32) -> bool {
        self.near.is_some() && {
            let past = self.past(z);
            let d = (z - self.zc).abs() * self.across;
            let ragged = 5.0 * noise1(self.seed ^ 0xFA13, (past + z) / 5.0);
            (-26.0..14.0).contains(&(past + ragged)) && d < self.own.run + 12.0 + ragged
        }
    }

    /// The most the river's level is over [`GenParams::water_level`] here.
    pub(crate) fn raised(&self) -> f32 {
        self.fall.map_or(0.0, |f| f.over as f32 - self.nominal)
    }

    /// Depth of the water on a ledge in the column at row `z`, in whole
    /// cells: it goes over as fast as its waves. None beside the river.
    fn on_ledge(&self, z: f32) -> Option<i32> {
        let n = self.near.as_ref()?;
        let z = z.floor();
        if (z + 0.5 - n.middle.zc).abs() * n.middle.across > n.middle.run {
            return None;
        }
        let t = n.middle.t(z + 0.5);
        // m²/s
        let q = 0.75 * (1.0 - t * t).max(0.0) * self.discharge / ((n.middle.run - STILL) * 0.1);
        let depth = (q / G.sqrt()).powf(2.0 / 3.0) / VOXEL_M;
        Some((depth.round() as i32).max(THIN))
    }

    /// The ground at row `z`, given its height `h` in a land whose water all
    /// stands at [`GenParams::water_level`]: the river's bed is dug and its
    /// ledges stand in it, the pools keep to their levels and the land goes
    /// up with them.
    pub(crate) fn lay(&self, z: f32, h: f32) -> f32 {
        let Some(f) = &self.fall else { return h };
        let run = self.own.run;
        let d = (z - self.zc).abs() * self.across;
        let t = d / run;
        let mut rel = h - self.nominal;
        rel += ((DEEP * (t * t - 1.0) - SHALLOW).min(rel) - rel) * ease((1.4 - t) / 0.3);
        let over = self.column_over(z);
        let past = self.past(z);
        let past = if over { past.max(0.0) } else { past.min(0.0) };
        let near = past.abs();
        if near < 160.0 {
            // dry land beside the river keeps the pools apart
            let dam = ease((d - run - 1.0) / 7.0) * ease((160.0 - near) / 60.0);
            rel += (rel.max(10.0) - rel) * dam;
        }
        if over && past < 50.0 {
            let ledge = match self.on_ledge(z) {
                Some(depth) => -depth as f32 / RES as f32,
                None => (0.6 + 0.6 * (d - run).max(0.0)).min(10.0),
            };
            let gone = ease((past - 7.0) / 40.0);
            rel = rel.max(ledge + (rel.min(ledge) - ledge) * gone);
        } else if !over && past > -50.0 && t < 1.25 {
            let hole = -17.0 * (1.0 - (t / 1.25).powi(2)) * ease((50.0 + past) / 25.0);
            rel = rel.min(hole);
        }
        let (over_l, under_l) = (f.over as f32, f.under as f32);
        let (level, land) = if over { (over_l, over_l) } else { (under_l, under_l + (over_l - under_l) * ease(1.0 + past / SLOPE)) };
        level + rel + (land - level) * ease(rel / 15.0)
    }

    /// The water in the air at row `z` as it looks from afar, in cells
    /// `cell` wide: the heights its body falls between and those of its
    /// white water, all in 10 cm units.
    pub(crate) fn veil(&self, z: f32, cell: f32) -> Option<[(f32, f32); 2]> {
        let f = self.fall?;
        let past = self.past(z);
        if !(-(LEAP as f32) - cell..0.0).contains(&past) {
            return None;
        }
        let depth = self.on_ledge(z)?;
        let speed = (G * depth as f32 * VOXEL_M).sqrt();
        let (sill, foot) = (f.over * RES - depth, f.under * RES);
        let nappe = Nappe { speed, down: 0.0, depth, sill, foot, heap: true };
        // (the nearest cell to the ledge has all of what falls beside it)
        let (near, far) = ((-past - 0.5 * cell).max(0.0) * RES as f32, (-past + 0.5 * cell) * RES as f32);
        let body = (nappe.body(far as i32).0, nappe.body(near as i32).1);
        let all = nappe.rows(near, far);
        let dm = |(lo, hi): (i32, i32)| (lo as f32 / RES as f32, hi as f32 / RES as f32);
        (all.1 > all.0).then(|| [if body.1 > body.0 { dm(body) } else { (0.0, 0.0) }, dm(all)])
    }

    /// May water fall through the air over the column at row `z`?
    pub(crate) fn below_ledge(&self, z: f32) -> bool {
        self.near.is_some() && (z - self.zc).abs() * self.across < self.own.run + LEAP as f32 && (-(LEAP as f32) - 6.0..3.0).contains(&self.past(z))
    }
}

/// The place of a line that is kept, with its x.
type Kept = Mutex<Option<(i32, StreamAt)>>;

/// The river by 10 cm columns: what runs from each to the next, and what
/// falls through the air past the ledges.
pub(crate) struct Columns {
    p: GenParams,
    /// What depends on x alone is asked for all along each line: the line at
    /// x is kept in place x modulo their number until another needs that.
    /// (One map for all of them had every thread wait for the others. And it
    /// was emptied when it was full, which the widest chart round the eye did
    /// to it at every row: 41 ms for one frame.)
    lines: Box<[Kept]>,
}

/// Lines kept for one chunk and what falls into it.
pub(crate) const LINES_OF_A_CHUNK: i32 = 64;
/// And for a simulation: more than the widest chart of its water has.
const LINES: i32 = 2 * crate::water::ACROSS * crate::water::SCALES[crate::water::SCALES.len() - 1];

impl Columns {
    pub(crate) fn new(p: &GenParams, kept: i32) -> Self {
        Self { p: p.clone(), lines: (0..kept).map(|_| Mutex::default()).collect() }
    }

    fn line(&self, x: i32) -> StreamAt {
        let place = &self.lines[x.rem_euclid(self.lines.len() as i32) as usize];
        let kept = || place.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, line)) = kept().filter(|k| k.0 == x) {
            return line;
        }
        let line = stream_at(&self.p, (x * RES) as f32);
        *kept() = Some((x, line));
        line
    }

    /// What of the river passes on the low side of the corner at row `z` of
    /// a line, units a tick.
    fn passed(line: &StreamAt, z: i32) -> i32 {
        let t = line.own.t(z as f32).clamp(-1.0, 1.0);
        (line.discharge * UNITS_PER_M3 * DT as f32 * (0.5 + 0.75 * (t - t * t * t / 3.0))).round() as i32
    }

    fn covers(line: &StreamAt, z: i32) -> bool {
        (z as f32 - line.zc).abs() * line.across <= line.own.run + 3.0
    }

    /// The layer over the still water in column (x, z) and how deep it is
    /// there, cells.
    fn bed(&self, (x, z): (i32, i32)) -> Option<(i32, i32)> {
        let (a, z) = (self.line(x), z as f32);
        if !Self::covers(&a, z as i32) {
            return None;
        }
        let cells = |h: f32| (h * RES as f32).round() as i32;
        let (top, floor) = (cells(a.level(z)), cells(a.lay(z + 0.5, a.nominal)));
        (top > floor).then_some((top, top - floor))
    }

    /// Units a tick from column (x, z) to the next one along `axis`, on the
    /// ground or over it in the air; None off the river.
    fn stream(&self, (x, z): (i32, i32), axis: usize) -> Option<i32> {
        let a = self.line(x);
        if !Self::covers(&a, z) {
            return None;
        }
        let b = self.line(x + 1);
        let far = Self::passed(&b, z + 1);
        // (it runs down along −x)
        Some(if axis == 0 { Self::passed(&b, z) - far } else { far - Self::passed(&a, z + 1) })
    }

    /// What falls through the air over column `c`. By a fall the river runs
    /// along −x to the unit, so that is the only way it goes over the ledge.
    pub(crate) fn veils(&self, (x, z): (i32, i32)) -> Option<Veil> {
        let (line, row) = (self.line(x), z as f32);
        if !line.below_ledge(row + 0.5) || line.column_over(row) {
            return None;
        }
        let off = line.ledge_at(&line.fall?, row) - x - 1;
        let ledge = self.line(x + off + 1);
        let units = -self.stream((x + off, z), 0)?;
        let (f, depth) = (ledge.fall?, ledge.on_ledge(row)?);
        if units <= 0 {
            return None;
        }
        let speed = units as f32 / UNITS_PER_M3 / DT as f32 / (depth * BRICK) as f32 / (VOXEL_M * VOXEL_M);
        let foot = f.under * RES;
        let sill = f.over * RES - depth;
        let reach = landing(speed, depth as f32, (sill - foot) as f32) as i32 / BRICK;
        (off <= reach + FRINGE).then_some(Veil { axis: 0, side: -1, off, reach, sill, speed, depth, foot, units })
    }

    /// Units a tick that run from column `c` to the next one along `axis`;
    /// None off the river. What falls past over their heads is not in it.
    pub(crate) fn flux(&self, c: (i32, i32), axis: usize) -> Option<i32> {
        let units = self.stream(c, axis)?;
        let over = if axis == 0 { self.veils((c.0 + 1, c.1)).filter(|v| v.off < v.reach) } else { None };
        Some(units + over.map_or(0, |v| v.units))
    }
}

/// The current of the river of `p` for the simulation.
pub fn current(p: &GenParams) -> Option<River> {
    runs(p).then(|| {
        let river = Arc::new(Columns::new(p, LINES));
        let (falls, beds) = (river.clone(), river.clone());
        River::new(move |c, axis| river.flux(c, axis), move |c| falls.veils(c).into_iter().collect(), move |c| beds.bed(c))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::far::FarLand;
    use crate::gen::Scene;
    use glam::IVec2;

    const RUNNING: [Scene; 6] = [Scene::Landscape, Scene::Highlands, Scene::Gorge, Scene::Wildwood, Scene::Vale, Scene::Alpine];

    fn land(scene: Scene, seed: u32) -> GenParams {
        GenParams { scene, seed, trees: false, bridge: false, ..GenParams::default() }
    }

    /// The falls start outside the box, lie well apart and step the pools
    /// up the valley.
    #[test]
    fn falls_step_the_pools_up_the_valley() {
        for seed in [1337, 7, 91, 2026] {
            let p = land(Scene::Alpine, seed);
            let all = falls(&p, -1e6, 1e6);
            assert_eq!(all.len() as i32, UP + DOWN);
            let size = (p.chunks.x * CHUNK / RES) as f32;
            assert!(all.iter().all(|f| f.x < -120.0 || f.x > size + 120.0));
            for w in all.windows(2) {
                assert!(w[1].x - w[0].x > 600.0 && w[0].over == w[1].under, "{w:?}");
            }
            for f in &all {
                let high = f.over - f.under;
                assert!((12..=60).contains(&high), "{f:?}");
                assert_eq!(nearest(&p, f.x + 200.0), *f);
                assert_eq!(nearest(&p, f.x - 200.0), *f);
            }
            println!("seed {seed}: {:?}", &all[..6]);
        }
    }

    /// What runs into a column runs out of it, to the unit, and all of the
    /// river goes through every cross-section.
    #[test]
    fn the_current_adds_up() {
        let p = land(Scene::Alpine, 1337);
        let f = falls(&p, 600.0, 1000.0)[0];
        let river = Columns::new(&p, LINES);
        let q = |x: i32, z: i32, axis: usize| river.stream((x, z), axis).unwrap_or(0);
        let whole = (discharge(&p) * UNITS_PER_M3 * DT as f32).round() as i32;
        for x in (f.x as i32 - 40..f.x as i32 + 40).chain(300..320) {
            let zc = centre(&p, x as f32) as i32;
            let mut sum = 0;
            for z in zc - 90..zc + 90 {
                assert_eq!(q(x - 1, z, 0) - q(x, z, 0) + q(x, z - 1, 1) - q(x, z, 1), 0, "({x}, {z})");
                sum += q(x, z, 0);
            }
            assert!((sum + whole).abs() <= 1, "{sum} of {whole} at {x}");
        }
        // What goes over the ledge is in the air until it comes down, and
        // no more runs under it than there was.
        let q = |x: i32, z: i32, axis: usize| river.flux((x, z), axis).unwrap_or(0);
        let mut down = 0;
        for x in f.x as i32 - 40..f.x as i32 + 40 {
            for z in centre(&p, f.x) as i32 - 60..centre(&p, f.x) as i32 + 60 {
                let v = river.veils((x, z));
                let lands = v.filter(|v| v.off == v.reach).map_or(0, |v| v.units);
                let leaves = river.veils((x - 1, z)).filter(|v| v.off == 0).map_or(0, |v| v.units);
                // (what comes off a ledge does not run into the column by it)
                let comes = if v.is_some_and(|v| v.off == 0) { 0 } else { -q(x, z, 0) };
                assert_eq!(comes + q(x - 1, z, 0) + lands + q(x, z - 1, 1) - q(x, z, 1), 0, "({x}, {z}) {v:?}");
                assert!(leaves == 0 || leaves == -q(x - 1, z, 0), "({x}, {z}) {leaves}");
                down += lands;
            }
        }
        assert!((down - whole).abs() <= 1, "{down} of {whole} comes down");
    }

    /// The widest chart round the eye finds every line kept at the second
    /// row, and however few are kept, what they say of the river is the same.
    #[test]
    fn lines_are_kept_for_the_widest_chart() {
        let p = land(Scene::Alpine, 1337);
        let f = falls(&p, 600.0, 1000.0)[0];
        let (all, few) = (Columns::new(&p, LINES), Columns::new(&p, 3));
        let wide = crate::water::ACROSS * crate::water::SCALES[2];
        let (from, zc) = (f.x as i32 - wide / 2, centre(&p, f.x) as i32);
        for x in from..from + wide {
            all.veils((x, zc));
        }
        let kept: std::collections::BTreeSet<i32> = all.lines.iter().filter_map(|l| l.lock().unwrap().map(|l| l.0)).collect();
        assert!((from..from + wide).all(|x| kept.contains(&x)));
        for (x, z) in (f.x as i32 - 40..f.x as i32 + 40).flat_map(|x| (zc - 20..zc + 20).map(move |z| (x, z))) {
            let of = |c: &Columns| format!("{:?} {:?} {:?} {:?}", c.bed((x, z)), c.flux((x, z), 0), c.flux((x, z), 1), c.veils((x, z)));
            assert_eq!(of(&all), of(&few), "({x}, {z})");
        }
    }

    /// The river runs in water deep enough for it, and no pool stands over
    /// open ground: only the ledges let water out, where the current goes
    /// over them.
    #[test]
    fn pools_are_held_by_their_banks() {
        const HALF: i32 = 150;
        for scene in RUNNING {
            for seed in [1337, 7, 91] {
                let p = land(scene, seed);
                let far = FarLand::new(&p).unwrap();
                let river = Columns::new(&p, LINES);
                for f in falls(&p, -1500.0, 2200.0) {
                    let o = IVec2::new(f.x as i32, centre(&p, f.x) as i32) - HALF;
                    let ground = far.heights(o, 2 * HALF as usize);
                    let streams: Vec<StreamAt> = (0..2 * HALF).map(|i| stream_at(&p, (o.x + i) as f32 * RES as f32)).collect();
                    // depth and level of the water in a column
                    let water = |x: i32, z: i32| {
                        let level = streams[(x - o.x) as usize].level(z as f32);
                        (level - ground[((x - o.x) + (z - o.y) * 2 * HALF) as usize], level)
                    };
                    let (mut lips, mut fastest) = (0, 0.0f32);
                    for x in o.x + HALF - 80..o.x + HALF + 80 {
                        for z in o.y..o.y + 2 * HALF - 1 {
                            for (axis, (nx, nz)) in [(0, (x + 1, z)), (1, (x, z + 1))] {
                                let (a, b) = (water(x, z), water(nx, nz));
                                let q = river.flux((x, z), axis).unwrap_or(0);
                                let place = || format!("{scene:?} {seed}, ({x}, {z}) axis {axis}: {q}, {a:?} {b:?} by {f:?}");
                                if a.1 == b.1 {
                                    let depth = a.0.min(b.0);
                                    if q != 0 {
                                        assert!(depth > 0.1, "runs over dry ground: {}", place());
                                        let u = q.abs() as f32 / UNITS_PER_M3 / DT as f32 / (0.01 * depth);
                                        fastest = fastest.max(u);
                                    }
                                    continue;
                                }
                                let (over, out) = if a.1 > b.1 { (a.0, q) } else { (b.0, -q) };
                                lips += i32::from(over > 0.1 && out > 0);
                                // (a corner of the ledge may have nothing to pour)
                                let ledge = over < 7.5 && (z as f32 - centre(&p, x as f32)).abs() < 60.0;
                                assert!(over <= 0.1 || out > 0 || ledge, "nothing holds the water: {}", place());
                            }
                        }
                    }
                    assert!((40..160).contains(&lips), "{lips} columns pour over {f:?}");
                    assert!(fastest < 2.5, "{fastest} m/s by {f:?}");
                }
            }
        }
    }
}
