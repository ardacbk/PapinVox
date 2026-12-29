//! Plain water, many openings at a time.
//!
//! Most of a flood runs over open land: no river was made there, nothing
//! falls or comes down, and no body has a hold on it. What [`super::flow`]
//! works out for any opening comes to a few sums there, without a single
//! question that sends one opening another way than the next. So they are
//! gathered into lots, whose sums a processor does several of at once.

use super::flow::{bed, carried, DEEP_M, DX, FASTEST, FILM, STEP};
use super::PART;
use crate::physics::GRAVITY_MS2 as G;
use crate::world::BRICK;
use crate::VOXEL_M;

/// The lesser and the greater of two numbers. (Neither is ever NaN here,
/// about which the ones of the library have to ask.)
#[inline]
fn lo(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline]
fn hi(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// One of the two columns beside an opening.
#[derive(Clone, Copy, Default)]
pub(crate) struct Beside {
    /// How high its water stands over the sill, cells (0: it does not).
    pub head: f32,
    /// 1 if there is any water in it, or else 0.
    pub wet: f32,
    /// Units a tick that come through its middle towards the opening, less
    /// than 0 where they go away from it, and their speed.
    pub comes: f32,
    pub pace: f32,
    /// Units that come in from across, and their speed along here.
    pub turned: f32,
    pub turned_u: f32,
}

/// An opening with plain water at both ends.
#[derive(Clone, Copy, Default)]
pub(crate) struct Opening {
    /// Speed of the water in it, m/s.
    pub u: f32,
    /// How high it is, cells, and how many lanes wide.
    pub open: f32,
    pub width: f32,
    /// The share of the room beside it that no body takes up.
    pub free: f32,
    /// Steps it takes the tick in.
    pub parts: f32,
    /// What the ground that shakes under it adds to its speed in a step, m/s.
    pub jolt: f32,
    pub a: Beside,
    pub b: Beside,
}

impl Opening {
    /// Its speed after a step, and the units that carries in a tick: what
    /// [`super::net::Edge::run`] makes of it.
    #[inline(always)]
    fn step(&self) -> (f32, i32) {
        let Self { u, open, width, free, parts, jolt, a, b } = *self;
        let step = STEP / parts;
        // the push of the level
        let deep = hi(a.head, b.head) * VOXEL_M / free;
        let pull = G * lo(DEEP_M / deep, 1.0) * (a.head - b.head) * (VOXEL_M / DX) * step;
        // what comes in, and the bed
        let mean = lo(hi(0.5 * (a.head + b.head), 0.5), open);
        let share = 0.5 / (mean * width * (BRICK * PART) as f32 * parts);
        let (qa, qb) = (hi(a.comes, 0.0), hi(b.comes, 0.0));
        let inflow = (qa + a.turned + (qb + b.turned)) * share;
        let brings = (qa * a.pace + a.turned * a.turned_u + (qb * b.pace + b.turned * b.turned_u)) * share;
        let v = (u + brings + pull + jolt) / (1.0 + inflow + bed(u, hi(mean * VOXEL_M, 0.004), step));
        // no faster than with all the energy it came with and falls by, and
        // over a weir at most the flow of its head
        let ran = |s: &Beside| hi(if s.comes > 0.0 { s.pace.abs() } else { 0.0 }, s.turned_u.abs());
        let came = hi(hi(ran(&a), ran(&b)), u.abs() + jolt.abs());
        let to_b = v > 0.0;
        let (up, down, wet) = (if to_b { a.head } else { b.head }, if to_b { b.head } else { a.head }, if to_b { a.wet } else { b.wet });
        let depth = lo(up, open);
        let fall = (came * came + 2.0 * G * VOXEL_M * hi(up - down, 0.0)).sqrt();
        let h = up * VOXEL_M + came * came / (2.0 * G);
        let over = 1.705 / VOXEL_M * h * h.sqrt() / hi(depth, FILM);
        let most = lo(if down >= 0.667 * up { fall } else { lo(fall, over) }, FASTEST);
        let v = lo(hi(v, -most), most);
        let v = if (up > FILM) & (wet > 0.0) { v } else { 0.0 };
        (v, carried(v, depth, width) as i32)
    }
}

/// Openings in a lot.
const MANY: usize = 64;

/// Openings that are worked out together, each of their numbers in a row of
/// its own.
pub(crate) struct Lot {
    /// Which they are.
    at: [u32; MANY],
    n: usize,
    own: [[f32; MANY]; 6],
    beside: [[[f32; MANY]; 6]; 2],
}

impl Lot {
    pub(crate) fn new() -> Self {
        Self { at: [0; MANY], n: 0, own: [[1.0; MANY]; 6], beside: [[[0.0; MANY]; 6]; 2] }
    }

    /// Take in opening `at`. Is the lot full now?
    #[inline]
    pub(crate) fn add(&mut self, at: u32, o: &Opening) -> bool {
        let i = self.n;
        self.at[i] = at;
        for (row, v) in self.own.iter_mut().zip([o.u, o.open, o.width, o.free, o.parts, o.jolt]) {
            row[i] = v;
        }
        for (rows, s) in self.beside.iter_mut().zip([&o.a, &o.b]) {
            for (row, v) in rows.iter_mut().zip([s.head, s.wet, s.comes, s.pace, s.turned, s.turned_u]) {
                row[i] = v;
            }
        }
        self.n += 1;
        self.n == MANY
    }

    /// Step all of them: `put` gets which it is, its speed and the units
    /// that carries in a tick. The lot is empty after that.
    pub(crate) fn step(&mut self, mut put: impl FnMut(u32, f32, i32)) {
        let n = std::mem::take(&mut self.n);
        if n == 0 {
            return;
        }
        let (mut u, mut q) = ([0.0; MANY], [0; MANY]);
        let side = |rows: &[[f32; MANY]; 6], i: usize| Beside {
            head: rows[0][i],
            wet: rows[1][i],
            comes: rows[2][i],
            pace: rows[3][i],
            turned: rows[4][i],
            turned_u: rows[5][i],
        };
        // (all of the rows: a loop that is as long every time is done
        // several at once)
        for i in 0..MANY {
            let o = &self.own;
            let (a, b) = (side(&self.beside[0], i), side(&self.beside[1], i));
            let o = Opening { u: o[0][i], open: o[1][i], width: o[2][i], free: o[3][i], parts: o[4][i], jolt: o[5][i], a, b };
            (u[i], q[i]) = o.step();
        }
        for i in 0..n {
            put(self.at[i], u[i], q[i]);
        }
    }
}
