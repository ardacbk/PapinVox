//! Natural caves: winding tunnels two to three metres across through the
//! rock under the ground, which open here and there in a hillside. Lengths
//! are in decimetres.
//!
//! A tunnel runs where two smooth noise fields are both near zero; a finer
//! third field roughs its walls. Tunnels keep two metres of rock over them
//! and narrow to nothing as they near it, except where a mouth lets them
//! break through; they lie only under land three metres or more over the
//! water and narrow to nothing as it falls, so no lake or stream meets one;
//! and they lie under some stretches of land and not others. Their floors
//! are strewn with gravel, with moss near the mouths.
//!
//! The fields are sampled on a lattice 40 cm apart fixed in the world and
//! blended between the samples. A blend stays between its samples, so a
//! block of the lattice whose samples all keep a field's sign past a
//! tunnel's radius holds no cave: most of the rock is passed over at the
//! cost of a few samples. In the blocks that are left the same holds of the
//! blend at the corners of each brick, and only the cells of the bricks
//! round a tunnel are looked at, eight side by side at once.

use crate::bits;
use crate::gen::GenParams;
use crate::material::blocks_ray;
use crate::material::ids::{GRAVEL, MOSS};
use crate::rng::{fbm, hash2, smoothstep, value_noise, value_noise3};
use crate::world::{Brick, Chunk, AIR, BRICK, CHUNK};
use crate::RES;
use glam::{IVec2, IVec3};

/// Tenths of a metre per unit of the tunnel fields.
const SCALE: f32 = 110.0;
/// A tunnel's squared radius, in field units.
const R2: f32 = 0.0042;
/// Amplitude of the wall roughness, in field units, and its size in 10 cm.
const ROUGH: f32 = 0.014;
const ROUGH_DM: f32 = 12.0;
/// Rock left over a tunnel, and the depth over which it narrows to nothing
/// above that, in 10 cm.
const COVER: f32 = 20.0;
const THIN: f32 = 14.0;
/// The deepest a tunnel goes under the ground, in 10 cm.
const DEEPEST: f32 = 110.0;
/// The ground over the water under which tunnels start, and under which
/// they are full width, in 10 cm.
const DRY: (f32, f32) = (30.0, 60.0);
/// Cells between the field samples.
const STEP: i32 = 4 * RES;
const _: () = assert!(CHUNK % STEP == 0);
/// Blocks of the lattice in a chunk, each way.
const BLOCKS: usize = (CHUNK / STEP) as usize;
/// The cells are looked at in cubes of so many, that lie in one block of the
/// lattice and in one brick.
const PART: usize = if STEP < BRICK { STEP } else { BRICK } as usize;
const SIDE: usize = CHUNK as usize;

const EIGHT: usize = BRICK as usize;

/// How wide the tunnels are under a piece of land.
#[derive(Clone, Copy)]
struct Bore {
    /// Where nothing narrows them, their squared radius.
    full: f32,
    /// The depth (10 cm) where they begin.
    cover: f32,
}

impl Bore {
    fn new(region: f32, mouth: f32) -> Self {
        Self { full: R2 * region, cover: COVER - mouth * (COVER + 10.0) }
    }

    /// The squared radius `depth` (10 cm) under the ground.
    #[inline(always)]
    fn at(&self, depth: f32) -> f32 {
        self.full * smoothstep(self.cover, self.cover + THIN, depth) * (1.0 - smoothstep(DEEPEST - 25.0, DEEPEST, depth))
    }

    /// The most of it between two depths: it grows and then goes down again.
    fn widest(&self, shallow: f32, deep: f32) -> f32 {
        match deep <= 0.0 || shallow >= DEEPEST {
            true => 0.0,
            false => self.at(deep.min(DEEPEST - 25.0).max(shallow)).max(self.at(deep)),
        }
    }
}

/// The land over a column of bricks that has caves under it.
struct Land {
    bore: Bore,
    /// The first air cell over its cells (by z, then x), how dry the land
    /// there is, and the lowest and the highest ground.
    ground: [[i32; EIGHT]; EIGHT],
    dry: [[f32; EIGHT]; EIGHT],
    lo: i32,
    hi: i32,
}

/// The caves under one column of chunks (see [`Caves::under`]).
pub struct Hollows {
    caves: Caves,
    /// Which one.
    at: IVec2,
    /// By brick columns, None where there is no cave.
    land: [Option<Land>; 16],
}

/// So much may a field round off differently in a corner than in a cell
/// next to it.
const CLOSE: f32 = 1e-5;

/// Between `u` and `v`.
#[inline(always)]
fn lerp(u: [f32; 2], v: [f32; 2], t: f32) -> [f32; 2] {
    [u[0] + (v[0] - u[0]) * t, u[1] + (v[1] - u[1]) * t]
}

/// The two fields at the corners of a block of the lattice (x fastest, then
/// y, then z).
struct Block([[f32; 2]; 8]);

impl Block {
    /// At `y` = 0 and 1 of it, over (`x`, `z`) in 0 to 1.
    #[inline(always)]
    fn planes(&self, x: f32, z: f32) -> [[f32; 2]; 2] {
        let f = &self.0;
        [0, 2].map(|y| lerp(lerp(f[y], f[y + 1], x), lerp(f[y + 4], f[y + 5], x), z))
    }

    /// Does a tunnel of radius `r` keep clear of the box from `lo` to `hi`
    /// (0 to 1)? A blend is at its least and its most in the corners.
    fn clear(&self, lo: [f32; 3], hi: [f32; 3], r: f32) -> bool {
        let mut least = [f32::MAX; 2];
        let mut most = [f32::MIN; 2];
        for (x, z) in [(lo[0], lo[2]), (hi[0], lo[2]), (lo[0], hi[2]), (hi[0], hi[2])] {
            let [p, q] = self.planes(x, z);
            for f in [lerp(p, q, lo[1]), lerp(p, q, hi[1])] {
                for k in 0..2 {
                    (least[k], most[k]) = (least[k].min(f[k]), most[k].max(f[k]));
                }
            }
        }
        (0..2).any(|k| least[k] > r + CLOSE || most[k] < -r - CLOSE)
    }
}

/// Cells open to a tunnel: a bit for each along x, by z and then y. There is
/// a row more than the chunk has, for the floor of its top.
type Open = [[u32; SIDE + 1]; SIDE];

impl Hollows {
    /// Carves the caves out of the chunk in row `cy` of the column. Bricks
    /// the caves leave as they were are not touched.
    pub fn carve(&self, cy: i32, chunk: &mut Chunk) {
        let o = IVec3::new(self.at.x, cy, self.at.y) * CHUNK;
        if o.y + CHUNK < self.caves.low || (chunk.is_collapsed() && matches!(chunk.brick(0), Brick::Empty)) {
            return;
        }
        // the widest a tunnel gets in the chunk (and the row over it)
        let depth = |cells: i32| cells as f32 / RES as f32;
        let widest = |l: &Land, y0: i32, y1: i32| l.bore.widest(depth(l.lo - y1), depth(l.hi - y0));
        let most = self.land.iter().flatten().map(|l| widest(l, o.y, o.y + CHUNK + 1)).fold(0.0, f32::max);
        if most <= 0.0 {
            return;
        }
        let mut open: Option<Box<Open>> = None;
        let first = o.div_euclid(IVec3::splat(STEP));
        let along = || 0..BLOCKS;
        for q in along().flat_map(|z| along().flat_map(move |y| along().map(move |x| [x, y, z]))) {
            let corner = |i: usize| IVec3::from([i & 1, i >> 1 & 1, i >> 2].map(|c| c as i32));
            let block = Block(std::array::from_fn(|i| self.caves.sample(first + IVec3::from(q.map(|c| c as i32)) + corner(i))));
            if block.clear([0.0; 3], [1.0; 3], most.sqrt()) {
                continue;
            }
            // (the top of the chunk is the top of its highest blocks)
            let over = usize::from(q[1] == BLOCKS - 1);
            let parts = STEP as usize / PART;
            for part in 0..parts.pow(3) {
                let at = [part % parts, part / parts % parts, part / parts / parts].map(|c| c * PART);
                let l: [usize; 3] = std::array::from_fn(|i| q[i] * STEP as usize + at[i]);
                let Some(land) = &self.land[l[0] / EIGHT + l[2] / EIGHT * 4] else { continue };
                let rows = PART + if at[1] + PART == STEP as usize { over } else { 0 };
                let y = o.y + l[1] as i32;
                let wide = widest(land, y, y + rows as i32);
                let share = |cells: usize| cells as f32 / STEP as f32;
                let (lo, hi) = (at.map(share), [at[0] + PART - 1, at[1] + rows - 1, at[2] + PART - 1].map(share));
                if wide <= 0.0 || block.clear(lo, hi, wide.sqrt()) {
                    continue;
                }
                let open = open.get_or_insert_with(|| Box::new([[0; SIDE + 1]; SIDE]));
                for z in 0..PART {
                    let (x0, lz) = (l[0] % EIGHT, (l[2] + z) % EIGHT);
                    let columns: [[[f32; 2]; 2]; PART] = std::array::from_fn(|x| block.planes(share(at[0] + x), share(at[2] + z)));
                    let ground: &[i32; PART] = land.ground[lz][x0..].first_chunk().expect("in a brick");
                    let dry: &[f32; PART] = land.dry[lz][x0..].first_chunk().expect("in a brick");
                    for ly in (0..rows).filter(|&ly| y + ly as i32 >= self.caves.low) {
                        let cells = open_cells(&columns, share(at[1] + ly), &land.bore, dry, ground, y + ly as i32);
                        open[l[2] + z][l[1] + ly] |= u32::from(cells) << l[0];
                    }
                }
            }
        }
        if let Some(open) = open {
            self.clear_out(o, &open, chunk);
        }
    }

    /// Take the `open` cells out of the chunk at `o`, and strew the floors.
    fn clear_out(&self, o: IVec3, open: &Open, chunk: &mut Chunk) {
        for slot in 0..64 {
            let b = [slot % 4, slot / 4 % 4, slot / 16].map(|c| c * EIGHT);
            let from = |up: usize| -> bits::Bits {
                std::array::from_fn(|z| u64::from_le_bytes(std::array::from_fn(|y| (open[b[2] + z][b[1] + y + up] >> b[0]) as u8)))
            };
            let brick = chunk.brick(slot);
            let rock = brick.bits_where(&blocks_ray);
            let gone = bits::and(&rock, &from(0));
            let floor = bits::less(&bits::and(&rock, &from(1)), &gone);
            if !bits::any(&gone) && !bits::any(&floor) {
                continue;
            }
            let mut cells = brick.cells_of(&bits::ALL);
            for c in bits::cells(gone) {
                cells[index(c)] = AIR;
            }
            let mut changed = bits::any(&gone);
            for c in bits::cells(floor) {
                // gravel, and moss where daylight reaches
                let p = o + IVec3::from(b.map(|c| c as i32)) + c;
                let h = hash2(self.caves.seed ^ 0xF1, p.x, p.z ^ (p.y << 12)) % 8;
                let land = self.land[slot % 4 + slot / 16 * 4].as_ref().expect("there is cave");
                let shallow = ((land.ground[c.z as usize][c.x as usize] - p.y) as f32 / RES as f32) < 45.0;
                let m = &mut cells[index(c)];
                let strewn = if shallow && h < 3 {
                    MOSS
                } else if h < 6 {
                    GRAVEL
                } else {
                    *m
                };
                changed |= strewn != *m;
                *m = strewn;
            }
            if changed {
                *chunk.brick_mut(slot) = Brick::of(&cells);
            }
        }
    }
}

/// The place of a cell of a brick.
fn index(c: IVec3) -> usize {
    (c.x + c.y * BRICK + c.z * BRICK * BRICK) as usize
}

/// Which cells of a row at height `y` are open, a bit each: `t` of the way
/// up between the fields of its `columns`, under `ground`. (A function by
/// itself, without a branch: the cells are done side by side.)
#[inline(never)]
fn open_cells(columns: &[[[f32; 2]; 2]; PART], t: f32, bore: &Bore, dry: &[f32; PART], ground: &[i32; PART], y: i32) -> u8 {
    let mut open = [false; PART];
    for x in 0..PART {
        let [a, b] = lerp(columns[x][0], columns[x][1], t);
        let w = dry[x] * bore.at((ground[x] - y) as f32 / RES as f32);
        open[x] = (a * a + b * b < w) & (y < ground[x]);
    }
    open.iter().rev().fold(0, |bits, &o| bits << 1 | u8::from(o))
}

/// The caves of one landscape.
#[derive(Clone, Copy, Debug)]
pub struct Caves {
    seed: u32,
    /// The lowest cell a tunnel opens.
    low: i32,
    /// The water's surface, in cells.
    water: i32,
}

impl Caves {
    /// The caves of `p`, None where it has none.
    pub fn new(p: &GenParams) -> Option<Self> {
        p.caves.then(|| Self { seed: p.seed ^ 0xCA7E_5EED, low: 10 * RES, water: p.wl() })
    }

    /// How much cave the land at cell column (`x`, `z`) has, 0 to 1: about
    /// one stretch of land in four has some.
    pub fn region(&self, x: i32, z: i32) -> f32 {
        let r = RES as f32;
        smoothstep(0.50, 0.58, fbm(self.seed ^ 0x51, x as f32 / r / 480.0, z as f32 / r / 480.0, 2))
    }

    /// How far a mouth opens at cell column (`x`, `z`), 0 to 1.
    fn mouth(&self, x: i32, z: i32) -> f32 {
        let r = RES as f32;
        smoothstep(0.66, 0.76, value_noise(self.seed ^ 0x77, x as f32 / r / 140.0, z as f32 / r / 140.0))
    }

    /// The two tunnel fields at lattice point `q` (cells `q * STEP`).
    fn sample(&self, q: IVec3) -> [f32; 2] {
        let c = (q * STEP).as_vec3() / RES as f32;
        let f = c / SCALE;
        let a = value_noise3(self.seed ^ 0xA1, f.x, f.y, f.z) - 0.5;
        let b = value_noise3(self.seed ^ 0xB2, f.x, f.y, f.z) - 0.5;
        let g = c / ROUGH_DM;
        let k = (value_noise3(self.seed ^ 0xC3, g.x, g.y, g.z) - 0.5) * 2.0 * ROUGH;
        [a + k, b - 0.7 * k]
    }

    /// How dry the land is under ground `ground` (cells), 0 to 1.
    fn dry(&self, ground: i32) -> f32 {
        smoothstep(DRY.0, DRY.1, (ground - self.water) as f32 / RES as f32)
    }

    /// The lowest chunk row of chunk column (`cx`, `cz`) that may hold cave,
    /// over ground no lower than `ground` cells; None where it has none.
    pub fn lowest(&self, cx: i32, cz: i32, ground: i32) -> Option<i32> {
        let o = IVec3::new(cx, 0, cz) * CHUNK + IVec3::splat(BRICK / 2);
        let any = (0..16).any(|i| self.region(o.x + (i % 4) * BRICK, o.z + (i / 4) * BRICK) > 0.0);
        let low = (ground - (DEEPEST * RES as f32) as i32).max(self.low);
        (any && ground > self.water).then(|| low.div_euclid(CHUNK))
    }

    /// The caves under chunk column (`cx`, `cz`), whose ground is
    /// `ground(lx, lz)`: the first air cell over each of its cell columns.
    /// None where there are none.
    pub fn under(&self, cx: i32, cz: i32, ground: impl Fn(usize, usize) -> i32) -> Option<Hollows> {
        let o = IVec2::new(cx, cz) * CHUNK;
        let land = std::array::from_fn(|k| {
            let (bx, bz) = (k % 4 * EIGHT, k / 4 * EIGHT);
            let (x, z) = (o.x + bx as i32 + BRICK / 2, o.y + bz as i32 + BRICK / 2);
            let region = self.region(x, z);
            if region <= 0.0 {
                return None;
            }
            let h: [[i32; EIGHT]; EIGHT] = std::array::from_fn(|lz| std::array::from_fn(|lx| ground(bx + lx, bz + lz)));
            let (lo, hi) = h.as_flattened().iter().fold((i32::MAX, i32::MIN), |(lo, hi), &g| (lo.min(g), hi.max(g)));
            (self.dry(hi) > 0.0).then(|| Land { bore: Bore::new(region, self.mouth(x, z)), dry: h.map(|row| row.map(|g| self.dry(g))), ground: h, lo, hi })
        });
        land.iter().any(Option::is_some).then_some(Hollows { caves: *self, at: IVec2::new(cx, cz), land })
    }

    /// Whether cell `p` is open under ground `ground`, from the fields alone
    /// (no block passed over): what [`Hollows::carve`] must agree with.
    #[cfg(test)]
    fn open_at(&self, p: IVec3, ground: i32) -> bool {
        if p.y < self.low || p.y >= ground {
            return false;
        }
        let s = STEP;
        let q = p.div_euclid(IVec3::splat(s));
        let t = (p - q * s).as_vec3() / s as f32;
        let plane = |dy: i32| {
            let row = |dz: i32| lerp(self.sample(q + IVec3::new(0, dy, dz)), self.sample(q + IVec3::new(1, dy, dz)), t.x);
            lerp(row(0), row(1), t.z)
        };
        let [a, b] = lerp(plane(0), plane(1), t.y);
        let k = p.div_euclid(IVec3::splat(BRICK)) * BRICK + IVec3::splat(BRICK / 2);
        let w = self.dry(ground) * Bore::new(self.region(k.x, k.z), self.mouth(k.x, k.z)).at((ground - p.y) as f32 / RES as f32);
        a * a + b * b < w
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::STONE;

    fn caves() -> (GenParams, Caves) {
        let p = GenParams { caves: true, ..Default::default() };
        let c = Caves::new(&p).unwrap();
        (p, c)
    }

    /// Rock under level ground, with its caves.
    fn carved(c: &Caves, k: IVec3, ground: i32) -> Chunk {
        let mut ch = Chunk::uniform(STONE);
        if let Some(under) = c.under(k.x, k.z, |_, _| ground) {
            under.carve(k.y, &mut ch);
        }
        ch
    }

    fn cave_land(c: &Caves) -> IVec3 {
        let at = (0..900).map(|i| IVec3::new((i % 30) * 64 * RES, 0, (i / 30) * 64 * RES)).find(|p| c.region(p.x, p.z) > 0.99);
        at.expect("cave land").div_euclid(IVec3::splat(CHUNK))
    }

    /// Tunnels are carved out of the rock of a cave region under high
    /// ground, and gravel lies on their floors; under low ground, by the
    /// water, or away from any region nothing is touched, and a world
    /// without caves has none.
    #[test]
    fn tunnels_wind_through_the_rock_under_high_ground() {
        let (p, c) = caves();
        let at = cave_land(&c);
        let ground = p.wl() + 120 * RES;
        let (mut open, mut floor) = (0, 0);
        // every other chunk of a block 13 m wide
        for cz in (0..32).step_by(2) {
            for cy in (0..64).step_by(2) {
                for cx in (0..32).step_by(2) {
                    let k = IVec3::new(at.x + cx, cy + 16, at.z + cz);
                    let ch = carved(&c, k, ground);
                    for i in 0..CHUNK * CHUNK * CHUNK {
                        let l = IVec3::new(i % CHUNK, i / CHUNK % CHUNK, i / CHUNK / CHUNK);
                        let y = k.y * CHUNK + l.y;
                        match ch.get(l) {
                            AIR => {
                                open += 1;
                                assert!(y >= 10 * RES && y < ground - 6 * RES, "an opening at {y}, ground {ground}");
                            }
                            GRAVEL | MOSS => floor += 1,
                            _ => {}
                        }
                    }
                }
            }
        }
        println!("{open} open cells, {floor} floor");
        assert!(open > 200_000, "tunnels: {open} cells");
        // (a floor is one cell thick: under tunnels 6 m high at most)
        assert!(floor * 60 * RES > open, "floors: {floor}");
        let none = (0..900)
            .map(|i| IVec3::new((i % 30) * 64, 0, (i / 30) * 64) * RES)
            .find(|p| (0..4).all(|k| c.region(p.x + k * 10 * RES, p.z + k * 10 * RES) == 0.0))
            .unwrap();
        for cy in 0..64 {
            let ch = carved(&c, IVec3::new(none.x / CHUNK, cy, none.z / CHUNK), ground);
            assert!(ch.is_collapsed(), "rock carved where there are no caves");
        }
        for cy in 0..64 {
            for cx in (0..64).step_by(3) {
                let ch = carved(&c, IVec3::new(at.x + cx, cy, at.z), p.wl() + 29 * RES);
                assert!(ch.is_collapsed(), "a cave under ground by the water");
            }
        }
        assert!(Caves::new(&GenParams::default()).is_none());
    }

    /// Carving a chunk gives the same cells as asking the fields about each
    /// cell alone: passing over the rock never misses a tunnel.
    #[test]
    fn passing_over_the_rock_misses_no_tunnel() {
        let (p, c) = caves();
        let ground = p.wl() + 60 * RES;
        // a tunnel, found from the fields, and the chunks round it
        let land = cave_land(&c) * CHUNK;
        let mut probe = (0..40 * 40 * 8).map(|i| land + IVec3::new(i % 40 * 5 * RES, p.wl() - 15 * RES + i / 1600 * 3 * RES, i / 40 % 40 * 5 * RES));
        let hit = probe.find(|&q| c.open_at(q, ground)).expect("a tunnel near");
        let (mut open, mut cells) = (0, 0);
        for k in 0..27 {
            let k = hit.div_euclid(IVec3::splat(CHUNK)) + IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1);
            let ch = carved(&c, k, ground);
            for i in (0..CHUNK * CHUNK * CHUNK).step_by(3) {
                let l = IVec3::new(i % CHUNK, i / CHUNK % CHUNK, i / CHUNK / CHUNK);
                let want = c.open_at(k * CHUNK + l, ground);
                let floor = matches!(ch.get(l), GRAVEL | MOSS);
                assert!(floor || (ch.get(l) == AIR) == want, "cell {}", k * CHUNK + l);
                open += want as usize;
                cells += 1;
            }
        }
        println!("{open} open of {cells} cells looked at");
        assert!(open > 100, "{open} open cells");
    }
}
