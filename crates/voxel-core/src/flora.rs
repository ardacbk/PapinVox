//! Plants and stones of the landscape.
//!
//! Five kinds of tree built from tapered limbs and ragged leaf clumps (oak,
//! pine, birch, blossoming cherry, autumn maple), bushes with berries,
//! mossy boulders, fallen logs with mushrooms, drifts of flowers, reeds and
//! cattails along the water. Everything is a list of shapes fixed
//! by the seed, placed in 10 cm units so the layout is the same at every
//! voxel size. Each chunk column draws the shapes that reach it, in list
//! order, so the result depends neither on threads nor on which chunks are
//! made.

use crate::gen::{column, GenParams};
use crate::material::ids::*;
use crate::rng::{fbm, hash2, value_noise, Rng};
use crate::world::{Chunk, MaterialId, CHUNK};
use glam::{IVec3, Vec3};
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug)]
enum Shape {
    /// Tapered capsule from `a` (radius `ra`) to `b` (radius `rb`).
    Limb {
        a: Vec3,
        b: Vec3,
        ra: f32,
        rb: f32,
    },
    /// Ellipsoid with a ragged edge (`rough` 0..0.6 of the radius eaten by
    /// noise); `dome` keeps only the part above the centre.
    Blob {
        c: Vec3,
        r: Vec3,
        rough: f32,
        dome: bool,
    },
    Cell(IVec3),
}

/// How a shape writes: `Solid` replaces anything (wood, stone: roots and
/// boulders sink into the ground), `Fill` only fills air (leaves, flowers).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    Solid,
    Fill,
}

/// A second material on part of a shape.
#[derive(Clone, Copy, Debug)]
enum Extra {
    None,
    /// Single cells of the outer shell (berries), this share of them.
    Speckle(MaterialId, f32),
    /// Patches on the upper side (moss), where noise is over the threshold.
    Cover(MaterialId, f32),
}

#[derive(Clone, Copy, Debug)]
struct Prim {
    shape: Shape,
    mat: MaterialId,
    rule: Rule,
    extra: Extra,
    seed: u32,
    lo: IVec3,
    hi: IVec3,
}

/// The landscape's decoration: shapes and, per chunk column, the shapes
/// reaching it (in list order).
pub struct Flora {
    prims: Vec<Prim>,
    cols: Vec<Vec<u32>>,
    nx: i32,
    /// Number of trees of each kind: oak, pine, birch, cherry, maple.
    pub trees: [usize; 5],
    /// Toadstool clusters under trees (global cells), for the stills.
    pub toadstools: Vec<Vec3>,
}

#[inline]
fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// 3D value noise in 0..1.
fn noise3(seed: u32, p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let s = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
    let h = |dx: i32, dy: i32, dz: i32| unit(hash2(seed ^ ((z + dz) as u32).wrapping_mul(0x9E37_79B1), x + dx, y + dy));
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(h(0, 0, 0), h(1, 0, 0), s.x);
    let x10 = lerp(h(0, 1, 0), h(1, 1, 0), s.x);
    let x01 = lerp(h(0, 0, 1), h(1, 0, 1), s.x);
    let x11 = lerp(h(0, 1, 1), h(1, 1, 1), s.x);
    lerp(lerp(x00, x10, s.y), lerp(x01, x11, s.y), s.z)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Shapes being collected, with the scale (cells per metre).
struct Builder {
    prims: Vec<Prim>,
    m: f32,
    seed: u32,
}

impl Builder {
    fn push(&mut self, shape: Shape, mat: MaterialId, rule: Rule, extra: Extra) {
        let (lo, hi) = match shape {
            Shape::Limb { a, b, ra, rb } => {
                let r = ra.max(rb).max(MIN_LIMB_R) + 1.0;
                ((a.min(b) - Vec3::splat(r)).floor().as_ivec3(), (a.max(b) + Vec3::splat(r)).ceil().as_ivec3())
            }
            Shape::Blob { c, r, .. } => ((c - r - Vec3::ONE).floor().as_ivec3(), (c + r + Vec3::ONE).ceil().as_ivec3()),
            Shape::Cell(p) => (p, p + IVec3::ONE),
        };
        self.seed = self.seed.wrapping_add(0x9E37_79B9);
        self.prims.push(Prim { shape, mat, rule, extra, seed: self.seed, lo, hi });
    }

    /// Branch or trunk: lengths in cells.
    fn limb(&mut self, a: Vec3, b: Vec3, ra: f32, rb: f32, mat: MaterialId) {
        self.push(Shape::Limb { a, b, ra, rb }, mat, Rule::Solid, Extra::None);
    }

    fn leaves(&mut self, c: Vec3, r: Vec3, mat: MaterialId) {
        let r = r.max(Vec3::splat(0.8));
        self.push(Shape::Blob { c, r, rough: 0.5, dome: false }, mat, Rule::Fill, Extra::None);
    }

    fn cell(&mut self, p: IVec3, mat: MaterialId) {
        self.push(Shape::Cell(p), mat, Rule::Fill, Extra::None);
    }
}

/// A direction from azimuth and elevation (radians).
fn dir(az: f32, el: f32) -> Vec3 {
    Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos())
}

fn range(rng: &mut Rng, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * rng.f32()
}

/// Broad-leaved tree: a flared trunk with roots, limbs that fork, clumps of
/// leaves at the twig ends. `maple` is smaller and rounder.
fn oak(b: &mut Builder, rng: &mut Rng, base: Vec3, leaf: MaterialId, maple: bool, woods: f32) {
    let m = b.m;
    let up = Vec3::Y;
    let h = (if maple { range(rng, 1.3, 1.8) } else { range(rng, 1.6, 2.4) } + woods * 1.1) * m;
    let r0 = if maple { range(rng, 0.13, 0.17) } else { range(rng, 0.17, 0.24) } * m;
    let lean_az = rng.f32() * TAU;
    let lean = dir(lean_az, 0.0) * range(rng, 0.05, 0.3) * m;
    let mid = base + up * h * 0.55 + lean * 0.35 + dir(rng.f32() * TAU, 0.0) * 0.06 * m;
    let top = base + up * h + lean;
    b.limb(base - up * 0.3 * m, mid, r0, r0 * 0.82, LOG);
    b.limb(mid, top, r0 * 0.82, r0 * 0.66, LOG);
    // roots spreading over the ground
    let roots = 4 + (rng.next_u32() % 3) as usize;
    let az0 = rng.f32() * TAU;
    for i in 0..roots {
        let az = az0 + i as f32 * TAU / roots as f32 + range(rng, -0.3, 0.3);
        let end = base + dir(az, 0.0) * range(rng, 0.45, 0.8) * m - up * 0.1 * m;
        b.limb(base + up * 0.18 * m, end, r0 * 0.55, 0.03 * m, LOG);
    }
    // limbs, each forking into twigs that end in clumps of leaves
    let limbs = 3 + (rng.next_u32() % 2) as usize;
    let az0 = rng.f32() * TAU;
    let spread = if maple { 0.75 } else { 1.0 };
    for i in 0..limbs {
        let az = az0 + i as f32 * TAU / limbs as f32 + range(rng, -0.35, 0.35);
        let el = range(rng, 0.6, 1.05);
        let len = range(rng, 1.0, 1.6) * m * spread;
        let start = top - up * range(rng, 0.0, 0.3) * m;
        let end = start + dir(az, el) * len;
        b.limb(start, end, r0 * 0.6, r0 * 0.3, LOG);
        let fork = start + (end - start) * 0.6;
        for s in [-1.0f32, 1.0] {
            let taz = az + s * range(rng, 0.5, 1.0);
            let tel = el + range(rng, -0.2, 0.25);
            let tl = range(rng, 0.55, 0.95) * m * spread;
            let tend = fork + dir(taz, tel) * tl;
            b.limb(fork, tend, r0 * 0.28, 0.025 * m, LOG);
            let cr = range(rng, 0.55, 0.85) * m * spread;
            b.leaves(tend + up * 0.1 * m, Vec3::new(cr, cr * 0.7, cr), leaf);
        }
        let cr = range(rng, 0.65, 0.95) * m * spread;
        b.leaves(end + up * 0.15 * m, Vec3::new(cr, cr * 0.72, cr), leaf);
    }
    let cr = range(rng, 0.8, 1.0) * m * spread;
    b.leaves(top + up * 0.75 * m, Vec3::new(cr, cr * 0.8, cr), leaf);
}

/// Conifer: a straight trunk, tiers of drooping branches with flat sprays of
/// needles, narrowing to a spike.
fn pine(b: &mut Builder, rng: &mut Rng, base: Vec3, woods: f32) {
    let m = b.m;
    let up = Vec3::Y;
    let h = range(rng, 5.5, 8.5) * m;
    let r0 = range(rng, 0.15, 0.21) * m;
    let tip = base + up * h + dir(rng.f32() * TAU, 0.0) * 0.12 * m;
    b.limb(base - up * 0.3 * m, base + up * h * 0.5, r0, r0 * 0.6, BARK_PINE);
    b.limb(base + up * h * 0.5, tip, r0 * 0.6, 0.03 * m, BARK_PINE);
    let y0 = h * range(rng, 0.22, 0.32) + woods * 1.4 * m;
    let rmax = range(rng, 1.3, 1.8) * m;
    let mut y = y0;
    let mut tier_az = rng.f32() * TAU;
    while y < h - 0.35 * m {
        let f = (y - y0) / (h - y0);
        let rt = rmax * (1.0 - f).powf(0.9) + 0.22 * m;
        let at = base + (tip - base) * (y / h);
        let n = 5 + (rng.next_u32() % 4) as usize;
        for i in 0..n {
            if rng.f32() < 0.15 {
                continue; // a gap in the whorl
            }
            let az = tier_az + i as f32 * TAU / n as f32 + range(rng, -0.35, 0.35);
            let len = rt * range(rng, 0.55, 1.0);
            // rises a little from the trunk, then droops towards the tip
            let elbow = at + dir(az, 0.25) * len * 0.45;
            let end = at + dir(az, 0.0) * len - up * len * range(rng, 0.15, 0.4);
            b.limb(at, elbow, 0.035 * m, 0.022 * m, BARK_PINE);
            b.limb(elbow, end, 0.022 * m, 0.01 * m, BARK_PINE);
            for (t, w) in [(0.35f32, 0.3f32), (0.65, 0.34), (0.95, 0.26)] {
                let c = if t < 0.45 { at + (elbow - at) * (t / 0.45) } else { elbow + (end - elbow) * ((t - 0.45) / 0.55) };
                let s = (len * w).max(0.16 * m);
                b.leaves(c - up * 0.03 * m, Vec3::new(s, range(rng, 0.1, 0.17) * m, s), LEAVES_PINE);
            }
        }
        b.leaves(at, Vec3::new(rt * 0.35, 0.2 * m, rt * 0.35), LEAVES_PINE);
        tier_az += range(rng, 0.5, 1.4);
        y += range(rng, 0.3, 0.6) * m;
    }
    b.leaves(tip - up * 0.25 * m, Vec3::new(0.24, 0.45, 0.24) * m, LEAVES_PINE);
}

/// Birch: one to three slender white stems leaning apart, thin upward twigs
/// and small loose clumps of light leaves.
fn birch(b: &mut Builder, rng: &mut Rng, base: Vec3, woods: f32) {
    let m = b.m;
    let up = Vec3::Y;
    let stems = if rng.f32() < 0.5 { 1 } else { 2 + (rng.next_u32() % 2) as usize };
    let az0 = rng.f32() * TAU;
    for s in 0..stems {
        let az = az0 + s as f32 * TAU / stems as f32;
        let tilt = if stems == 1 { range(rng, 0.0, 0.08) } else { range(rng, 0.1, 0.22) };
        let h = range(rng, 3.4, 5.0) * m;
        let r0 = range(rng, 0.075, 0.1) * m;
        let foot = base + dir(az, 0.0) * 0.06 * m * (stems > 1) as i32 as f32;
        let d = (up + dir(az, 0.0) * tilt).normalize();
        let kink = foot + d * h * 0.5 + dir(rng.f32() * TAU, 0.0) * 0.07 * m;
        let top = kink + (d + dir(rng.f32() * TAU, 0.0) * 0.06).normalize() * h * 0.5;
        b.limb(foot - up * 0.25 * m, kink, r0, r0 * 0.72, BARK_BIRCH);
        b.limb(kink, top, r0 * 0.72, 0.022 * m, BARK_BIRCH);
        let twigs = 8 + (rng.next_u32() % 5) as usize;
        for i in 0..twigs {
            let t = range(rng, 0.35 + 0.25 * woods, 0.97);
            let at = if t < 0.5 { foot + (kink - foot) * (t / 0.5) } else { kink + (top - kink) * ((t - 0.5) / 0.5) };
            let taz = rng.f32() * TAU + i as f32;
            let len = range(rng, 0.4, 0.9) * m * (1.2 - t * 0.5);
            let end = at + dir(taz, range(rng, 0.3, 0.8)) * len;
            b.limb(at, end, 0.02 * m, 0.008 * m, BARK_BIRCH);
            // hanging sprays of small leaves along the twig and below its tip
            for k in 0..3 {
                let c = at + (end - at) * (0.45 + 0.3 * k as f32) - up * range(rng, 0.0, 0.25) * m;
                let cr = range(rng, 0.16, 0.3) * m;
                b.push(Shape::Blob { c, r: Vec3::new(cr, cr * 1.3, cr), rough: 0.6, dome: false }, LEAVES_BIRCH, Rule::Fill, Extra::None);
            }
        }
        let cr = range(rng, 0.25, 0.35) * m;
        b.push(Shape::Blob { c: top, r: Vec3::new(cr, cr * 1.4, cr), rough: 0.6, dome: false }, LEAVES_BIRCH, Rule::Fill, Extra::None);
    }
}

/// Blossoming cherry: a short leaning trunk, long nearly level limbs, wide
/// flat clouds of blossom; petals on the ground around it.
fn cherry(b: &mut Builder, rng: &mut Rng, base: Vec3, woods: f32) {
    let m = b.m;
    let up = Vec3::Y;
    let h = (range(rng, 1.0, 1.4) + woods * 1.1) * m;
    let r0 = range(rng, 0.13, 0.17) * m;
    let lean = dir(rng.f32() * TAU, 0.0) * range(rng, 0.25, 0.45) * m;
    let top = base + up * h + lean;
    b.limb(base - up * 0.3 * m, base + up * h * 0.5 + lean * 0.2, r0, r0 * 0.85, LOG);
    b.limb(base + up * h * 0.5 + lean * 0.2, top, r0 * 0.85, r0 * 0.7, LOG);
    let limbs = 3 + (rng.next_u32() % 2) as usize;
    let az0 = rng.f32() * TAU;
    for i in 0..limbs {
        let az = az0 + i as f32 * TAU / limbs as f32 + range(rng, -0.3, 0.3);
        let el = range(rng, 0.25, 0.55);
        let len = range(rng, 1.3, 1.9) * m;
        let end = top + dir(az, el) * len;
        b.limb(top, end, r0 * 0.6, r0 * 0.22, LOG);
        for t in [0.45f32, 0.75, 1.0] {
            let at = top + (end - top) * t;
            let off = dir(az + range(rng, -1.2, 1.2), range(rng, 0.2, 0.6)) * range(rng, 0.25, 0.5) * m;
            if t < 1.0 {
                b.limb(at, at + off, r0 * 0.2, 0.02 * m, LOG);
            }
            let cr = range(rng, 0.5, 0.8) * m;
            b.leaves(at + off + up * range(rng, 0.05, 0.3) * m, Vec3::new(cr, cr * range(rng, 0.6, 0.8), cr), LEAVES_PINK);
        }
    }
    let cr = range(rng, 0.7, 0.9) * m;
    b.leaves(top + up * 0.4 * m, Vec3::new(cr, cr * 0.7, cr), LEAVES_PINK);
}

/// Low shrub of a few clumps; some carry berries.
fn bush(b: &mut Builder, rng: &mut Rng, base: Vec3) {
    let m = b.m;
    let leaf = if rng.f32() < 0.6 { LEAVES } else { LEAVES_BIRCH };
    let berries = rng.f32() < 0.45;
    let n = 2 + (rng.next_u32() % 3) as usize;
    for _ in 0..n {
        let off = dir(rng.f32() * TAU, 0.0) * range(rng, 0.0, 0.35) * m;
        let r = range(rng, 0.3, 0.55) * m;
        let c = base + off + Vec3::Y * r * 0.45;
        let extra = if berries { Extra::Speckle(BERRY, 0.035) } else { Extra::None };
        b.push(Shape::Blob { c, r: Vec3::new(r, r * 0.75, r), rough: 0.45, dome: false }, leaf, Rule::Fill, extra);
    }
}

/// Boulder of one to three lumps, half sunk, moss on top.
fn boulder(b: &mut Builder, rng: &mut Rng, base: Vec3, big: f32) {
    let m = b.m;
    let n = 1 + (rng.next_u32() % 3) as usize;
    let mossy = rng.f32() < 0.75;
    for i in 0..n {
        let r = range(rng, 0.25, 0.7) * m * big * if i == 0 { 1.0 } else { 0.6 };
        let off = dir(rng.f32() * TAU, 0.0) * r * 0.6 * (i > 0) as i32 as f32;
        let ry = r * range(rng, 0.55, 0.8);
        let c = base + off - Vec3::Y * ry * 0.25;
        let extra = if mossy { Extra::Cover(MOSS, 0.48) } else { Extra::None };
        b.push(Shape::Blob { c, r: Vec3::new(r, ry, r * range(rng, 0.8, 1.2)), rough: 0.22, dome: false }, STONE, Rule::Solid, extra);
    }
}

/// Toadstools: a stem and a red dome with white spots (the recipe).
fn mushrooms(b: &mut Builder, rng: &mut Rng, p: &GenParams, at: Vec3, count: usize) {
    let m = b.m;
    for _ in 0..count {
        let q = at + dir(rng.f32() * TAU, 0.0) * range(rng, 0.0, 0.25) * m;
        let ground = column(p, q.x as i32, q.z as i32).0 as f32;
        let h = range(rng, 0.07, 0.15) * m;
        let foot = Vec3::new(q.x, ground, q.z);
        let top = foot + Vec3::Y * h;
        b.push(Shape::Limb { a: foot, b: top, ra: 0.022 * m, rb: 0.016 * m }, MUSHROOM_STEM, Rule::Fill, Extra::None);
        let cr = range(rng, 0.045, 0.08) * m;
        b.push(Shape::Blob { c: top - Vec3::Y * 0.01 * m, r: Vec3::new(cr, cr * 0.75, cr), rough: 0.0, dome: true }, MUSHROOM_CAP, Rule::Fill, Extra::None);
    }
}

/// A fallen trunk lying on the ground, mossy on top, a broken branch stub.
fn fallen_log(b: &mut Builder, rng: &mut Rng, p: &GenParams, base: Vec3) {
    let m = b.m;
    let az = rng.f32() * TAU;
    let len = range(rng, 1.6, 2.8) * m;
    let r = range(rng, 0.13, 0.19) * m;
    let ends = [base - dir(az, 0.0) * len * 0.5, base + dir(az, 0.0) * len * 0.5];
    let [a, c] = ends.map(|e| Vec3::new(e.x, column(p, e.x as i32, e.z as i32).0 as f32 + r * 0.75, e.z));
    b.push(Shape::Limb { a, b: c, ra: r, rb: r * 0.85 }, LOG, Rule::Solid, Extra::Cover(MOSS, 0.42));
    let at = a + (c - a) * range(rng, 0.3, 0.7);
    b.limb(at, at + dir(az + 1.4, 0.5) * 0.35 * m, r * 0.35, 0.03 * m, LOG);
    let side = dir(az + TAU / 4.0, 0.0) * r * 1.4;
    let n = 2 + (rng.next_u32() % 4) as usize;
    mushrooms(b, rng, p, at + side, n);
}

/// One flower: a stem and a head of its kind (0..6).
fn flower(b: &mut Builder, rng: &mut Rng, foot: Vec3, kind: u32) {
    let m = b.m;
    let h = range(rng, 0.12, 0.3) * m;
    let top = foot + Vec3::new(range(rng, -0.02, 0.02) * m, h, range(rng, -0.02, 0.02) * m);
    b.push(Shape::Limb { a: foot, b: top, ra: 0.006 * m, rb: 0.006 * m }, STEM, Rule::Fill, Extra::None);
    let pr = range(rng, 0.035, 0.055) * m;
    let head = |b: &mut Builder, mat: MaterialId, centre: Option<MaterialId>| {
        // at least a cell thick, so the head always meets the stem
        b.push(Shape::Blob { c: top, r: Vec3::new(pr, (0.012 * m).max(0.75), pr), rough: 0.25, dome: false }, mat, Rule::Fill, Extra::None);
        if let Some(cm) = centre {
            b.push(Shape::Cell((top + Vec3::Y * 0.5).floor().as_ivec3()), cm, Rule::Solid, Extra::None);
        }
    };
    match kind {
        0 => head(b, FLOWER_WHITE, Some(FLOWER_YELLOW)), // daisy
        1 => head(b, FLOWER_YELLOW, None),               // buttercup
        2 => head(b, FLOWER_RED, Some(FLOWER_DARK)),     // poppy
        3 => head(b, FLOWER_BLUE, Some(FLOWER_WHITE)),   // cornflower
        4 => {
            // lavender: a purple spike
            b.push(
                Shape::Limb { a: top - Vec3::Y * 0.05 * m, b: top + Vec3::Y * 0.03 * m, ra: 0.014 * m, rb: 0.008 * m },
                FLOWER_PURPLE,
                Rule::Fill,
                Extra::None,
            );
        }
        _ => head(b, FLOWER_PINK, Some(FLOWER_CENTRE)),
    }
}

/// Reed in or by the water; some carry a cattail.
fn reed(b: &mut Builder, rng: &mut Rng, foot: Vec3) {
    let m = b.m;
    let h = range(rng, 0.6, 1.15) * m;
    let lean = dir(rng.f32() * TAU, 0.0) * range(rng, 0.02, 0.12) * m;
    let top = foot + Vec3::Y * h + lean;
    b.limb(foot - Vec3::Y * 0.1 * m, top, 0.012 * m, 0.006 * m, REED);
    if rng.f32() < 0.35 {
        let d = (top - foot).normalize();
        let a = top - d * 0.2 * m;
        b.limb(a, a + d * 0.13 * m, 0.024 * m, 0.022 * m, CATTAIL);
    }
    // a blade leaning out
    let blade = foot + (top - foot) * 0.2; // on the stalk's axis
    b.limb(blade, blade + dir(rng.f32() * TAU, range(rng, 0.9, 1.2)) * h * 0.6, 0.008 * m, 0.004 * m, REED);
}

/// Everything, in a fixed order. `avoid` keeps trees, rocks and logs out of
/// a box (the bridge), x0..x1 × z0..z1 in cells.
pub fn build(p: &GenParams, avoid: Option<(i32, i32, i32, i32)>) -> Flora {
    let r = p.res;
    let rf = r as f32;
    let size = p.chunks * CHUNK / r; // 10 cm units
    let mut b = Builder { prims: vec![], m: 10.0 * rf, seed: p.seed.wrapping_mul(0x2545_F491) };
    let wl = p.wl();
    // woodland where this is high, meadow where it is low (22 m features)
    let forest = |x: f32, z: f32| fbm(p.seed ^ 0xF0E5, x / 220.0, z / 220.0, 3);
    let blocked =
        |x: i32, z: i32, margin: i32| avoid.is_some_and(|(x0, x1, z0, z1)| x >= x0 - margin && x < x1 + margin && z >= z0 - margin && z < z1 + margin);
    // a point of a jittered grid of `g` (10 cm units): cells, and its RNG
    let slot = |salt: u32, gx: i32, gz: i32, g: i32| {
        let mut rng = Rng::new(hash2(p.seed ^ salt, gx, gz) as u64 | ((salt as u64) << 32));
        let x = (gx * g) as f32 + g as f32 * range(&mut rng, 0.1, 0.9);
        let z = (gz * g) as f32 + g as f32 * range(&mut rng, 0.1, 0.9);
        (x, z, rng)
    };
    let cell_xz = |x: f32, z: f32| ((x * rf) as i32, (z * rf) as i32);
    let mut trees = [0usize; 5];
    let mut toadstools = vec![];

    // trees
    let g = 26;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z, mut rng) = slot(0x7EE5, gx, gz, g);
            let f = forest(x, z);
            if rng.f32() > smoothstep(0.42, 0.66, f) * 0.75 + 0.03 {
                continue;
            }
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            if top != GRASS || ground <= wl + 6 * r || blocked(cx, cz, 25 * r) {
                continue;
            }
            let base = Vec3::new(cx as f32 + 0.5, ground as f32, cz as f32 + 0.5);
            // inside the woods trees shed their low branches: taller trunks,
            // crowns above head height; out in the open they stay low and wide
            let woods = smoothstep(0.5, 0.68, f);
            let kind = fbm(p.seed ^ 0x5EC, x / 160.0, z / 160.0, 2);
            let high = ground as f32 / rf > 165.0;
            let k = if (high && rng.f32() < 0.55) || rng.f32() < 0.06 {
                1
            } else if kind < 0.42 {
                2
            } else if kind > 0.6 {
                if rng.f32() < 0.5 {
                    3
                } else {
                    4
                }
            } else {
                0
            };
            trees[k] += 1;
            match k {
                0 => oak(&mut b, &mut rng, base, LEAVES, false, woods),
                1 => pine(&mut b, &mut rng, base, woods),
                2 => birch(&mut b, &mut rng, base, woods),
                3 => cherry(&mut b, &mut rng, base, woods),
                _ => {
                    let leaf = if rng.f32() < 0.6 { LEAVES_AUTUMN } else { LEAVES_COPPER };
                    oak(&mut b, &mut rng, base, leaf, true, woods)
                }
            }
            // fallen petals and leaves around blossom and autumn trees
            if k >= 3 {
                let mat = if k == 3 { LEAVES_PINK } else { LEAVES_AUTUMN };
                let n = (if k == 3 { 900.0 } else { 500.0 } * rf * rf / 16.0) as usize;
                for _ in 0..n {
                    let d = range(&mut rng, 0.0, 1.0).sqrt() * 2.6 * b.m;
                    let q = base + dir(rng.f32() * TAU, 0.0) * d;
                    let (h, t) = column(p, q.x as i32, q.z as i32);
                    if t == GRASS {
                        b.cell(IVec3::new(q.x as i32, h, q.z as i32), mat);
                    }
                }
            }
            if rng.f32() < 0.3 {
                let at = base + dir(rng.f32() * TAU, 0.0) * range(&mut rng, 0.45, 0.9) * b.m;
                let n = 3 + (rng.next_u32() % 5) as usize;
                mushrooms(&mut b, &mut rng, p, at, n);
                toadstools.push(Vec3::new(at.x, column(p, at.x as i32, at.z as i32).0 as f32, at.z));
            }
        }
    }

    // bushes: forest edges and above the banks
    let g = 18;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z, mut rng) = slot(0xB05, gx, gz, g);
            let f = forest(x, z);
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            if top != GRASS || blocked(cx, cz, 10 * r) {
                continue;
            }
            let edge = 1.0 - ((f - 0.5).abs() / 0.12).min(1.0);
            let bank = (ground > wl + 4 * r && ground < wl + 22 * r) as i32 as f32;
            if rng.f32() < 0.08 + 0.3 * edge + 0.25 * bank {
                bush(&mut b, &mut rng, Vec3::new(cx as f32 + 0.5, ground as f32, cz as f32 + 0.5));
            }
        }
    }

    // boulders, some in the stream bed
    let g = 40;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z, mut rng) = slot(0xB0D, gx, gz, g);
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            if blocked(cx, cz, 10 * r) {
                continue;
            }
            let chance = if top == SAND { 0.3 } else { 0.16 };
            if rng.f32() < chance {
                let big = if top == SAND { 0.7 } else { 1.0 };
                boulder(&mut b, &mut rng, Vec3::new(cx as f32 + 0.5, ground as f32, cz as f32 + 0.5), big);
            }
        }
    }

    // fallen logs in the woods
    let g = 60;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z, mut rng) = slot(0x10C, gx, gz, g);
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            if top != GRASS || ground <= wl + 8 * r || blocked(cx, cz, 30 * r) || forest(x, z) < 0.48 || rng.f32() > 0.45 {
                continue;
            }
            fallen_log(&mut b, &mut rng, p, Vec3::new(cx as f32 + 0.5, ground as f32, cz as f32 + 0.5));
        }
    }

    // flowers in drifts of one kind, mostly in the meadows
    let g = 2;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z) = ((gx * g) as f32 + 1.0, (gz * g) as f32 + 1.0);
            let h = hash2(p.seed ^ 0xF10, gx, gz);
            let meadow = smoothstep(0.52, 0.34, forest(x, z));
            let drift = smoothstep(0.42, 0.68, fbm(p.seed ^ 0xF11, x / 60.0, z / 60.0, 2));
            let chance = meadow * drift * 0.45 + 0.012;
            if unit(h) >= chance {
                continue;
            }
            let mut rng = Rng::new(h as u64 | 0xF1 << 40);
            let x = x + range(&mut rng, -0.9, 0.9);
            let z = z + range(&mut rng, -0.9, 0.9);
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            if top != GRASS || blocked(cx, cz, 0) {
                continue;
            }
            let kind = (value_noise(p.seed ^ 0xF12, x / 45.0, z / 45.0) * 6.0) as u32;
            let foot = Vec3::new(cx as f32 + 0.5, ground as f32, cz as f32 + 0.5);
            flower(&mut b, &mut rng, foot, kind.min(5));
        }
    }

    // reeds and cattails at the water's edge
    let g = 3;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z, mut rng) = slot(0x2EE, gx, gz, g);
            let (cx, cz) = cell_xz(x, z);
            let (ground, _) = column(p, cx, cz);
            let d = (ground - wl) as f32 / rf; // 10 cm units above the water
            if !(-3.0..=4.0).contains(&d) || blocked(cx, cz, 0) {
                continue;
            }
            let clump = smoothstep(0.45, 0.65, value_noise(p.seed ^ 0x2EF, x / 18.0, z / 18.0));
            if rng.f32() < clump * 0.8 + 0.05 {
                reed(&mut b, &mut rng, Vec3::new(cx as f32 + 0.5, ground as f32, cz as f32 + 0.5));
            }
        }
    }

    // index: shapes per chunk column, in list order
    let (nx, nz) = (p.chunks.x, p.chunks.z);
    let mut cols = vec![vec![]; (nx * nz) as usize];
    for (i, pr) in b.prims.iter().enumerate() {
        let (c0, c1) = (pr.lo.div_euclid(IVec3::splat(CHUNK)), (pr.hi - IVec3::ONE).div_euclid(IVec3::splat(CHUNK)));
        for cz in c0.z.max(0)..=c1.z.min(nz - 1) {
            for cx in c0.x.max(0)..=c1.x.min(nx - 1) {
                cols[(cx + cz * nx) as usize].push(i as u32);
            }
        }
    }
    Flora { prims: b.prims, cols, nx, trees, toadstools }
}

impl Flora {
    /// Number of shapes (trees count many).
    pub fn len(&self) -> usize {
        self.prims.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prims.is_empty()
    }

    /// Draw everything reaching chunk column (cx, cz) into its chunks
    /// (`None` = not wanted). Each cell written depends only on itself and
    /// the shapes before it, so any subset of chunks comes out the same.
    pub fn draw(&self, p: &GenParams, cx: i32, cz: i32, chunks: &mut [Option<Chunk>]) {
        let Some(list) = self.cols.get((cx + cz * self.nx) as usize) else { return };
        let (x0, z0) = (cx * CHUNK, cz * CHUNK);
        let ymax = p.chunks.y * CHUNK;
        for &i in list {
            let pr = &self.prims[i as usize];
            let (lo, hi) = (pr.lo.max(IVec3::new(x0, 0, z0)), pr.hi.min(IVec3::new(x0 + CHUNK, ymax, z0 + CHUNK)));
            for y in lo.y..hi.y {
                let Some(Some(ch)) = chunks.get_mut((y / CHUNK) as usize) else { continue };
                for z in lo.z..hi.z {
                    for x in lo.x..hi.x {
                        let q = IVec3::new(x, y, z);
                        let Some(m) = pr.material_at(q) else { continue };
                        let l = IVec3::new(x - x0, y % CHUNK, z - z0);
                        if pr.rule == Rule::Solid || ch.get(l) == AIR_ID {
                            ch.set(l, m);
                        }
                    }
                }
            }
        }
    }
}

const AIR_ID: MaterialId = crate::world::AIR;

/// Thinnest limb, in cells: every cell the axis passes through has its
/// centre within √3/2 of it, so a thin twig or stem at any slant stays in
/// one face-joined piece (at 0.62 a slanted one fell apart into cells
/// touching only at their edges, which hold nothing together).
const MIN_LIMB_R: f32 = 0.87;

impl Prim {
    /// The material this shape puts in cell `q`, if it covers it.
    #[inline]
    fn material_at(&self, q: IVec3) -> Option<MaterialId> {
        let pc = q.as_vec3() + Vec3::splat(0.5);
        match self.shape {
            Shape::Cell(c) => (c == q).then_some(self.mat),
            Shape::Limb { a, b, ra, rb } => {
                let ab = b - a;
                let t = ((pc - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
                let near = a + ab * t;
                let rad = (ra + (rb - ra) * t).max(MIN_LIMB_R);
                if (pc - near).length_squared() > rad * rad {
                    return None;
                }
                if let Extra::Cover(m, th) = self.extra {
                    if pc.y - near.y > rad * 0.35 && noise3(self.seed, pc / (0.6 * rad + 1.0)) > th {
                        return Some(m);
                    }
                }
                Some(self.mat)
            }
            Shape::Blob { c, r, rough, dome } => {
                if dome && pc.y < c.y {
                    return None;
                }
                let d = (pc - c) / r;
                let n2 = d.length_squared();
                if n2 > 1.0 {
                    return None;
                }
                if n2 > 1.0 - rough {
                    // ragged edge: lumps about a fifth of the radius and finer
                    // tufts. Both depend only on the direction from the centre,
                    // so every cell is joined to the centre along its ray: no
                    // stray leaves floating off the clump.
                    let dir = d / n2.sqrt().max(1e-6);
                    let lump = noise3(self.seed, dir * 4.5 + Vec3::splat(8.0));
                    let tuft = noise3(self.seed ^ 0x7F, dir * (0.45 * r.max_element()).max(4.5) + Vec3::splat(8.0));
                    if n2 > 1.0 - rough * (0.75 * lump + 0.25 * tuft) {
                        return None;
                    }
                }
                match self.extra {
                    Extra::Speckle(m, share) if n2 > 0.55 && unit(hash2(self.seed ^ 0xBE, q.x ^ (q.y << 11), q.z)) < share => Some(m),
                    Extra::Cover(m, th) if d.y > 0.2 && noise3(self.seed ^ 0x1, pc / (r.max_element() * 0.35 + 1.0)) > th => Some(m),
                    _ => Some(self.mat),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_chunks, generate_world};

    /// The seed fixes the layout, every kind of tree grows, and a chunk made
    /// on its own (a checkpoint load) equals the same chunk of the whole world.
    #[test]
    fn layout_is_fixed_and_chunks_agree() {
        let p = GenParams::default();
        let (a, b) = (build(&p, None), build(&p, None));
        assert_eq!((a.len(), a.trees), (b.len(), b.trees));
        assert!(a.trees.iter().all(|&n| n > 0), "every kind of tree: {:?}", a.trees);
        let world = generate_world(&p);
        let some: Vec<IVec3> = world.chunk_coords().copied().step_by(7).collect();
        for (c, chunk) in generate_chunks(&p, &some).expect("landscape chunks") {
            for i in 0..CHUNK * CHUNK * CHUNK {
                let l = IVec3::new(i % CHUNK, i / CHUNK % CHUNK, i / (CHUNK * CHUNK));
                assert_eq!(chunk.get(l), world.material(c * CHUNK + l), "{c} {l}");
            }
        }
    }

    /// Plants come in one piece: every leaf, flower and reed joins (through
    /// foliage) something that carries, and every piece of wood joins
    /// something else that carries through wood. Nothing is left floating
    /// when a tree is cut.
    #[test]
    fn plants_hang_together() {
        use crate::material::{blocks_ray, is_foliage};
        let p = GenParams::default();
        let world = generate_world(&p);
        let wood = |m: MaterialId| matches!(m, LOG | BARK_BIRCH | BARK_PINE);
        let size = p.size();
        let mut seen = std::collections::HashSet::new();
        let (mut loose, mut floating) = (vec![], vec![]);
        for y in 0..size.y {
            for z in 0..size.z {
                for x in 0..size.x {
                    let c = IVec3::new(x, y, z);
                    let m = world.material(c);
                    let leafy = is_foliage(m);
                    if !(leafy || wood(m)) || seen.contains(&c) {
                        continue;
                    }
                    seen.insert(c);
                    let (mut stack, mut held) = (vec![c], false);
                    while let Some(q) = stack.pop() {
                        for d in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                            let r = q + d;
                            let n = world.material(r);
                            let same = if leafy { is_foliage(n) } else { wood(n) };
                            if same {
                                if seen.insert(r) {
                                    stack.push(r);
                                }
                            } else if (blocks_ray(n) && !is_foliage(n)) || world.get(r) == crate::world::Voxel::Unloaded {
                                held = true; // the edge of the world holds, as in the game
                            }
                        }
                    }
                    if !held {
                        if leafy {
                            loose.push(c)
                        } else {
                            floating.push(c)
                        }
                    }
                }
            }
        }
        assert!(loose.is_empty(), "foliage hanging on nothing: {} pieces, first at {:?}", loose.len(), loose.first());
        assert!(floating.is_empty(), "wood held by nothing: {} pieces, first at {:?}", floating.len(), floating.first());
    }
}
