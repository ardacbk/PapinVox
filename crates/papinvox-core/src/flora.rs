//! Plants and stones of the landscape.
//!
//! Seven kinds of tree built from tapered limbs and ragged leaf clumps (oak,
//! pine, birch, blossoming cherry, autumn maple, old plane trees with thick,
//! sometimes hollow trunks, weeping willows by the water), bushes with berries,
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
    /// A flat cluster of leaves: an ellipsoid `r` wide and `th` thick
    /// across its plane (normal `n`), its outline cut into `lobes` points
    /// (a star, turned by `rot`).
    Leaf {
        c: Vec3,
        n: Vec3,
        r: f32,
        th: f32,
        rot: f32,
        lobes: u8,
    },
    /// Axis-aligned box [lo, hi) in cells (cell centres inside).
    Box {
        lo: Vec3,
        hi: Vec3,
    },
}

/// How a shape writes: `Solid` replaces anything (wood, stone: roots and
/// boulders sink into the ground), `Fill` only fills air (leaves, flowers).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    Solid,
    Fill,
    /// Replaces anything but wood (reeds rooted in the bank and the water,
    /// next to a willow's roots).
    Reed,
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
    /// Number of trees of each kind: oak, pine, birch, cherry, maple, plane, willow.
    pub trees: [usize; 7],
    /// Old plane trees with a hollow foot (their bases, cells) and the
    /// azimuth their doorway faces.
    pub hollows: Vec<(Vec3, f32)>,
    /// Willows (their bases, cells) and the azimuth of the water.
    pub willows: Vec<(Vec3, f32)>,
    /// Toadstool clusters under trees (global cells), for the stills.
    pub toadstools: Vec<Vec3>,
    /// Maples of each growth form: upright, forked, one-sided.
    pub maple_forms: [usize; 3],
    /// The broad-leaved trees (maples, oaks): their bases (cells) and leaves.
    pub broadleaves: Vec<(Vec3, MaterialId)>,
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

pub(crate) fn vale_density(forest: f32) -> f32 {
    0.065 + 0.77 * smoothstep(0.37, 0.65, forest)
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
    /// Leave out what only fills air (leaves, flowers): bare skeletons.
    bare: bool,
}

impl Builder {
    /// Shape seeds of what follows come from `seed` alone (the plant's own,
    /// from its place): adding a limb to one tree leaves the leaf edges of
    /// every later tree as they were.
    fn begin(&mut self, seed: u32) {
        self.seed = seed;
    }

    fn push(&mut self, shape: Shape, mat: MaterialId, rule: Rule, extra: Extra) {
        if self.bare && rule == Rule::Fill {
            return;
        }
        let (lo, hi) = match shape {
            Shape::Limb { a, b, ra, rb } => {
                let r = ra.max(rb).max(MIN_LIMB_R) + 1.0;
                ((a.min(b) - Vec3::splat(r)).floor().as_ivec3(), (a.max(b) + Vec3::splat(r)).ceil().as_ivec3())
            }
            Shape::Blob { c, r, .. } => ((c - r - Vec3::ONE).floor().as_ivec3(), (c + r + Vec3::ONE).ceil().as_ivec3()),
            Shape::Cell(p) => (p, p + IVec3::ONE),
            Shape::Box { lo, hi } => (lo.floor().as_ivec3(), hi.ceil().as_ivec3()),
            Shape::Leaf { c, n, r, th, .. } => {
                // the ellipsoid's half extent along each axis
                let e = Vec3::new(
                    (r * r * (1.0 - n.x * n.x) + th * th * n.x * n.x).sqrt(),
                    (r * r * (1.0 - n.y * n.y) + th * th * n.y * n.y).sqrt(),
                    (r * r * (1.0 - n.z * n.z) + th * th * n.z * n.z).sqrt(),
                ) + Vec3::ONE;
                ((c - e).floor().as_ivec3(), (c + e).ceil().as_ivec3())
            }
        };
        self.seed = self.seed.wrapping_add(0x9E37_79B9);
        self.prims.push(Prim { shape, mat, rule, extra, seed: self.seed, lo, hi });
    }

    /// Branch or trunk: lengths in cells.
    fn limb(&mut self, a: Vec3, b: Vec3, ra: f32, rb: f32, mat: MaterialId) {
        self.push(Shape::Limb { a, b, ra, rb }, mat, Rule::Solid, Extra::None);
    }

    fn leaves(&mut self, c: Vec3, r: Vec3, mat: MaterialId) {
        self.lumpy(c, r, mat, 0.5, Extra::None);
    }

    /// A mass of leaves that is not a ball: a smaller core with four to six
    /// lobes bulging out of it, bays between them. Each lobe's solid inside
    /// overlaps the core's, so the mass stays in one piece. Small sprays (under 30 cm) stay single.
    fn lumpy(&mut self, c: Vec3, r: Vec3, mat: MaterialId, rough: f32, extra: Extra) {
        let r = r.max(Vec3::splat(0.8));
        if r.max_element() < 0.3 * self.m {
            self.push(Shape::Blob { c, r, rough, dome: false }, mat, Rule::Fill, extra);
            return;
        }
        // its own stream from the shape seed: the plant's limbs stay as they were
        let mut rng = Rng::new(self.seed as u64 ^ 0x1EAF_0000_0000);
        let core = r * 0.72;
        self.push(Shape::Blob { c, r: core, rough, dome: false }, mat, Rule::Fill, extra);
        // the part of a blob its ragged edge never eats
        let inner = (1.0 - rough).sqrt() * 0.95;
        let lobes = 4 + (rng.next_u32() % 3) as usize;
        let az0 = rng.f32() * TAU;
        for i in 0..lobes {
            // round the sides and over the top, a little below the middle too
            let az = az0 + i as f32 * TAU / lobes as f32 + range(&mut rng, -0.45, 0.45);
            let d = dir(az, range(&mut rng, -0.4, 0.95));
            let k = range(&mut rng, 0.36, 0.56);
            let lr = Vec3::new(r.x * k, r.y * k * range(&mut rng, 0.8, 1.2), r.z * k);
            let lr = lr.max(Vec3::splat(0.8));
            // out to where the two solid insides still overlap by a good
            // third of the lobe's: it bulges past the old outline, a bay
            // opens between neighbours, and the mass stays in one piece
            let reach = core * inner + lr * inner * range(&mut rng, 0.45, 0.62);
            self.push(Shape::Blob { c: c + d * reach, r: lr, rough, dome: false }, mat, Rule::Fill, extra);
        }
    }

    fn cell(&mut self, p: IVec3, mat: MaterialId) {
        self.push(Shape::Cell(p), mat, Rule::Fill, Extra::None);
    }

    /// Replace whatever is in the box (air carves, earth fills).
    fn solid_box(&mut self, lo: Vec3, hi: Vec3, mat: MaterialId) {
        self.push(Shape::Box { lo, hi }, mat, Rule::Solid, Extra::None);
    }

    /// Carve along a capsule (hollows, doorways).
    fn carve(&mut self, a: Vec3, b: Vec3, r: f32) {
        self.push(Shape::Limb { a, b, ra: r, rb: r }, AIR_ID, Rule::Solid, Extra::None);
    }
}

/// A direction from azimuth and elevation (radians).
fn dir(az: f32, el: f32) -> Vec3 {
    Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos())
}

fn range(rng: &mut Rng, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * rng.f32()
}

/// Oak: a broad-leaved forest tree in green or lime leaf ([`broadleaf`]);
/// at the edge of the woods it reaches for the open side (`open`: its
/// azimuth), alone in the open it forks low.
fn oak(b: &mut Builder, rng: &mut Rng, base: Vec3, woods: f32, open: Option<f32>, leaf: MaterialId) {
    let form = match open {
        Some(o) => MapleForm::OneSided(o),
        None if woods < 0.3 && rng.f32() < 0.5 => MapleForm::Forked,
        None => MapleForm::Upright,
    };
    broadleaf(b, rng, base, leaf, woods, form, f32::INFINITY);
}

/// How a maple grew.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MapleForm {
    /// Crowded in the woods: a leader to the top, short limbs, a tall narrow crown.
    Upright,
    /// Alone in the open: the trunk forks low into two unequal leaders, each
    /// with its own crown mass.
    Forked,
    /// At the edge of the woods: leaning out and reaching for the open side
    /// (`open`: its azimuth), little on the side of the trees.
    OneSided(f32),
}

/// A branch from `a` along `d`, bending by `bend` halfway: (middle, end).
fn bough(b: &mut Builder, a: Vec3, d: Vec3, len: f32, ra: f32, rb: f32, bend: Vec3) -> (Vec3, Vec3) {
    bough_of(b, a, d, len, ra, rb, bend, LOG)
}

#[allow(clippy::too_many_arguments)]
fn bough_of(b: &mut Builder, a: Vec3, d: Vec3, len: f32, ra: f32, rb: f32, bend: Vec3, mat: MaterialId) -> (Vec3, Vec3) {
    let mid = a + d * len * 0.5;
    let end = mid + (d + bend).normalize() * len * 0.5;
    let rm = (ra + rb) * 0.5;
    b.limb(a, mid, ra, rm, mat);
    b.limb(mid, end, rm, rb, mat);
    (mid, end)
}

/// Autumn maple in red, orange or lime leaf: a broad-leaved forest tree
/// ([`broadleaf`]) after its growth form.
fn maple(b: &mut Builder, rng: &mut Rng, base: Vec3, leaf: MaterialId, woods: f32, form: MapleForm) {
    broadleaf(b, rng, base, leaf, woods, form, f32::INFINITY);
}

/// A broad-leaved forest tree (maple, oak): a thick, slightly crooked trunk
/// on spreading roots, scaffold limbs reaching for the outline of a broad,
/// domed crown, branches off them towards it, and many hundreds of small,
/// flat, lobed clusters of leaves filling the crown's outer shell (fewer
/// inside), each on a twig from the nearest branch. Patches of the shell
/// stay open, so branches and the crown's inner layers show through it.
/// `form` sets the skeleton (see [`MapleForm`]); `radius` limits its spread in crowded stands.
#[allow(clippy::too_many_arguments)]
fn broadleaf(b: &mut Builder, rng: &mut Rng, base: Vec3, leaf: MaterialId, woods: f32, form: MapleForm, radius: f32) {
    let m = b.m;
    let up = Vec3::Y;
    let age = range(rng, 0.88, 1.12);
    let r0 = range(rng, 0.2, 0.26) * m * age;
    // roots spreading over the ground
    let roots = 5 + (rng.next_u32() % 3) as usize;
    let az0 = rng.f32() * TAU;
    for i in 0..roots {
        let az = az0 + i as f32 * TAU / roots as f32 + range(rng, -0.3, 0.3);
        let end = base + dir(az, 0.0) * range(rng, 0.6, 1.1) * m * age - up * 0.12 * m;
        b.limb(base + up * 0.25 * m, end, r0 * 0.6, 0.03 * m, LOG);
    }
    // the crown: an ellipsoid (centre, half width, half height) per leader
    let mut crowns: Vec<(Vec3, f32, f32)> = vec![];
    // branches the twigs grow from: (from, to)
    let mut wood: Vec<(Vec3, Vec3)> = vec![];
    let crown_base = (range(rng, 1.6, 2.2) + woods * 0.5) * m * age;
    match form {
        MapleForm::Upright | MapleForm::OneSided(_) => {
            let open = if let MapleForm::OneSided(o) = form { Some(o) } else { None };
            let (rh, rv) = match open {
                None => (range(rng, 3.7, 4.4), range(rng, 3.4, 3.9)),
                Some(_) => (range(rng, 3.9, 4.6), range(rng, 3.2, 3.6)),
            };
            let (rh, rv) = ((rh * m * age).min(radius * m), rv * m * age);
            let shift = open.map_or(Vec3::ZERO, |o| dir(o, 0.0) * rh * 0.3);
            let c = base + up * (crown_base + rv * 0.85) + shift;
            crowns.push((c, rh, rv));
            trunk(b, rng, base, c - shift * 0.6 + up * rv * 0.2, r0, &mut wood);
        }
        MapleForm::Forked => {
            // a low fork into two or three leaders, each a crown of its own
            let fork = base + up * range(rng, 1.6, 2.3) * m * age;
            b.limb(base - up * 0.3 * m, fork, r0 * 1.1, r0 * 0.9, LOG);
            let leaders = 2 + (rng.next_u32() % 2) as usize;
            let az0 = rng.f32() * TAU;
            for k in 0..leaders {
                let az = az0 + k as f32 * TAU / leaders as f32 + range(rng, -0.4, 0.4);
                let (rh, rv) = (range(rng, 2.9, 3.4) * m * age, range(rng, 2.7, 3.2) * m * age);
                let c = base + up * (crown_base + rv * 0.9) + dir(az, 0.0) * rh * 0.55;
                crowns.push((c, rh, rv));
                trunk(b, rng, fork, c + up * rv * 0.2, r0 * 0.68, &mut wood);
            }
        }
    }
    // scaffold limbs from each leader towards its crown's outline, and
    // branches off them towards it
    let leaders = wood.clone();
    for (k, &(c, rh, rv)) in crowns.iter().enumerate() {
        let (foot, top) = leaders[k];
        let limbs = 6 + (rng.next_u32() % 3) as usize;
        let mut az = rng.f32() * TAU;
        for i in 0..limbs {
            let f = (i as f32 + range(rng, 0.0, 0.6)) / limbs as f32;
            let at = foot + (top - foot) * (0.35 + 0.55 * f);
            let el = range(rng, -0.25, 0.35) + 0.6 * f;
            let target = c + Vec3::new(az.cos() * el.cos() * rh, el.sin() * rv, az.sin() * el.cos() * rh) * 0.82;
            let d = (target - at).normalize_or(up);
            let len = (target - at).length();
            let (mid, end) = bough(b, at, d, len, r0 * (0.4 - 0.18 * f), 0.025 * m, up * range(rng, 0.05, 0.25));
            wood.push((at, mid));
            wood.push((mid, end));
            // branches off its outer part, towards the shell on either side
            for _ in 0..5 {
                let t = range(rng, 0.35, 0.95);
                let from = if t < 0.5 { at + (mid - at) * (t / 0.5) } else { mid + (end - mid) * ((t - 0.5) / 0.5) };
                let a2 = az + range(rng, -0.7, 0.7);
                let e2 = (el + range(rng, -0.6, 0.6)).clamp(-0.5, 1.3);
                let tgt = c + Vec3::new(a2.cos() * e2.cos() * rh, e2.sin() * rv, a2.sin() * e2.cos() * rh) * range(rng, 0.7, 0.9);
                let d2 = (tgt - from).normalize_or(d);
                let l2 = (tgt - from).length();
                if l2 < 0.3 * m {
                    continue;
                }
                let (m2, e2p) = bough(b, from, d2, l2, 0.018 * m, 0.009 * m, up * 0.15);
                wood.push((from, m2));
                wood.push((m2, e2p));
            }
            az += 2.4 + range(rng, -0.3, 0.3); // about the golden angle
        }
    }
    leaf_shells(b, rng, &crowns, &wood[leaders.len()..], leaf, 15.0);
}

/// Clusters of leaves over the shell of each crown (centre, half width,
/// half height), `density` per square metre of it, thinning inwards, with
/// open patches; each on a stalk from the nearest of the branches `wood`.
fn leaf_shells(b: &mut Builder, rng: &mut Rng, crowns: &[(Vec3, f32, f32)], wood: &[(Vec3, Vec3)], leaf: MaterialId, density: f32) {
    let m = b.m;
    let up = Vec3::Y;
    // the leaves: clusters over each crown's shell, thinning inwards, with
    // open patches; each on a twig from the nearest branch
    for &(c, rh, rv) in crowns {
        let shell = 4.0 * std::f32::consts::PI * (rh / m) * (rv / m).max(rh / m) * 0.8;
        let n = (shell * density) as usize;
        let gap_seed = rng.next_u32();
        for _ in 0..n {
            let d = loop {
                let v = Vec3::new(range(rng, -1.0, 1.0), range(rng, -1.0, 1.0), range(rng, -1.0, 1.0));
                if v.length_squared() <= 1.0 && v.length_squared() > 0.01 {
                    break v.normalize();
                }
            };
            if d.y < -0.85 {
                continue; // the underside stays open
            }
            let u = 1.0 - 0.8 * rng.f32() * rng.f32();
            // the lower half of the crown hangs: its outer clusters droop
            // further down and out, the crown's skirt reaching for the ground
            let droop = (-d.y).max(0.0) * (1.0 - d.y * d.y).max(0.0) * 0.25 + (-d.y).max(0.0) * 0.15;
            let p = c + Vec3::new(d.x * rh * (1.0 + 0.12 * droop), d.y * rv * (1.0 + droop), d.z * rh * (1.0 + 0.12 * droop)) * u;
            // open patches about a metre and a half across
            let gap = noise3(gap_seed, p / (1.5 * m));
            if gap < 0.5 && u > 0.78 {
                continue;
            }
            // the nearest branch
            let mut best = (f32::MAX, p);
            for &(a, e) in wood {
                let ab = e - a;
                let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
                let q = a + ab * t;
                let dd = q.distance_squared(p);
                if dd < best.0 {
                    best = (dd, q);
                }
            }
            let q = best.1;
            // a twig of bark off the branch, at most half a metre, then a
            // leaf stalk on to the cluster: through the shell's open
            // patches the wood reads as the tree's branches, not as more
            // leaf, and the twigs do not fan out as dark bristles to every
            // cluster. (Solid: unbroken from the branch, held by it.)
            let len = q.distance(p);
            let near = q + (p - q) * ((0.5 * m).min((len - 0.12 * m).max(0.0)) / len.max(1e-3));
            // (a knot a cell and a half round where it leaves the branch:
            // two thin slanting lines need not share a cell where they meet)
            b.push(Shape::Limb { a: q, b: near, ra: (0.012 * m).max(1.5), rb: 0.009 * m }, LOG, Rule::Solid, Extra::None);
            b.push(Shape::Limb { a: near, b: p, ra: 0.008 * m, rb: 0.008 * m }, leaf, Rule::Fill, Extra::None);
            let out = (p - c).normalize_or(up);
            cluster(b, rng, p, out, leaf);
        }
    }
}

/// A trunk from `foot` to `top`, crooked a little and tapering from `r`; its
/// pieces go into `wood` as one leader (foot, top).
fn trunk(b: &mut Builder, rng: &mut Rng, foot: Vec3, top: Vec3, r: f32, wood: &mut Vec<(Vec3, Vec3)>) {
    let m = b.m;
    let n = 3;
    let mut a = foot - Vec3::Y * 0.3 * m;
    for k in 1..=n {
        let t = k as f32 / n as f32;
        let wobble = if k < n { dir(rng.f32() * TAU, 0.0) * range(rng, 0.05, 0.14) * m } else { Vec3::ZERO };
        let p = foot + (top - foot) * t + wobble;
        let (ra, rb) = (r * (1.0 - 0.6 * (t - 1.0 / n as f32)), r * (1.0 - 0.6 * t));
        b.limb(a, p, ra, rb, LOG);
        a = p;
    }
    wood.push((foot, top));
}

/// A cluster of leaves at `at` (`out`: away from the crown's centre): a
/// flat, lobed star 40–60 cm across, facing up and out.
fn cluster(b: &mut Builder, rng: &mut Rng, at: Vec3, out: Vec3, leaf: MaterialId) {
    let m = b.m;
    let r = (range(rng, 0.24, 0.36) * m).max(0.8);
    let th = (r * range(rng, 0.26, 0.4)).max(0.9);
    let n = (Vec3::Y * range(rng, 0.4, 1.0) + out * range(rng, 0.4, 1.0) + dir(rng.f32() * TAU, range(rng, -0.5, 0.5)) * 0.45).normalize();
    let lobes = 5 + (rng.next_u32() % 3) as u8;
    b.push(Shape::Leaf { c: at, n, r, th, rot: rng.f32() * TAU, lobes }, leaf, Rule::Fill, Extra::None);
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
        b.lumpy(top, Vec3::new(cr, cr * 1.4, cr), LEAVES_BIRCH, 0.6, Extra::None);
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
/// Old plane tree: a short bole well over a metre thick on buttress roots,
/// three or four massive limbs from above head height and a broad crown of
/// big leaf masses, twice as tall as the other trees. A `hollow` one has a
/// cavity in its foot, open on one side, that a crouching player fits into.
fn plane(b: &mut Builder, rng: &mut Rng, base: Vec3, hollow: bool, side: Option<u32>) -> f32 {
    let m = b.m;
    let up = Vec3::Y;
    let r0 = if hollow { range(rng, 0.74, 0.86) } else { range(rng, 0.5, 0.74) } * m;
    let bole = range(rng, 2.3, 3.0) * m;
    let lean = dir(rng.f32() * TAU, 0.0) * range(rng, 0.1, 0.3) * m;
    let mid = base + up * bole * 0.5 + lean * 0.4 + dir(rng.f32() * TAU, 0.0) * 0.08 * m;
    let top = base + up * bole + lean;
    // the foot flares out, the bole narrows a little up to the limbs
    b.limb(base - up * 0.4 * m, base + up * 0.6 * m, r0 * 1.3, r0, BARK_PLANE);
    b.limb(base + up * 0.5 * m, mid, r0, r0 * 0.9, BARK_PLANE);
    b.limb(mid, top, r0 * 0.9, r0 * 0.78, BARK_PLANE);
    // a doorway on one of the four sides (axis-aligned, so its floor can be
    // levelled with a box), between two buttresses
    let k = rng.next_u32() % 4;
    let door = side.unwrap_or(k) as f32 * TAU / 4.0;
    let roots = 5 + (rng.next_u32() % 3) as usize;
    let az0 = door + TAU / (2.0 * roots as f32);
    for i in 0..roots {
        let az = az0 + i as f32 * TAU / roots as f32 + range(rng, -0.15, 0.15);
        let start = base + up * 0.75 * m + dir(az, 0.0) * r0 * 0.5;
        let end = base + dir(az, 0.0) * (r0 + range(rng, 0.8, 1.4) * m) - up * 0.15 * m;
        b.limb(start, end, r0 * 0.55, 0.04 * m, BARK_PLANE);
    }
    // scaffold limbs leaving the bole at different heights and spreading
    // wide, each with side boughs alternating along it; leaf masses on the
    // ends of all of them
    let limbs = 3 + (rng.next_u32() % 2) as usize;
    let laz0 = rng.f32() * TAU;
    // leaf masses (centre, half width, half height) and the branches they grow on
    let mut masses: Vec<(Vec3, f32, f32)> = vec![];
    let mut wood: Vec<(Vec3, Vec3)> = vec![];
    for i in 0..limbs {
        let az = laz0 + i as f32 * TAU / limbs as f32 + range(rng, -0.3, 0.3);
        let d = dir(az, range(rng, 0.3, 0.65));
        let len = range(rng, 3.0, 4.2) * m;
        let start = top - up * range(rng, 0.0, 0.6) * m;
        let (lmid, end) = bough_of(b, start, d, len, r0 * 0.42, r0 * 0.1, up * 0.4, BARK_PLANE);
        wood.extend([(start, lmid), (lmid, end)]);
        let flip = if rng.f32() < 0.5 { 1.0 } else { -1.0 };
        for (k, t) in [0.4f32, 0.65, 0.9].into_iter().enumerate() {
            let at = if t < 0.5 { start + (lmid - start) * (t / 0.5) } else { lmid + (end - lmid) * ((t - 0.5) / 0.5) };
            let s = if k % 2 == 0 { flip } else { -flip };
            let sd = (dir(az + s * range(rng, 0.8, 1.3), 0.0) + up * range(rng, 0.25, 0.7)).normalize();
            let sl = range(rng, 1.4, 2.2) * m * (1.2 - t * 0.4);
            let (smid, se) = bough_of(b, at, sd, sl, r0 * 0.16 * (1.3 - t * 0.6), 0.025 * m, up * 0.3, BARK_PLANE);
            wood.extend([(at, smid), (smid, se)]);
            // a twig off the side bough, for a less even outline
            let td = (sd + dir(az - s * 0.9, 0.0) * 0.8 + up * 0.3).normalize();
            let te = smid + td * sl * range(rng, 0.35, 0.5);
            b.limb(smid, te, 0.03 * m, 0.02 * m, BARK_PLANE);
            wood.push((smid, te));
            let cr = range(rng, 0.75, 1.0) * m;
            masses.push((te + up * 0.1 * m, cr * 1.2, cr * 0.8));
            let cr = range(rng, 0.95, 1.25) * m;
            masses.push((se + up * 0.15 * m, cr * 1.2, cr * 0.8));
        }
        let cr = range(rng, 1.1, 1.4) * m;
        masses.push((end + up * 0.2 * m, cr * 1.2, cr * 0.8));
    }
    // a short leader up the middle carries the top mass
    let crown = top + up * 2.4 * m + dir(rng.f32() * TAU, 0.0) * 0.3 * m;
    b.limb(top - up * 0.3 * m, crown, r0 * 0.32, 0.05 * m, BARK_PLANE);
    wood.push((top - up * 0.3 * m, crown));
    let cr = range(rng, 1.3, 1.7) * m;
    masses.push((crown, cr * 1.2, cr * 0.75));
    leaf_shells(b, rng, &masses, &wood, LEAVES, 9.0);
    if hollow {
        // the cavity: a shaft up the middle, rounded at the top
        let rc = r0 - 0.22 * m;
        // follow the bole's axis as it leans, narrowing towards the top, so
        // the walls stay about a quarter metre thick all the way up
        let axis = |y: f32| {
            if y < mid.y - base.y {
                base + (mid - base) * (y / (mid.y - base.y))
            } else {
                mid + (top - mid) * ((y - (mid.y - base.y)) / (top.y - mid.y))
            }
        };
        // straight walls down to the floor: the shaft's rounded end goes
        // into the ground, which is then levelled again inside the trunk
        let (lo, hi) = (axis(0.0) - up * rc, axis(1.7 * m));
        b.push(Shape::Limb { a: lo, b: hi, ra: rc, rb: rc * 0.85 }, AIR_ID, Rule::Solid, Extra::None);
        // (only under the shaft: on a slope a wider box would stand out of
        // the ground below the tree)
        let q = Vec3::new(rc, 0.0, rc);
        b.solid_box(base - q - up * (rc + 0.1 * m), base + q, DIRT);
        // the doorway: square below, arched above, through the wall
        let out = dir(door, 0.0);
        let side = Vec3::new(out.z.abs(), 0.0, out.x.abs()) * 0.36 * m;
        let a = base - side;
        let c = base + side + out * (r0 + 0.35 * m) + up * 1.0 * m;
        b.solid_box(a.min(c), a.max(c), AIR_ID);
        b.carve(base + up * 1.0 * m, base + up * 1.0 * m + out * (r0 + 0.2 * m), 0.36 * m);
    }
    door
}

/// Weeping willow by the water: a short trunk leaning towards the water
/// (`water`: its azimuth), arching limbs, and curtains of leafy strands
/// hanging from their ends nearly to the ground.
fn willow(b: &mut Builder, rng: &mut Rng, base: Vec3, water: f32) {
    let m = b.m;
    let up = Vec3::Y;
    let r0 = range(rng, 0.2, 0.28) * m;
    let h = range(rng, 1.6, 2.2) * m;
    let lean = dir(water + range(rng, -0.4, 0.4), 0.0) * range(rng, 0.35, 0.8) * m;
    let top = base + up * h + lean;
    b.limb(base - up * 0.3 * m, base + up * h * 0.5 + lean * 0.3, r0 * 1.15, r0 * 0.9, LOG);
    b.limb(base + up * h * 0.5 + lean * 0.3, top, r0 * 0.9, r0 * 0.7, LOG);
    for i in 0..4 {
        let az = i as f32 * TAU / 4.0 + range(rng, -0.4, 0.4);
        let end = base + dir(az, 0.0) * range(rng, 0.4, 0.7) * m - up * 0.12 * m;
        b.limb(base + up * 0.15 * m, end, r0 * 0.5, 0.03 * m, LOG);
    }
    let limbs = 5 + (rng.next_u32() % 3) as usize;
    let az0 = rng.f32() * TAU;
    for i in 0..limbs {
        let az = az0 + i as f32 * TAU / limbs as f32 + range(rng, -0.3, 0.3);
        let d = dir(az, range(rng, 0.6, 1.0));
        let len = range(rng, 1.7, 2.5) * m;
        // arching: up and out, then over
        let (_, end) = bough(b, top - up * range(rng, 0.0, 0.3) * m, d, len, r0 * 0.45, 0.03 * m, -up * 0.9 + dir(az, 0.0) * 0.4);
        let c = end + up * 0.1 * m;
        let cr = range(rng, 0.65, 0.85) * m;
        b.leaves(c, Vec3::new(cr, cr * 0.55, cr), LEAVES_WILLOW);
        // the curtain: strands from under the clump, swaying a little apart
        let strands = 9 + (rng.next_u32() % 5) as usize;
        for k in 0..strands {
            let a = k as f32 * TAU / strands as f32 + range(rng, -0.3, 0.3);
            // rooted well inside the clump (its ragged edge may eat the rim)
            let s = c + dir(a, 0.0) * cr * range(rng, 0.2, 0.55) - up * cr * 0.1;
            let bottom = (base.y + range(rng, 0.2, 1.2) * m).min(s.y - 0.4 * m);
            let mid = Vec3::new(s.x, (s.y + bottom) * 0.5, s.z) + dir(a, 0.0) * range(rng, 0.05, 0.2) * m;
            let e = Vec3::new(mid.x, bottom, mid.z) + dir(rng.f32() * TAU, 0.0) * range(rng, 0.0, 0.12) * m;
            let rs = 0.03 * m;
            b.push(Shape::Limb { a: s, b: mid, ra: rs, rb: rs * 0.85 }, LEAVES_WILLOW, Rule::Fill, Extra::None);
            b.push(Shape::Limb { a: mid, b: e, ra: rs * 0.85, rb: rs * 0.6 }, LEAVES_WILLOW, Rule::Fill, Extra::None);
        }
    }
    let cr = range(rng, 0.7, 0.9) * m;
    b.leaves(top + up * 0.45 * m, Vec3::new(cr, cr * 0.6, cr), LEAVES_WILLOW);
}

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
        b.lumpy(c, Vec3::new(r, r * 0.75, r), leaf, 0.45, extra);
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

/// One flower: a short stem and a round head of its kind (0..8), just
/// above the grass.
fn flower(b: &mut Builder, rng: &mut Rng, foot: Vec3, kind: u32) {
    let m = b.m;
    let h = range(rng, 0.06, 0.16) * m;
    let top = foot + Vec3::new(range(rng, -0.02, 0.02) * m, h, range(rng, -0.02, 0.02) * m);
    b.push(Shape::Limb { a: foot, b: top, ra: 0.006 * m, rb: 0.006 * m }, STEM, Rule::Fill, Extra::None);
    let pr = range(rng, 0.04, 0.065) * m;
    let head = |b: &mut Builder, mat: MaterialId, centre: Option<MaterialId>| {
        // a round head, at least a cell thick, so it always meets the stem
        b.push(Shape::Blob { c: top, r: Vec3::new(pr, (pr * 0.6).max(0.75), pr), rough: 0.25, dome: false }, mat, Rule::Fill, Extra::None);
        if let Some(cm) = centre {
            // (over its own head, never over wood: a twig hanging down to the
            // flowers would be cut in two)
            b.push(Shape::Cell((top + Vec3::Y * 0.5).floor().as_ivec3()), cm, Rule::Reed, Extra::None);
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
        5 => head(b, FLOWER_ORANGE, None), // marigold
        6 => head(b, FLOWER_CYAN, None),
        _ => head(b, FLOWER_PINK, Some(FLOWER_CENTRE)),
    }
}

/// Reed in or by the water; some carry a cattail.
fn reed(b: &mut Builder, rng: &mut Rng, foot: Vec3) {
    let m = b.m;
    let h = range(rng, 0.6, 1.15) * m;
    let lean = dir(rng.f32() * TAU, 0.0) * range(rng, 0.02, 0.12) * m;
    let top = foot + Vec3::Y * h + lean;
    let mut stalk = |a: Vec3, b_: Vec3, ra: f32, rb: f32, mat: MaterialId| b.push(Shape::Limb { a, b: b_, ra, rb }, mat, Rule::Reed, Extra::None);
    stalk(foot - Vec3::Y * 0.1 * m, top, 0.012 * m, 0.006 * m, REED);
    if rng.f32() < 0.35 {
        let d = (top - foot).normalize();
        let a = top - d * 0.2 * m;
        stalk(a, a + d * 0.13 * m, 0.024 * m, 0.022 * m, CATTAIL);
    }
    // a blade leaning out
    let blade = foot + (top - foot) * 0.2; // on the stalk's axis
    stalk(blade, blade + dir(rng.f32() * TAU, range(rng, 0.9, 1.2)) * h * 0.6, 0.008 * m, 0.004 * m, REED);
}

/// Everything, in a fixed order. `avoid` keeps trees, rocks and logs out of
/// a box (the bridge), x0..x1 × z0..z1 in cells.
pub fn build(p: &GenParams, avoid: Option<(i32, i32, i32, i32)>) -> Flora {
    let r = p.res;
    let rf = r as f32;
    let size = p.chunks * CHUNK / r; // 10 cm units
    let mut b = Builder { prims: vec![], m: 10.0 * rf, seed: 0, bare: false };
    let wl = p.wl();
    // woodland where this is high, meadow where it is low (22 m features)
    let forest = |x: f32, z: f32| fbm(p.seed ^ 0xF0E5, x / 220.0, z / 220.0, 3);
    let wild = p.scene.woodland();
    let alpine = p.scene == crate::gen::Scene::Alpine;
    let start = 174 * r;
    let bank = crate::gen::stream_center_z(p, start as f32) as i32 - 49 * r;
    let clearing = p.scene.meadows().then(|| crate::gen::vale_landing(p));
    let blocked = |x: i32, z: i32, margin: i32| {
        // Leave room at the river landing while keeping a ragged verge.
        let landing = if let Some(pad) = clearing {
            (x - pad.x).pow(2) + (z - pad.z).pow(2) < (margin + 33 * r).pow(2)
        } else {
            wild && (x - start).abs() < margin + 10 * r && (z - bank).abs() < margin + 6 * r
        };
        landing || avoid.is_some_and(|(x0, x1, z0, z1)| x >= x0 - margin && x < x1 + margin && z >= z0 - margin && z < z1 + margin)
    };
    // a point of a jittered grid of `g` (10 cm units): cells, and its RNG
    let slot = |salt: u32, gx: i32, gz: i32, g: i32| {
        let mut rng = Rng::new(hash2(p.seed ^ salt, gx, gz) as u64 | ((salt as u64) << 32));
        // the plant's own shape seeds (see `Builder::begin`)
        let own = hash2(p.seed ^ salt ^ 0x5EED_0000, gx, gz);
        let x = (gx * g) as f32 + g as f32 * range(&mut rng, 0.1, 0.9);
        let z = (gz * g) as f32 + g as f32 * range(&mut rng, 0.1, 0.9);
        (x, z, rng, own)
    };
    let cell_xz = |x: f32, z: f32| ((x * rf) as i32, (z * rf) as i32);
    let mut trees = [0usize; 7];
    let mut hollows = vec![];
    let mut willows = vec![];
    let mut maple_forms = [0usize; 3];
    let mut toadstools = vec![];
    // the direction of the most open ground 6 m round (x, z), and how much
    // more open it is than the most wooded one
    let open_side = |x: f32, z: f32| {
        let (mut lo, mut hi, mut az) = (f32::MAX, f32::MIN, 0.0);
        for i in 0..8 {
            let a = i as f32 * TAU / 8.0;
            let f = forest(x + a.cos() * 60.0, z + a.sin() * 60.0);
            if f < lo {
                (lo, az) = (f, a);
            }
            hi = hi.max(f);
        }
        (az, hi - lo)
    };

    // the big trees first; the others keep clear of them (bases and how
    // far, in cells)
    let mut big: Vec<(Vec3, f32)> = vec![];
    // old plane trees, alone in the open or at the edge of the woods
    let g = 110;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z, mut rng, own) = slot(0x91A, gx, gz, g);
            b.begin(own);
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            if top != GRASS || ground <= wl + 10 * r || blocked(cx, cz, 45 * r) || forest(x, z) > (if wild { 0.34 } else { 0.55 }) || rng.f32() > 0.6 {
                continue;
            }
            let base = Vec3::new(cx as f32 + 0.5, ground as f32, cz as f32 + 0.5);
            let hollow = rng.f32() < 0.5;
            let door = plane(&mut b, &mut rng, base, hollow, None);
            if hollow {
                hollows.push((base, door));
            }
            trees[5] += 1;
            big.push((base, 45.0 * rf));
        }
    }
    // willows on the low banks, leaning over the water
    let g = 40;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z, mut rng, own) = slot(0x5A1, gx, gz, g);
            b.begin(own);
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            let bank = (top == GRASS || top == SAND) && ground > wl + 2 * r && ground <= wl + 20 * r;
            if !bank || blocked(cx, cz, 35 * r) || rng.f32() > (if wild { 0.055 } else { 0.7 }) {
                continue;
            }
            let base = Vec3::new(cx as f32 + 0.5, ground as f32, cz as f32 + 0.5);
            if big.iter().any(|(q, d)| q.distance(base) < *d) {
                continue;
            }
            // the water lies where the ground is lowest 3 m round
            let water = (0..8)
                .map(|i| i as f32 * TAU / 8.0)
                .min_by_key(|a| column(p, (base.x + a.cos() * 30.0 * rf) as i32, (base.z + a.sin() * 30.0 * rf) as i32).0)
                .unwrap_or(0.0);
            willow(&mut b, &mut rng, base, water);
            willows.push((base, water));
            trees[6] += 1;
            big.push((base, 28.0 * rf));
        }
    }

    // trees
    let mut crowns: Vec<(Vec3, bool)> = vec![];
    let mut broadleaves = vec![];
    let g = 26;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z, mut rng, own) = slot(0x7EE5, gx, gz, g);
            b.begin(own);
            let f = forest(x, z);
            let density = if p.scene.meadows() {
                vale_density(f)
            } else if wild {
                0.44 + 0.54 * smoothstep(0.26, 0.57, f)
            } else {
                smoothstep(0.42, 0.66, f) * 0.9 + 0.03
            };
            if rng.f32() > density {
                continue;
            }
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            if top != GRASS || ground <= wl + 6 * r || blocked(cx, cz, 25 * r) {
                continue;
            }
            let base = Vec3::new(cx as f32 + 0.5, ground as f32, cz as f32 + 0.5);
            if big.iter().any(|(q, d)| q.distance(base) < *d) {
                continue;
            }
            // inside the woods trees shed their low branches: taller trunks,
            // crowns above head height; out in the open they stay low and wide
            let woods = if wild { 0.5 + 0.5 * f } else { smoothstep(0.5, 0.68, f) };
            let kind = fbm(p.seed ^ 0x5EC, x / 160.0, z / 160.0, 2);
            let high = ground as f32 / rf > 165.0;
            // mostly broad crowns in red, orange, lime and green; birch
            // groves, a few pines and blossoming cherries between them
            let k = if alpine {
                match rng.f32() {
                    v if v < 0.54 => 1,
                    v if v < 0.61 => 2,
                    _ => 0,
                }
            } else if wild && rng.f32() < 0.38 {
                if kind < 0.41 {
                    2
                } else {
                    1
                }
            } else if (high && rng.f32() < 0.35) || rng.f32() < 0.015 {
                1
            } else if kind < 0.26 {
                2
            } else if kind > 0.44 {
                if rng.f32() < 0.08 {
                    3
                } else {
                    4
                }
            } else {
                0
            };
            // the big crowns keep room between them (from each other 5 m,
            // from smaller trees 3 m)
            let broad = k == 0 || k == 4;
            // Give branches room before the streaming handoff. Wood that
            // reaches an unloaded neighbour counts as support.
            let edge = x.min(z).min(size.x as f32 - x).min(size.z as f32 - z) * 0.1;
            if wild && edge < (if broad { 1.25 } else { 0.8 }) {
                continue;
            }
            let radius = (edge - 0.45).min(2.0);
            if crowns.iter().any(|&(q, qb): &(Vec3, bool)| {
                // Separate woody skeletons even on slopes. Interleaving
                // leaves alone do not pin a cut trunk to another tree.
                if wild {
                    let gap = match (broad, qb) {
                        (true, true) => 4.2,
                        (false, false) => 1.85,
                        _ => 3.35,
                    };
                    return ((q.x - base.x).powi(2) + (q.z - base.z).powi(2)) < (gap * b.m).powi(2);
                }
                let need = if broad && qb {
                    3.6
                } else if broad || qb {
                    3.0
                } else {
                    0.0
                };
                q.distance(base) < need * b.m
            }) {
                continue;
            }
            if wild
                && broad
                && (0..12).any(|i| {
                    let point = base + dir(i as f32 * TAU / 12.0, 0.0) * b.m * 2.05;
                    column(p, point.x as i32, point.z as i32).0 > ground + 16 * r
                })
            {
                continue;
            }
            crowns.push((base, broad));
            trees[k] += 1;
            let (open_az, contrast) = open_side(x, z);
            let open = (contrast > 0.15).then_some(open_az);
            // what falls round the tree
            let mut fallen = LEAVES_PINK;
            match k {
                0 => {
                    let pick = rng.f32();
                    let leaf = if alpine {
                        if pick < 0.95 {
                            LEAVES
                        } else {
                            LEAVES_LIME
                        }
                    } else if (wild || p.scene == crate::gen::Scene::Gorge) && pick < 0.38 {
                        LEAVES_COPPER
                    } else if pick < 0.4 {
                        LEAVES_LIME
                    } else if pick < 0.55 {
                        LEAVES
                    } else {
                        LEAVES_AUTUMN
                    };
                    fallen = leaf;
                    broadleaves.push((base, leaf));
                    if wild {
                        broadleaf(&mut b, &mut rng, base, leaf, woods, MapleForm::Upright, radius)
                    } else {
                        oak(&mut b, &mut rng, base, woods, open, leaf)
                    }
                }
                1 => pine(&mut b, &mut rng, base, woods),
                2 => birch(&mut b, &mut rng, base, woods),
                3 => cherry(&mut b, &mut rng, base, woods),
                _ => {
                    let leaf = if rng.f32() < 0.58 { LEAVES_COPPER } else { LEAVES_AUTUMN };
                    fallen = leaf;
                    broadleaves.push((base, leaf));
                    // deep in the woods upright; where the woods end
                    // sharply one-sided; out in the open forked
                    let form = if wild || woods >= 0.6 {
                        MapleForm::Upright
                    } else if contrast > 0.2 {
                        MapleForm::OneSided(open_az)
                    } else {
                        MapleForm::Forked
                    };
                    maple_forms[match form {
                        MapleForm::Upright => 0,
                        MapleForm::Forked => 1,
                        MapleForm::OneSided(_) => 2,
                    }] += 1;
                    if wild {
                        broadleaf(&mut b, &mut rng, base, leaf, woods, form, radius)
                    } else {
                        maple(&mut b, &mut rng, base, leaf, woods, form)
                    }
                }
            }
            // fallen petals and leaves around blossom and autumn trees
            if k >= 3 || k == 0 {
                let n = (if k == 3 { 900.0 } else { 2600.0 } * rf * rf / 16.0) as usize;
                let spread = if k == 3 { 2.6 } else { 4.6 };
                for _ in 0..n {
                    let d = range(&mut rng, 0.0, 1.0).sqrt() * spread * b.m;
                    let q = base + dir(rng.f32() * TAU, 0.0) * d;
                    let (h, t) = column(p, q.x as i32, q.z as i32);
                    if t == GRASS {
                        b.cell(IVec3::new(q.x as i32, h, q.z as i32), fallen);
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
            let (x, z, mut rng, own) = slot(0xB05, gx, gz, g);
            b.begin(own);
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
            let (x, z, mut rng, own) = slot(0xB0D, gx, gz, g);
            b.begin(own);
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            if blocked(cx, cz, 10 * r) {
                continue;
            }
            let chance = if wild {
                if top == SAND {
                    0.30
                } else {
                    0.22
                }
            } else if p.scene == crate::gen::Scene::Gorge {
                if top == SAND {
                    0.54
                } else {
                    0.32
                }
            } else if top == SAND {
                0.3
            } else {
                0.16
            };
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
            let (x, z, mut rng, own) = slot(0x10C, gx, gz, g);
            b.begin(own);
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
            // in the meadows and on into the edge of the woods
            let meadow = smoothstep(0.62, 0.34, forest(x, z));
            let drift = smoothstep(0.38, 0.66, fbm(p.seed ^ 0xF11, x / 60.0, z / 60.0, 2));
            let chance = if wild || p.scene == crate::gen::Scene::Gorge { meadow * drift + 0.16 } else { meadow * drift * 1.0 + 0.045 };
            if unit(h) >= chance {
                continue;
            }
            let mut rng = Rng::new(h as u64 | 0xF1 << 40);
            b.begin(hash2(p.seed ^ 0x5EED_0F10, gx, gz));
            let x = x + range(&mut rng, -0.9, 0.9);
            let z = z + range(&mut rng, -0.9, 0.9);
            let (cx, cz) = cell_xz(x, z);
            let (ground, top) = column(p, cx, cz);
            if top != GRASS || blocked(cx, cz, 0) {
                continue;
            }
            // drifts of one kind, mostly red, orange and pink
            const KINDS: [u32; 12] = [2, 2, 2, 5, 5, 7, 7, 4, 6, 1, 3, 0];
            let kind = KINDS[((value_noise(p.seed ^ 0xF12, x / 45.0, z / 45.0) * 12.0) as usize).min(11)];
            // a clump of two to four heads
            let heads = 2 + (rng.next_u32() % 3) as usize;
            for i in 0..heads {
                let off = if i == 0 { Vec3::ZERO } else { dir(rng.f32() * TAU, 0.0) * range(&mut rng, 0.05, 0.1) * b.m };
                let (fx, fz) = ((cx as f32 + 0.5 + off.x) as i32, (cz as f32 + 0.5 + off.z) as i32);
                let (g2, t2) = column(p, fx, fz);
                if t2 == GRASS && (g2 - ground).abs() <= 1 {
                    flower(&mut b, &mut rng, Vec3::new(fx as f32 + 0.5, g2 as f32, fz as f32 + 0.5), kind);
                }
            }
        }
    }

    // reeds and cattails at the water's edge
    let g = 3;
    for gz in 0..size.z / g {
        for gx in 0..size.x / g {
            let (x, z, mut rng, own) = slot(0x2EE, gx, gz, g);
            b.begin(own);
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

    let mut f = index(p, b.prims, trees, maple_forms, toadstools, hollows, willows);
    f.broadleaves = broadleaves;
    f
}

/// Shapes per chunk column, in list order.
#[allow(clippy::too_many_arguments)]
fn index(
    p: &GenParams,
    prims: Vec<Prim>,
    trees: [usize; 7],
    maple_forms: [usize; 3],
    toadstools: Vec<Vec3>,
    hollows: Vec<(Vec3, f32)>,
    willows: Vec<(Vec3, f32)>,
) -> Flora {
    let (nx, nz) = (p.chunks.x, p.chunks.z);
    let mut cols = vec![vec![]; (nx * nz) as usize];
    for (i, pr) in prims.iter().enumerate() {
        let (c0, c1) = (pr.lo.div_euclid(IVec3::splat(CHUNK)), (pr.hi - IVec3::ONE).div_euclid(IVec3::splat(CHUNK)));
        for cz in c0.z.max(0)..=c1.z.min(nz - 1) {
            for cx in c0.x.max(0)..=c1.x.min(nx - 1) {
                cols[(cx + cz * nx) as usize].push(i as u32);
            }
        }
    }
    Flora { prims, cols, nx, trees, toadstools, maple_forms, hollows, willows, broadleaves: vec![] }
}

/// What the specimen scene shows, left to right (see [`specimens`]).
pub const SPECIMENS: &[&str] = &[
    "maple upright 1",
    "maple upright 2",
    "maple upright 3",
    "maple upright 4",
    "maple forked 1",
    "maple forked 2",
    "maple forked 3",
    "maple forked 4",
    "maple one-sided 1",
    "maple one-sided 2",
    "maple one-sided 3",
    "maple one-sided 4",
    "oak",
    "pine",
    "cherry",
    "plane tree",
    "plane tree, hollow",
    "willow",
];

/// Room each specimen gets along the row, in 10 cm units.
pub fn specimen_width(i: usize) -> i32 {
    match i {
        15 | 16 => 130,
        17 => 90,
        // the broad crowns
        0..=12 => 100,
        _ => 70,
    }
}

/// Centre of specimen `i` along the row and the row's length, 10 cm units.
pub fn specimen_x(i: usize) -> i32 {
    (0..i).map(specimen_width).sum::<i32>() + specimen_width(i) / 2
}

pub fn specimen_row() -> i32 {
    (0..SPECIMENS.len()).map(specimen_width).sum()
}

/// Trees in a row on flat ground for comparing shapes ([`SPECIMENS`]): 12
/// maples (four of each form, their own seeds), then an oak, a pine, a
/// cherry, two plane trees (the second hollow, its doorway towards -z: the
/// camera) and a willow. One-sided maples reach towards +x, across the camera's view. `bare`
/// leaves the leaves out. Returns the plants and each tree's base (cells).
pub fn specimens(p: &GenParams, bare: bool) -> (Flora, Vec<Vec3>) {
    let rf = p.res as f32;
    let mut b = Builder { prims: vec![], m: 10.0 * rf, seed: 0, bare };
    let mut bases = vec![];
    for i in 0..SPECIMENS.len() {
        bases.push(specimen(&mut b, p, i));
    }
    let (hollow, willow) = ((bases[16], 3.0 * TAU / 4.0), (bases[17], 0.0));
    (index(p, b.prims, [1, 1, 0, 1, 12, 2, 1], [4, 4, 4], vec![], vec![hollow], vec![willow]), bases)
}

/// Specimen `i` into `b`; its base.
fn specimen(b: &mut Builder, p: &GenParams, i: usize) -> Vec3 {
    let z = (p.size().z / 2) as f32;
    let x = (specimen_x(i) * p.res) as f32 + 0.5;
    let (ground, _) = column(p, x as i32, z as i32);
    let base = Vec3::new(x, ground as f32, z + 0.5);
    let own = hash2(p.seed ^ 0x5BEC, i as i32, 0);
    b.begin(own);
    let mut rng = Rng::new(own as u64 | 0x5BEC << 32);
    let leaf = if i.is_multiple_of(2) { LEAVES_AUTUMN } else { LEAVES_COPPER };
    match i {
        0..=11 => {
            let form = [MapleForm::Upright, MapleForm::Forked, MapleForm::OneSided(0.0)][i / 4];
            maple(b, &mut rng, base, leaf, 0.0, form);
        }
        12 => oak(b, &mut rng, base, 0.0, None, LEAVES_LIME),
        13 => pine(b, &mut rng, base, 0.0),
        14 => cherry(b, &mut rng, base, 0.0),
        // the hollow one's doorway faces the camera (-z: the fourth side)
        15 | 16 => {
            plane(b, &mut rng, base, i == 16, Some(3));
        }
        _ => willow(b, &mut rng, base, 0.0),
    }
    base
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
            if lo.cmpge(hi).any() {
                continue;
            }
            pr.cover(lo, hi, |q, m| {
                let Some(Some(ch)) = chunks.get_mut((q.y / CHUNK) as usize) else { return };
                let l = IVec3::new(q.x - x0, q.y % CHUNK, q.z - z0);
                let ok = match pr.rule {
                    Rule::Solid => true,
                    Rule::Fill => ch.get(l) == AIR_ID,
                    Rule::Reed => !matches!(ch.get(l), LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE),
                };
                if ok {
                    ch.set(l, m);
                }
            });
        }
    }
}

const AIR_ID: MaterialId = crate::world::AIR;

/// Thinnest limb, in cells: every cell the axis passes through has its
/// centre within √3/2 of it, so a thin twig or stem at any slant stays in
/// one face-joined piece (at 0.62 a slanted one fell apart into cells
/// touching only at their edges, which hold nothing together).
const MIN_LIMB_R: f32 = 0.87;

/// Axes in a leaf's plane (normal `n`), the angle round it measured from
/// the first.
#[inline]
fn leaf_plane(n: Vec3) -> (Vec3, Vec3) {
    let u = if n.y.abs() < 0.9 { n.cross(Vec3::Y).normalize() } else { n.cross(Vec3::X).normalize() };
    (u, n.cross(u))
}

/// Largest error of [`atan2_quick`], radians, with room to spare (measured
/// 1.0e-5 over the circle; see the test `quick_leaf_maths`).
const ATAN_ERR: f32 = 1e-4;
/// Largest error of [`abs_cos`] for arguments up to 40, with room to spare.
const COS_ERR: f32 = 1e-4;

/// `y.atan2(x)` to within [`ATAN_ERR`], without the library call.
#[inline]
fn atan2_quick(y: f32, x: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let (ax, ay) = (x.abs(), y.abs());
    let (lo, hi) = (ax.min(ay), ax.max(ay));
    if hi == 0.0 {
        return 0.0;
    }
    let a = lo / hi;
    let s = a * a;
    let mut t = ((((0.020_835_1 * s - 0.085_133) * s + 0.180_141) * s - 0.330_299_5) * s + 0.999_866) * a;
    if ay > ax {
        t = FRAC_PI_2 - t;
    }
    if x < 0.0 {
        t = PI - t;
    }
    if y.is_sign_negative() {
        -t
    } else {
        t
    }
}

/// `x.cos().abs()` to within [`COS_ERR`] for |x| up to 40.
#[inline]
fn abs_cos(x: f32) -> f32 {
    use std::f32::consts::PI;
    let t = x.abs();
    // (not `%` or `floor`: library calls; `t` is not negative)
    let t = t - ((t * (1.0 / PI)) as i32) as f32 * PI;
    let t = t.clamp(0.0, PI);
    let t = t.min(PI - t);
    let s = t * t;
    1.0 + s * (-0.5 + s * (1.0 / 24.0 + s * (-1.0 / 720.0 + s * (1.0 / 40320.0 - s / 3628800.0))))
}

const IN: u8 = 1;

struct LeafMask {
    lo: IVec3,
    d: IVec3,
    state: Vec<u8>,
    spans: Vec<(u16, u16)>,
}

/// One step along the walk from a leaf cell to its centre cell, `d` away:
/// along the axis it is furthest on.
#[inline]
fn step_home(d: IVec3) -> IVec3 {
    let a = d.abs();
    if a.x >= a.y && a.x >= a.z {
        IVec3::X * d.x.signum()
    } else if a.y >= a.z {
        IVec3::Y * d.y.signum()
    } else {
        IVec3::Z * d.z.signum()
    }
}

/// A leaf cluster's test of points, what it needs worked out once.
#[derive(Clone, Copy)]
struct LeafTest {
    c: Vec3,
    n: Vec3,
    u: Vec3,
    v: Vec3,
    r: f32,
    th: f32,
    rot: f32,
    lobes: u8,
    rr2: f32,
    r_in2: f32,
    k: f32,
    e: f32,
}

impl LeafTest {
    fn new(p: &Prim) -> Option<Self> {
        let Shape::Leaf { c, n, r, th, rot, lobes } = p.shape else { return None };
        let (u, v) = leaf_plane(n);
        let r_in = r * 0.42;
        let k = 0.5 * lobes as f32;
        let e = r * (0.87 * (k * ATAN_ERR + COS_ERR)) + r * 1e-5;
        Some(Self { c, n, u, v, r, th, rot, lobes, rr2: r * r, r_in2: r_in * r_in, k, e })
    }

    /// Whether point `p` is inside the leaf's star.
    #[inline(always)]
    fn has(&self, p: Vec3) -> bool {
        let (r, th) = (self.r, self.th);
        let d = p - self.c;
        let y = d.dot(self.n);
        let flat = d - self.n * y;
        let rho2 = flat.length_squared();
        let yy = (y / th) * (y / th);
        if yy + rho2 / self.rr2 > 1.0 {
            return false;
        }
        // inside the notches' depth whatever the angle: the outline below
        // is never nearer than 0.42 r (the same sum, so the same rounding)
        if yy + rho2 / self.r_in2 <= 1.0 {
            return true;
        }
        let (fx, fy) = (flat.dot(self.u), flat.dot(self.v));
        // broad lobes with pointed tips and deep notches, like a maple leaf:
        // first with a quick angle and cosine, good to `ATAN_ERR` and
        // `COS_ERR`; most cells are that far from the outline, the rest
        // are worked out exactly as always (so the leaf is the same to the cell)
        let lobe = abs_cos(self.k * (atan2_quick(fy, fx) - self.rot));
        let rr = r * (0.42 + 0.58 * lobe * lobe.sqrt());
        let (e, tol) = (self.e, 1e-4);
        if yy + rho2 / ((rr + e) * (rr + e)) > 1.0 + tol {
            return false;
        }
        if yy + rho2 / ((rr - e) * (rr - e)) < 1.0 - tol {
            return true;
        }
        Prim::leaf_outline_has(fx, fy, yy, rho2, r, self.rot, self.lobes)
    }
}

impl Prim {
    /// Whether point `p` is inside this leaf cluster's star.
    #[inline]
    fn leaf_has(&self, p: Vec3) -> bool {
        LeafTest::new(self).is_some_and(|t| t.has(p))
    }

    /// The exact test of a point against a leaf's lobed outline: `fx`, `fy`
    /// its place in the leaf's plane, `yy` its height across it (in
    /// thicknesses, squared), `rho2` its distance² from the centre line.
    #[inline(never)]
    fn leaf_outline_has(fx: f32, fy: f32, yy: f32, rho2: f32, r: f32, rot: f32, lobes: u8) -> bool {
        let phi = fy.atan2(fx);
        let lobe = (0.5 * lobes as f32 * (phi - rot)).cos().abs();
        let rr = r * (0.42 + 0.58 * lobe * lobe.sqrt());
        yy + rho2 / (rr * rr) <= 1.0
    }

    /// The cells of the box `lo..hi` (inside this shape's box) it covers,
    /// in z, y, x order, with their material: [`Prim::material_at`] of each.
    fn cover(&self, lo: IVec3, hi: IVec3, mut put: impl FnMut(IVec3, MaterialId)) {
        let Some(mask) = self.leaf_mask(lo, hi) else {
            for z in lo.z..hi.z {
                for y in lo.y..hi.y {
                    let (x0, x1) = self.row_span(y, z).map_or((lo.x, hi.x), |(a, b)| (a.max(lo.x), b.min(hi.x)));
                    for x in x0..x1 {
                        let q = IVec3::new(x, y, z);
                        if let Some(m) = self.material_at(q) {
                            put(q, m);
                        }
                    }
                }
            }
            return;
        };
        let (o, d) = (mask.lo, mask.d);
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                let row = (y - o.y + d.y * (z - o.z)) as usize;
                let (a, b) = mask.spans[row];
                let (x0, x1) = (lo.x.max(o.x + a as i32), hi.x.min(o.x + b as i32));
                for x in x0..x1 {
                    if mask.state[(x - o.x) as usize + d.x as usize * row] == IN {
                        put(IVec3::new(x, y, z), self.mat);
                    }
                }
            }
        }
    }

    /// For a limb, the cells of row (y, z) that may be in it, a little
    /// more than the cells within its thickest radius of its axis line (a
    /// slanted limb's box is mostly empty). None: the whole row.
    fn row_span(&self, y: i32, z: i32) -> Option<(i32, i32)> {
        let Shape::Limb { a, b, ra, rb } = self.shape else { return None };
        let (a, ab) = (a.as_dvec3(), (b - a).as_dvec3());
        let len = ab.length();
        if len < 1e-3 {
            return None;
        }
        let u = ab / len;
        let r = ra.max(rb).max(MIN_LIMB_R) as f64 + 1.0;
        // distance² from the line of (x + 0.5, y + 0.5, z + 0.5), as
        // qa t² + qb t + qc with t = x + 0.5 - a.x
        let (wy, wz) = (y as f64 + 0.5 - a.y, z as f64 + 0.5 - a.z);
        let k = wy * u.y + wz * u.z;
        let (qa, qb, qc) = (1.0 - u.x * u.x, -2.0 * u.x * k, wy * wy + wz * wz - k * k - r * r);
        if qa < 1e-6 {
            // along x: the whole row or none of it
            return Some(if qc > 1.0 { (0, 0) } else { (i32::MIN, i32::MAX) });
        }
        let disc = qb * qb - 4.0 * qa * qc;
        if disc < 0.0 {
            return Some((0, 0));
        }
        let s = disc.sqrt();
        let (t0, t1) = ((-qb - s) / (2.0 * qa), (-qb + s) / (2.0 * qa));
        Some(((t0 + a.x - 0.5).floor() as i32 - 1, (t1 + a.x - 0.5).ceil() as i32 + 2))
    }

    /// For a leaf, the cells of row (y, z) that may be in its ellipsoid (a
    /// cell or two more each way). None: none of them.
    fn leaf_row(&self, y: i32, z: i32) -> Option<(i32, i32)> {
        let Shape::Leaf { c, n, r, th, .. } = self.shape else { return None };
        let (c, n) = (c.as_dvec3(), n.as_dvec3());
        // a hair wider than the ellipsoid (the test in f32 rounds), the
        // cells at the ends of the row a cell or two more
        let (r, th) = (r as f64 * 1.001 + 1e-3, th as f64 * 1.001 + 1e-3);
        let (wy, wz) = (y as f64 + 0.5 - c.y, z as f64 + 0.5 - c.z);
        let k = wy * n.y + wz * n.z;
        let al = 1.0 / (th * th) - 1.0 / (r * r);
        let (qa, qb, qc) = (al * n.x * n.x + 1.0 / (r * r), 2.0 * al * n.x * k, al * k * k + (wy * wy + wz * wz) / (r * r) - 1.0);
        let disc = qb * qb - 4.0 * qa * qc;
        if disc < 0.0 {
            return None;
        }
        let s = disc.sqrt();
        let (t0, t1) = ((-qb - s) / (2.0 * qa), (-qb + s) / (2.0 * qa));
        Some(((t0 + c.x - 0.5).floor() as i32 - 1, (t1 + c.x - 0.5).ceil() as i32 + 2))
    }

    /// Visit rows away from the centre. In the middle of a row the
    /// step towards home goes to the preceding y or z row. On each wing
    /// it moves along x, so the first gap excludes the rest of that wing.
    /// This is the same walk as material_at with no per-cell path stack.
    fn leaf_mask(&self, want_lo: IVec3, want_hi: IVec3) -> Option<LeafMask> {
        let test = LeafTest::new(self)?;
        let home = test.c.floor().as_ivec3();
        if home.cmplt(self.lo).any() || home.cmpge(self.hi).any() {
            return None;
        }
        // No walk can leave the box enclosing the request and the centre.
        let lo = want_lo.min(home);
        let d = want_hi.max(home + IVec3::ONE) - lo;
        let h = home - lo;
        let mut state = vec![0u8; (d.x * d.y * d.z) as usize];
        let mut spans = vec![(0u16, 0u16); (d.y * d.z) as usize];
        state[(h.x + d.x * (h.y + d.y * h.z)) as usize] = IN;
        let outward = |m: i32, end: i32| (m..end).chain((0..m).rev());
        for z in outward(h.z, d.z) {
            for y in outward(h.y, d.y) {
                let yz = y + d.y * z;
                let row = d.x * yz;
                let centre = y == h.y && z == h.z;
                let (mut a, mut b) = self.leaf_row(lo.y + y, lo.z + z).map_or((h.x, h.x), |(a, b)| ((a - lo.x).max(0), (b - lo.x).min(d.x)));
                if centre {
                    a = a.min(h.x);
                    b = b.max(h.x + 1);
                }
                if a >= b {
                    continue;
                }
                spans[yz as usize] = (a as u16, b as u16);
                let (dy, dz) = (y - h.y, z - h.z);
                let radius = dy.abs().max(dz.abs());
                let point = |x| (lo + IVec3::new(x, y, z)).as_vec3() + Vec3::splat(0.5);
                if radius > 0 {
                    let stride = if dy.abs() >= dz.abs() { d.x * dy.signum() } else { d.x * d.y * dz.signum() };
                    for x in a.max(h.x - radius + 1)..b.min(h.x + radius) {
                        if state[(row + x - stride) as usize] == IN && test.has(point(x)) {
                            state[(row + x) as usize] = IN;
                        }
                    }
                }
                let wing = radius.max(1);
                for x in (a..b.min(h.x - wing + 1)).rev() {
                    let k = (row + x) as usize;
                    if state[k + 1] != IN || !test.has(point(x)) {
                        break;
                    }
                    state[k] = IN;
                }
                for x in a.max(h.x + wing)..b {
                    let k = (row + x) as usize;
                    if state[k - 1] != IN || !test.has(point(x)) {
                        break;
                    }
                    state[k] = IN;
                }
            }
        }
        Some(LeafMask { lo, d, state, spans })
    }

    /// The material this shape puts in cell `q`, if it covers it.
    #[inline]
    fn material_at(&self, q: IVec3) -> Option<MaterialId> {
        let pc = q.as_vec3() + Vec3::splat(0.5);
        match self.shape {
            Shape::Cell(c) => (c == q).then_some(self.mat),
            Shape::Box { lo, hi } => (pc.cmpge(lo).all() && pc.cmplt(hi).all()).then_some(self.mat),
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
            Shape::Leaf { c, .. } => {
                // every cell on a straight walk (one axis at a time) to the
                // centre cell must be in the leaf too, so it all hangs
                // together face to face: no lobe tip ever comes loose
                let home = c.floor().as_ivec3();
                let mut p = q;
                while p != home {
                    if !self.leaf_has(p.as_vec3() + Vec3::splat(0.5)) {
                        return None;
                    }
                    p += step_home(home - p);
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

/// Kinds of tree in the far land ([`crate::far`]): the landscape's own,
/// so that its woods go on past the world's edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FarSpecies {
    Pine,
    Birch,
    Oak,
    /// Autumn maple.
    Maple,
    /// Maple in copper leaf.
    Copper,
    /// Broad-leaved tree in lime leaf.
    Lime,
    /// Narrow crowns that fit the closer spacing in Wildwood.
    Woodland,
    /// The same in summer green.
    Summer,
}

/// The original distant tree models, prewarmed for older landscapes.
pub(crate) const FAR_SPECIES: [FarSpecies; 6] = [FarSpecies::Lime, FarSpecies::Copper, FarSpecies::Maple, FarSpecies::Oak, FarSpecies::Pine, FarSpecies::Birch];

/// Shapes of each far kind (each is also drawn mirrored, four ways).
pub(crate) const FAR_VARIANTS: u32 = 4;

/// A far tree at one level (cells `2^shift` fine cells wide): runs of cells
/// along x, row by row, around the cell whose low corner is its base.
pub(crate) struct Runs {
    /// The box's lowest cell, from the base.
    pub lo: IVec3,
    /// Rows along y in the box (they go z by z).
    pub ys: i32,
    pub zs: i32,
    /// Occupied x interval relative to the trunk, then occupied y rows
    /// for each z slice. A fine column usually misses most of the crown.
    pub slices: Vec<[i32; 4]>,
    /// Row `y + ys * z` holds `runs[rows[k]..rows[k + 1]]`.
    pub rows: Vec<u32>,
    /// x from and to (exclusive), from the base, and the material.
    pub runs: Vec<(i16, i16, MaterialId)>,
}

/// A far tree at every level, finest first: its fine cells drawn once,
/// coarser ones made from them like the world's own levels are.
pub(crate) struct FarTree {
    pub levels: Vec<Runs>,
}

/// The shapes of variant `v` of `species` (base at the origin, in fine
/// cells of `res`): a little larger than the landscape's trees, as the far
/// land's trees have room to grow.
fn far_prims(species: FarSpecies, v: u32, res: i32) -> Vec<Prim> {
    let k = v as f32 / (FAR_VARIANTS - 1) as f32;
    // (the broad crowns are already as wide as the far land allows)
    let scale = if matches!(species, FarSpecies::Pine | FarSpecies::Birch) { 1.15 + 0.35 * k } else { 1.0 + 0.15 * k };
    let mut b = Builder { prims: vec![], m: 10.0 * res as f32 * scale, seed: 0, bare: false };
    let tag = species as u32;
    let mut rng = Rng::new(hash2(0xFA77_EE50 ^ tag, v as i32, 0) as u64);
    b.begin(hash2(0x5EED_FA70 ^ tag, v as i32, 0));
    let woods = [0.0, 0.6, 0.3, 0.9][(v % 4) as usize];
    let base = Vec3::ZERO;
    let form = |rng: &mut Rng| match v % 4 {
        0 | 3 => MapleForm::Upright,
        1 => MapleForm::Forked,
        _ => MapleForm::OneSided(rng.f32() * TAU),
    };
    match species {
        FarSpecies::Woodland => {
            let leaf = [LEAVES_LIME, LEAVES_COPPER, LEAVES_AUTUMN, LEAVES][(v % 4) as usize];
            broadleaf(&mut b, &mut rng, base, leaf, 0.75, MapleForm::Upright, 1.8);
        }
        FarSpecies::Summer => {
            let leaf = if v == 3 { LEAVES_LIME } else { LEAVES };
            broadleaf(&mut b, &mut rng, base, leaf, 0.6 + 0.1 * v as f32, MapleForm::Upright, 1.8 + 0.12 * v as f32);
        }
        FarSpecies::Pine => pine(&mut b, &mut rng, base, woods),
        FarSpecies::Birch => birch(&mut b, &mut rng, base, woods),
        FarSpecies::Oak => oak(&mut b, &mut rng, base, woods, None, LEAVES),
        FarSpecies::Lime => oak(&mut b, &mut rng, base, woods, None, LEAVES_LIME),
        FarSpecies::Maple => {
            let f = form(&mut rng);
            maple(&mut b, &mut rng, base, LEAVES_AUTUMN, woods, f)
        }
        FarSpecies::Copper => {
            let f = form(&mut rng);
            maple(&mut b, &mut rng, base, LEAVES_COPPER, woods, f)
        }
    }
    b.prims
}

/// Trees that grow up from a planted sapling (see [`grown`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Grown {
    /// A cherry in blossom.
    Cherry,
    Pine,
    Birch,
    /// A maple in copper leaf.
    Copper,
    /// A broad-leaved tree in lime leaf.
    Lime,
}

impl Grown {
    pub const ALL: [Grown; 5] = [Grown::Cherry, Grown::Pine, Grown::Birch, Grown::Copper, Grown::Lime];
}

/// A grown tree's cells, as runs along x (start relative to the base,
/// length, material), ordered by row: by y, then z, then x.
#[derive(Debug)]
pub struct GrownTree {
    pub runs: Vec<(IVec3, u32, MaterialId)>,
    /// The box round it, relative to the base.
    pub lo: IVec3,
    pub hi: IVec3,
}

impl GrownTree {
    /// The runs in rows `lo..hi` (cells above the base).
    pub fn rows(&self, lo: i32, hi: i32) -> &[(IVec3, u32, MaterialId)] {
        let a = self.runs.partition_point(|r| r.0.y < lo);
        let b = self.runs.partition_point(|r| r.0.y < hi);
        &self.runs[a..b.max(a)]
    }

    /// Cells in it.
    pub fn cells(&self) -> usize {
        self.runs.iter().map(|r| r.1 as usize).sum()
    }
}

type GrownKey = (Grown, u32, i32);

fn grown_cache() -> &'static std::sync::Mutex<std::collections::HashMap<GrownKey, std::sync::Arc<GrownTree>>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<GrownKey, std::sync::Arc<GrownTree>>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The tree of `kind` that grows from a planted sapling, as the landscape
/// grows them, its base at the origin, in cells of `res`; `seed` picks its
/// shape, the roots reach below the base. Drawing one takes a fraction of
/// a second: the last few drawn are kept, and [`grown_ready`] draws one
/// ahead on another thread.
pub fn grown(kind: Grown, seed: u32, res: i32) -> std::sync::Arc<GrownTree> {
    let key = (kind, seed, res);
    if let Some(t) = grown_cache().lock().unwrap().get(&key) {
        return t.clone();
    }
    let tree = std::sync::Arc::new(draw_grown(kind, seed, res));
    let mut cache = grown_cache().lock().unwrap();
    if cache.len() >= 12 {
        let old = *cache.keys().next().unwrap();
        cache.remove(&old);
    }
    cache.insert(key, tree.clone());
    tree
}

/// The tree [`grown`] gives, if it is drawn already; else it starts
/// drawing it on another thread (once) and says `None`.
pub fn grown_ready(kind: Grown, seed: u32, res: i32) -> Option<std::sync::Arc<GrownTree>> {
    static DRAWING: std::sync::Mutex<Vec<GrownKey>> = std::sync::Mutex::new(Vec::new());
    let key = (kind, seed, res);
    if let Some(t) = grown_cache().lock().unwrap().get(&key) {
        return Some(t.clone());
    }
    let mut drawing = DRAWING.lock().unwrap();
    if !drawing.contains(&key) {
        drawing.push(key);
        std::thread::spawn(move || {
            grown(kind, seed, res);
            DRAWING.lock().unwrap().retain(|k| *k != key);
        });
    }
    None
}

fn draw_grown(kind: Grown, seed: u32, res: i32) -> GrownTree {
    // the broad crowns a size smaller than the landscape's old trees: a
    // planted tree in its prime, not a veteran
    let scale = match kind {
        Grown::Copper | Grown::Lime => 0.72,
        Grown::Birch => 1.15,
        _ => 1.0,
    };
    let mut b = Builder { prims: vec![], m: 10.0 * res as f32 * scale, seed: 0, bare: false };
    let tag = kind as u32;
    let mut rng = Rng::new(hash2(0x6E0_57A6 ^ tag, seed as i32, 7) as u64);
    b.begin(hash2(0x05EE_D6E0 ^ tag, seed as i32, 3));
    let base = Vec3::new(0.5, 0.0, 0.5);
    match kind {
        Grown::Cherry => cherry(&mut b, &mut rng, base, 0.35),
        Grown::Pine => pine(&mut b, &mut rng, base, 0.2),
        Grown::Birch => birch(&mut b, &mut rng, base, 0.2),
        Grown::Copper => {
            let form = if seed % 3 == 1 { MapleForm::Forked } else { MapleForm::Upright };
            maple(&mut b, &mut rng, base, LEAVES_COPPER, 0.2, form)
        }
        Grown::Lime => oak(&mut b, &mut rng, base, 0.2, None, LEAVES_LIME),
    }
    let prims = b.prims;
    let lo = prims.iter().fold(IVec3::MAX, |a, p| a.min(p.lo));
    let hi = prims.iter().fold(IVec3::MIN, |a, p| a.max(p.hi));
    // drawn a tile at a time (the box is mostly air)
    const TILE: i32 = 64;
    let tiles = (hi - lo + IVec3::splat(TILE - 1)) / TILE;
    let mut runs = vec![];
    for tz in 0..tiles.z {
        for ty in 0..tiles.y {
            for tx in 0..tiles.x {
                let t0 = lo + IVec3::new(tx, ty, tz) * TILE;
                let t1 = (t0 + IVec3::splat(TILE)).min(hi);
                let mut part = crate::prefab::Prefab::new(t1 - t0);
                for pr in &prims {
                    let (a, z) = (pr.lo.max(t0), pr.hi.min(t1));
                    if a.cmpge(z).any() {
                        continue;
                    }
                    pr.cover(a, z, |q, m| {
                        let l = q - t0;
                        let ok = match pr.rule {
                            Rule::Solid => true,
                            Rule::Fill => part.get(l) == AIR_ID,
                            Rule::Reed => !matches!(part.get(l), LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE),
                        };
                        if ok {
                            part.set(l, m);
                        }
                    });
                }
                runs.extend(part.spans(t0));
            }
        }
    }
    runs.sort_unstable_by_key(|r| (r.0.y, r.0.z, r.0.x));
    // runs cut at tile edges join up again
    let mut joined: Vec<(IVec3, u32, MaterialId)> = Vec::with_capacity(runs.len());
    for r in runs {
        if let Some(last) = joined.last_mut() {
            if last.2 == r.2 && last.0.y == r.0.y && last.0.z == r.0.z && last.0.x + last.1 as i32 == r.0.x {
                last.1 += r.1;
                continue;
            }
        }
        joined.push(r);
    }
    GrownTree { runs: joined, lo, hi }
}

/// Cells of a box while a far tree is drawn (8³ bricks, the all-air ones
/// not stored: a broad crown's box at 2.5 cm is 60 million cells, mostly
/// air).
struct Dense {
    lo: IVec3,
    cells: crate::body_cells::BodyCells,
}

impl Dense {
    /// The next coarser level, cell by cell from its eight children.
    fn coarser(&self) -> Dense {
        let lo = self.lo.div_euclid(IVec3::splat(2));
        let hi = (self.lo + self.cells.dims() + IVec3::ONE).div_euclid(IVec3::splat(2));
        let mut cells = crate::body_cells::BodyCells::new(hi - lo);
        let width = ((hi.x - lo.x) * 2) as usize;
        let start = (self.lo.x - 2 * lo.x) as usize;
        let mut rows = vec![AIR_ID; 4 * width];
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                // two fine rows a coarse row covers that are all air: air
                let (fy, fz) = (2 * y - self.lo.y, 2 * z - self.lo.z);
                let d = self.cells.dims();
                let stored = |y: i32, z: i32| (0..d.y).contains(&y) && (0..d.z).contains(&z) && self.cells.row_stored(y, z);
                if !(stored(fy, fz) || stored(fy + 1, fz) || stored(fy, fz + 1) || stored(fy + 1, fz + 1)) {
                    continue;
                }
                // Unpack four child rows once, with air padding at odd bounds.
                for (k, row) in rows.chunks_exact_mut(width).enumerate() {
                    let (y, z) = (fy + (k as i32 & 1), fz + (k as i32 >> 1));
                    if (0..d.y).contains(&y) && (0..d.z).contains(&z) {
                        self.cells.row(y, z, &mut row[start..]);
                    } else {
                        row.fill(AIR_ID)
                    }
                }
                for x in lo.x..hi.x {
                    let i = ((x - lo.x) * 2) as usize;
                    let m: [MaterialId; 8] = std::array::from_fn(|k| rows[i + (k & 1) + (k >> 1) * width]);
                    if m == [AIR_ID; 8] {
                        continue;
                    }
                    let m = crate::lod::coarse_cell(m);
                    if m != AIR_ID {
                        cells.set(IVec3::new(x, y, z) - lo, m);
                    }
                }
            }
        }
        Dense { lo, cells }
    }

    fn runs(&self) -> Runs {
        let d = self.cells.dims();
        let (ys, zs) = (d.y, d.z);
        let mut rows = Vec::with_capacity((ys * zs) as usize + 1);
        let mut slices = Vec::with_capacity(zs as usize);
        let mut runs = vec![];
        let mut row = vec![AIR_ID; d.x as usize];
        for z in 0..zs {
            let mut span = [i32::MAX, i32::MIN, ys, 0];
            for y in 0..ys {
                rows.push(runs.len() as u32);
                if !self.cells.row(y, z, &mut row) {
                    continue;
                }
                let mut x = 0;
                while x < row.len() {
                    let m = row[x];
                    let start = x;
                    while x < row.len() && row[x] == m {
                        x += 1;
                    }
                    if m != AIR_ID {
                        let x0 = self.lo.x + start as i32;
                        let x1 = self.lo.x + x as i32;
                        span[0] = span[0].min(x0);
                        span[1] = span[1].max(x1);
                        span[2] = span[2].min(y);
                        span[3] = y + 1;
                        runs.push((x0 as i16, x1 as i16, m));
                    }
                }
            }
            slices.push(span);
        }
        rows.push(runs.len() as u32);
        Runs { lo: self.lo, ys, zs, slices, rows, runs }
    }
}

/// Draw variant `v` of `species` at every level up to `levels - 1`.
fn draw_far_tree(species: FarSpecies, v: u32, res: i32, levels: usize) -> FarTree {
    let prims = far_prims(species, v, res);
    let lo = prims.iter().fold(IVec3::splat(i32::MAX), |a, p| a.min(p.lo));
    let hi = prims.iter().fold(IVec3::splat(i32::MIN), |a, p| a.max(p.hi));
    let mut d = Dense { lo, cells: crate::body_cells::BodyCells::new(hi - lo) };
    for pr in &prims {
        pr.cover(pr.lo, pr.hi, |q, m| {
            let l = q - lo;
            if pr.rule != Rule::Fill || d.cells.get(l) == AIR_ID {
                d.cells.set(l, m);
            }
        });
    }
    let mut out = vec![d.runs()];
    for _ in 1..levels {
        d = d.coarser();
        out.push(d.runs());
    }
    FarTree { levels: out }
}

/// Variant `v` of `species` at voxel size `res`, drawn once and kept.
pub(crate) fn far_tree(species: FarSpecies, v: u32, res: i32) -> std::sync::Arc<FarTree> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    type Slot = Arc<OnceLock<Arc<FarTree>>>;
    type Slots = Mutex<HashMap<(FarSpecies, u32, i32), Slot>>;
    static TREES: OnceLock<Slots> = OnceLock::new();
    let slot = TREES.get_or_init(Default::default).lock().unwrap().entry((species, v, res)).or_default().clone();
    // drawn outside the lock: other kinds are drawn meanwhile on other
    // threads (a broad crown's cells take some 20 MB while it is drawn)
    slot.get_or_init(|| Arc::new(draw_far_tree(species, v, res, crate::lod::MAX_LEVELS + 1))).clone()
}

/// Draw every far tree model for voxel size `res` now, on all cores (the
/// coarse levels and the land round the eye then find them drawn: drawn
/// as they are first met, one by one, they held the first far land up for
/// 12-14 s at 2.5 cm).
pub fn prepare_far_trees(res: i32) {
    prepare_species(res, &FAR_SPECIES);
}

/// Warm only the variants that can actually appear in this landscape.
/// Woodland uses a different crown and never samples the four broad forms.
pub fn prepare_scene_trees(scene: crate::gen::Scene, res: i32) {
    if scene == crate::gen::Scene::Alpine {
        prepare_species(res, &[FarSpecies::Summer, FarSpecies::Pine, FarSpecies::Birch]);
    } else if scene.woodland() {
        prepare_species(res, &[FarSpecies::Woodland, FarSpecies::Pine, FarSpecies::Birch]);
    } else {
        prepare_far_trees(res);
    }
}

fn prepare_species(res: i32, species: &[FarSpecies]) {
    let all: Vec<(FarSpecies, u32)> = species.iter().flat_map(|&s| (0..FAR_VARIANTS).map(move |v| (s, v))).collect();
    // taken one by one from the list, broad crowns first, so no core is
    // left drawing one at the end
    let next = std::sync::atomic::AtomicUsize::new(0);
    let cores = std::thread::available_parallelism().map_or(1, usize::from).min(all.len());
    std::thread::scope(|sc| {
        for _ in 0..cores {
            sc.spawn(|| {
                while let Some(&(s, v)) = all.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    far_tree(s, v, res);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_chunks, generate_world};

    /// The quick angle and cosine of the leaf test are as close as their
    /// bounds say, and the leaf test gives the exact one's answer.
    #[test]
    fn quick_leaf_maths() {
        let mut worst = (0f32, 0f32);
        for i in 0..200_000 {
            let a = i as f32 * 0.000_031_4;
            for r in [1e-3f32, 1.0, 37.0] {
                let (x, y) = (r * a.cos(), r * a.sin());
                for (x, y) in [(x, y), (-x, y), (x, -y), (-x, -y), (y, x)] {
                    worst.0 = worst.0.max((atan2_quick(y, x) - y.atan2(x)).abs());
                }
            }
            let x = -40.0 + i as f32 * 0.0004;
            worst.1 = worst.1.max((abs_cos(x) - x.cos().abs()).abs());
        }
        assert!(worst.0 < ATAN_ERR * 0.5 && worst.1 < COS_ERR * 0.5, "{worst:?}");
        let prims = build(&GenParams::default(), None).prims;
        let mut n = 0;
        for pr in prims.iter().filter(|p| matches!(p.shape, Shape::Leaf { .. })).take(2000) {
            let Shape::Leaf { c, n: nn, r, th, rot, lobes } = pr.shape else { unreachable!() };
            let plane = leaf_plane(nn);
            for z in pr.lo.z..pr.hi.z {
                for y in pr.lo.y..pr.hi.y {
                    for x in pr.lo.x..pr.hi.x {
                        let p = IVec3::new(x, y, z).as_vec3() + Vec3::splat(0.5);
                        let d = p - c;
                        let h = d.dot(nn);
                        let flat = d - nn * h;
                        let yy = (h / th) * (h / th);
                        let exact = yy + flat.length_squared() / (r * r) <= 1.0
                            && (yy + flat.length_squared() / (r * r * 0.42 * 0.42) <= 1.0
                                || Prim::leaf_outline_has(flat.dot(plane.0), flat.dot(plane.1), yy, flat.length_squared(), r, rot, lobes));
                        assert_eq!(pr.leaf_has(p), exact, "{p}");
                        n += 1;
                    }
                }
            }
        }
        assert!(n > 100_000);
    }

    /// A shape's cells drawn a box at a time (a leaf's walks to its centre
    /// shared) are the cells it covers one by one.
    #[test]
    fn clipped_leaves_follow_the_same_walk_as_whole_leaves() {
        for res in [2, 4, 8] {
            let prims = far_prims(FarSpecies::Woodland, 1, res);
            let mut n = 0;
            for pr in prims.iter().filter(|p| matches!(p.shape, Shape::Leaf { .. })).take(40) {
                n += 1;
                for i in 0..8 {
                    let split = (pr.lo + pr.hi).div_euclid(IVec3::splat(2));
                    let mask = IVec3::new(i & 1, (i >> 1) & 1, i >> 2).cmpne(IVec3::ZERO);
                    let lo = IVec3::select(mask, split, pr.lo);
                    let hi = IVec3::select(mask, pr.hi, split);
                    let mut got = vec![];
                    pr.cover(lo, hi, |p, m| got.push((p, m)));
                    let mut want = vec![];
                    for z in lo.z..hi.z {
                        for y in lo.y..hi.y {
                            for x in lo.x..hi.x {
                                let p = IVec3::new(x, y, z);
                                if let Some(m) = pr.material_at(p) {
                                    want.push((p, m));
                                }
                            }
                        }
                    }
                    assert_eq!(got, want);
                }
            }
            assert!(n > 0);
        }
    }

    #[test]
    fn grown_trees_stand_tall_on_their_trunk_in_rows() {
        let res = 4;
        for kind in [Grown::Cherry, Grown::Pine, Grown::Birch, Grown::Copper, Grown::Lime] {
            let t = std::time::Instant::now();
            let tree = draw_grown(kind, 7, res);
            let ms = t.elapsed().as_secs_f32() * 1e3;
            eprintln!("{kind:?}: {} m tall, {} cells in {} runs, {ms:.0} ms", tree.hi.y as f32 / (10 * res) as f32, tree.cells(), tree.runs.len());
            assert!(tree.runs.windows(2).all(|w| (w[0].0.y, w[0].0.z, w[0].0.x) < (w[1].0.y, w[1].0.z, w[1].0.x)));
            let foot =
                tree.rows(2, 3).iter().any(|r| r.0.z == 0 && r.0.x <= 0 && r.0.x + r.1 as i32 > 0 && matches!(r.2, LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE));
            assert!(foot, "{kind:?} stands on its trunk");
            assert!(tree.hi.y as f32 > 2.5 * (10 * res) as f32, "{kind:?} is a grown tree");
            let rows: usize = (tree.lo.y..tree.hi.y).step_by(16).map(|y| tree.rows(y, y + 16).len()).sum();
            assert_eq!(rows, tree.runs.len(), "the rows cover it");
        }
        let a = grown(Grown::Birch, 1, 2);
        assert!(std::sync::Arc::ptr_eq(&a, &grown(Grown::Birch, 1, 2)), "kept");
        assert_eq!(a.runs, draw_grown(Grown::Birch, 1, 2).runs, "the same every time");
    }

    #[test]
    fn cover_is_material_at() {
        let res = crate::res();
        let mut prims = build(&GenParams::default(), None).prims;
        for sp in [FarSpecies::Pine, FarSpecies::Birch, FarSpecies::Oak, FarSpecies::Maple, FarSpecies::Copper, FarSpecies::Lime] {
            prims.extend(far_prims(sp, 0, res));
        }
        let (mut leaves, mut limbs) = (0, 0);
        let leaf = prims.iter().filter(|p| matches!(p.shape, Shape::Leaf { .. })).take(3000);
        let limb = prims.iter().filter(|p| matches!(p.shape, Shape::Limb { .. })).take(3000);
        for pr in leaf.chain(limb) {
            match pr.shape {
                Shape::Leaf { .. } => leaves += 1,
                _ => limbs += 1,
            }
            let mut got = vec![];
            pr.cover(pr.lo, pr.hi, |q, m| got.push((q, m)));
            let mut want = vec![];
            for z in pr.lo.z..pr.hi.z {
                for y in pr.lo.y..pr.hi.y {
                    for x in pr.lo.x..pr.hi.x {
                        let q = IVec3::new(x, y, z);
                        if let Some(m) = pr.material_at(q) {
                            want.push((q, m));
                        }
                    }
                }
            }
            assert_eq!(got, want);
        }
        assert!(leaves > 100 && limbs > 100, "{leaves} leaves, {limbs} limbs");
    }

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

    /// Every growth form of maple grows in the landscape, and a tree's shapes
    /// depend on its own seed only: made alone, a tree comes out as it is
    /// in the row after all the others.
    #[test]
    fn maples_by_form_and_trees_on_their_own_seeds() {
        let p = GenParams::default();
        let f = build(&p, None);
        assert!(f.maple_forms.iter().all(|&n| n > 0), "every maple form: {:?} (upright, forked, one-sided)", f.maple_forms);
        let sp = GenParams::specimens(1, false);
        let (row, _) = specimens(&sp, false);
        let key = |pr: &Prim| (pr.seed, pr.lo, pr.hi, pr.mat);
        let all: Vec<_> = row.prims.iter().map(key).collect();
        for i in [5, 13] {
            let mut b = Builder { prims: vec![], m: 10.0, seed: 0, bare: false };
            specimen(&mut b, &sp, i);
            let alone: Vec<_> = b.prims.iter().map(key).collect();
            assert!(!alone.is_empty() && all.windows(alone.len()).any(|w| w == alone.as_slice()), "specimen {i} differs when made alone");
        }
    }

    /// A crouching player walks into the hollow plane tree through its
    /// doorway and stands up inside; standing it does not get in.
    #[test]
    fn hollow_plane_fits_a_crouching_player() {
        use crate::player::Player;
        // at 10 cm (the player's size follows the process-wide resolution;
        // tests/res4.rs walks in at 2.5 cm)
        let p = GenParams::specimens(1, false);
        let world = generate_world(&p);
        let (f, bases) = specimens(&p, false);
        let base = f.hollows[0].0;
        assert_eq!(base, bases[16]);
        let walk = |crouch: bool| {
            let mut pl = Player::new(base - Vec3::Z * 25.0);
            let none = |_: Vec3, _: Vec3| false;
            pl.crouch(&world, &none, crouch);
            for _ in 0..240 {
                pl.step(&world, Vec3::Z * 12.0, false, 1.0 / 60.0);
            }
            pl
        };
        let mut pl = walk(true);
        assert!((pl.pos.z - base.z).abs() < 4.0 && (pl.pos.y - base.y).abs() < 1.0, "inside the hollow: {} (base {base})", pl.pos);
        pl.crouch(&world, &|_, _| false, false);
        assert!(!pl.crouching, "room to stand up inside");
        let pl = walk(false);
        assert!(base.z - pl.pos.z > 5.0, "standing it stops at the doorway: {}", pl.pos);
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
        let wood = |m: MaterialId| matches!(m, LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE);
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
