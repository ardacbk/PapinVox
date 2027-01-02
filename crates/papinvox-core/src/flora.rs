//! Plants and stones of the landscape.
//!
//! Seven kinds of tree built from tapered limbs, clusters of leaves and sprays of needles (oak,
//! pine, birch, blossoming cherry, autumn maple, old plane trees with thick,
//! sometimes hollow trunks, weeping willows by the water), bushes with berries, ferns,
//! mossy boulders, fallen logs with mushrooms, drifts of flowers, reeds and
//! cattails along the water. Everything is a list of shapes fixed
//! by the seed, placed in decimetres. Each chunk column draws the shapes that reach it, in list
//! order, so the result depends neither on threads nor on which chunks are
//! made.

use crate::crew::{Background, Task};
use crate::gen::{column, GenParams, Scene};
use crate::material::ids::*;
use crate::rng::{fbm, hash2, smoothstep, unit, value_noise, Rng};
use crate::world::{brick_slot, cell_index_in_brick, Brick, Chunk, MaterialId, BRICK, CHUNK};
use crate::RES;
use glam::{IVec2, IVec3, Vec3, Vec3Swizzles};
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
    /// Needles or small leaves all round the twig from `a` to `b`: a tapered
    /// capsule whose ragged edge (`rough` of the radius at most is eaten by
    /// noise) hangs lower under the twig than it stands over it (by `hang`
    /// of the radius).
    Spray {
        a: Vec3,
        b: Vec3,
        ra: f32,
        rb: f32,
        rough: f32,
        hang: f32,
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

impl Shape {
    /// The line that a limb or a spray goes round, and how far it reaches
    /// from it at most.
    #[inline]
    fn axis(&self) -> Option<(Vec3, Vec3, f32)> {
        match *self {
            Shape::Limb { a, b, ra, rb } => Some((a, b, ra.max(rb).max(MIN_LIMB_R))),
            Shape::Spray { a, b, ra, rb, hang, .. } => Some((a, b, (ra.max(rb) * (1.0 + hang)).max(MIN_LIMB_R))),
            _ => None,
        }
    }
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
    /// Maples of each growth form: upright, forked, one-sided.
    pub maple_forms: [usize; 3],
}

/// 3D value noise in 0..1.
fn noise3(seed: u32, p: Vec3) -> f32 {
    noise3_near(seed, p, &mut None)
}

/// The lattice cube noise was last asked in and the values at its corners
/// (of one seed): neighbouring cells mostly fall in the same one.
type Corners = Option<(IVec3, [f32; 8])>;

fn noise3_near(seed: u32, p: Vec3, last: &mut Corners) -> f32 {
    let i = p.floor();
    let f = p - i;
    let s = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let at = i.as_ivec3();
    let h = match last {
        Some((c, h)) if *c == at => *h,
        _ => {
            let h = std::array::from_fn(|k| {
                let q = at + IVec3::new(k as i32 & 1, k as i32 >> 1 & 1, k as i32 >> 2);
                unit(hash2(seed ^ (q.z as u32).wrapping_mul(0x9E37_79B1), q.x, q.y))
            });
            last.insert((at, h)).1
        }
    };
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let along = |k: usize| lerp(h[k], h[k + 1], s.x);
    lerp(lerp(along(0), along(2), s.y), lerp(along(4), along(6), s.y), s.z)
}

pub(crate) fn vale_density(forest: f32) -> f32 {
    0.065 + 0.77 * smoothstep(0.37, 0.65, forest)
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
            Shape::Limb { .. } | Shape::Spray { .. } => {
                let (a, b, r) = shape.axis().expect("it has one");
                let r = r + 1.0;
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

    /// Needles or small leaves round a twig (see [`Shape::Spray`]).
    fn spray(&mut self, a: Vec3, b: Vec3, ra: f32, rb: f32, hang: f32, mat: MaterialId) {
        self.push(Shape::Spray { a, b, ra, rb, rough: 0.62, hang }, mat, Rule::Fill, Extra::None);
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

/// How an oak grew: at the edge of the woods it reaches for the open side
/// (`open`: its azimuth), alone in the open it may fork low.
fn oak_form(rng: &mut Rng, woods: f32, open: Option<f32>) -> MapleForm {
    match open {
        Some(o) => MapleForm::OneSided(o),
        None if woods < 0.3 && rng.f32() < 0.5 => MapleForm::Forked,
        None => MapleForm::Upright,
    }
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

/// A broad-leaved forest tree (maple, oak): a thick, slightly crooked trunk
/// on spreading roots, scaffold limbs reaching for the outline of a broad,
/// domed crown, and branches off them. Every limb carries a mass of leaves of
/// its own, domed above and flat below, so that the crown is a heap of clouds
/// with deep shade and bare wood between them: many hundreds of small, flat,
/// lobed clusters over the masses, each on a twig from the nearest branch.
/// `form` sets the skeleton (see [`MapleForm`]); `radius` limits its spread in crowded stands.
/// No mass bulges out of the crown it is of.
#[allow(clippy::too_many_arguments)]
fn broadleaf(b: &mut Builder, rng: &mut Rng, base: Vec3, leaf: MaterialId, woods: f32, form: MapleForm, radius: f32) {
    let m = b.m;
    let up = Vec3::Y;
    // (here and there a young one among the old)
    let age = if rng.f32() < 0.13 { range(rng, 0.52, 0.74) } else { range(rng, 0.86, 1.16) };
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
    let mut masses: Vec<(Vec3, f32, f32)> = vec![];
    for (k, &(c, rh, rv)) in crowns.iter().enumerate() {
        let (foot, top) = leaders[k];
        let inside = |at: Vec3, w: f32| {
            let out = (at - c).with_y(0.0);
            at - out.normalize_or_zero() * (out.length() - (rh - w)).max(0.0)
        };
        // the top of the crown, on the leader's last bough
        let w = rh * range(rng, 0.44, 0.56);
        let peak = c + up * (rv - w * 0.66) + dir(rng.f32() * TAU, 0.0) * rh * 0.12;
        b.limb(top, peak, r0 * 0.3, 0.02 * m, LOG);
        wood.push((top, peak));
        masses.push((peak, w, w * 0.78));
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
            let w = rh * range(rng, 0.38, 0.54) * (1.06 - 0.22 * f);
            masses.push((inside(end + up * 0.1 * w - d * 0.2 * w, w), w, w * range(rng, 0.62, 0.8)));
            // branches off its outer part, towards the shell on either side
            for n in 0..5 {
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
                if n < 2 {
                    let w = w * range(rng, 0.5, 0.72);
                    masses.push((inside(e2p - d2 * 0.2 * w, w), w, w * range(rng, 0.6, 0.8)));
                }
            }
            az += 2.4 + range(rng, -0.3, 0.3); // about the golden angle
        }
    }
    leaf_shells(b, rng, &masses, &wood[leaders.len()..], Leafage { leaf, density: 9.0, size: 0.94, under: -0.5 });
}

/// How leaves cover the masses of a crown ([`leaf_shells`]).
#[derive(Clone, Copy)]
struct Leafage {
    leaf: MaterialId,
    /// Clusters per square metre of shell, and their size (1: half a metre).
    density: f32,
    size: f32,
    /// How far down the sides they go: none where the way out of the mass
    /// points lower than this (-1: straight down).
    under: f32,
}

/// Clusters of leaves over the shell of each mass of a crown (centre, half
/// width, half height), thinning inwards, with open patches; each on a stalk
/// from the nearest of the branches `wood`.
fn leaf_shells(b: &mut Builder, rng: &mut Rng, crowns: &[(Vec3, f32, f32)], wood: &[(Vec3, Vec3)], of: Leafage) {
    let Leafage { leaf, density, size, under } = of;
    let m = b.m;
    let up = Vec3::Y;
    // the leaves: clusters over each crown's shell, thinning inwards, with
    // open patches; each on a twig from the nearest branch
    for (k, &(c, rh, rv)) in crowns.iter().enumerate() {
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
            if d.y < under {
                continue; // the underside stays open
            }
            let u = 1.0 - 0.8 * rng.f32() * rng.f32();
            // the lower half of the crown hangs: its outer clusters droop
            // further down and out, the crown's skirt reaching for the ground
            let droop = (-d.y).max(0.0) * (1.0 - d.y * d.y).max(0.0) * 0.25 + (-d.y).max(0.0) * 0.15;
            let p = c + Vec3::new(d.x * rh * (1.0 + 0.12 * droop), d.y * rv * (1.0 + droop), d.z * rh * (1.0 + 0.12 * droop)) * u;
            // (none deep in another mass: nobody sees it there)
            let within = |&(j, &(c, rh, rv)): &(usize, &(Vec3, f32, f32))| j != k && ((p - c) / Vec3::new(rh, rv, rh)).length_squared() < 0.36;
            if crowns.iter().enumerate().any(|o| within(&o)) {
                continue;
            }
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
            cluster(b, rng, p, out, leaf, size);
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
/// flat, lobed star 40–60 cm across (times `size`), facing up and out.
fn cluster(b: &mut Builder, rng: &mut Rng, at: Vec3, out: Vec3, leaf: MaterialId, size: f32) {
    let m = b.m;
    let r = range(rng, 0.24, 0.36) * m * size;
    let th = r * range(rng, 0.26, 0.4);
    let n = (Vec3::Y * range(rng, 0.4, 1.0) + out * range(rng, 0.4, 1.0) + dir(rng.f32() * TAU, range(rng, -0.5, 0.5)) * 0.45).normalize();
    let lobes = 5 + (rng.next_u32() % 3) as u8;
    b.push(Shape::Leaf { c: at, n, r, th, rot: rng.f32() * TAU, lobes }, leaf, Rule::Fill, Extra::None);
}

/// How tall a pine of the woods is, in metres: one in seven is young.
fn pine_height(rng: &mut Rng) -> f32 {
    if rng.f32() < 0.15 {
        range(rng, 2.8, 4.8)
    } else {
        range(rng, 6.2, 10.0)
    }
}

/// Conifer, `tall` metres high: a straight trunk on a few roots, and boughs
/// that wind up round it one by one, hanging at the foot of the crown and
/// reaching up at its top. Each bends up at its end and carries sprays of
/// needles on either side, which shorten towards its tip. Alone in the open
/// they begin near the ground, in the woods higher up, over the stubs of
/// those that died.
fn pine(b: &mut Builder, rng: &mut Rng, base: Vec3, woods: f32, tall: f32) {
    let m = b.m;
    let up = Vec3::Y;
    let h = tall * m;
    let r0 = (0.03 + 0.018 * tall) * m;
    // the trunk leans a hair and is not quite straight
    let tip = base + up * h + dir(rng.f32() * TAU, 0.0) * range(rng, 0.01, 0.03) * h;
    let middle = base.lerp(tip, 0.45) + dir(rng.f32() * TAU, 0.0) * range(rng, 0.03, 0.1) * m;
    let axis = |t: f32| if t < 0.45 { base.lerp(middle, t / 0.45) } else { middle.lerp(tip, (t - 0.45) / 0.55) };
    b.limb(base - up * 0.3 * m, middle, r0, r0 * 0.66, BARK_PINE);
    b.limb(middle, tip, r0 * 0.66, 0.016 * m, BARK_PINE);
    let az0 = rng.f32() * TAU;
    for i in 0..5 {
        let d = dir(az0 + i as f32 * TAU / 5.0 + range(rng, -0.3, 0.3), 0.0);
        b.limb(base + up * r0 * 1.5, base + d * r0 * range(rng, 2.2, 3.4) - up * 0.1 * m, r0 * 0.55, 0.03 * m, BARK_PINE);
    }
    let y0 = h * (range(rng, 0.05, 0.13) + 0.19 * woods);
    for _ in 0..(y0 / m * 4.0) as usize {
        let at = axis(range(rng, 0.3, 1.0) * y0 / h);
        b.limb(at, at + dir(rng.f32() * TAU, range(rng, -0.35, 0.2)) * range(rng, 0.2, 0.5) * m, 0.016 * m, 0.01 * m, BARK_PINE);
    }
    let widest = (h * range(rng, 0.175, 0.235)).min(2.05 * m);
    let mut az = rng.f32() * TAU;
    let mut y = y0;
    while y < h - 0.22 * m {
        let f = (y - y0) / (h - y0);
        let at = axis(y / h);
        let len = (widest * (1.0 - f).powf(0.82) * (0.7 + 0.3 * (f / 0.12).min(1.0)) + 0.13 * m) * range(rng, 0.7, 1.08);
        let rise = -0.34 + 0.98 * f.powf(1.25) + range(rng, -0.12, 0.12);
        let elbow = at + dir(az, rise) * len * 0.56;
        let end = elbow + dir(az + range(rng, -0.12, 0.12), rise + 0.34 * (1.0 - f)) * len * 0.44;
        let r = 0.013 * m + 0.014 * len;
        b.limb(at, elbow, r, r * 0.6, BARK_PINE);
        b.limb(elbow, elbow.lerp(end, 0.6), r * 0.6, 0.009 * m, BARK_PINE);
        // the needles: along the bough, and on the twigs off its sides
        let w = 0.05 * m + 0.052 * len;
        b.spray(at.lerp(elbow, 0.12), elbow, w * 0.8, w, 0.55, LEAVES_PINE);
        b.spray(elbow, end, w, 0.022 * m, 0.45, LEAVES_PINE);
        let twigs = [0.5, 0.95].iter().filter(|&&l| len > l * m).count() + 1;
        for k in 0..twigs {
            let t = 0.36 + 0.25 * k as f32 + range(rng, -0.05, 0.05);
            let from = if t < 0.56 { at.lerp(elbow, t / 0.56) } else { elbow.lerp(end, (t - 0.56) / 0.44) };
            for side in [-1.0, 1.0] {
                let l = len * (0.50 - 0.14 * k as f32) * range(rng, 0.75, 1.15);
                let to = from + dir(az + side * range(rng, 0.62, 0.95), rise - range(rng, 0.02, 0.3)) * l;
                b.spray(from, to, w * 0.72, 0.02 * m, 0.55, LEAVES_PINE);
            }
        }
        az += 2.4 + range(rng, -0.25, 0.25); // about the golden angle
        y += (0.032 + 0.062 * (1.0 - f)) * m * range(rng, 0.65, 1.35) * (0.6 + 0.045 * tall);
    }
    b.spray(tip - up * 0.45 * m, tip + up * 0.06 * m, 0.085 * m, 0.02 * m, 0.0, LEAVES_PINE);
}

/// Birch: one to three slender white stems leaning apart, thin boughs that
/// rise and arch over, and from them long tresses of small light leaves.
fn birch(b: &mut Builder, rng: &mut Rng, base: Vec3, woods: f32) {
    let m = b.m;
    let up = Vec3::Y;
    let stems = if rng.f32() < 0.5 { 1 } else { 2 + (rng.next_u32() % 2) as usize };
    let az0 = rng.f32() * TAU;
    for s in 0..stems {
        let lean = az0 + s as f32 * TAU / stems as f32;
        let tilt = if stems == 1 { range(rng, 0.0, 0.08) } else { range(rng, 0.1, 0.22) };
        let h = if stems == 1 { range(rng, 4.6, 6.8) } else { range(rng, 3.6, 5.4) } * m;
        let r0 = h * range(rng, 0.0165, 0.02);
        let foot = base + dir(lean, 0.0) * 0.06 * m * (stems > 1) as i32 as f32;
        let d = (up + dir(lean, 0.0) * tilt).normalize();
        let kink = foot + d * h * 0.5 + dir(rng.f32() * TAU, 0.0) * 0.07 * m;
        let top = kink + (d + dir(rng.f32() * TAU, 0.0) * 0.06).normalize() * h * 0.5;
        b.limb(foot - up * 0.25 * m, kink, r0, r0 * 0.72, BARK_BIRCH);
        b.limb(kink, top, r0 * 0.72, 0.014 * m, BARK_BIRCH);
        let boughs = (h / m * 3.3) as usize;
        let low = 0.3 + 0.2 * woods;
        let mut az = rng.f32() * TAU;
        for i in 0..boughs {
            let f = (i as f32 + rng.f32()) / boughs as f32;
            let t = low + (0.97 - low) * f;
            let at = if t < 0.5 { foot.lerp(kink, t / 0.5) } else { kink.lerp(top, (t - 0.5) / 0.5) };
            let len = h * (0.23 - 0.13 * f) * range(rng, 0.75, 1.2);
            let out = dir(az, 0.0);
            let (mid, end) = bough_of(b, at, dir(az, range(rng, 0.6, 1.0)), len, 0.02 * m, 0.009 * m, out * 0.3 - up * 0.95, BARK_BIRCH);
            for k in 0..5 {
                let u = (k as f32 + rng.f32()) / 5.0;
                let from = if u < 0.3 { at.lerp(mid, 0.55 + 1.5 * u) } else { mid.lerp(end, (u - 0.3) / 0.7) };
                let l = h * range(rng, 0.06, 0.15) * (1.1 - 0.5 * f);
                let to = from - up * l + (out * 0.2 + dir(rng.f32() * TAU, 0.0) * 0.22) * l;
                b.spray(from, to, range(rng, 0.05, 0.075) * m, 0.022 * m, 0.0, LEAVES_BIRCH);
                if k % 2 == 0 {
                    cluster(b, rng, from, out, LEAVES_BIRCH, 0.56);
                }
            }
            az += 2.4 + range(rng, -0.4, 0.4);
        }
        b.spray(top - up * 0.4 * m, top + up * 0.1 * m, 0.08 * m, 0.03 * m, 0.0, LEAVES_BIRCH);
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
    let mut masses: Vec<(Vec3, f32, f32)> = vec![];
    let mut wood: Vec<(Vec3, Vec3)> = vec![];
    for i in 0..limbs {
        let az = az0 + i as f32 * TAU / limbs as f32 + range(rng, -0.3, 0.3);
        let el = range(rng, 0.25, 0.55);
        let len = range(rng, 1.3, 1.9) * m;
        let end = top + dir(az, el) * len;
        b.limb(top, end, r0 * 0.6, r0 * 0.22, LOG);
        wood.push((top, end));
        for t in [0.45f32, 0.75, 1.0] {
            let at = top + (end - top) * t;
            let off = dir(az + range(rng, -1.2, 1.2), range(rng, 0.2, 0.6)) * range(rng, 0.25, 0.5) * m;
            if t < 1.0 {
                b.limb(at, at + off, r0 * 0.2, 0.02 * m, LOG);
                wood.push((at, at + off));
            }
            let cr = range(rng, 0.55, 0.85) * m;
            masses.push((at + off + up * range(rng, 0.05, 0.3) * m, cr, cr * range(rng, 0.58, 0.76)));
        }
    }
    let cr = range(rng, 0.7, 0.9) * m;
    masses.push((top + up * 0.4 * m, cr, cr * 0.7));
    leaf_shells(b, rng, &masses, &wood, Leafage { leaf: LEAVES_PINK, density: 15.0, size: 0.66, under: -0.7 });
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
    leaf_shells(b, rng, &masses, &wood, Leafage { leaf: LEAVES, density: 9.0, size: 1.0, under: -0.85 });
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
            b.spray(s, mid, rs * 1.3, rs * 1.9, 0.0, LEAVES_WILLOW);
            b.spray(mid, e, rs * 1.9, rs * 0.7, 0.0, LEAVES_WILLOW);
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
        b.lumpy(c, Vec3::new(r, r * 0.75, r) * 0.86, leaf, 0.45, extra);
        // leaves standing off it every way
        for _ in 0..14 {
            let d = dir(rng.f32() * TAU, range(rng, -0.2, 1.3));
            let at = c + d * Vec3::new(r, r * 0.75, r) * range(rng, 0.5, 0.72);
            cluster(b, rng, at, d, leaf, 0.42);
        }
    }
}

/// A fern: fronds that arch out of one root, each with a row of leaflets on
/// either side, the longest below its middle.
fn fern(b: &mut Builder, rng: &mut Rng, base: Vec3) {
    let m = b.m;
    let up = Vec3::Y;
    let leaf = if rng.f32() < 0.7 { LEAVES } else { LEAVES_LIME };
    let size = range(rng, 0.34, 0.66) * m;
    let n = 6 + (rng.next_u32() % 4) as usize;
    let az0 = rng.f32() * TAU;
    let mut stalk = |a: Vec3, c: Vec3| b.push(Shape::Limb { a, b: c, ra: 0.006 * m, rb: 0.006 * m }, leaf, Rule::Fill, Extra::None);
    for i in 0..n {
        let az = az0 + i as f32 * TAU / n as f32 + range(rng, -0.25, 0.25);
        let l = size * range(rng, 0.8, 1.15);
        let rise = range(rng, 0.85, 1.15);
        let a = base - up * 0.02 * m;
        let c = a + dir(az, rise) * l * 0.42;
        let d = c + dir(az, rise - 0.75) * l * 0.36;
        let e = d + dir(az, rise - 1.55) * l * 0.3;
        for (p, q) in [(a, c), (c, d), (d, e)] {
            stalk(p, q);
        }
        let side = dir(az + TAU / 4.0, 0.0);
        for (at, w) in [(a.lerp(c, 0.55), 0.17), (c, 0.25), (c.lerp(d, 0.55), 0.24), (d.lerp(e, 0.1), 0.18), (d.lerp(e, 0.6), 0.1)] {
            for s in [-1.0, 1.0] {
                stalk(at, at + (side * s + dir(az, 0.0) * 0.45 - up * 0.2) * w * l);
            }
        }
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

/// What grows in a kind of country and how thickly: every layer of plants
/// reads its numbers here.
struct Country {
    /// The share of places with a tree, by how wooded they are (0..1).
    density: fn(f32) -> f32,
    /// How tall the woods draw their trees up, by how wooded a place is:
    /// under others they shed their low branches and carry their crowns
    /// above head height, out in the open they stay low and wide.
    drawn_up: fn(f32) -> f32,
    kind: fn(&mut Rng, Place) -> Kind,
    /// The leaves of a broad crown that is not a maple, from a draw in 0..1.
    leaf: fn(f32) -> MaterialId,
    /// Trees stand close and upright, their trunks apart but their crowns
    /// touching, and none grows against a wall of rock or the world's edge.
    dense: bool,
    /// Old planes grow where it is less wooded than this.
    planes_under: f32,
    /// The share of places on a low bank with a willow.
    willows: f32,
    /// The share of places with a boulder, in sand and elsewhere.
    boulders: (f32, f32),
    /// The share of places with flowers away from their drifts.
    stray_flowers: f32,
}

/// What the choice of a tree looks at.
#[derive(Clone, Copy)]
struct Place {
    /// Slow noise that gives each grove its kind (0..1).
    grove: f32,
    /// Up where pines take over.
    high: bool,
}

/// Kinds of trees, in the order [`Flora::trees`] counts them.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Oak,
    Pine,
    Birch,
    Cherry,
    Maple,
    Plane,
    Willow,
}

/// Mostly broad crowns in red, orange, lime and green; birch groves, a few
/// pines and blossoming cherries between them.
fn mixed_kind(rng: &mut Rng, at: Place) -> Kind {
    if (at.high && rng.f32() < 0.35) || rng.f32() < 0.015 {
        Kind::Pine
    } else if at.grove < 0.26 {
        Kind::Birch
    } else if at.grove <= 0.44 {
        Kind::Oak
    } else if rng.f32() < 0.08 {
        Kind::Cherry
    } else {
        Kind::Maple
    }
}

fn lime_to_autumn(pick: f32) -> MaterialId {
    match pick {
        v if v < 0.4 => LEAVES_LIME,
        v if v < 0.55 => LEAVES,
        _ => LEAVES_AUTUMN,
    }
}

fn copper_to_autumn(pick: f32) -> MaterialId {
    if pick < 0.38 {
        LEAVES_COPPER
    } else {
        lime_to_autumn(pick)
    }
}

impl Country {
    /// Loose groves in rolling meadows.
    const HILLS: Self = Self {
        density: |f| smoothstep(0.42, 0.66, f) * 0.9 + 0.03,
        drawn_up: |f| smoothstep(0.5, 0.68, f),
        kind: mixed_kind,
        leaf: lime_to_autumn,
        dense: false,
        planes_under: 0.55,
        willows: 0.7,
        boulders: (0.3, 0.16),
        stray_flowers: 0.045,
    };
    /// The same groves in autumn, among more rock.
    const GORGE: Self = Self { leaf: copper_to_autumn, boulders: (0.54, 0.32), stray_flowers: 0.16, ..Self::HILLS };
    /// A closed autumn forest.
    const WILDWOOD: Self = Self {
        density: |f| 0.44 + 0.54 * smoothstep(0.26, 0.57, f),
        drawn_up: |f| 0.5 + 0.5 * f,
        kind: |rng, at| match rng.f32() {
            v if v >= 0.38 => mixed_kind(rng, at),
            _ if at.grove < 0.41 => Kind::Birch,
            _ => Kind::Pine,
        },
        leaf: copper_to_autumn,
        dense: true,
        planes_under: 0.34,
        willows: 0.055,
        boulders: (0.3, 0.22),
        stray_flowers: 0.16,
    };
    /// That forest in stands, with meadows between them.
    const VALE: Self = Self { density: vale_density, ..Self::WILDWOOD };
    /// Green mountain woods, half of them pines.
    const ALPINE: Self = Self {
        kind: |rng, _| match rng.f32() {
            v if v < 0.54 => Kind::Pine,
            v if v < 0.61 => Kind::Birch,
            _ => Kind::Oak,
        },
        leaf: |pick| if pick < 0.95 { LEAVES } else { LEAVES_LIME },
        ..Self::VALE
    };

    fn of(scene: Scene) -> Self {
        match scene {
            Scene::Alpine => Self::ALPINE,
            Scene::Vale => Self::VALE,
            Scene::Wildwood => Self::WILDWOOD,
            Scene::Gorge => Self::GORGE,
            _ => Self::HILLS,
        }
    }
}

/// The clearing where a game begins.
enum Landing {
    None,
    /// The round terrace of the meadow scenes, its middle in cells.
    Terrace(IVec2),
    /// A strip of the bank.
    Bank(IVec2),
}

/// The ground being planted.
struct Land<'a> {
    p: &'a GenParams,
    country: Country,
    /// Keep trees, rocks and logs out of this box (the bridge),
    /// x0..x1 × z0..z1 in cells.
    avoid: Option<(i32, i32, i32, i32)>,
    landing: Landing,
}

/// One place of a jittered grid: where, and its own random numbers.
struct Spot {
    /// 10 cm units.
    x: f32,
    z: f32,
    /// The cell.
    cx: i32,
    cz: i32,
    rng: Rng,
    /// The plant's own shape seeds (see [`Builder::begin`]).
    own: u32,
}

impl Spot {
    fn base(&self, ground: i32) -> Vec3 {
        Vec3::new(self.cx as f32 + 0.5, ground as f32, self.cz as f32 + 0.5)
    }
}

const RF: f32 = RES as f32;

impl<'a> Land<'a> {
    fn new(p: &'a GenParams, avoid: Option<(i32, i32, i32, i32)>) -> Self {
        let landing = if p.scene.meadows() {
            Landing::Terrace(crate::gen::vale_landing(p).xz())
        } else if p.scene.woodland() {
            let x = 174 * RES;
            Landing::Bank(IVec2::new(x, crate::gen::stream_center_z(p, x as f32) as i32 - 49 * RES))
        } else {
            Landing::None
        };
        Self { p, country: Country::of(p.scene), avoid, landing }
    }

    /// How wooded it is at (x, z), 10 cm units: woods where this is high,
    /// meadow where it is low (22 m features).
    fn forest(&self, x: f32, z: f32) -> f32 {
        fbm(self.p.seed ^ 0xF0E5, x / 220.0, z / 220.0, 3)
    }

    /// Is the cell within `margin` of a place kept open?
    fn blocked(&self, x: i32, z: i32, margin: i32) -> bool {
        let landing = match self.landing {
            Landing::None => false,
            Landing::Terrace(c) => (x - c.x).pow(2) + (z - c.y).pow(2) < (margin + 33 * RES).pow(2),
            Landing::Bank(c) => (x - c.x).abs() < margin + 10 * RES && (z - c.y).abs() < margin + 6 * RES,
        };
        landing || self.avoid.is_some_and(|(x0, x1, z0, z1)| x >= x0 - margin && x < x1 + margin && z >= z0 - margin && z < z1 + margin)
    }

    /// The squares of a grid `g` wide (10 cm units), row by row.
    fn squares(&self, g: i32) -> impl Iterator<Item = (i32, i32)> {
        let size = self.p.size() / RES;
        (0..size.z / g).flat_map(move |gz| (0..size.x / g).map(move |gx| (gx, gz)))
    }

    /// One place in every square of a grid `g` wide, drawn from `salt`.
    fn spots(&self, salt: u32, g: i32) -> impl Iterator<Item = Spot> + use<> {
        let seed = self.p.seed;
        self.squares(g).map(move |(gx, gz)| {
            let mut rng = Rng::new(hash2(seed ^ salt, gx, gz) as u64 | ((salt as u64) << 32));
            let own = hash2(seed ^ salt ^ 0x5EED_0000, gx, gz);
            let x = (gx * g) as f32 + g as f32 * range(&mut rng, 0.1, 0.9);
            let z = (gz * g) as f32 + g as f32 * range(&mut rng, 0.1, 0.9);
            Spot { x, z, cx: (x * RF) as i32, cz: (z * RF) as i32, rng, own }
        })
    }

    /// The direction of the most open ground 6 m round (x, z), and how much
    /// more open it is than the most wooded one.
    fn open_side(&self, x: f32, z: f32) -> (f32, f32) {
        let (mut lo, mut hi, mut az) = (f32::MAX, f32::MIN, 0.0);
        for i in 0..8 {
            let a = i as f32 * TAU / 8.0;
            let f = self.forest(x + a.cos() * 60.0, z + a.sin() * 60.0);
            if f < lo {
                (lo, az) = (f, a);
            }
            hi = hi.max(f);
        }
        (az, hi - lo)
    }
}

/// The plants of a landscape while they are chosen, layer by layer.
struct Planting<'a> {
    land: Land<'a>,
    b: Builder,
    trees: [usize; 7],
    maple_forms: [usize; 3],
    hollows: Vec<(Vec3, f32)>,
    /// The big trees (bases), and how far others keep from them, in cells.
    big: Vec<(Vec3, f32)>,
}

/// Everything, in a fixed order. `avoid` keeps trees, rocks and logs out of
/// a box (the bridge), x0..x1 × z0..z1 in cells.
pub fn build(p: &GenParams, avoid: Option<(i32, i32, i32, i32)>) -> Flora {
    let b = Builder { prims: vec![], m: 10.0 * RF, seed: 0, bare: false };
    let mut s = Planting { land: Land::new(p, avoid), b, trees: [0; 7], maple_forms: [0; 3], hollows: vec![], big: vec![] };
    s.planes();
    s.willows();
    s.trees();
    s.bushes();
    s.ferns();
    s.boulders();
    s.logs();
    s.flowers();
    s.reeds();
    index(p, s.b.prims, s.trees, s.maple_forms, s.hollows)
}

impl Planting<'_> {
    /// The floor and the doorway of a hollow tree are dug out of the ground
    /// that small plants and fallen leaves lie on: none belongs there.
    fn dug(&self, x: i32, z: i32, margin: i32) -> bool {
        self.hollows.iter().any(|(q, _)| (x as f32 - q.x).hypot(z as f32 - q.z) < ((14 + margin) * RES) as f32)
    }

    fn by_a_big_tree(&self, at: Vec3) -> bool {
        self.big.iter().any(|(q, d)| q.distance(at) < *d)
    }

    /// Old plane trees, alone in the open or at the edge of the woods.
    fn planes(&mut self) {
        let p = self.land.p;
        for mut s in self.land.spots(0x91A, 110) {
            let (ground, top) = column(p, s.cx, s.cz);
            let open = self.land.forest(s.x, s.z) <= self.land.country.planes_under;
            if top != GRASS || ground <= p.wl() + 10 * RES || self.land.blocked(s.cx, s.cz, 45 * RES) || !open || s.rng.f32() > 0.6 {
                continue;
            }
            self.b.begin(s.own);
            let base = s.base(ground);
            let hollow = s.rng.f32() < 0.5;
            let door = plane(&mut self.b, &mut s.rng, base, hollow, None);
            if hollow {
                self.hollows.push((base, door));
            }
            self.trees[Kind::Plane as usize] += 1;
            self.big.push((base, 45.0 * RF));
        }
    }

    /// Willows on the low banks, leaning over the water.
    fn willows(&mut self) {
        let p = self.land.p;
        let above = p.wl() + 2 * RES + 1..=p.wl() + 20 * RES;
        for mut s in self.land.spots(0x5A1, 40) {
            let (ground, top) = column(p, s.cx, s.cz);
            let bank = (top == GRASS || top == SAND) && above.contains(&ground);
            if !bank || self.land.blocked(s.cx, s.cz, 35 * RES) || s.rng.f32() > self.land.country.willows {
                continue;
            }
            let base = s.base(ground);
            if self.by_a_big_tree(base) {
                continue;
            }
            // the water lies where the ground is lowest 3 m round
            let water = (0..8)
                .map(|i| i as f32 * TAU / 8.0)
                .min_by_key(|a| column(p, (base.x + a.cos() * 30.0 * RF) as i32, (base.z + a.sin() * 30.0 * RF) as i32).0)
                .unwrap_or(0.0);
            self.b.begin(s.own);
            willow(&mut self.b, &mut s.rng, base, water);
            self.trees[Kind::Willow as usize] += 1;
            self.big.push((base, 28.0 * RF));
        }
    }

    fn trees(&mut self) {
        let p = self.land.p;
        // bases, and which have a broad crown
        let mut standing: Vec<(Vec3, bool)> = vec![];
        for mut s in self.land.spots(0x7EE5, 26) {
            let f = self.land.forest(s.x, s.z);
            if s.rng.f32() > (self.land.country.density)(f) {
                continue;
            }
            let (ground, top) = column(p, s.cx, s.cz);
            if top != GRASS || ground <= p.wl() + 6 * RES || self.land.blocked(s.cx, s.cz, 25 * RES) {
                continue;
            }
            let base = s.base(ground);
            if self.by_a_big_tree(base) {
                continue;
            }
            let place = Place { grove: fbm(p.seed ^ 0x5EC, s.x / 160.0, s.z / 160.0, 2), high: ground as f32 / RF > 165.0 };
            let kind = (self.land.country.kind)(&mut s.rng, place);
            let broad = matches!(kind, Kind::Oak | Kind::Maple);
            if !self.has_room(&s, base, broad, &standing) {
                continue;
            }
            standing.push((base, broad));
            self.trees[kind as usize] += 1;
            self.b.begin(s.own);
            self.tree(&mut s, base, kind, (self.land.country.drawn_up)(f));
        }
    }

    /// Room for a tree at `base` among those `standing`, the broad crowns
    /// further from each other than from smaller trees.
    fn has_room(&self, s: &Spot, base: Vec3, broad: bool, standing: &[(Vec3, bool)]) -> bool {
        let m = self.b.m;
        if !self.land.country.dense {
            let need = |other| match (broad, other) {
                (true, true) => 3.6,
                (false, false) => 0.0,
                _ => 3.0,
            };
            return standing.iter().all(|&(q, other)| q.distance(base) >= need(other) * m);
        }
        // Wood that reaches into land not loaded yet counts as held there:
        // trees keep off the world's edge.
        if self.edge(s) < if broad { 3.0 } else { 1.2 } {
            return false;
        }
        // The trunks and limbs stay apart on slopes too; leaves alone do
        // not pin a cut trunk to another tree.
        let gap = |other| match (broad, other) {
            (true, true) => 4.2,
            (false, false) => 1.85,
            _ => 3.35,
        };
        let apart = |&(q, other): &(Vec3, bool)| (q.x - base.x).powi(2) + (q.z - base.z).powi(2) >= (gap(other) * m).powi(2);
        // (a crown does not grow into a wall of rock)
        let walled = || {
            (0..12).any(|i| {
                let q = base + dir(i as f32 * TAU / 12.0, 0.0) * m * 2.05;
                column(self.land.p, q.x as i32, q.z as i32).0 > base.y as i32 + 16 * RES
            })
        };
        standing.iter().all(apart) && !(broad && walled())
    }

    /// Metres from the world's nearest edge.
    fn edge(&self, s: &Spot) -> f32 {
        let size = self.land.p.size() / RES;
        s.x.min(s.z).min(size.x as f32 - s.x).min(size.z as f32 - s.z) * 0.1
    }

    /// A tree and what lies round it.
    fn tree(&mut self, s: &mut Spot, base: Vec3, kind: Kind, woods: f32) {
        let dense = self.land.country.dense;
        let radius = if dense { (self.edge(s) - 0.45).min(2.9) } else { f32::INFINITY };
        let (open_az, contrast) = self.land.open_side(s.x, s.z);
        let (b, rng) = (&mut self.b, &mut s.rng);
        // what falls round the tree: cells per 10 cm square, how far (m), of what
        let fallen = match kind {
            Kind::Oak => {
                let leaf = (self.land.country.leaf)(rng.f32());
                let form = if dense { MapleForm::Upright } else { oak_form(rng, woods, (contrast > 0.15).then_some(open_az)) };
                broadleaf(b, rng, base, leaf, woods, form, radius);
                Some((162.5, 4.6, leaf))
            }
            Kind::Maple => {
                let leaf = if rng.f32() < 0.58 { LEAVES_COPPER } else { LEAVES_AUTUMN };
                // deep in the woods upright; where the woods end sharply
                // one-sided; out in the open forked
                let (form, n) = if dense || woods >= 0.6 {
                    (MapleForm::Upright, 0)
                } else if contrast > 0.2 {
                    (MapleForm::OneSided(open_az), 2)
                } else {
                    (MapleForm::Forked, 1)
                };
                self.maple_forms[n] += 1;
                broadleaf(b, rng, base, leaf, woods, form, radius);
                Some((162.5, 4.6, leaf))
            }
            Kind::Cherry => {
                cherry(b, rng, base, woods);
                Some((56.25, 2.6, LEAVES_PINK))
            }
            Kind::Birch => {
                birch(b, rng, base, woods);
                None
            }
            Kind::Pine => {
                let tall = pine_height(rng);
                pine(b, rng, base, woods, tall);
                None
            }
            Kind::Plane | Kind::Willow => unreachable!("planted before the other trees"),
        };
        let p = self.land.p;
        if let Some((count, spread, leaf)) = fallen {
            for _ in 0..(count * RF * RF) as usize {
                let d = range(rng, 0.0, 1.0).sqrt() * spread * self.b.m;
                let q = base + dir(rng.f32() * TAU, 0.0) * d;
                let (x, z) = (q.x as i32, q.z as i32);
                let (h, top) = column(p, x, z);
                if top == GRASS && !self.dug(x, z, 0) {
                    self.b.cell(IVec3::new(x, h, z), leaf);
                }
            }
        }
        if rng.f32() < 0.3 {
            let at = base + dir(rng.f32() * TAU, 0.0) * range(rng, 0.45, 0.9) * self.b.m;
            let n = 3 + (rng.next_u32() % 5) as usize;
            if !self.dug(at.x as i32, at.z as i32, 3) {
                mushrooms(&mut self.b, rng, p, at, n);
            }
        }
    }

    /// Bushes at the edges of the woods and above the banks.
    fn bushes(&mut self) {
        let p = self.land.p;
        let bank = p.wl() + 4 * RES + 1..p.wl() + 22 * RES;
        for mut s in self.land.spots(0xB05, 18) {
            let (ground, top) = column(p, s.cx, s.cz);
            if top != GRASS || self.land.blocked(s.cx, s.cz, 10 * RES) || self.dug(s.cx, s.cz, 10) {
                continue;
            }
            let edge = 1.0 - ((self.land.forest(s.x, s.z) - 0.5).abs() / 0.12).min(1.0);
            let bank = if bank.contains(&ground) { 1.0 } else { 0.0 };
            if s.rng.f32() < 0.08 + 0.3 * edge + 0.25 * bank {
                self.b.begin(s.own);
                let base = s.base(ground);
                bush(&mut self.b, &mut s.rng, base);
            }
        }
    }

    /// Ferns on the floor of the woods.
    fn ferns(&mut self) {
        let p = self.land.p;
        for mut s in self.land.spots(0xFE2, 17) {
            let (ground, top) = column(p, s.cx, s.cz);
            if top != GRASS || ground <= p.wl() + 3 * RES || self.land.blocked(s.cx, s.cz, 6 * RES) || self.dug(s.cx, s.cz, 6) {
                continue;
            }
            // (in patches of their own)
            let patch = smoothstep(0.42, 0.62, value_noise(p.seed ^ 0xFE3, s.x / 70.0, s.z / 70.0));
            if s.rng.f32() < 0.62 * patch * smoothstep(0.38, 0.52, self.land.forest(s.x, s.z)) {
                self.b.begin(s.own);
                let base = s.base(ground);
                fern(&mut self.b, &mut s.rng, base);
            }
        }
    }

    /// Boulders, some in the stream bed.
    fn boulders(&mut self) {
        let (in_sand, on_land) = self.land.country.boulders;
        for mut s in self.land.spots(0xB0D, 40) {
            let (ground, top) = column(self.land.p, s.cx, s.cz);
            if self.land.blocked(s.cx, s.cz, 10 * RES) || self.dug(s.cx, s.cz, 10) {
                continue;
            }
            let (chance, big) = if top == SAND { (in_sand, 0.7) } else { (on_land, 1.0) };
            if s.rng.f32() < chance {
                self.b.begin(s.own);
                let base = s.base(ground);
                boulder(&mut self.b, &mut s.rng, base, big);
            }
        }
    }

    /// Fallen logs in the woods.
    fn logs(&mut self) {
        let p = self.land.p;
        for mut s in self.land.spots(0x10C, 60) {
            let (ground, top) = column(p, s.cx, s.cz);
            let woods = self.land.forest(s.x, s.z) >= 0.48;
            if top == GRASS && ground > p.wl() + 8 * RES && !self.land.blocked(s.cx, s.cz, 30 * RES) && woods && s.rng.f32() <= 0.45 {
                self.b.begin(s.own);
                let base = s.base(ground);
                fallen_log(&mut self.b, &mut s.rng, p, base);
            }
        }
    }

    /// Flowers in drifts of one kind, in the meadows and on into the edge
    /// of the woods.
    fn flowers(&mut self) {
        // mostly red, orange and pink
        const KINDS: [u32; 12] = [2, 2, 2, 5, 5, 7, 7, 4, 6, 1, 3, 0];
        let p = self.land.p;
        for (gx, gz) in self.land.squares(2) {
            let (x, z) = ((gx * 2) as f32 + 1.0, (gz * 2) as f32 + 1.0);
            let h = hash2(p.seed ^ 0xF10, gx, gz);
            let meadow = smoothstep(0.62, 0.34, self.land.forest(x, z));
            let drift = smoothstep(0.38, 0.66, fbm(p.seed ^ 0xF11, x / 60.0, z / 60.0, 2));
            if unit(h) >= meadow * drift + self.land.country.stray_flowers {
                continue;
            }
            let mut rng = Rng::new(h as u64 | 0xF1 << 40);
            let x = x + range(&mut rng, -0.9, 0.9);
            let z = z + range(&mut rng, -0.9, 0.9);
            let (cx, cz) = ((x * RF) as i32, (z * RF) as i32);
            let (ground, top) = column(p, cx, cz);
            if top != GRASS || self.land.blocked(cx, cz, 0) || self.dug(cx, cz, 0) {
                continue;
            }
            self.b.begin(hash2(p.seed ^ 0x5EED_0F10, gx, gz));
            let kind = KINDS[((value_noise(p.seed ^ 0xF12, x / 45.0, z / 45.0) * 12.0) as usize).min(11)];
            // a clump of two to four heads
            for i in 0..2 + rng.next_u32() % 3 {
                let off = if i == 0 { Vec3::ZERO } else { dir(rng.f32() * TAU, 0.0) * range(&mut rng, 0.05, 0.1) * self.b.m };
                let (fx, fz) = ((cx as f32 + 0.5 + off.x) as i32, (cz as f32 + 0.5 + off.z) as i32);
                let (h, top) = column(p, fx, fz);
                if top == GRASS && (h - ground).abs() <= 1 {
                    flower(&mut self.b, &mut rng, Vec3::new(fx as f32 + 0.5, h as f32, fz as f32 + 0.5), kind);
                }
            }
        }
    }

    /// Reeds and cattails at the water's edge.
    fn reeds(&mut self) {
        let p = self.land.p;
        for mut s in self.land.spots(0x2EE, 3) {
            let (ground, _) = column(p, s.cx, s.cz);
            let above = (ground - p.wl()) as f32 / RF;
            if !(-3.0..=4.0).contains(&above) || self.land.blocked(s.cx, s.cz, 0) {
                continue;
            }
            let clump = smoothstep(0.45, 0.65, value_noise(p.seed ^ 0x2EF, s.x / 18.0, s.z / 18.0));
            if s.rng.f32() < clump * 0.8 + 0.05 {
                self.b.begin(s.own);
                let base = s.base(ground);
                reed(&mut self.b, &mut s.rng, base);
            }
        }
    }
}

/// Shapes per chunk column, in list order.
fn index(p: &GenParams, prims: Vec<Prim>, trees: [usize; 7], maple_forms: [usize; 3], hollows: Vec<(Vec3, f32)>) -> Flora {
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
    Flora { prims, cols, nx, trees, maple_forms, hollows }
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
    let rf = RES as f32;
    let mut b = Builder { prims: vec![], m: 10.0 * rf, seed: 0, bare };
    let mut bases = vec![];
    for i in 0..SPECIMENS.len() {
        bases.push(specimen(&mut b, p, i));
    }
    (index(p, b.prims, [1, 1, 0, 1, 12, 2, 1], [4, 4, 4], vec![(bases[16], 3.0 * TAU / 4.0)]), bases)
}

/// Specimen `i` into `b`; its base.
fn specimen(b: &mut Builder, p: &GenParams, i: usize) -> Vec3 {
    let z = (p.size().z / 2) as f32;
    let x = (specimen_x(i) * RES) as f32 + 0.5;
    let (ground, _) = column(p, x as i32, z as i32);
    let base = Vec3::new(x, ground as f32, z + 0.5);
    let own = hash2(p.seed ^ 0x5BEC, i as i32, 0);
    b.begin(own);
    let mut rng = Rng::new(own as u64 | 0x5BEC << 32);
    let leaf = if i.is_multiple_of(2) { LEAVES_AUTUMN } else { LEAVES_COPPER };
    match i {
        0..=11 => {
            let form = [MapleForm::Upright, MapleForm::Forked, MapleForm::OneSided(0.0)][i / 4];
            broadleaf(b, &mut rng, base, leaf, 0.0, form, f32::INFINITY);
        }
        12 => {
            let form = oak_form(&mut rng, 0.0, None);
            broadleaf(b, &mut rng, base, LEAVES_LIME, 0.0, form, f32::INFINITY)
        }
        13 => pine(b, &mut rng, base, 0.0, 8.0),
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
    /// `masks` belongs to a piece of land with this column in it.
    pub(crate) fn draw(&self, p: &GenParams, cx: i32, cz: i32, chunks: &mut [Option<Chunk>], masks: &mut LeafMasks) {
        let Some(list) = self.cols.get((cx + cz * self.nx) as usize) else { return };
        let (x0, z0) = (cx * CHUNK, cz * CHUNK);
        let ymax = p.chunks.y * CHUNK;
        for &i in list {
            let pr = &self.prims[i as usize];
            let (lo, hi) = (pr.lo.max(IVec3::new(x0, 0, z0)), pr.hi.min(IVec3::new(x0 + CHUNK, ymax, z0 + CHUNK)));
            if lo.cmpge(hi).any() {
                continue;
            }
            // cells come row by row: those of one brick's row are written
            // together
            let mut run = Run { at: IVec3::ZERO, n: 0, cells: [AIR_ID; BRICK as usize] };
            let mut write = |run: &Run| {
                if run.n == 0 {
                    return;
                }
                let Some(Some(ch)) = chunks.get_mut((run.at.y / CHUNK) as usize) else { return };
                run.write(ch, IVec3::new(run.at.x - x0, run.at.y % CHUNK, run.at.z - z0), pr.rule);
            };
            pr.cover_with(masks.of(i, pr), lo, hi, |q, m| {
                if q != run.at + IVec3::X * run.n as i32 || q.x % BRICK == 0 {
                    write(&run);
                    (run.at, run.n) = (q, 0);
                }
                run.cells[run.n] = m;
                run.n += 1;
            });
            write(&run);
        }
    }
}

const AIR_ID: MaterialId = crate::world::AIR;

/// Cells next to each other along x in one brick, from `at` on.
struct Run {
    at: IVec3,
    n: usize,
    cells: [MaterialId; BRICK as usize],
}

impl Run {
    /// Write the cells the rule lets through at `l` of a chunk.
    fn write(&self, ch: &mut Chunk, l: IVec3, rule: Rule) {
        let new = &self.cells[..self.n];
        let writes = |old: MaterialId, new: MaterialId| {
            old != new
                && match rule {
                    Rule::Solid => true,
                    Rule::Fill => old == AIR_ID,
                    Rule::Reed => !matches!(old, LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE),
                }
        };
        let (slot, i) = (brick_slot(l), cell_index_in_brick(l));
        // (a brick is spread out only for a cell that changes)
        let old = ch.brick(slot);
        if !matches!(old, Brick::Mixed(_)) && !new.iter().enumerate().any(|(k, &m)| writes(old.get(i + k), m)) {
            return;
        }
        for (c, &m) in ch.brick_mut(slot).cells_mut()[i..].iter_mut().zip(new) {
            if writes(*c, m) {
                *c = m;
            }
        }
    }
}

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

/// A cell of the leaf (0: not one).
const IN: u8 = 1;
/// Too near a leaf's outline for [`LeafTest::row`] to say.
const NEAR: u8 = 2;

/// Cells of a leaf tested at a time: a compiler makes vectors of a loop
/// whose length it knows, and does the rest of any other cell by cell.
const LANES: usize = 16;

/// Largest error of the lobes' reach in [`LeafTest::row`], as a share of
/// the leaf's radius, with room to spare (measured 3e-5).
const REACH_ERR: f32 = 3e-4;

struct LeafMask {
    lo: IVec3,
    d: IVec3,
    state: Vec<u8>,
    spans: Vec<(u16, u16)>,
}

/// The masks of the leaves drawn so far in a box (of land, of one tree), by shape: a
/// cluster is worked out from its centre, which is as much work for each
/// column it reaches as for all of them.
pub(crate) struct LeafMasks {
    lo: IVec3,
    hi: IVec3,
    made: crate::fasthash::FastMap<u32, Option<LeafMask>>,
}

impl LeafMasks {
    /// For the land of the chunk columns `cols`.
    pub(crate) fn new(p: &GenParams, cols: &[(i32, i32)]) -> Self {
        let at = |c: &(i32, i32)| IVec3::new(c.0, 0, c.1) * CHUNK;
        let lo = cols.iter().map(at).fold(IVec3::MAX, IVec3::min);
        let hi = cols.iter().map(at).fold(IVec3::MIN, IVec3::max) + IVec3::new(CHUNK, p.chunks.y * CHUNK, CHUNK);
        Self { lo, hi, made: Default::default() }
    }

    /// The mask of shape `i`, `pr`, over this land. None: not a leaf.
    fn of(&mut self, i: u32, pr: &Prim) -> Option<&LeafMask> {
        matches!(pr.shape, Shape::Leaf { .. }).then_some(())?;
        self.made.entry(i).or_insert_with(|| pr.leaf_mask(pr.lo.max(self.lo), pr.hi.min(self.hi))).as_ref()
    }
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

/// A smooth random field in 0..1 for the tufts of sprays, which ask for it
/// at every cell: it repeats every 16 units.
fn tuft(p: Vec3) -> f32 {
    const N: usize = 16;
    static FIELD: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| (0..N * N * N).map(|i| unit(hash2(0x70F7, i as i32, 0))).collect());
    let field: &[f32; N * N * N] = FIELD[..].try_into().expect("so many");
    let i = p.floor();
    let f = p - i;
    let s = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let at = i.as_ivec3();
    let near = |a: i32, unit: usize| [(a as usize % N) * unit, ((a + 1) as usize % N) * unit];
    let (x, y, z) = (near(at.x, 1), near(at.y, N), near(at.z, N * N));
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let along = |y: usize, z: usize| lerp(field[(x[0] + y + z) % (N * N * N)], field[(x[1] + y + z) % (N * N * N)], s.x);
    lerp(lerp(along(y[0], z[0]), along(y[1], z[0]), s.y), lerp(along(y[0], z[1]), along(y[1], z[1]), s.y), s.z)
}

/// A spray's test of cells, what it needs worked out once.
struct SprayTest {
    a: Vec3,
    ab: Vec3,
    /// One over its length, squared.
    inv: f32,
    /// How thick it is, and how much thicker at its end.
    ra: f32,
    more: f32,
    rough: f32,
    hang: f32,
    /// Nothing is missing this near to the twig, nor on the way to it from
    /// there (as a share of how thick it is).
    whole: f32,
    /// Where its tufts are in the field.
    off: Vec3,
}

impl SprayTest {
    fn new(p: &Prim) -> Option<Self> {
        let Shape::Spray { a, b, ra, rb, rough, hang } = p.shape else { return None };
        let ab = b - a;
        let inv = 1.0 / ab.length_squared().max(1e-6);
        // (the way is at most 1.75 times as long as the distance, and the
        // spray may taper on it)
        let whole = (1.0 - rough) / (1.0 + 1.75 * (1.0 - rough) * (ra - rb).abs() * inv.sqrt());
        let part = |k: u32| (hash2(p.seed, k as i32, 3) >> 20) as f32 / 256.0 + 64.0;
        Some(Self { a, ab, inv, ra, more: rb - ra, rough, hang, whole, off: Vec3::new(part(0), part(1), part(2)) })
    }

    /// As with a leaf: the cell next to it on the way to the twig must be in
    /// the spray too, and the one next to that, and so on. A tuft's tip that
    /// only touches the rest at an edge or a corner would hang on nothing.
    /// (Each step is taken from where it is, so that a cell's way is part of
    /// its neighbour's. It ends, as each is nearer the twig than the last.)
    #[inline]
    fn has(&self, q: IVec3) -> bool {
        let mut p = q;
        while let Some(home) = self.home(p) {
            if home == p {
                return true;
            }
            p += step_home(home - p);
        }
        false
    }

    /// Where the way to the twig goes on from cell `q` of the spray: the cell
    /// of the twig that is nearest, or `q` itself where nothing on the way can
    /// be missing. None: the spray has no such cell.
    #[inline]
    fn home(&self, q: IVec3) -> Option<IVec3> {
        let pc = q.as_vec3() + Vec3::splat(0.5);
        let t = ((pc - self.a).dot(self.ab) * self.inv).clamp(0.0, 1.0);
        let near = self.a + self.ab * t;
        let off = pc - near;
        let d2 = off.length_squared();
        if d2 > MIN_LIMB_R * MIN_LIMB_R {
            let radius = self.ra + self.more * t;
            let (most, sure) = (radius * (1.0 + self.hang), radius * self.whole);
            if d2 > most * most {
                return None;
            }
            if d2 <= sure * sure {
                return Some(q);
            }
            let d = d2.sqrt();
            let out = off / d;
            let radius = radius * (1.0 + self.hang * (-out.y).max(0.0));
            if d > radius {
                return None;
            }
            // (tufts by the place along the twig and the way from it)
            if d > radius * (1.0 - self.rough) && d > radius * (1.0 - self.rough * tuft(out * 2.1 + self.ab * (t * 0.26) + self.off)) {
                return None;
            }
        }
        Some(near.floor().as_ivec3())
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
    /// Where the first lobe points, in the leaf's plane.
    tip: Vec3,
}

impl LeafTest {
    fn new(p: &Prim) -> Option<Self> {
        let Shape::Leaf { c, n, r, th, rot, lobes } = p.shape else { return None };
        let (u, v) = leaf_plane(n);
        let r_in = r * 0.42;
        Some(Self { c, n, u, v, r, th, rot, lobes, rr2: r * r, r_in2: r_in * r_in, tip: u * rot.cos() + v * rot.sin() })
    }

    /// Whether point `p` is inside the leaf's star: broad lobes with
    /// pointed tips and deep notches, like a maple leaf.
    fn has(&self, p: Vec3) -> bool {
        let d = p - self.c;
        let y = d.dot(self.n);
        let flat = d - self.n * y;
        let rho2 = flat.length_squared();
        let yy = (y / self.th) * (y / self.th);
        if yy + rho2 / self.rr2 > 1.0 {
            return false;
        }
        // inside the notches' depth whatever the angle
        if yy + rho2 / self.r_in2 <= 1.0 {
            return true;
        }
        let phi = flat.dot(self.v).atan2(flat.dot(self.u));
        let lobe = (0.5 * self.lobes as f32 * (phi - self.rot)).cos().abs();
        let rr = self.r * (0.42 + 0.58 * lobe * lobe.sqrt());
        yy + rho2 / (rr * rr) <= 1.0
    }

    /// [`LeafTest::has`] of the cells from `first` on along x, [`LANES`] at
    /// a time: 0, [`IN`] or [`NEAR`].
    fn row(&self, first: IVec3, out: &mut [[u8; LANES]]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2
            return unsafe { self.row_avx2(first, out) };
        }
        self.row_any(first, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn row_avx2(&self, first: IVec3, out: &mut [[u8; LANES]]) {
        self.row_any(first, out);
    }

    #[inline(always)]
    fn row_any(&self, first: IVec3, out: &mut [[u8; LANES]]) {
        match self.lobes {
            5 => self.row_of::<5>(first, out),
            6 => self.row_of::<6>(first, out),
            7 => self.row_of::<7>(first, out),
            _ => out.fill([NEAR; LANES]),
        }
    }

    /// The first two sums are those of [`LeafTest::has`], operation by
    /// operation, so they round alike. The angle's cosine comes without the
    /// angle: |cos(n a / 2)| is √((1 + cos n a) / 2), and cos n a a
    /// polynomial in cos a.
    #[inline(always)]
    fn row_of<const LOBES: usize>(&self, first: IVec3, out: &mut [[u8; LANES]]) {
        let Self { c, n, r, th, rr2, r_in2, tip, .. } = *self;
        let (dy, dz) = (first.y as f32 + 0.5 - c.y, first.z as f32 + 0.5 - c.z);
        let (ny, nz) = (dy * n.y, dz * n.z);
        for (k, block) in out.iter_mut().enumerate() {
            let x0 = first.x + (k * LANES) as i32;
            for (i, o) in block.iter_mut().enumerate() {
                let dx = (x0 + i as i32) as f32 + 0.5 - c.x;
                let y = dx * n.x + ny + nz;
                let (fx, fy, fz) = (dx - n.x * y, dy - n.y * y, dz - n.z * y);
                let rho2 = fx * fx + fy * fy + fz * fz;
                let yy = (y / th) * (y / th);
                let outside = yy + rho2 / rr2 > 1.0;
                let core = yy + rho2 / r_in2 <= 1.0;
                let cos = ((fx * tip.x + fy * tip.y + fz * tip.z) / rho2.max(1e-12).sqrt()).clamp(-1.0, 1.0);
                let (mut before, mut cos_n) = (1.0, cos);
                for _ in 1..LOBES {
                    (before, cos_n) = (cos_n, 2.0 * cos * cos_n - before);
                }
                let lobe = (0.5 + 0.5 * cos_n).max(0.0).sqrt();
                let reach = 0.42 + 0.58 * lobe * lobe.sqrt();
                let (far, near) = (r * (reach + REACH_ERR), r * (reach - REACH_ERR));
                let beyond = rho2 > (1.0001 - yy) * far * far;
                let within = rho2 < (0.9999 - yy) * near * near;
                *o = if outside {
                    0
                } else if core {
                    IN
                } else if beyond {
                    0
                } else if within {
                    IN
                } else {
                    NEAR
                };
            }
        }
    }
}

impl Prim {
    /// Whether point `p` is inside this leaf cluster's star.
    #[inline]
    fn leaf_has(&self, p: Vec3) -> bool {
        LeafTest::new(self).is_some_and(|t| t.has(p))
    }

    /// The cells of the box `lo..hi` (inside this shape's box) it covers,
    /// in z, y, x order, with their material: [`Prim::material_at`] of each.
    #[cfg(test)]
    fn cover(&self, lo: IVec3, hi: IVec3, put: impl FnMut(IVec3, MaterialId)) {
        self.cover_with(self.leaf_mask(lo, hi).as_ref(), lo, hi, put);
    }

    /// [`Prim::cover`] with a leaf's mask, which has the box in it.
    fn cover_with(&self, mask: Option<&LeafMask>, lo: IVec3, hi: IVec3, mut put: impl FnMut(IVec3, MaterialId)) {
        if let Some(test) = SprayTest::new(self) {
            for z in lo.z..hi.z {
                let (y0, y1) = self.slab_span(z);
                for y in lo.y.max(y0)..hi.y.min(y1) {
                    let (x0, x1) = self.row_span(y, z).map_or((lo.x, hi.x), |(a, b)| (a.max(lo.x), b.min(hi.x)));
                    for q in (x0..x1).map(|x| IVec3::new(x, y, z)).filter(|&q| test.has(q)) {
                        put(q, self.mat);
                    }
                }
            }
            return;
        }
        let Some(mask) = mask else {
            let mut noise = [None; 3];
            for z in lo.z..hi.z {
                let (y0, y1) = self.slab_span(z);
                for y in lo.y.max(y0)..hi.y.min(y1) {
                    let (x0, x1) = self.row_span(y, z).map_or((lo.x, hi.x), |(a, b)| (a.max(lo.x), b.min(hi.x)));
                    for x in x0..x1 {
                        let q = IVec3::new(x, y, z);
                        if let Some(m) = self.material_near(q, &mut noise) {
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

    /// The rows of slab `z` that a limb may reach: its axis is near the slab
    /// for a stretch only. Anything else: all of them.
    fn slab_span(&self, z: i32) -> (i32, i32) {
        let Some((a, b, r)) = self.shape.axis() else { return (i32::MIN, i32::MAX) };
        let (ab, r) = (b - a, r + 1.0);
        let from = z as f32 + 0.5 - a.z;
        let (mut t0, mut t1) = (0.0f32, 1.0f32);
        if ab.z.abs() > 1e-3 {
            let (p, q) = ((from - r) / ab.z, (from + r) / ab.z);
            (t0, t1) = (p.min(q).clamp(0.0, 1.0), p.max(q).clamp(0.0, 1.0));
        }
        let (p, q) = (a.y + ab.y * t0, a.y + ab.y * t1);
        ((p.min(q) - r).floor() as i32 - 1, (p.max(q) + r).ceil() as i32 + 1)
    }

    /// For a limb or a blob, the cells of row (y, z) that may be in it: a
    /// little more than its ellipsoid, or than the cells within a limb's
    /// thickest radius of its axis line (a slanted limb's box is mostly
    /// empty). None: the whole row.
    fn row_span(&self, y: i32, z: i32) -> Option<(i32, i32)> {
        if let Shape::Blob { c, r, dome, .. } = self.shape {
            let (dy, dz) = ((y as f32 + 0.5 - c.y) / r.y, (z as f32 + 0.5 - c.z) / r.z);
            let left = 1.001 - dy * dy - dz * dz;
            if left < 0.0 || (dome && y as f32 + 0.5 < c.y) {
                return Some((0, 0));
            }
            let half = left.sqrt() * r.x;
            return Some(((c.x - half).floor() as i32 - 1, (c.x + half).ceil() as i32 + 1));
        }
        let (a, b, r) = self.shape.axis()?;
        let (a, ab) = (a.as_dvec3(), (b - a).as_dvec3());
        let len = ab.length();
        if len < 1e-3 {
            return None;
        }
        let u = ab / len;
        let r = r as f64 + 1.0;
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
        // rows with a cell of the leaf, and what the test says of one
        let mut taken = vec![false; (d.y * d.z) as usize];
        let mut said = vec![[0u8; LANES]; (d.x as usize).div_ceil(LANES)];
        let outward = |m: i32, end: i32| (m..end).chain((0..m).rev());
        for z in outward(h.z, d.z) {
            for y in outward(h.y, d.y) {
                let yz = y + d.y * z;
                let row = d.x * yz;
                let (dy, dz) = (y - h.y, z - h.z);
                let radius = dy.abs().max(dz.abs());
                let step = if dy.abs() >= dz.abs() { dy.signum() } else { d.y * dz.signum() };
                if radius > 0 && !taken[(yz - step) as usize] {
                    continue; // every walk from here goes through that row
                }
                let (mut a, mut b) = self.leaf_row(lo.y + y, lo.z + z).map_or((h.x, h.x), |(a, b)| ((a - lo.x).max(0), (b - lo.x).min(d.x)));
                if radius == 0 {
                    a = a.min(h.x);
                    b = b.max(h.x + 1);
                }
                if a >= b {
                    continue;
                }
                let first = lo + IVec3::new(a, y, z);
                test.row(first, &mut said[..((b - a) as usize).div_ceil(LANES)]);
                let said = &mut said.as_flattened_mut()[..(b - a) as usize];
                if said.contains(&NEAR) {
                    for (i, s) in said.iter_mut().enumerate().filter(|s| *s.1 == NEAR) {
                        *s = u8::from(test.has((first + IVec3::X * i as i32).as_vec3() + Vec3::splat(0.5)));
                    }
                }
                // the middle: cells whose step home is in the row before
                let (m0, m1) = (a.max(h.x - radius + 1), b.min(h.x + radius));
                if m0 < m1 {
                    let (from, to) = ((row + m0) as usize, (row + m1) as usize);
                    let before = from as i32 - d.x * step;
                    state.copy_within(before as usize..(before + m1 - m0) as usize, from);
                    let mut any = 0;
                    for (s, said) in state[from..to].iter_mut().zip(&said[(m0 - a) as usize..]) {
                        *s &= said;
                        any |= *s;
                    }
                    if any != IN {
                        continue;
                    }
                } else if radius > 0 {
                    continue;
                }
                spans[yz as usize] = (a as u16, b as u16);
                taken[yz as usize] = true;
                let wing = radius.max(1);
                for x in (a..b.min(h.x - wing + 1)).rev() {
                    let k = (row + x) as usize;
                    if state[k + 1] & said[(x - a) as usize] != IN {
                        break;
                    }
                    state[k] = IN;
                }
                for x in a.max(h.x + wing)..b {
                    let k = (row + x) as usize;
                    if state[k - 1] & said[(x - a) as usize] != IN {
                        break;
                    }
                    state[k] = IN;
                }
            }
        }
        Some(LeafMask { lo, d, state, spans })
    }

    /// The material this shape puts in cell `q`, if it covers it.
    #[cfg(test)]
    fn material_at(&self, q: IVec3) -> Option<MaterialId> {
        self.material_near(q, &mut [None; 3])
    }

    /// [`Prim::material_at`], with what the shape's noises remember of the
    /// cell asked before.
    #[inline]
    fn material_near(&self, q: IVec3, noise: &mut [Corners; 3]) -> Option<MaterialId> {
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
                    if pc.y - near.y > rad * 0.35 && noise3_near(self.seed, pc / (0.6 * rad + 1.0), &mut noise[0]) > th {
                        return Some(m);
                    }
                }
                Some(self.mat)
            }
            Shape::Spray { .. } => SprayTest::new(self)?.has(q).then_some(self.mat),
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
                    let lump = noise3_near(self.seed, dir * 4.5 + Vec3::splat(8.0), &mut noise[0]);
                    let edge = |tuft: f32| 1.0 - rough * (0.75 * lump + 0.25 * tuft);
                    // (the tufts only where they decide: they are 0 to 1)
                    if n2 > edge(-0.001) {
                        return None;
                    }
                    if n2 > edge(1.001) {
                        let tuft = noise3_near(self.seed ^ 0x7F, dir * (0.45 * r.max_element()).max(4.5) + Vec3::splat(8.0), &mut noise[1]);
                        if n2 > edge(tuft) {
                            return None;
                        }
                    }
                }
                match self.extra {
                    Extra::Speckle(m, share) if n2 > 0.55 && unit(hash2(self.seed ^ 0xBE, q.x ^ (q.y << 11), q.z)) < share => Some(m),
                    Extra::Cover(m, th) if d.y > 0.2 && noise3_near(self.seed ^ 0x1, pc / (r.max_element() * 0.35 + 1.0), &mut noise[2]) > th => Some(m),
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

/// The far trees of the landscapes that are not woodland.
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

/// The shapes of variant `v` of `species` (base at the origin): a little larger than the landscape's trees, as the far
/// land's trees have room to grow.
fn far_prims(species: FarSpecies, v: u32) -> Vec<Prim> {
    let k = v as f32 / (FAR_VARIANTS - 1) as f32;
    // (the broad crowns are already as wide as the far land allows)
    let scale = if matches!(species, FarSpecies::Pine | FarSpecies::Birch) { 1.06 + 0.24 * k } else { 1.0 + 0.15 * k };
    let mut b = Builder { prims: vec![], m: 10.0 * RES as f32 * scale, seed: 0, bare: false };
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
            broadleaf(&mut b, &mut rng, base, leaf, 0.75, MapleForm::Upright, 2.75);
        }
        FarSpecies::Summer => {
            let leaf = if v == 3 { LEAVES_LIME } else { LEAVES };
            broadleaf(&mut b, &mut rng, base, leaf, 0.6 + 0.1 * v as f32, MapleForm::Upright, 2.75 + 0.1 * v as f32);
        }
        FarSpecies::Pine => {
            let tall = [7.0, 9.2, 8.2, 9.8][(v % 4) as usize];
            pine(&mut b, &mut rng, base, woods, tall);
        }
        FarSpecies::Birch => birch(&mut b, &mut rng, base, woods),
        FarSpecies::Oak => {
            let form = oak_form(&mut rng, woods, None);
            broadleaf(&mut b, &mut rng, base, LEAVES, woods, form, f32::INFINITY)
        }
        FarSpecies::Lime => {
            let form = oak_form(&mut rng, woods, None);
            broadleaf(&mut b, &mut rng, base, LEAVES_LIME, woods, form, f32::INFINITY)
        }
        FarSpecies::Maple => {
            let f = form(&mut rng);
            broadleaf(&mut b, &mut rng, base, LEAVES_AUTUMN, woods, f, f32::INFINITY)
        }
        FarSpecies::Copper => {
            let f = form(&mut rng);
            broadleaf(&mut b, &mut rng, base, LEAVES_COPPER, woods, f, f32::INFINITY)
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

type GrownKey = (Grown, u32);

fn grown_cache() -> &'static std::sync::Mutex<std::collections::HashMap<GrownKey, std::sync::Arc<GrownTree>>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<GrownKey, std::sync::Arc<GrownTree>>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The tree of `kind` that grows from a planted sapling, as the landscape
/// grows them, its base at the origin; `seed` picks its
/// shape, the roots reach below the base. Drawing one takes a fraction of
/// a second: the last few drawn are kept, and [`grown_ready`] draws one
/// ahead on another thread.
pub fn grown(kind: Grown, seed: u32) -> std::sync::Arc<GrownTree> {
    let key = (kind, seed);
    if let Some(t) = grown_cache().lock().unwrap().get(&key) {
        return t.clone();
    }
    let tree = std::sync::Arc::new(draw_grown(kind, seed));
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
pub fn grown_ready(kind: Grown, seed: u32) -> Option<std::sync::Arc<GrownTree>> {
    static DRAWING: std::sync::Mutex<Vec<GrownKey>> = std::sync::Mutex::new(Vec::new());
    let key = (kind, seed);
    if let Some(t) = grown_cache().lock().unwrap().get(&key) {
        return Some(t.clone());
    }
    let mut drawing = DRAWING.lock().unwrap();
    if !drawing.contains(&key) {
        drawing.push(key);
        Task::background(Background::Near, move || {
            grown(kind, seed);
            DRAWING.lock().unwrap().retain(|k| *k != key);
        });
    }
    None
}

fn draw_grown(kind: Grown, seed: u32) -> GrownTree {
    // the broad crowns a size smaller than the landscape's old trees: a
    // planted tree in its prime, not a veteran
    let scale = match kind {
        Grown::Copper | Grown::Lime => 0.72,
        Grown::Birch => 1.15,
        _ => 1.0,
    };
    let mut b = Builder { prims: vec![], m: 10.0 * RES as f32 * scale, seed: 0, bare: false };
    let tag = kind as u32;
    let mut rng = Rng::new(hash2(0x6E0_57A6 ^ tag, seed as i32, 7) as u64);
    b.begin(hash2(0x05EE_D6E0 ^ tag, seed as i32, 3));
    let base = Vec3::new(0.5, 0.0, 0.5);
    match kind {
        Grown::Cherry => cherry(&mut b, &mut rng, base, 0.35),
        Grown::Pine => {
            let tall = range(&mut rng, 6.2, 8.4);
            pine(&mut b, &mut rng, base, 0.2, tall);
        }
        Grown::Birch => birch(&mut b, &mut rng, base, 0.2),
        Grown::Copper => {
            let form = if seed % 3 == 1 { MapleForm::Forked } else { MapleForm::Upright };
            broadleaf(&mut b, &mut rng, base, LEAVES_COPPER, 0.2, form, f32::INFINITY)
        }
        Grown::Lime => {
            let form = oak_form(&mut rng, 0.2, None);
            broadleaf(&mut b, &mut rng, base, LEAVES_LIME, 0.2, form, f32::INFINITY)
        }
    }
    let prims = b.prims;
    let lo = prims.iter().fold(IVec3::MAX, |a, p| a.min(p.lo));
    let hi = prims.iter().fold(IVec3::MIN, |a, p| a.max(p.hi));
    // drawn a tile at a time (the box is mostly air)
    const TILE: i32 = 64;
    let tiles = (hi - lo + IVec3::splat(TILE - 1)) / TILE;
    let mut runs = vec![];
    let mut masks = LeafMasks { lo, hi, made: Default::default() };
    for tz in 0..tiles.z {
        for ty in 0..tiles.y {
            for tx in 0..tiles.x {
                let t0 = lo + IVec3::new(tx, ty, tz) * TILE;
                let t1 = (t0 + IVec3::splat(TILE)).min(hi);
                let mut part = crate::prefab::Prefab::new(t1 - t0);
                for (i, pr) in prims.iter().enumerate() {
                    let (a, z) = (pr.lo.max(t0), pr.hi.min(t1));
                    if a.cmpge(z).any() {
                        continue;
                    }
                    pr.cover_with(masks.of(i as u32, pr), a, z, |q, m| {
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
        masks.made.retain(|&i, _| prims[i as usize].hi.z > lo.z + (tz + 1) * TILE);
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
/// not stored: a broad crown's box is mostly air).
struct Dense {
    lo: IVec3,
    cells: crate::body_cells::BodyCells,
}

impl Dense {
    /// An empty box of the next coarser level over `lo..hi` of this one.
    fn coarser_box(lo: IVec3, hi: IVec3) -> Dense {
        let (lo, hi) = (lo.div_euclid(IVec3::splat(2)), (hi + IVec3::ONE).div_euclid(IVec3::splat(2)));
        Dense { lo, cells: crate::body_cells::BodyCells::new(hi - lo) }
    }

    /// Draw this box into the next coarser level, each cell from its eight
    /// children: `into` reaches over it, and its slabs of z all begin at an
    /// even one.
    fn coarsen(&self, into: &mut Dense) {
        let lo = into.lo.with_z(self.lo.z.div_euclid(2));
        let hi = (into.lo + into.cells.dims()).with_z((self.lo.z + self.cells.dims().z + 1).div_euclid(2));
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
                        into.cells.set(IVec3::new(x, y, z) - into.lo, m);
                    }
                }
            }
        }
    }

    /// Add this box's slices to `out`, which has those before it.
    fn append(&self, out: &mut Runs) {
        let d = self.cells.dims();
        let mut row = vec![AIR_ID; d.x as usize];
        for z in 0..d.z {
            let mut span = [i32::MAX, i32::MIN, d.y, 0];
            for y in 0..d.y {
                self.cells.row(y, z, &mut row);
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
                        out.runs.push((x0 as i16, x1 as i16, m));
                    }
                }
                out.rows.push(out.runs.len() as u32);
            }
            out.slices.push(span);
        }
    }
}

impl Runs {
    /// Of the box `lo..lo + d`, no slice of it drawn.
    fn new(lo: IVec3, d: IVec3) -> Self {
        let mut rows = Vec::with_capacity((d.y * d.z) as usize + 1);
        rows.push(0);
        Self { lo, ys: d.y, zs: d.z, slices: Vec::with_capacity(d.z as usize), rows, runs: vec![] }
    }
}

/// Slices of a far tree drawn at a time (even).
const SLAB: i32 = 16;

/// Draw variant `v` of `species` at every level up to `levels - 1`.
fn draw_far_tree(species: FarSpecies, v: u32, levels: usize) -> FarTree {
    let prims = far_prims(species, v);
    let lo = prims.iter().fold(IVec3::splat(i32::MAX), |a, p| a.min(p.lo));
    let hi = prims.iter().fold(IVec3::splat(i32::MIN), |a, p| a.max(p.hi));
    // The finest level is drawn a slab at a time: a broad crown has some
    // 200 MB of cells, and every core draws one.
    let mut fine = Runs::new(lo, hi - lo);
    let mut d = Dense::coarser_box(lo, hi);
    let mut masks = LeafMasks { lo, hi, made: Default::default() };
    let mut z0 = lo.z;
    while z0 < hi.z {
        let z1 = ((z0.div_euclid(SLAB) + 1) * SLAB).min(hi.z);
        let at = lo.with_z(z0);
        let mut slab = Dense { lo: at, cells: crate::body_cells::BodyCells::new(hi.with_z(z1) - at) };
        for (i, pr) in prims.iter().enumerate().filter(|(_, pr)| pr.lo.z < z1 && pr.hi.z > z0) {
            pr.cover_with(masks.of(i as u32, pr), pr.lo.with_z(pr.lo.z.max(z0)), pr.hi.with_z(pr.hi.z.min(z1)), |q, m| {
                if pr.rule != Rule::Fill || slab.cells.get(q - at) == AIR_ID {
                    slab.cells.set(q - at, m);
                }
            });
        }
        masks.made.retain(|&i, _| prims[i as usize].hi.z > z1);
        slab.append(&mut fine);
        slab.coarsen(&mut d);
        z0 = z1;
    }
    let mut out = vec![fine];
    for level in 1..levels {
        let mut runs = Runs::new(d.lo, d.cells.dims());
        d.append(&mut runs);
        out.push(runs);
        if level + 1 < levels {
            let mut next = Dense::coarser_box(d.lo, d.lo + d.cells.dims());
            d.coarsen(&mut next);
            d = next;
        }
    }
    FarTree { levels: out }
}

/// Variant `v` of `species`, drawn once and kept.
pub(crate) fn far_tree(species: FarSpecies, v: u32) -> std::sync::Arc<FarTree> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    type Slot = Arc<OnceLock<Arc<FarTree>>>;
    type Slots = Mutex<HashMap<(FarSpecies, u32), Slot>>;
    static TREES: OnceLock<Slots> = OnceLock::new();
    let slot = TREES.get_or_init(Default::default).lock().unwrap().entry((species, v)).or_default().clone();
    // drawn outside the lock: other kinds are drawn meanwhile on other
    // threads
    slot.get_or_init(|| Arc::new(draw_far_tree(species, v, crate::lod::MAX_LEVELS + 1))).clone()
}

/// Draw every far tree model now, on all cores (drawn one
/// by one as they are first met, they hold the first far land up for many
/// seconds).
pub fn prepare_far_trees() {
    prepare_species(&FAR_SPECIES);
}

/// Warm only the variants that can actually appear in this landscape.
/// Woodland uses a different crown and never samples the four broad forms.
pub fn prepare_scene_trees(scene: Scene) {
    if scene == Scene::Alpine {
        prepare_species(&[FarSpecies::Summer, FarSpecies::Pine, FarSpecies::Birch]);
    } else if scene.woodland() {
        prepare_species(&[FarSpecies::Woodland, FarSpecies::Pine, FarSpecies::Birch]);
    } else {
        prepare_far_trees();
    }
}

fn prepare_species(species: &[FarSpecies]) {
    let all: Vec<(FarSpecies, u32)> = species.iter().flat_map(|&s| (0..FAR_VARIANTS).map(move |v| (s, v))).collect();
    crate::crew::map(&all, |&(s, v)| drop(far_tree(s, v)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::generate_world;

    /// A row of a leaf tested at a time says the same as its cells one by
    /// one, and leaves next to none open.
    #[test]
    fn a_leafs_rows_are_its_cells() {
        let prims = build(&GenParams::default(), None).prims;
        let (mut cells, mut open) = (0, 0);
        for pr in prims.iter().filter(|p| matches!(p.shape, Shape::Leaf { .. })).take(60) {
            let test = LeafTest::new(pr).unwrap();
            let mut said = vec![[0; LANES]; ((pr.hi.x - pr.lo.x) as usize).div_ceil(LANES)];
            for z in pr.lo.z..pr.hi.z {
                for y in pr.lo.y..pr.hi.y {
                    let first = IVec3::new(pr.lo.x, y, z);
                    test.row(first, &mut said);
                    for (i, &s) in said.as_flattened().iter().enumerate() {
                        let q = first + IVec3::X * i as i32;
                        cells += 1;
                        if s == NEAR {
                            open += 1;
                        } else {
                            assert_eq!(s == IN, test.has(q.as_vec3() + Vec3::splat(0.5)), "{q}");
                        }
                    }
                }
            }
        }
        assert!(cells > 100_000 && open * 200 < cells, "{open} of {cells} left open");
    }

    /// A shape's cells drawn a box at a time (a leaf's walks to its centre
    /// shared) are the cells it covers one by one.
    #[test]
    fn clipped_leaves_follow_the_same_walk_as_whole_leaves() {
        let prims = far_prims(FarSpecies::Woodland, 1);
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

    /// A spray of any size and slant is one piece, face to face, however
    /// ragged its tufts are.
    #[test]
    fn a_spray_is_one_piece() {
        let mut b = Builder { prims: vec![], m: (10 * RES) as f32, seed: 0, bare: false };
        b.begin(77);
        let mut rng = Rng::new(5);
        for _ in 0..1500 {
            let a = Vec3::new(rng.f32(), rng.f32(), rng.f32()) * 9.0;
            let way = dir(rng.f32() * TAU, range(&mut rng, -1.5, 1.5)) * range(&mut rng, 3.0, 60.0);
            let (ra, rb) = (range(&mut rng, 1.0, 11.0), range(&mut rng, 1.0, 8.0));
            let hang = range(&mut rng, 0.0, 0.6);
            b.spray(a, a + way, ra, rb, hang, LEAVES_PINE);
        }
        for pr in &b.prims {
            let mut left = std::collections::HashSet::new();
            pr.cover(pr.lo, pr.hi, |q, _| {
                left.insert(q);
            });
            let first = *left.iter().next().expect("an empty spray");
            left.remove(&first);
            let mut next = vec![first];
            while let Some(q) = next.pop() {
                for d in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                    if left.remove(&(q + d)) {
                        next.push(q + d);
                    }
                }
            }
            assert!(left.is_empty(), "{} cells come loose of {pr:?}", left.len());
        }
    }

    #[test]
    fn grown_trees_stand_tall_on_their_trunk_in_rows() {
        let m = (10 * RES) as f32;
        for kind in [Grown::Cherry, Grown::Pine, Grown::Birch, Grown::Copper, Grown::Lime] {
            let t = std::time::Instant::now();
            let tree = draw_grown(kind, 7);
            let ms = t.elapsed().as_secs_f32() * 1e3;
            eprintln!("{kind:?}: {} m tall, {} cells in {} runs, {ms:.0} ms", tree.hi.y as f32 / m, tree.cells(), tree.runs.len());
            assert!(tree.runs.windows(2).all(|w| (w[0].0.y, w[0].0.z, w[0].0.x) < (w[1].0.y, w[1].0.z, w[1].0.x)));
            let foot =
                tree.rows(2, 3).iter().any(|r| r.0.z == 0 && r.0.x <= 0 && r.0.x + r.1 as i32 > 0 && matches!(r.2, LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE));
            assert!(foot, "{kind:?} stands on its trunk");
            assert!(tree.hi.y as f32 > 2.5 * m, "{kind:?} is a grown tree");
            let rows: usize = (tree.lo.y..tree.hi.y).step_by(16).map(|y| tree.rows(y, y + 16).len()).sum();
            assert_eq!(rows, tree.runs.len(), "the rows cover it");
        }
        let a = grown(Grown::Birch, 1);
        assert!(std::sync::Arc::ptr_eq(&a, &grown(Grown::Birch, 1)), "kept");
        assert_eq!(a.runs, draw_grown(Grown::Birch, 1).runs, "the same every time");
    }

    #[test]
    fn cover_is_material_at() {
        let mut prims = build(&GenParams::default(), None).prims;
        for sp in [FarSpecies::Pine, FarSpecies::Birch, FarSpecies::Oak, FarSpecies::Maple, FarSpecies::Copper, FarSpecies::Lime] {
            prims.extend(far_prims(sp, 0));
        }
        let (mut leaves, mut limbs, mut blobs, mut sprays) = (0, 0, 0, 0);
        let leaf = prims.iter().filter(|p| matches!(p.shape, Shape::Leaf { .. })).take(150);
        let limb = prims.iter().filter(|p| matches!(p.shape, Shape::Limb { .. })).take(150);
        let blob = prims.iter().filter(|p| matches!(p.shape, Shape::Blob { .. })).step_by(97).take(150);
        let spray = prims.iter().filter(|p| matches!(p.shape, Shape::Spray { .. })).step_by(23).take(150);
        for pr in leaf.chain(limb).chain(blob).chain(spray) {
            match pr.shape {
                Shape::Leaf { .. } => leaves += 1,
                Shape::Blob { .. } => blobs += 1,
                Shape::Spray { .. } => sprays += 1,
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
            assert!(got == want, "{pr:?}");
        }
        assert!(leaves.min(limbs).min(blobs).min(sprays) > 100, "{leaves} leaves, {limbs} limbs, {blobs} blobs, {sprays} sprays");
    }

    /// The seed fixes the layout, and every kind of tree grows.
    #[test]
    fn layout_is_fixed() {
        let p = GenParams::default();
        let (a, b) = (build(&p, None), build(&p, None));
        assert_eq!((a.len(), a.trees), (b.len(), b.trees));
        assert!(a.trees.iter().all(|&n| n > 0), "every kind of tree: {:?}", a.trees);
    }

    /// Every growth form of maple grows in the landscape, and a tree's shapes
    /// depend on its own seed only: made alone, a tree comes out as it is
    /// in the row after all the others.
    #[test]
    fn maples_by_form_and_trees_on_their_own_seeds() {
        let p = GenParams::default();
        let f = build(&p, None);
        assert!(f.maple_forms.iter().all(|&n| n > 0), "every maple form: {:?} (upright, forked, one-sided)", f.maple_forms);
        let sp = GenParams::specimens(false);
        let (row, _) = specimens(&sp, false);
        let key = |pr: &Prim| (pr.seed, pr.lo, pr.hi, pr.mat);
        let all: Vec<_> = row.prims.iter().map(key).collect();
        for i in [5, 13] {
            let mut b = Builder { prims: vec![], m: (10 * RES) as f32, seed: 0, bare: false };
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
        let p = GenParams::specimens(false);
        let world = generate_world(&p);
        let dm = RES as f32;
        let (f, bases) = specimens(&p, false);
        let base = f.hollows[0].0;
        assert_eq!(base, bases[16]);
        let walk = |crouch: bool| {
            let mut pl = Player::new(base - Vec3::Z * 25.0 * dm);
            let none = |_: Vec3, _: Vec3| false;
            pl.crouch(&world, &none, crouch);
            for _ in 0..240 {
                pl.step(&world, Vec3::Z * 12.0 * dm, false, 1.0 / 60.0);
            }
            pl
        };
        let mut pl = walk(true);
        assert!((pl.pos.z - base.z).abs() < 4.0 * dm && (pl.pos.y - base.y).abs() < 1.0, "inside the hollow: {} (base {base})", pl.pos);
        pl.crouch(&world, &|_, _| false, false);
        assert!(!pl.crouching, "room to stand up inside");
        let pl = walk(false);
        assert!(base.z - pl.pos.z > 5.0 * dm, "standing it stops at the doorway: {}", pl.pos);
    }

    /// Plants come in one piece: every leaf, flower and reed joins (through
    /// foliage) something that carries, and every piece of wood joins
    /// something else that carries through wood. Nothing is left floating
    /// when a tree is cut.
    #[test]
    fn plants_hang_together() {
        use crate::material::{blocks_ray, is_foliage};
        const CELLS: usize = (CHUNK * CHUNK * CHUNK) as usize;
        let dims = IVec3::new(40, 80, 80);
        let world = crate::gen::test_world(&GenParams { chunks: dims, ..Default::default() });
        let wood = |m: MaterialId| matches!(m, LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE);
        let flat = |c: IVec3, n: IVec3| (c * IVec3::new(1, n.x, n.x * n.y)).element_sum() as usize;
        // every cell of the box is asked for several times: by index
        let place = |c: IVec3| {
            let at = c.div_euclid(IVec3::splat(CHUNK));
            (at.cmpge(IVec3::ZERO).all() && at.cmplt(dims).all()).then(|| flat(at, dims))
        };
        let mut chunks = vec![None; dims.element_product() as usize];
        for at in world.chunk_coords() {
            chunks[flat(at, dims)] = world.chunk(at);
        }
        let get = |c: IVec3| place(c).and_then(|k| chunks[k]).map(|ch| ch.get(c.rem_euclid(IVec3::splat(CHUNK))));
        let mut seen: Vec<Vec<u64>> = vec![vec![]; chunks.len()];
        let mut mark = |c: IVec3| {
            let words = &mut seen[place(c).unwrap()];
            words.resize(CELLS / 64, 0);
            let i = flat(c.rem_euclid(IVec3::splat(CHUNK)), IVec3::splat(CHUNK));
            let new = words[i / 64] & (1 << (i % 64)) == 0;
            words[i / 64] |= 1 << (i % 64);
            new
        };
        let (mut loose, mut floating, mut pieces) = (vec![], vec![], 0);
        for at in world.chunk_coords() {
            let chunk = world.chunk(at).unwrap();
            if chunk.is_collapsed() {
                continue;
            }
            for i in 0..CHUNK * CHUNK * CHUNK {
                let l = IVec3::new(i % CHUNK, i / CHUNK % CHUNK, i / (CHUNK * CHUNK));
                let (m, c) = (chunk.get(l), at * CHUNK + l);
                let leafy = is_foliage(m);
                if !(leafy || wood(m)) || !mark(c) {
                    continue;
                }
                pieces += 1;
                let (mut stack, mut held) = (vec![c], false);
                while let Some(q) = stack.pop() {
                    for d in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                        let r = q + d;
                        match get(r) {
                            Some(n) if if leafy { is_foliage(n) } else { wood(n) } => {
                                if mark(r) {
                                    stack.push(r);
                                }
                            }
                            Some(n) => held |= blocks_ray(n) && !is_foliage(n),
                            None => held = true, // the edge of the world holds, as in the game
                        }
                    }
                }
                if !held {
                    if leafy { &mut loose } else { &mut floating }.push(c);
                }
            }
        }
        assert!(pieces > 100, "{pieces} plants and parts of plants");
        assert!(loose.is_empty(), "foliage hanging on nothing: {} pieces, first at {:?}", loose.len(), loose.first());
        assert!(floating.is_empty(), "wood held by nothing: {} pieces, first at {:?}", floating.len(), floating.first());
    }
}
