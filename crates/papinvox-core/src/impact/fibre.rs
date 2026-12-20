//! Longitudinal splitting and cross-grain rupture. Each split follows
//! a slightly different fibre through the whole thickness of the board.
//! The two ends run out independently. Only the compressed core and a
//! single layer of voxels along the split faces turn into chips.
use super::*;

struct Split {
    start: f32,
    drift: f32,
    bend: f32,
    depth: f32,
    reach: f32,
}

impl Split {
    fn at(&self, t: f32) -> f32 {
        self.start + self.drift * t + self.bend * t * (1. - t)
    }

    fn half_depth(&self, t: f32) -> f32 {
        self.depth * (1. - 0.86 * t * t)
    }
    fn runs(&self, along: f32, across: f32, depth: f32) -> bool {
        let t = along / self.reach;
        if t > 1.0 || depth.abs() > self.half_depth(t) {
            return false;
        }
        let offset = across - self.at(t);
        (-0.5..0.5).contains(&offset)
    }
}

/// A bundle between neighbouring splits bends under a transverse load.
/// At its root the bending moment can tear it across the grain. Only
/// fibres common to both split faces can detach. A thick beam keeps a
/// ligament behind the split and end grain has no such bending load.
struct Tear {
    end: f32,
    rake: f32,
    slope: f32,
    lower: f32,
    upper: f32,
    half_depth: f32,
}

impl Tear {
    fn cuts(&self, along: f32, across: f32, depth: f32) -> bool {
        if across < self.lower || across > self.upper || depth.abs() > self.half_depth {
            return false;
        }
        let tip = self.end + self.rake * (across - 0.5 * (self.lower + self.upper)) + self.slope * depth;
        (-0.5..0.5).contains(&(along - tip))
    }
}

/// The first bundle that ruptures unloads the others on this side.
/// Work out the largest bending moment per unit width.
fn tear(cuts: &[Split], radius: f32, transverse: f32, seed: u32) -> Option<Tear> {
    let mut best = None;
    let mut peak = 0.;
    for (i, pair) in cuts.windows(2).enumerate() {
        let (a, b) = (&pair[0], &pair[1]);
        let arm = a.reach.min(b.reach);
        let mid = 0.5 * (a.start + b.start);
        let load = transverse * (1. - (mid / radius).powi(2)).max(0.);
        if arm * load < 2.5 * radius {
            continue;
        }
        let noise = |k| unit(hash3(seed, IVec3::new(i as i32, k, 4)));
        let end = arm * (0.62 + 0.15 * noise(0));
        let (ta, tb) = (end / a.reach, end / b.reach);
        let (lower, upper) = (a.at(ta), b.at(tb));
        // Adjacent cut faces must leave a bundle of intact fibres.
        if upper - lower <= 1. {
            continue;
        }
        let moment = arm * load / (upper - lower);
        if moment <= peak {
            continue;
        }
        peak = moment;
        best = Some(Tear {
            end,
            rake: noise(1) - 0.5,
            slope: noise(2) - 0.5,
            lower: lower - 0.5,
            upper: upper + 0.5,
            half_depth: a.half_depth(ta).min(b.half_depth(tb)),
        });
    }
    best
}
fn paths(d: &Damage, seed: u32) -> Vec<Split> {
    if d.crack <= d.crush {
        return vec![];
    }
    let r = d.crush;
    let count = (2. * r / d.spacing as f32).ceil().clamp(3., 6.) as i32;
    (0..count)
        .map(|i| {
            let noise = |k| unit(hash3(seed, IVec3::new(i, k, 3)));
            let s = (2. * (i as f32 + 0.23 + 0.54 * noise(0)) / count as f32) - 1.;
            let length = if i == count / 2 { 0.88 + 0.1 * noise(1) } else { 0.49 + 0.48 * noise(1) };
            Split {
                start: s * r,
                drift: s * (0.16 + 0.39 * noise(2)) * r,
                bend: (noise(3) - 0.5) * r,
                depth: r * (1.02 + 0.61 * noise(4)),
                reach: d.crack * length,
            }
        })
        .collect()
}

/// The outermost path is bounded by its start plus maximum drift and bow.
pub(super) fn bound(centre: Vec3, crush: f32, long: usize, a: &mut IVec3, b: &mut IVec3) {
    for axis in [(long + 1) % 3, (long + 2) % 3] {
        a[axis] = a[axis].max((centre[axis] - 1.8 * crush - 1.).floor() as i32);
        b[axis] = b[axis].min((centre[axis] + 1.8 * crush + 1.).ceil() as i32);
    }
}

pub(super) fn split(
    get: impl Fn(IVec3) -> MaterialId,
    centre: Vec3,
    d: &Damage,
    seed: u32,
    lo: IVec3,
    hi: IVec3,
    direction: Option<usize>,
) -> Vec<(IVec3, MaterialId)> {
    let reach = d.crack.max(d.crush * 1.5);
    let mut a = (centre - reach).floor().as_ivec3().max(lo);
    let mut b = (centre + reach).ceil().as_ivec3().min(hi);
    if a.cmpgt(b).any() {
        return vec![];
    }
    let long = direction.unwrap_or_else(|| grain(&get, centre, a, b));
    let (mut across, mut depth) = ((long + 1) % 3, (long + 2) % 3);
    if d.axis[across].abs() > d.axis[depth].abs() {
        std::mem::swap(&mut depth, &mut across);
    }
    bound(centre, d.crush, long, &mut a, &mut b);
    let seeds = [seed ^ 0xc052, seed ^ 0x19e2];
    let cuts = seeds.map(|s| paths(d, s));
    let transverse = if direction.is_some() { (1. - d.axis[long].powi(2)).max(0.).sqrt() } else { 0. };
    let tips = [0, 1].map(|i| tear(&cuts[i], d.crush, transverse, seeds[i]));
    let mut out = vec![];
    for z in a.z..=b.z {
        for y in a.y..=b.y {
            for x in a.x..=b.x {
                let c = IVec3::new(x, y, z);
                let off = c.as_vec3() + 0.5 - centre;
                let t = off[long].abs();
                let side = usize::from(off[long] > 0.);
                let (u, v) = (off[across], off[depth]);
                let cross2 = u * u + v * v;
                let candidate = cross2 <= d.crush * d.crush * 1.5625 && t <= d.crush * 2.;
                let split = cuts[side].iter().any(|p| p.runs(t, u, v)) || tips[side].as_ref().is_some_and(|p| p.cuts(t, u, v));
                if !candidate && !split {
                    continue;
                }
                let m = get(c);
                let g = toughness(m);
                if !g.is_finite() {
                    continue;
                }
                let r = d.crush * (d.toughness / g).cbrt().min(1.25);
                let gone = if fracture(m) == Fracture::Splinter {
                    // Fibre ends vary independently on the entry and exit
                    // sides. Longer fibres pull free at a different depth.
                    let h = hash3(seed, IVec3::new(c[across], c[depth], side as i32));
                    let stretch = 0.55 + 1.01 * unit(h);
                    split || cross2 + (t / stretch).powi(2) <= r * r
                } else {
                    off.length_squared() <= r * r
                };
                if gone {
                    out.push((c, m));
                }
            }
        }
    }
    out
}
