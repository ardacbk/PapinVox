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
    fn runs(&self, along: f32, across: f32, depth: f32) -> bool {
        let t = along / self.reach;
        if t > 1.0 || depth.abs() > self.depth * (1. - 0.86 * t * t) {
            return false;
        }
        let centre = self.start + self.drift * t + self.bend * t * (1. - t);
        let offset = across - centre;
        (-0.5..0.5).contains(&offset)
    }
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

pub(super) fn split(get: impl Fn(IVec3) -> MaterialId, centre: Vec3, d: &Damage, seed: u32, lo: IVec3, hi: IVec3) -> Vec<(IVec3, MaterialId)> {
    let reach = d.crack.max(d.crush * 1.5);
    let mut a = (centre - reach).floor().as_ivec3().max(lo);
    let mut b = (centre + reach).ceil().as_ivec3().min(hi);
    if a.cmpgt(b).any() {
        return vec![];
    }
    let long = grain(&get, centre, a, b);
    let (mut across, mut depth) = ((long + 1) % 3, (long + 2) % 3);
    if d.axis[across].abs() > d.axis[depth].abs() {
        std::mem::swap(&mut depth, &mut across);
    }
    // The outermost path is bounded by its start plus the maximum
    // drift and bow. Walk only the slender prism touched by the blow.
    for axis in [across, depth] {
        a[axis] = a[axis].max((centre[axis] - 1.8 * d.crush - 1.).floor() as i32);
        b[axis] = b[axis].min((centre[axis] + 1.8 * d.crush + 1.).ceil() as i32);
    }
    let cuts = [paths(d, seed ^ 0xc052), paths(d, seed ^ 0x19e2)];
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
                let split = cuts[side].iter().any(|p| p.runs(t, u, v));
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
