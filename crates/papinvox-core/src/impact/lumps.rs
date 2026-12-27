//! Stone comes apart into lumps: each cell goes with the nearest of some points
//! strewn through the rock, one in every block of [`Damage::spacing`] cells.
//! The cracks are where one lump meets the next.
use super::*;

/// The way the faces between lumps are looked for.
const AHEAD: [IVec3; 3] = [IVec3::X, IVec3::Y, IVec3::Z];

/// The lumps in a brick, for its joined cells near enough to the blow.
enum Of {
    /// None is near enough.
    None,
    /// They all go with this one.
    One(u32),
    /// The lump of each cell, 0 where none is.
    Many(Box<[u32; CELLS_PER_BRICK]>),
}

pub(super) struct Lumps {
    /// For each brick of the region, and which cells of it are near enough.
    of: Vec<(Of, Bits)>,
}

impl Lumps {
    pub fn new(region: &front::Region, centre: Vec3, d: &Damage, seed: u32) -> Self {
        let limit = (d.crack + 1.5) * (d.crack + 1.5);
        let of = |held: &front::Held| {
            let near = and(&held.joined, &front::ball(held.at, centre, limit));
            (if any(&near) { split(held.at, &near, d.spacing, seed) } else { Of::None }, near)
        };
        let of = crate::crew::batches(&region.bricks, |some| some.iter().map(of).collect::<Vec<_>>());
        Self { of: of.into_iter().flatten().collect() }
    }

    fn lump(&self, i: usize, l: IVec3) -> u32 {
        let at = (l.x + BRICK * (l.y + BRICK * l.z)) as usize;
        match &self.of[i] {
            (Of::Many(all), _) => all[at],
            (Of::One(k), near) if near[l.z as usize] >> (l.x + BRICK * l.y) & 1 != 0 => *k,
            _ => 0,
        }
    }

    /// The cells of brick `i` of the region with another lump next to them, on
    /// the side of greater x, y or z.
    pub fn faces(&self, region: &front::Region, i: usize) -> Bits {
        let next = AHEAD.map(|d| region.place(region.bricks[i].at + d));
        if let (Of::One(own), _) = &self.of[i] {
            let same = |j: &usize| match &self.of[*j].0 {
                Of::None => true,
                Of::One(k) => k == own,
                Of::Many(_) => false,
            };
            if next.iter().flatten().all(same) {
                return NONE;
            }
        }
        let mut out = NONE;
        for l in crate::bits::cells(self.of[i].1) {
            let own = self.lump(i, l);
            let other = |k: usize| {
                let q = l + AHEAD[k];
                if q[k] < BRICK {
                    self.lump(i, q)
                } else {
                    next[k].map_or(0, |j| self.lump(j, q - AHEAD[k] * BRICK))
                }
            };
            if (0..3).map(other).any(|o| o != 0 && o != own) {
                out[l.z as usize] |= 1 << (l.x + BRICK * l.y);
            }
        }
        out
    }
}

/// The lumps of the cells `near` in the brick at `b`.
fn split(b: IVec3, near: &Bits, s: i32, seed: u32) -> Of {
    let (lo, hi) = (b * BRICK, b * BRICK + BRICK - 1);
    let side = IVec3::splat(s);
    let (g0, g1) = (lo.div_euclid(side), hi.div_euclid(side));
    // the points that may be nearest to one of its cells: a cell looks no
    // further than the blocks next to its own
    let n = g1 - g0 + 3;
    let points: Vec<(IVec3, Vec3, f32, f32)> = (0..n.element_product())
        .map(|i| {
            let g = g0 - 1 + IVec3::new(i % n.x, i / n.x % n.y, i / (n.x * n.y));
            let h = hash3(seed, g);
            let at = (g.as_vec3() + Vec3::new(unit(h), unit(h.wrapping_mul(0x9E37_79B1)), unit(h.wrapping_mul(0x85EB_CA6B)))) * s as f32;
            let (a, b) = (lo.as_vec3() + 0.5 - at, hi.as_vec3() + 0.5 - at);
            let (least, most) = (a.max(-b).max(Vec3::ZERO), a.abs().max(b.abs()));
            (g, at, least.length_squared(), most.length_squared())
        })
        .collect();
    let seen_by_all = |g: IVec3| (g - g0).cmple(IVec3::ONE).all() && (g1 - g).cmple(IVec3::ONE).all();
    let bound = points.iter().filter(|p| seen_by_all(p.0)).map(|p| p.3).fold(f32::MAX, f32::min);
    let some: Vec<_> = points.into_iter().filter(|p| p.2 <= bound * 1.001).collect();
    let name = |g: IVec3| 1 + ((g.x & 0x3FF) | (g.y & 0x3FF) << 10 | (g.z & 0x3FF) << 20) as u32;
    if let [only] = &some[..] {
        return Of::One(name(only.0));
    }
    let mut out = Box::new([0; CELLS_PER_BRICK]);
    for l in crate::bits::cells(*near) {
        let c = lo + l;
        let (p, g) = (c.as_vec3() + Vec3::splat(0.5), c.div_euclid(side));
        let (mut best, mut least) = (0, f32::MAX);
        for (q, at, ..) in some.iter().filter(|q| (q.0 - g).abs().max_element() <= 1) {
            let dist = (*at - p).length_squared();
            if dist < least {
                (best, least) = (name(*q), dist);
            }
        }
        out[(l.x + BRICK * (l.y + BRICK * l.z)) as usize] = best;
    }
    Of::Many(out)
}
