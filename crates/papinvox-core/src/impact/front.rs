//! Work can travel through solid faces. A second object across a gap
//! needs another contact, even if it lies inside the first blow's radius.
//! Build a compact, connected material grid before cutting cells from it.
use super::*;
use crate::world::AIR;
use std::collections::VecDeque;

/// Seek the first solid cell along the blow. Rigid contacts can be
/// displaced by up to a physics cell from the visible surface.
pub(super) fn entry(at: Vec3, d: &Damage, a: IVec3, b: IVec3, solid: impl Fn(IVec3) -> bool) -> Option<IVec3> {
    let valid = |c: IVec3| c.cmpge(a).all() && c.cmple(b).all() && solid(c);
    for i in 0..=(d.crush * 0.8).ceil() as i32 + 1 {
        let cell = (at + d.axis * (i as f32 * 0.5)).floor().as_ivec3();
        if valid(cell) {
            return Some(cell);
        }
    }
    let r = crate::res();
    let p = at.floor().as_ivec3();
    let mut nearest = f32::INFINITY;
    let mut best = None;
    for z in -r..=r {
        for y in -r..=r {
            for x in -r..=r {
                let c = p + IVec3::new(x, y, z);
                let distance = (c.as_vec3() + 0.5 - at).length_squared();
                if distance < nearest && valid(c) {
                    nearest = distance;
                    best = Some(c);
                }
            }
        }
    }
    best
}

pub(super) struct Region {
    lo: IVec3,
    hi: IVec3,
    dims: IVec3,
    values: Vec<MaterialId>,
    pub grain: Option<usize>,
}

impl Region {
    fn index(&self, cell: IVec3) -> Option<usize> {
        if cell.cmplt(self.lo).any() || cell.cmpgt(self.hi).any() {
            return None;
        }
        let p = cell - self.lo;
        Some((p.x + self.dims.x * (p.y + self.dims.y * p.z)) as usize)
    }

    pub fn get(&self, cell: IVec3) -> MaterialId {
        self.index(cell).map_or(AIR, |i| self.values[i])
    }

    pub fn at(get: &impl Fn(IVec3) -> MaterialId, centre: Vec3, d: &Damage, lo: IVec3, hi: IVec3) -> Option<Self> {
        let fibres = d.style == Fracture::Splinter;
        // The coarse model can take out an entire 10 cm block, including
        // its far corner, when the block centre is in range.
        let pad = if d.fine { 0. } else { crate::res() as f32 * 3.0f32.sqrt() };
        let radius = d.crack.max(d.crush * if fibres { 1.5 } else { 1. }) + pad;
        let mut a = (centre - radius).floor().as_ivec3().max(lo);
        let mut b = (centre + radius).ceil().as_ivec3().min(hi);
        if a.cmpgt(b).any() {
            return None;
        }
        // The centre lies *inside* the target. For a thin board that
        // can be behind it. Start from the actual face the tool reached.
        let entry = if d.fine { centre - d.axis * (0.4 * d.crush) } else { centre };
        let material = |c| {
            let m = get(c);
            if blocks_ray(m) && toughness(m).is_finite() && (!d.fine || fracture(m) == d.style) {
                m
            } else {
                AIR
            }
        };
        let anchor = self::entry(entry, d, a, b, |c| material(c) != AIR)?;
        // A long split travels down a bundle of fibres. Restrict storage
        // to that bundle, even if its length exceeds a hundred cells.
        let grain = if fibres {
            let axis = grain(get, anchor.as_vec3() + 0.5, a, b);
            fibre::bound(centre, d.crush, axis, &mut a, &mut b);
            Some(axis)
        } else {
            None
        };
        // A rounded rigid contact may find material just outside the
        // narrower bundle. Check the clipped extents before allocating.
        if anchor.cmplt(a).any() || anchor.cmpgt(b).any() {
            return None;
        }
        let dims = b - a + IVec3::ONE;
        let mut region = Self { lo: a, hi: b, dims, values: vec![AIR; dims.element_product() as usize], grain };
        let mut seen = vec![false; region.values.len()];
        let start = region.index(anchor)?;
        seen[start] = true;
        let mut queue = VecDeque::from([(anchor, start)]);
        let span = (radius + 1.5).powi(2);
        while let Some((c, i)) = queue.pop_front() {
            if !fibres && (c.as_vec3() + 0.5 - centre).length_squared() > span {
                continue;
            }
            let m = material(c);
            if m == AIR {
                continue;
            }
            region.values[i] = m;
            for n in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                let q = c + n;
                if let Some(j) = region.index(q) {
                    if !std::mem::replace(&mut seen[j], true) {
                        queue.push_back((q, j));
                    }
                }
            }
        }
        Some(region)
    }
}
