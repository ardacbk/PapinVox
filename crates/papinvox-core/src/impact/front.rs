//! Work can travel through solid faces. A second object across a gap
//! needs another contact, even if it lies inside the first blow's radius.
//! Find what is joined to where the blow lands before cutting cells from it.
//! That is done by the brick: a hard blow reaches millions of cells.
use super::*;
use crate::bits::{and, any, block, less, or, Bits, ALL, NONE};
use crate::support::{flood, spill, WAYS};
use crate::world::{BRICK, CELLS_PER_BRICK};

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
    let r = crate::RES;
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

/// The cells of the brick at `b` (bricks) whose middles are at most the root
/// of `r2` from `centre`.
pub(super) fn ball(b: IVec3, centre: Vec3, r2: f32) -> Bits {
    let lo = (b * BRICK).as_vec3() + 0.5 - centre;
    let hi = lo + (BRICK - 1) as f32;
    if lo.max(-hi).max(Vec3::ZERO).length_squared() > r2 * 1.001 {
        return NONE;
    }
    if lo.abs().max(hi.abs()).length_squared() < r2 * 0.999 {
        return ALL;
    }
    let inside = |i: usize, z: usize| {
        let c = b * BRICK + IVec3::new(i as i32 & 7, i as i32 >> 3, z as i32);
        (c.as_vec3() + Vec3::splat(0.5) - centre).length_squared() <= r2
    };
    std::array::from_fn(|z| (0..64).fold(0, |all, i| all | u64::from(inside(i, z)) << i))
}

/// A brick that the blow reaches.
pub(super) struct Held {
    /// Which it is (bricks).
    pub at: IVec3,
    /// What the blow can go through there, and what of that is joined to
    /// where it lands.
    open: Bits,
    pub joined: Bits,
    pub cells: Box<[MaterialId; CELLS_PER_BRICK]>,
}

/// What a blow can go through.
pub(super) struct Region {
    /// The first brick of the box round it, and how many there are each way.
    first: IVec3,
    dims: IVec3,
    /// For each of them 0, or one more than its place in `bricks`.
    slots: Vec<u32>,
    pub bricks: Vec<Held>,
    pub grain: Option<usize>,
}

impl Region {
    fn slot(&self, b: IVec3) -> Option<usize> {
        let p = b - self.first;
        let inside = p.cmpge(IVec3::ZERO).all() && p.cmplt(self.dims).all();
        inside.then(|| (p.x + self.dims.x * (p.y + self.dims.y * p.z)) as usize)
    }

    /// Where in `bricks` the one at `b` is, if the blow reaches it.
    pub fn place(&self, b: IVec3) -> Option<usize> {
        (self.slots[self.slot(b)?] as usize).checked_sub(1)
    }

    pub fn at(matter: &impl Matter, centre: Vec3, d: &Damage, lo: IVec3, hi: IVec3) -> Option<Self> {
        let fibres = d.style == Fracture::Splinter;
        let radius = d.crack.max(d.crush * if fibres { 1.5 } else { 1. });
        let mut a = (centre - radius).floor().as_ivec3().max(lo);
        let mut b = (centre + radius).ceil().as_ivec3().min(hi);
        if a.cmpgt(b).any() {
            return None;
        }
        // The centre lies *inside* the target. For a thin board that
        // can be behind it. Start from the actual face the tool reached.
        let entry = centre - d.axis * (0.4 * d.crush);
        let gives = |m: MaterialId| blocks_ray(m) && toughness(m).is_finite() && fracture(m) == d.style;
        let anchor = self::entry(entry, d, a, b, |c| gives(matter.cell(c)))?;
        // A long split travels down a bundle of fibres. Restrict storage
        // to that bundle, even if its length exceeds a hundred cells.
        let grain = if fibres {
            let axis = grain(&|c| matter.cell(c), anchor.as_vec3() + 0.5, a, b);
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
        let side = IVec3::splat(BRICK);
        let first = a.div_euclid(side);
        let dims = b.div_euclid(side) - first + 1;
        let mut region = Self { first, dims, slots: vec![0; dims.element_product() as usize], bricks: vec![], grain };
        // What it can go through in each of them, on all threads: a hard blow
        // reaches thousands. Only which of that is joined goes from one to
        // the next.
        let span = (radius + 1.5).powi(2);
        let read = matter.bricks();
        let held = |&at: &IVec3| {
            let o = at * BRICK;
            let mut open = block((a - o).max(IVec3::ZERO), (b + 1 - o).min(side));
            if !fibres {
                open = and(&open, &ball(at, centre, span));
            }
            let mut cells = Box::new([AIR; CELLS_PER_BRICK]);
            if !any(&open) || !read(at, &mut cells) {
                return None;
            }
            open = and(&open, &crate::bits::of(&cells, &gives));
            any(&open).then_some(Held { at, open, joined: NONE, cells })
        };
        let all: Vec<IVec3> = (0..region.slots.len() as i32).map(|i| first + IVec3::new(i % dims.x, i / dims.x % dims.y, i / (dims.x * dims.y))).collect();
        region.bricks = crate::crew::each(&all, held).into_iter().flatten().collect();
        region.number();
        let l = anchor.rem_euclid(side);
        let mut found = vec![(anchor.div_euclid(side), block(l, l + 1))];
        while let Some((at, from)) = found.pop() {
            let Some(place) = region.place(at) else { continue };
            let held = &mut region.bricks[place];
            let new = less(&and(&from, &held.open), &held.joined);
            if !any(&new) {
                continue;
            }
            let new = flood(&new, &held.open);
            held.joined = or(&held.joined, &new);
            let over = WAYS.iter().enumerate().map(|(way, d)| (at + d, spill(&new, way)));
            found.extend(over.filter(|(_, over)| any(over)));
        }
        region.bricks.retain(|held| any(&held.joined));
        region.number();
        Some(region)
    }

    /// Note where each of `bricks` is.
    fn number(&mut self) {
        self.slots.fill(0);
        for i in 0..self.bricks.len() {
            let slot = self.slot(self.bricks[i].at).expect("it is in the box");
            self.slots[slot] = i as u32 + 1;
        }
    }

    /// The cells `gone` of each of its bricks, in (z, y, x) order.
    pub fn cells(&self, gone: &[Bits]) -> Vec<(IVec3, MaterialId)> {
        let mut out = Vec::with_capacity(gone.iter().map(crate::bits::count).sum());
        let mut row: Vec<usize> = vec![];
        for bz in 0..self.dims.z {
            for z in 0..BRICK {
                for by in 0..self.dims.y {
                    let from = self.dims.x * (by + self.dims.y * bz);
                    let slots = &self.slots[from as usize..(from + self.dims.x) as usize];
                    row.clear();
                    row.extend(slots.iter().filter_map(|&s| (s as usize).checked_sub(1)).filter(|&i| gone[i][z as usize] != 0));
                    if row.is_empty() {
                        continue;
                    }
                    for y in 0..BRICK {
                        for &i in &row {
                            let held = &self.bricks[i];
                            let mut some = gone[i][z as usize] >> (8 * y) & 0xFF;
                            while some != 0 {
                                let x = some.trailing_zeros() as i32;
                                some &= some - 1;
                                out.push((held.at * BRICK + IVec3::new(x, y, z), held.cells[(x + BRICK * (y + BRICK * z)) as usize]));
                            }
                        }
                    }
                }
            }
        }
        out
    }
}
