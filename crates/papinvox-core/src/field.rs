//! Bounded, deterministic terrain and timber operations. A single stroke
//! becomes a single multi-material change set for undo and support.
use crate::fasthash::{FastMap, FastSet};
use crate::material::ids::*;
use crate::water::{wcell, Water};
use crate::world::{brick_slot, split_cell, Brick, Chunk, MaterialId, World};
use glam::IVec3;

pub(crate) mod hew;
mod sweep;

const FACES: [IVec3; 6] = [IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z];
const GROW: [&str; 6] = ["grow+x", "grow+y", "grow+z", "grow-x", "grow-y", "grow-z"];
const CUT: [&str; 6] = ["cut+x", "cut+y", "cut+z", "cut-x", "cut-y", "cut-z"];

/// Work performed at an aimed cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stroke {
    /// Move the centre of a patch to a bank around its edge.
    Hollow,
    /// Pull material from a surrounding ring into the centre.
    Raise,
    /// Redistribute high spots into low ones.
    Level,
    /// Cut only connected wood, starting on the selected face.
    Chop,
    /// Compress the exposed ground into a trail.
    Trail,
    /// Cover exposed terrain with turf.
    Turf,
    /// Dig a round scoop of loose soil (earth, sand, gravel, snow), not
    /// rock: a shovel's bite, taken away.
    Scoop,
    /// Heap earth into a low round mound: a shovelful put down.
    Heap,
    /// Offset the connected surface along a signed unit grid axis.
    Sculpt { normal: IVec3, cut: bool },
    /// One axe blow along `dir`, as deep as the radius at most. The piece
    /// breaks once too little of its section is left. The cut runs across
    /// the grain of the wood that is hit.
    Hew { dir: IVec3 },
    /// Draw the brush from the aimed cell to `to` (relative to it), adding
    /// ground or boring through it.
    Sweep { to: IVec3, cut: bool },
}

impl Stroke {
    pub(crate) fn name(self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::Hew { dir } => return format!("hew:{}:{}:{}", dir.x, dir.y, dir.z).into(),
            Self::Sweep { to, cut } => return format!("{}:{}:{}:{}", if cut { "bore" } else { "draw" }, to.x, to.y, to.z).into(),
            Self::Hollow => "hollow",
            Self::Raise => "raise",
            Self::Level => "level",
            Self::Chop => "chop",
            Self::Trail => "trail",
            Self::Turf => "turf",
            Self::Scoop => "scoop",
            Self::Heap => "heap",
            Self::Sculpt { normal, cut } => FACES.iter().position(|&v| v == normal).map_or("invalid", |i| if cut { CUT[i] } else { GROW[i] }),
        }
        .into()
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        if let Some((verb, v)) = s.split_once(':') {
            let mut n = v.split(':').map(|n| n.parse().ok());
            let v = IVec3::new(n.next()??, n.next()??, n.next()??);
            if verb == "hew" {
                let rest: Vec<Option<i32>> = n.collect();
                return match rest[..] {
                    // a blade line written by older versions is read and
                    // dropped: every blow cuts across the grain
                    [] | [Some(_), Some(_), Some(_)] => Some(Self::Hew { dir: v }),
                    _ => None,
                };
            }
            return match verb {
                _ if n.next().is_some() => None,
                "draw" | "bore" => Some(Self::Sweep { to: v, cut: verb == "bore" }),
                _ => None,
            };
        }
        for (cut, names) in [(false, GROW), (true, CUT)] {
            if let Some(i) = names.iter().position(|&n| n == s) {
                return Some(Self::Sculpt { normal: FACES[i], cut });
            }
        }
        [Self::Hollow, Self::Raise, Self::Level, Self::Chop, Self::Trail, Self::Turf, Self::Scoop, Self::Heap].into_iter().find(|v| v.name() == s)
    }

    /// Whether a stroke transfers existing material between columns.
    pub fn moves_soil(self) -> bool {
        matches!(self, Self::Hollow | Self::Raise | Self::Level | Self::Scoop | Self::Heap)
    }
}

/// Ground a shovel goes into: soil and what lies loose on it, not rock.
pub fn loose(m: MaterialId) -> bool {
    matches!(m, DIRT | GRASS | SAND | GRAVEL | MOSS | PATH | SNOW)
}

/// Soil, natural outcrops and their cover. Timber and masonry stay put.
pub fn terrain(m: MaterialId) -> bool {
    matches!(m, DIRT | GRASS | SAND | STONE | GRAVEL | MOSS | PATH | SANDSTONE | SNOW)
}

/// Cells a placed block may take over: open air and water (the water is
/// displaced) and small soft plants (flowers, reeds, cattails, berries).
/// Ground, rock, wood, leaves and built work are never overwritten.
pub fn open_for_building(m: MaterialId) -> bool {
    !crate::material::blocks_ray(m) || wildflower(m) || matches!(m, REED | CATTAIL | BERRY)
}

/// Longest sweep of the round brush in one stroke, in radii.
pub const MAX_SWEEP: i32 = 4;

/// Maximum reach from the near face to the far side of a flared trunk.
pub const FELL_DM: i32 = 22;

/// Materials the axe can cut, including the different forest barks.
pub fn timber(m: MaterialId) -> bool {
    matches!(m, LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE | HEARTWOOD | PLANKS | CHAR | POST | BEAM_X | BEAM_Z)
}

type Writes = Vec<(IVec3, MaterialId)>;
type StrokeRuns = Vec<(IVec3, u32, MaterialId)>;

// A brush visits the same few chunks many thousands of times. Keep
// pointers for just this stroke. The rare petal outside the rectangle
// still goes through the normal world and water lookups.
struct Patch<'a> {
    world: &'a World,
    water: &'a Water,
    first: IVec3,
    dims: IVec3,
    chunks: Vec<Option<&'a Chunk>>,
    wet_start: IVec3,
    wet_size: IVec3,
    wet: Vec<bool>,
}

impl<'a> Patch<'a> {
    fn new(world: &'a World, water: &'a Water, at: IVec3, r: i32) -> Self {
        let reach = IVec3::splat(r * 2 + 1);
        let (lo, hi) = (at - reach, at + reach);
        let first = split_cell(lo).0;
        let dims = split_cell(hi).0 - first + IVec3::ONE;
        let mut chunks = Vec::with_capacity(dims.element_product() as usize);
        for z in 0..dims.z {
            for y in 0..dims.y {
                for x in 0..dims.x {
                    chunks.push(world.chunk(first + IVec3::new(x, y, z)));
                }
            }
        }
        let wet_start = wcell(lo);
        let last = wcell(hi);
        let wet_size = last - wet_start + IVec3::ONE;
        let mut wet = Vec::new();
        if water.near_water(wet_start, last) {
            wet.reserve(wet_size.element_product() as usize);
            for z in 0..wet_size.z {
                for y in 0..wet_size.y {
                    for x in 0..wet_size.x {
                        wet.push(water.vol(wet_start + IVec3::new(x, y, z)) != 0);
                    }
                }
            }
        }
        Self { world, water, first, dims, chunks, wet_start, wet_size, wet }
    }

    #[inline]
    fn index(d: IVec3, dims: IVec3) -> Option<usize> {
        if (d.x as u32) < dims.x as u32 && (d.y as u32) < dims.y as u32 && (d.z as u32) < dims.z as u32 {
            Some((d.x + dims.x * (d.y + d.z * dims.y)) as usize)
        } else {
            None
        }
    }

    #[inline]
    fn get(&self, p: IVec3) -> Option<MaterialId> {
        let (c, l) = split_cell(p);
        let ch = if let Some(i) = Self::index(c - self.first, self.dims) { self.chunks[i]? } else { self.world.chunk(c)? };
        Some(ch.get(l))
    }

    fn brick(&self, p: IVec3) -> Option<&Brick> {
        let (c, l) = split_cell(p);
        let ch = if let Some(i) = Self::index(c - self.first, self.dims) { self.chunks[i]? } else { self.world.chunk(c)? };
        Some(ch.brick(brick_slot(l)))
    }

    #[inline]
    fn material(&self, p: IVec3) -> MaterialId {
        self.get(p).unwrap_or(AIR)
    }

    #[inline]
    fn vacant(&self, p: IVec3) -> bool {
        if self.get(p) != Some(AIR) {
            return false;
        }
        self.dry(p)
    }

    #[inline]
    fn dry(&self, p: IVec3) -> bool {
        let w = wcell(p);
        if let Some(i) = Self::index(w - self.wet_start, self.wet_size) {
            self.wet.is_empty() || !self.wet[i]
        } else {
            self.water.vol(w) == 0
        }
    }
}

/// A disk through a trunk. Reach is measured from the notch, not the
/// centre of the tree. A gap between trunks stops the cut.
fn notch(world: &World, at: IVec3, radius: i32) -> Writes {
    let start = world.material(at);
    if !timber(start) {
        return vec![];
    }
    let thickness = crate::res();
    let width = 2 * radius + 1;
    let mut seen = vec![false; (width * width * thickness) as usize];
    let mut open = vec![at];
    let mut writes = Vec::new();
    while let Some(p) = open.pop() {
        let d = p - at;
        let y = d.y + thickness / 2;
        if !(0..thickness).contains(&y) || d.x * d.x + d.z * d.z > radius * radius {
            continue;
        }
        let index = ((y * width + d.z + radius) * width + d.x + radius) as usize;
        if std::mem::replace(&mut seen[index], true) {
            continue;
        }
        let m = world.material(p);
        // A plank floor abutting a trunk is not part of its cross section.
        if !timber(m) || (m == PLANKS) != (start == PLANKS) {
            continue;
        }
        writes.push((p, AIR));
        for a in [IVec3::X, IVec3::Y, IVec3::Z] {
            open.extend([p - a, p + a]);
        }
    }
    writes
}

#[derive(Clone, Copy)]
struct Column {
    top: IVec3,
    distance2: i32,
}

/// Find the nearest exposed ground surface, without tunnelling through
/// a roof or lifting the foundations of a tree.
fn surface(world: &Patch<'_>, mut p: IVec3, reach: i32, plants: bool) -> Option<IVec3> {
    let y = p.y;
    let soft = |m| m == AIR || plants && wildflower(m);
    if soft(world.material(p)) {
        while p.y > y - reach && soft(world.material(p)) {
            p.y -= 1;
        }
    } else {
        while p.y < y + reach && terrain(world.material(p + IVec3::Y)) {
            p.y += 1;
        }
    }
    (terrain(world.material(p)) && soft(world.material(p + IVec3::Y))).then_some(p)
}

#[derive(Default)]
struct Side {
    columns: Vec<(IVec3, i32)>,
    total: i32,
}

impl Side {
    fn push(&mut self, top: IVec3, count: i32) {
        if count > 0 {
            self.columns.push((top, count));
            self.total += count;
        }
    }

    // Integer error diffusion: even a blocked side of the ring cannot
    // cause the other side to duplicate a cell or lose a thin layer.
    fn take(&self, quantity: i32, dir: IVec3) -> Vec<IVec3> {
        let mut cells = Vec::with_capacity(quantity as usize);
        let mut carry = i64::from(self.total / 2);
        for &(start, n) in &self.columns {
            carry += i64::from(n) * i64::from(quantity);
            let count = (carry / i64::from(self.total)) as i32;
            carry %= i64::from(self.total);
            for i in 0..count {
                cells.push(start + dir * i);
            }
        }
        cells
    }
}

/// Small plants that can travel intact with a piece of turf. A reed,
/// a bush or a leaf from a much larger tree is not an independent flower.
pub fn wildflower(m: MaterialId) -> bool {
    matches!(m,FLOWER_YELLOW..=FLOWER_CENTRE | STEM..=FLOWER_BLUE | FLOWER_DARK | FLOWER_ORANGE | MUSHROOM_CAP | MUSHROOM_STEM)
}

fn transplant(world: &Patch<'_>, roots: &[IVec3], to: &[IVec3], writes: &mut Writes) -> FastSet<IVec3> {
    let mut blocked = FastSet::default();
    let rooted: FastSet<_> = roots.iter().copied().collect();
    let mut seen = FastSet::default();
    let mut taken = FastSet::default();
    let mut surfaces = FastMap::default();
    let mut beds = vec![];
    for stack in to.chunk_by(|p, q| p.x == q.x && p.z == q.z) {
        let top = *stack.last().unwrap();
        surfaces.insert((top.x, top.z), top.y);
        beds.push(top + IVec3::Y);
    }
    let r = crate::res();
    for &root in roots {
        if seen.contains(&root) {
            continue;
        }
        let mut plant = vec![];
        let mut open = vec![root];
        let mut movable = true;
        while let Some(p) = open.pop() {
            if seen.contains(&p) {
                continue;
            }
            let mat = world.material(p);
            if !wildflower(mat) && mat != LEAVES_LIME {
                continue;
            }
            let d = (p - root).abs();
            // Never peel a leaf mass off a touching canopy, move a
            // different rooted cluster, or bury a low petal.
            if plant.len() >= (48 * r * r) as usize || d.max_element() > 8 * r {
                // The unexplored part may touch another root. Never cut a
                // cluster at the search boundary to move only half of it.
                return rooted;
            }
            if p.y < root.y || (p != root && terrain(world.material(p - IVec3::Y)) && !rooted.contains(&p)) {
                movable = false;
            }
            seen.insert(p);
            plant.push((p - root, mat));
            for axis in [IVec3::X, IVec3::Y, IVec3::Z] {
                open.extend([p + axis, p - axis]);
            }
        }
        // Choose the nearest new patch of soil with room above every
        // prospective petal. A fixed tie-break keeps replays identical.
        let fits = |&bed: &IVec3| {
            plant.iter().all(|&(offset, _)| {
                let p = bed + offset;
                world.vacant(p) && !taken.contains(&p) && surfaces.get(&(p.x, p.z)).is_none_or(|&y| p.y > y)
            })
        };
        let score = |&bed: &IVec3| ((bed - root).length_squared(), bed.z, bed.x);
        let dest = if movable {
            // Only test the best candidate against the entire shape.
            // Order the rest by distance only if that one was obstructed.
            beds.iter().copied().min_by_key(score).filter(fits).or_else(|| {
                beds.sort_unstable_by_key(score);
                beds.iter().copied().find(fits)
            })
        } else {
            None
        };
        let Some(dest) = dest else {
            for &(offset, _) in &plant {
                if rooted.contains(&(root + offset)) {
                    blocked.insert(root + offset);
                }
            }
            continue;
        };
        for (offset, m) in plant {
            writes.push((root + offset, AIR));
            writes.push((dest + offset, m));
            taken.insert(dest + offset);
        }
    }
    blocked
}

fn earth(world: &Patch<'_>, at: IVec3, r: i32, mode: Stroke, plants: bool) -> Writes {
    if !terrain(world.material(at)) {
        return vec![];
    }
    let rim = if matches!(mode, Stroke::Hollow | Stroke::Raise) { r + (r * 2 / 3).max(1) } else { r };
    let mut columns = Vec::new();
    let mut offset = 0;
    let mut writes = Vec::new();
    for z in -rim..=rim {
        for x in -rim..=rim {
            let distance2 = x * x + z * z;
            if distance2 > rim * rim {
                continue;
            }
            let Some(top) = surface(world, at + IVec3::new(x, 0, z), r, plants) else { continue };
            if matches!(mode, Stroke::Trail | Stroke::Turf) {
                let cover = if mode == Stroke::Trail { PATH } else { GRASS };
                if world.material(top) != cover {
                    writes.push((top, cover));
                }
            } else {
                offset += top.y - at.y;
                columns.push(Column { top, distance2 });
            }
        }
    }
    if columns.is_empty() {
        return writes;
    }
    let len = columns.len() as i32;
    let floor = at.y + offset.div_euclid(len);
    // The mean can be fractional. Give the leftover layer to the highest
    // columns first, avoiding churn when the entire surface is already flat
    // to within a cell. This also levels a lone bump on a broad plain.
    let extra = offset.rem_euclid(len) as usize;
    if mode == Stroke::Level && extra > 0 {
        columns.sort_by_key(|c| std::cmp::Reverse(c.top.y));
    }
    let mut candidates = vec![];
    let mut source = Side::default();
    let mut target = Side::default();
    for (i, Column { top, distance2: d }) in columns.into_iter().enumerate() {
        let delta = if mode == Stroke::Level {
            let level = floor + i32::from(i < extra);
            (level - top.y).clamp(-r, r)
        } else {
            // Round bowl and a broad raised lip. Use squared distance so
            // identical hits across chunk boundaries have identical profiles.
            // Both sides taper to zero at the seam. The ridge crests
            // between the inner and outer circles, without a vertical lip.
            let profile = if d <= r * r {
                let a = r * r - d;
                -((2 * a * a + 3 * r * r * r / 2) / (3 * r * r * r))
            } else {
                let w = i64::from(rim * rim - r * r);
                let t = i64::from(d - r * r);
                ((4 * i64::from(r) * t * (w - t) + w * w / 2) / (w * w)) as i32
            };
            if matches!(mode, Stroke::Hollow | Stroke::Scoop) {
                profile
            } else {
                -profile
            }
        };
        if delta < 0 {
            let mut n = 0;
            let takes = |m| if mode == Stroke::Scoop { loose(m) } else { terrain(m) };
            while n < -delta && takes(world.material(top - IVec3::Y * n)) {
                n += 1;
            }
            if plants && wildflower(world.material(top + IVec3::Y)) {
                candidates.push(top + IVec3::Y);
            }
            source.push(top, n);
        } else if delta > 0 {
            let mut n = 0;
            for y in 1..=delta {
                let q = top + IVec3::Y * y;
                if !world.vacant(q) {
                    break;
                }
                n += 1;
            }
            target.push(top + IVec3::Y, n);
        }
    }
    // A scoop is taken away and a heap brought: nothing to balance. The
    // flowers on a scoop go with it.
    if mode == Stroke::Scoop {
        for &(top, n) in &source.columns {
            writes.extend((0..n).map(|i| (top - IVec3::Y * i, AIR)));
            if wildflower(world.material(top + IVec3::Y)) {
                writes.push((top + IVec3::Y, AIR));
            }
        }
        return writes;
    }
    if mode == Stroke::Heap {
        for &(foot, n) in &target.columns {
            writes.extend((0..n).map(|i| (foot + IVec3::Y * i, DIRT)));
        }
        return writes;
    }
    // An obstructed flower at the very edge must not leave spires under
    // every other flower in the bowl. Exclude just its roots and balance
    // both sides again. Bound re-planning even in a wall of tangled plants.
    let mut attempts = 0;
    let (from, to) = loop {
        let count = source.total.min(target.total);
        if count == 0 {
            return writes;
        }
        let from = source.take(count, IVec3::NEG_Y);
        let to = target.take(count, IVec3::Y);
        debug_assert_eq!(from.len(), to.len());
        if candidates.is_empty() {
            break (from, to);
        }
        let mut moved = FastSet::default();
        for stack in from.chunk_by(|a, b| a.x == b.x && a.z == b.z) {
            moved.insert(stack[0] + IVec3::Y);
        }
        let roots: Vec<_> = candidates.iter().copied().filter(|p| moved.contains(p)).collect();
        if roots.is_empty() {
            break (from, to);
        }
        let mut blocked = transplant(world, &roots, &to, &mut writes);
        if blocked.is_empty() {
            break (from, to);
        }
        writes.clear();
        attempts += 1;
        if attempts >= 3 {
            blocked.extend(candidates.iter().copied());
        }
        candidates.retain(|p| !blocked.contains(p));
        source.columns.retain(|&(p, _)| !blocked.contains(&(p + IVec3::Y)));
        source.total = source.columns.iter().map(|c| c.1).sum();
    };
    writes.reserve(2 * from.len());
    for (p, q) in from.into_iter().zip(to) {
        writes.push((q, world.material(p)));
        writes.push((p, AIR));
    }
    writes
}

/// Maximum advance of the brush centre per stroke, in cells.
pub fn sculpt_depth(r: i32) -> i32 {
    (r * 3 / 8).max(1)
}

// Integer lattice noise. Euclidean division keeps the field continuous
// across the world origin.
fn grain(x: i32, y: i32, span: i32) -> i32 {
    let (a, b) = (x.div_euclid(span), y.div_euclid(span));
    let (s, t) = (x.rem_euclid(span), y.rem_euclid(span));
    let sample = |i: i32, j: i32| {
        let h = (i as u32).wrapping_mul(0x9e3779b9) ^ (j as u32).wrapping_mul(0x85ebca6b);
        (((h ^ (h >> 16)).wrapping_mul(0x7feb352d) >> 24) as i32) - 128
    };
    let row = |j| sample(a, j) * (span - s) + sample(a + 1, j) * s;
    (row(b) * (span - t) + row(b + 1) * t) / (span * span)
}

// Sample two oblique cuts through the earth as the stroke advances.
// Changing depth moves the shoulders independently, so a held brush
// cannot extrude a fixed stamp. Keep the strongest point under the ray.
fn stroke_profile(p: IVec3, x: i32, y: i32, r: i32) -> i32 {
    let IVec3 { x: a, y: b, z: c } = p;
    let (a, b, c) = (a as i64, b as i64, c as i64);
    let coarse = grain((6 * a + 3 * b) as i32, (6 * c - 4 * b) as i32, (3 * r).max(12));
    let fine = grain((6 * b - 3 * c) as i32, (6 * a + 6 * c - 2 * b) as i32, (6 * r / 5).max(12));
    let edge = x.abs().max(y.abs());
    let bevel = x.abs().min(y.abs());
    let reach = (edge * 100 + bevel * 38) * (256 + coarse / 2 + fine / 3) / 256;
    let shoulder = (edge * 4).min(r);
    // The two scales pull in opposite directions so small lips survive
    // where the broad shoulder recedes.
    // A tilted, slowly varying layer persists across strokes. Without
    // this term the finer variations average back to a cone as it grows.
    let layer = grain((8 * a + 3 * c + b) as i32, (8 * c - 3 * a - b) as i32, (4 * r).max(16));
    let lobe = (layer * (r - 6).clamp(0, 18) / 36).clamp(-32, 34);
    let push = shoulder * (13 + fine / 6 - coarse / 13 + lobe);
    let ceiling = 100 * r - edge * (26 - lobe / 4);
    let pressure = (100 * r - reach + push).clamp(0, ceiling).min((r - edge) * 156);
    (sculpt_depth(r) * pressure + 50 * r) / (100 * r)
}

// Close short gaps below the advancing lip. Only extend into dry space
// with a natural floor. Never backfill a tunnel or span a deep drop.
fn settle_lip(patch: &Patch<'_>, writes: &mut Writes, at: IVec3, r: i32) {
    let mut feet = FastMap::default();
    for &(p, m) in writes.iter() {
        let foot = feet.entry((p.x, p.z)).or_insert((p, m));
        if p.y < foot.0.y {
            *foot = (p, m);
        }
    }
    for &(p, m) in feet.values() {
        let mut q = p - IVec3::Y;
        let limit = (p.y - r).max(at.y - 2 * r);
        while q.y >= limit && patch.vacant(q) {
            q.y -= 1;
        }
        if q.y < limit || !terrain(patch.material(q)) {
            continue;
        }
        let soil = match m {
            GRASS | PATH | MOSS | SNOW => DIRT,
            _ => m,
        };
        for y in q.y + 1..p.y {
            writes.push((p.with_y(y), soil));
        }
    }
}

// Project onto the hit face. Trace the connected skin outwards from
// the cursor, following steps in the existing surface. A second pass
// spreads pressure over that skin. No column starts in empty space.
fn sculpt(patch: &Patch<'_>, at: IVec3, r: i32, normal: IVec3, cut: bool) -> Writes {
    let Some(k) = FACES.iter().position(|&d| d == normal) else { return vec![] };
    let u = IVec3::AXES[(k % 3 + 1) % 3];
    let v = IVec3::AXES[(k % 3 + 2) % 3];
    let supports = |m| terrain(m) || cut && crate::material::blocks_ray(m) && !wildflower(m);
    if !supports(patch.material(at)) {
        return vec![];
    }
    let empty = |q| patch.vacant(q) || wildflower(patch.material(q));
    let side = 2 * r + 3;
    let origin = side * (r + 1) + r + 1;
    let mut height = vec![i32::MIN; (side * side) as usize];
    let mut queue = Vec::with_capacity(height.len());
    height[origin as usize] = 0;
    queue.push((0_i32, 0_i32, origin));
    let mut read = 0;
    let climb = (r / 3).max(2);
    while read < queue.len() {
        let (x, y, i) = queue[read];
        read += 1;
        let h = height[i as usize];
        for (a, b, j) in [(x + 1, y, i + 1), (x - 1, y, i - 1), (x, y + 1, i + side), (x, y - 1, i - side)] {
            if a.abs().max(b.abs()) > r || height[j as usize] != i32::MIN {
                continue;
            }
            let column = at + u * a + v * b;
            let mut z = h;
            let p = column + normal * z;
            if supports(patch.material(p)) {
                while z < h + climb && supports(patch.material(column + normal * (z + 1))) {
                    z += 1;
                }
            } else {
                while z > h - climb && empty(column + normal * z) {
                    z -= 1;
                }
            }
            if z.abs() > r * 2 || !supports(patch.material(column + normal * z)) || !empty(column + normal * (z + 1)) {
                continue;
            }
            height[j as usize] = z;
            queue.push((a, b, j));
        }
    }
    let mut writes = Vec::new();
    let peak = sculpt_depth(r);
    let mut turf = Vec::new();
    let mut raised = height.clone();
    for (x, y, i) in queue {
        let h = height[i as usize];
        let p = at + u * x + v * y + normal * h;
        let m = patch.material(p);
        let depth = stroke_profile(p, x, y, r);
        if depth == 0 {
            continue;
        }
        let mut lap = 0;
        for j in [i - side, i + side, i - 1, i + 1] {
            let q = height[j as usize];
            if q != i32::MIN {
                lap += q - h;
            }
        }
        let n = (depth + if cut { -lap / 6 } else { lap / 6 }).clamp(0, peak);
        if cut {
            for t in 0..n {
                let q = p - normal * t;
                if !supports(patch.material(q)) {
                    break;
                }
                writes.push((q, AIR));
            }
        } else {
            let mut count = 0;
            while count < n && empty(p + normal * (count + 1)) {
                count += 1;
            }
            if count == 0 {
                continue;
            }
            let inner = match m {
                GRASS | PATH | MOSS | SNOW => DIRT,
                _ => m,
            };
            if inner != m {
                writes.push((p, inner));
            }
            raised[i as usize] += count;
            if m == GRASS {
                turf.push((i, writes.len() + count as usize - 1));
            }
            for t in 1..=count {
                writes.push((p + normal * t, if t == count { m } else { inner }));
            }
        }
    }
    // Keep turf only on walkable shoulders. A single green cell on
    // each tall column otherwise draws a contour line at every step.
    for (i, index) in turf {
        let h = raised[i as usize];
        let steep = [i - 1, i + 1, i - side, i + side].into_iter().any(|j| {
            let z = raised[j as usize];
            z != i32::MIN && (h - z).abs() > 1
        });
        if normal != IVec3::Y || steep {
            writes[index].1 = DIRT;
        }
    }
    if !cut && normal.y == 0 {
        settle_lip(patch, &mut writes, at, r);
    }
    writes
}

#[cfg(test)]
pub(crate) fn plan(world: &World, water: &Water, at: IVec3, radius: i32, mode: Stroke) -> Writes {
    plan_stroke(world, water, at, radius, mode).0.into_iter().flat_map(|(p, n, m)| (0..n).map(move |i| (p + IVec3::X * i as i32, m))).collect()
}

/// The ordered x runs a stroke changes, and the axis of a standing trunk it broke.
pub(crate) fn plan_stroke(world: &World, water: &Water, at: IVec3, radius: i32, mode: Stroke) -> (StrokeRuns, Option<usize>) {
    let mut broke = None;
    let mut writes = match mode {
        Stroke::Sweep { to, cut } if to.clamp(IVec3::splat(-MAX_SWEEP * radius), IVec3::splat(MAX_SWEEP * radius)) == to => {
            let reach = radius + to.abs().max_element() / 2 + 1;
            return (sweep::sweep(&Patch::new(world, water, at, reach), at, radius, to, cut), None);
        }
        Stroke::Sweep { .. } => vec![],
        Stroke::Chop => notch(world, at, radius),
        Stroke::Hew { dir } => {
            let (writes, through) = hew::standing(world, at, dir, radius);
            broke = through;
            writes
        }
        Stroke::Sculpt { normal, cut } => sculpt(&Patch::new(world, water, at, radius), at, radius, normal, cut),
        _ => earth(&Patch::new(world, water, at, radius), at, radius, mode, mode.moves_soil()),
    };
    // Dense strokes spend most of their time sorting individual cells.
    // Three stable counting passes produce the same x runs in z,y,x order.
    if writes.len() >= 8192 && matches!(mode, Stroke::Sculpt { .. } | Stroke::Hew { .. }) && radius <= 80 && crate::res() <= 8 {
        let mut scratch = vec![(IVec3::ZERO, AIR); writes.len()];
        for axis in 0..3 {
            // A sculpt column reaches 2r plus its depth. A wedge spans
            // at most FELL_DM * res + 4 * radius plus its exposed skin.
            let bin = |p: IVec3| (p[axis] - at[axis] + 512) as usize;
            let mut start = [0_usize; 1024];
            for &(p, _) in &writes {
                start[bin(p)] += 1;
            }
            let mut sum = 0;
            for count in &mut start {
                let n = *count;
                *count = sum;
                sum += n;
            }
            for &cell in &writes {
                let i = &mut start[bin(cell.0)];
                scratch[*i] = cell;
                *i += 1;
            }
            std::mem::swap(&mut writes, &mut scratch);
        }
    } else {
        writes.sort_unstable_by_key(|(p, _)| (p.z, p.y, p.x));
    }
    (World::cell_runs(&writes), broke)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{parse_replay, write_replay, Command, Sim};
    use crate::world::CHUNK;
    use glam::Vec3;

    fn flat() -> World {
        let mut w = World::with_chunks(IVec3::new(2, 1, 2));
        w.fill_box(IVec3::ZERO, IVec3::new(64, 10, 64), STONE);
        w.fill_box(IVec3::new(0, 10, 0), IVec3::new(64, 17, 64), DIRT);
        w.fill_box(IVec3::new(0, 17, 0), IVec3::new(64, 18, 64), GRASS);
        w
    }

    fn top(w: &World, x: i32, z: i32) -> i32 {
        (0..CHUNK).rev().find(|&y| w.material(IVec3::new(x, y, z)) != AIR).unwrap()
    }

    #[test]
    fn rooted_blossoms_ride_the_cut_to_a_bank_and_return_on_undo() {
        let mut w = flat();
        let p = IVec3::new(32, 17, 32);
        let plant = [(p + IVec3::Y, STEM), (p + 2 * IVec3::Y, STEM), (p + 3 * IVec3::Y, FLOWER_RED), (p + 3 * IVec3::Y + IVec3::Z, FLOWER_CENTRE)];
        w.write_cells(&plant);
        let before = w.material_counts();
        let mut sim = Sim::new(w);
        sim.submit(Command::Stroke { op_id: 1, at: p, radius: 8, mode: Stroke::Hollow });
        let changes = sim.step();
        let dest = changes[0].cells().find(|&(_, _, m)| m == FLOWER_RED).expect("transplanted flower").0;
        assert!((dest - p).with_y(0).length_squared() > 64);
        assert!(terrain(sim.world.material(dest - 3 * IVec3::Y)));
        assert_eq!(sim.world.material(dest + IVec3::Z), FLOWER_CENTRE);
        assert_eq!(sim.world.material(p + IVec3::Y), AIR);
        assert_eq!(sim.world.material_counts(), before);
        sim.submit(Command::Undo { op_id: 2, target: 1 });
        sim.step();
        for (cell, mat) in plant {
            assert_eq!(sim.world.material(cell), mat);
        }
        assert_eq!(sim.world.material_counts(), before);
        assert!(sim.bodies.is_empty());
    }

    #[test]
    fn a_tangled_flower_on_the_edge_does_not_stop_the_centre_from_moving() {
        let mut w = flat();
        let p = IVec3::new(32, 17, 32);
        let lip = p + IVec3::X * 6;
        w.write_cells(&[(p + IVec3::Y, STEM), (p + 2 * IVec3::Y, FLOWER_BLUE), (lip + IVec3::Y, STEM)]);
        // The cluster is also rooted on the far side of the cut.
        let far = lip + 3 * IVec3::X;
        w.write_cells(&[(far + IVec3::Y, STEM)]);
        w.fill_box(lip + 2 * IVec3::Y, far + 3 * IVec3::Y + IVec3::X + IVec3::Z, LEAVES_LIME);
        let before = w.material_counts();
        let mut sim = Sim::new(w);
        sim.submit(Command::Stroke { op_id: 1, at: p, radius: 8, mode: Stroke::Hollow });
        sim.step();
        assert_eq!(sim.world.material(p), AIR);
        assert_eq!(sim.world.material(p + 2 * IVec3::Y), AIR);
        assert_eq!(sim.world.material(lip), GRASS);
        assert_eq!(sim.world.material(lip + IVec3::Y), STEM);
        assert_eq!(sim.world.material_counts(), before);
    }

    #[test]
    fn levels_a_lone_bump_without_erasing_the_fractional_layer() {
        let mut world = flat();
        world.fill_box(IVec3::new(32, 18, 32), IVec3::new(33, 23, 33), DIRT);
        let before = world.material_counts();
        let mut sim = Sim::new(world);
        sim.submit(Command::Stroke { op_id: 1, at: IVec3::new(32, 22, 32), radius: 8, mode: Stroke::Level });
        sim.step();
        assert_eq!(sim.world.material_counts(), before);
        assert_eq!(top(&sim.world, 32, 32), 18);
        assert!(plan(&sim.world, &sim.water, IVec3::new(32, 18, 32), 8, Stroke::Level).is_empty());
    }

    #[test]
    fn banks_conserve_every_material_across_chunks_and_undo() {
        let mut world = flat();
        world.fill_box(IVec3::new(31, 18, 39), IVec3::new(35, 24, 42), BRICK);
        let before = world.material_counts();
        let mut sim = Sim::new(world);
        let cmd = Command::Stroke { op_id: 7, at: IVec3::new(32, 17, 32), radius: 7, mode: Stroke::Hollow };
        sim.submit(cmd.clone());
        sim.submit(cmd);
        sim.step();
        assert_eq!(sim.strokes.len(), 1);
        assert_eq!(sim.counters.commands_duplicate, 1);
        assert_eq!(sim.world.material_counts(), before);
        assert!(top(&sim.world, 32, 32) <= 14);
        assert!((39..=43).any(|x| top(&sim.world, x, 32) > 17));
        assert!((21..=25).any(|x| top(&sim.world, x, 32) > 17));
        assert_eq!(sim.world.material(IVec3::new(32, 18, 40)), BRICK);
        sim.submit(Command::Undo { op_id: 8, target: 7 });
        sim.step();
        for z in 20..44 {
            for x in 20..44 {
                assert_eq!(sim.world.material(IVec3::new(x, 17, z)), GRASS);
                assert_eq!(sim.world.material(IVec3::new(x, 16, z)), DIRT);
            }
        }
        assert_eq!(sim.world.material_counts(), before);
        assert!(sim.bodies.is_empty());
    }

    /// A scoop takes loose soil away and stops at rock; a heap puts earth
    /// down in a mound. Neither moves anything elsewhere, and both undo.
    #[test]
    fn a_scoop_takes_soil_but_not_rock_and_a_heap_puts_it_back() {
        let mut world = flat();
        world.fill_box(IVec3::new(0, 0, 0), IVec3::new(64, 15, 64), STONE);
        let before = world.material_counts();
        let mut sim = Sim::new(world);
        let at = IVec3::new(32, 17, 32);
        sim.submit(Command::Stroke { op_id: 1, at, radius: 8, mode: Stroke::Scoop });
        sim.step();
        assert_eq!(top(&sim.world, 32, 32), 14, "down to the rock and no further");
        assert_eq!(top(&sim.world, 44, 32), 17, "nothing past the scoop");
        let after = sim.world.material_counts();
        assert_eq!(after[&STONE], before[&STONE], "no rock taken");
        let dug = before[&DIRT] - after[&DIRT];
        assert!(dug > 20, "{dug} cells of earth dug");
        sim.submit(Command::Undo { op_id: 2, target: 1 });
        sim.step();
        assert_eq!(sim.world.material_counts(), before);
        sim.submit(Command::Stroke { op_id: 3, at, radius: 8, mode: Stroke::Heap });
        sim.step();
        assert!(top(&sim.world, 32, 32) >= 20, "a mound: {}", top(&sim.world, 32, 32));
        assert_eq!(top(&sim.world, 44, 32), 17);
        assert_eq!(sim.world.material(IVec3::new(32, 18, 32)), DIRT);
        assert_eq!(Stroke::parse("scoop"), Some(Stroke::Scoop));
        assert_eq!(Stroke::parse(&Stroke::Heap.name()), Some(Stroke::Heap));
    }

    #[test]
    fn raise_and_level_are_balanced_and_cannot_erase_a_pond() {
        let mut world = flat();
        world.fill_box(IVec3::new(23, 14, 16), IVec3::new(32, 18, 32), WATER);
        let mut sim = Sim::new(world);
        let volume = sim.water.total;
        let at = IVec3::new(18, 17, 20);
        let initial = sim.world.material_counts();
        sim.submit(Command::Stroke { op_id: 1, at, radius: 6, mode: Stroke::Raise });
        sim.step();
        let peak = top(&sim.world, 18, 20);
        assert!(peak > 17);
        sim.submit(Command::Stroke { op_id: 2, at: at.with_y(peak), radius: 10, mode: Stroke::Level });
        sim.step();
        assert!(top(&sim.world, 18, 20) < peak);
        assert_eq!(sim.water.total, volume);
        assert!(sim.water.balanced());
        for m in [STONE, GRASS, DIRT] {
            assert_eq!(sim.world.material_counts().get(&m), initial.get(&m));
        }
    }

    #[test]
    fn a_notch_stops_at_the_first_gap_and_spares_other_materials() {
        let mut world = flat();
        world.fill_box(IVec3::new(20, 18, 20), IVec3::new(23, 30, 23), BARK_PINE);
        world.fill_box(IVec3::new(24, 18, 20), IVec3::new(26, 30, 23), LOG);
        let mut sim = Sim::new(world);
        sim.submit(Command::Stroke { op_id: 1, at: IVec3::new(20, 21, 21), radius: 8, mode: Stroke::Chop });
        for _ in 0..50 {
            sim.step();
        }
        assert_eq!(sim.world.material(IVec3::new(21, 21, 21)), AIR);
        assert_eq!(sim.world.material(IVec3::new(24, 21, 21)), LOG);
        assert_eq!(sim.world.material(IVec3::new(20, 17, 21)), GRASS);
        assert!(sim.bodies.iter().any(|b| b.solid == 8 * 9));
    }

    #[test]
    fn full_cut_reaches_the_far_face_of_a_plane_and_stops_at_a_walkway() {
        let mut w = flat();
        w.fill_box(IVec3::new(20, 18, 20), IVec3::new(35, 26, 34), BARK_PLANE);
        w.fill_box(IVec3::new(35, 20, 20), IVec3::new(40, 21, 34), PLANKS);
        let writes = notch(&w, IVec3::new(27, 20, 20), FELL_DM);
        assert_eq!(writes.len(), 15 * 14);
        assert!(writes.iter().all(|&(p, _)| w.material(p) == BARK_PLANE));
    }

    #[test]
    fn dense_stroke_keeps_the_same_run_order() {
        let w = flat();
        let water = Water::new();
        let p = IVec3::new(31, 17, 31);
        let r = 31;
        let mut expected = sculpt(&Patch::new(&w, &water, p, r), p, r, IVec3::Y, false);
        assert!(expected.len() >= 8192);
        expected.sort_unstable_by_key(|(q, _)| (q.z, q.y, q.x));
        assert_eq!(plan(&w, &water, p, r, Stroke::Sculpt { normal: IVec3::Y, cut: false }), expected);
    }

    #[test]
    fn a_new_lip_joins_dry_ground_but_leaves_a_deep_drop_open() {
        for y in [23, 30] {
            let mut w = flat();
            w.fill_box(IVec3::new(8, y, 20), IVec3::new(20, y + 1, 31), DIRT);
            let p = IVec3::new(19, y, 25);
            let writes = plan(&w, &Water::new(), p, 8, Stroke::Sculpt { normal: IVec3::X, cut: false });
            assert!(writes.contains(&(p + IVec3::X, DIRT)));
            for level in 18..y {
                assert_eq!(writes.contains(&((p + IVec3::X).with_y(level), DIRT)), y == 23);
            }
            assert!(writes.windows(2).all(|v| v[0].0 != v[1].0));
        }
    }

    #[test]
    fn exposed_grass_steps_turn_to_soil_on_steep_cuts() {
        let mut w = flat();
        w.fill_box(IVec3::new(20, 17, 10), IVec3::new(32, 20, 42), DIRT);
        w.fill_box(IVec3::new(20, 20, 10), IVec3::new(32, 21, 42), GRASS);
        let p = IVec3::new(31, 20, 25);
        let writes = plan(&w, &Water::new(), p, 12, Stroke::Sculpt { normal: IVec3::Y, cut: false });
        assert!(writes.contains(&(p + IVec3::Y * sculpt_depth(12), DIRT)));
        assert!(writes.iter().any(|(q, m)| q.x < 30 && *m == GRASS));
    }

    #[test]
    fn a_held_brush_changes_profile_as_it_crosses_layers() {
        let r = 56;
        for n in IVec3::AXES {
            let u = if n.x == 0 { IVec3::X } else { IVec3::Z };
            let profile = |layer| (-r..=r).map(|x| stroke_profile(n * layer + u * x, x, 0, r)).collect::<Vec<_>>();
            let a = profile(90);
            let b = profile(90 + sculpt_depth(r));
            assert!(a.iter().zip(&b).filter(|(x, y)| x != y).count() > r as usize / 2);
            assert!(a.iter().filter(|&&v| v == sculpt_depth(r)).count() < r as usize / 3);
        }
    }

    #[test]
    fn both_sculpt_directions_have_a_strong_centre_and_asymmetric_shoulders() {
        let w = flat();
        let p = IVec3::new(28, 17, 31);
        for cut in [true, false] {
            let writes = plan(&w, &Water::new(), p, 16, Stroke::Sculpt { normal: IVec3::Y, cut });
            let depth = |x| writes.iter().filter(|(q, _)| q.x == p.x + x && q.z == p.z && (cut || q.y > p.y)).count();
            assert_eq!(depth(0), 6);
            assert!((1..16).any(|i| depth(i) != depth(-i)));
        }
    }

    #[test]
    fn a_cliff_follows_its_steps_and_preserves_a_neighbouring_wall() {
        let mut w = flat();
        w.fill_box(IVec3::new(8, 18, 6), IVec3::new(20, 32, 50), STONE);
        w.fill_box(IVec3::new(20, 18, 27), IVec3::new(22, 32, 50), SANDSTONE);
        w.fill_box(IVec3::new(20, 23, 20), IVec3::new(25, 26, 23), BRICK);
        let mut sim = Sim::new(w);
        let p = IVec3::new(19, 24, 25);
        for (i, h) in [0, 3, 6].into_iter().enumerate() {
            sim.submit(Command::Stroke { op_id: 1 + i as u64, at: p + IVec3::X * h, radius: 8, mode: Stroke::Sculpt { normal: IVec3::X, cut: false } });
            sim.step();
        }
        for x in 20..=25 {
            assert_eq!(sim.world.material(IVec3::new(x, 24, 25)), STONE);
        }
        assert_eq!(sim.world.material(IVec3::new(23, 24, 27)), SANDSTONE);
        assert_eq!(sim.world.material(IVec3::new(22, 24, 21)), BRICK);
        // The stronger shoulder reaches the upper step but stops at the rim.
        assert_eq!(sim.world.material(IVec3::new(20, 30, 25)), STONE);
        assert_eq!(sim.world.material(IVec3::new(20, 32, 25)), AIR);
        assert_eq!(sim.world.material(IVec3::new(25, 24, 33)), AIR);
    }

    #[test]
    fn field_commands_replay_and_leave_builds_intact() {
        let mut sim = Sim::new(flat());
        for (i, mode) in [
            Stroke::Hollow,
            Stroke::Raise,
            Stroke::Level,
            Stroke::Chop,
            Stroke::Trail,
            Stroke::Turf,
            Stroke::Scoop,
            Stroke::Heap,
            Stroke::Sculpt { normal: IVec3::Y, cut: false },
            Stroke::Sculpt { normal: IVec3::NEG_Z, cut: true },
            Stroke::Hew { dir: IVec3::new(40, -50, -3) },
        ]
        .into_iter()
        .enumerate()
        {
            sim.submit(Command::Stroke { op_id: i as u64 + 1, at: IVec3::new(25, 17, 22), radius: 5, mode });
            sim.step();
        }
        sim.submit(Command::Tow { body: 1, hand: Vec3::new(2.5, 6.0, -2.0), length_m: 3.5 });
        sim.submit(Command::Row { body: 2, throttle: -30, turn: 100, brake: true });
        sim.step();
        let parsed = parse_replay(&write_replay(&sim.log)).unwrap();
        assert_eq!(sim.log, parsed);
        let mut replay = Sim::new(flat());
        for c in parsed {
            replay.submit_timed(c);
        }
        for _ in 0..sim.tick {
            replay.step();
        }
        assert_eq!(sim.digest(), replay.digest());
        assert!(parse_replay("1 2 stroke 3 4 5 6 7 fake").is_err());
        assert!(parse_replay("1 2 tow 5 NaN 0 0 3").is_err());
    }
}
