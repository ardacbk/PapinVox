//! Light sources made of glowing cells. Every brick (8³ cells) that holds
//! cells of a material that gives off light ([`crate::material::Material::light`])
//! becomes one light: the centre and box of its glowing cells, their mean
//! radiance and how many there are. The renderer turns these into lights
//! with ray-traced shadows.
//!
//! The same scan finds the cells flames stand on
//! ([`crate::material::Material::flame`]), joined into whole flames by
//! [`join_flames`], and notes which bricks hold glass or something polished.

mod fuel;

use glam::{IVec3, Quat, Vec3};

use crate::material::{ids, Glow};
use crate::world::{cell_index_in_brick, Brick, MaterialId, BRICK, CELLS_PER_BRICK};

/// The glowing cells of one brick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrickLight {
    /// Centre of the glowing cells, in the cells of whatever holds the brick
    /// (world cells for the world, local cells for a body); the brick's own
    /// centre when nothing in it glows.
    pub centre: Vec3,
    /// Half the size of the box around them, cells.
    pub half: Vec3,
    /// Mean radiance of the glowing cells, linear RGB.
    pub radiance: Vec3,
    /// How many glowing cells (0: the brick only holds glass or the like).
    pub cells: u32,
    /// The box of the cells a flame stands on and its height in metres.
    pub wick: Option<Wick>,
    /// [`crate::material::Finish::GLASS`] and
    /// [`crate::material::Finish::POLISHED`] bits of what is in the brick.
    pub finish: u8,
}

/// Burning cells of one brick: their box (cells) and the flame's height (m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wick {
    pub lo: Vec3,
    pub hi: Vec3,
    pub height: f32,
}

impl BrickLight {
    /// Strength as a point light: radiance times the area the cells show
    /// from afar (cells², about a quarter of the surface of a lump of
    /// `cells` cells). The light a surface `d` cells away receives is
    /// `intensity / d²`.
    pub fn intensity(&self) -> Vec3 {
        lump(self.radiance, self.cells)
    }

    /// The flame on this brick's wick, moved by `shift` cells.
    pub fn flame(&self, shift: Vec3) -> Option<Flame> {
        let w = self.wick?;
        let (lo, hi) = (w.lo + shift, w.hi + shift);
        Some(Flame { lo, hi, height: w.height * (10 * crate::res()) as f32, radiance: self.radiance, cells: self.cells, beat: beat(lo) })
    }

    /// The flame on the wick of a body at `pos` turned by `rot`. It stands
    /// up whichever way the body lies.
    pub fn flame_on(&self, pos: Vec3, rot: Quat) -> Option<Flame> {
        let f = self.flame(Vec3::ZERO)?;
        let half = (f.hi - f.lo) * 0.5;
        let centre = pos + rot * ((f.lo + f.hi) * 0.5);
        let reach = (rot * Vec3::X).abs() * half.x + (rot * Vec3::Y).abs() * half.y + (rot * Vec3::Z).abs() * half.z;
        Some(Flame { lo: centre - reach, hi: centre + reach, ..f })
    }
}

/// A time offset of its own for what burns at `p`, 0..64 s.
fn beat(p: Vec3) -> f32 {
    let c = p.floor().as_ivec3();
    (crate::rng::hash2(c.x as u32, c.y, c.z) % 1024) as f32 / 16.0
}

fn lump(radiance: Vec3, cells: u32) -> Vec3 {
    radiance * (1.5 * (cells as f32).powf(2.0 / 3.0))
}

/// One whole flame: what it stands on and how tall it is, all in cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flame {
    /// Box of the burning cells.
    pub lo: Vec3,
    pub hi: Vec3,
    /// How far the flame rises over them.
    pub height: f32,
    /// Mean radiance and number of the glowing cells (see [`BrickLight`]).
    pub radiance: Vec3,
    pub cells: u32,
    /// Its own time offset, seconds, so that no two flames move alike. A
    /// wick that is carried keeps it.
    pub beat: f32,
}

/// Wicks join into one flame up to this wide, metres: a torch head across
/// four bricks is one flame, a burning house many.
const FLAME_SPAN_M: f32 = 0.8;

impl Flame {
    /// Strength as a point light (see [`BrickLight::intensity`]): the
    /// glowing wick's and that of the flame's own body.
    pub fn intensity(&self) -> Vec3 {
        let wide = (self.hi.x - self.lo.x).max(self.hi.z - self.lo.z);
        lump(self.radiance, self.cells) + self.radiance * (0.8 * (wide + 0.3 * self.height) * self.height)
    }

    /// The middle of the light it sheds: a little above the wick, so what
    /// holds the flame throws its shadow down.
    pub fn heart(&self) -> Vec3 {
        ((self.lo + self.hi) * 0.5).with_y(self.hi.y + 0.3 * self.height)
    }

    /// Radius of the light's lump, cells.
    pub fn radius(&self) -> f32 {
        ((self.hi.x - self.lo.x).max(self.hi.z - self.lo.z) * 0.5).max(0.2 * self.height)
    }

    fn touches(&self, o: &Flame, span: f32) -> bool {
        let (lo, hi) = (self.lo.min(o.lo), self.hi.max(o.hi));
        let gap = self.lo.max(o.lo) - self.hi.min(o.hi);
        gap.max_element() < 0.5 && (hi - lo).max_element() <= span
    }

    fn join(&mut self, o: &Flame) {
        let n = (self.cells + o.cells).max(1);
        self.radiance = (self.radiance * self.cells as f32 + o.radiance * o.cells as f32) / n as f32;
        self.cells += o.cells;
        self.lo = self.lo.min(o.lo);
        self.hi = self.hi.max(o.hi);
        self.height = self.height.max(o.height);
    }
}

/// Join the flames of neighbouring bricks that touch into whole ones. The
/// result does not depend on the order they come in.
pub fn join_flames(mut parts: Vec<Flame>) -> Vec<Flame> {
    if parts.len() < 2 {
        return parts;
    }
    let span = FLAME_SPAN_M * (10 * crate::res()) as f32;
    let key = |f: &Flame| (f.lo.y, f.lo.z, f.lo.x);
    parts.sort_by(|a, b| {
        let (a, b) = (key(a), key(b));
        a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2))
    });
    // Index each result by the centre of its first patch. That point
    // stays inside its growing bounds. Any valid union fits in a cube
    // of side `span`, so all possible anchors are in a small horizontal
    // neighbourhood. Sorting by the lower y face also lets us stop as
    // soon as even the tallest admissible union could not reach.
    let key = |v: Vec3| ((v.x / (2. * span)).floor() as i32, (v.z / (2. * span)).floor() as i32);
    let mut bins: crate::fasthash::FastMap<(i32, i32), Vec<usize>> = Default::default();
    let mut out: Vec<Flame> = vec![];
    for p in parts {
        let lower = key(p.hi - span);
        let upper = key(p.lo + span);
        let mut match_at = None;
        for z in lower.1..=upper.1 {
            for x in lower.0..=upper.0 {
                let Some(bucket) = bins.get(&(x, z)) else {
                    continue;
                };
                for &i in bucket.iter().rev() {
                    if match_at.is_some_and(|j| i <= j) || p.hi.y - out[i].lo.y > span {
                        break;
                    }
                    if out[i].touches(&p, span) {
                        match_at = Some(i);
                        break;
                    }
                }
            }
        }
        if let Some(i) = match_at {
            out[i].join(&p);
        } else {
            bins.entry(key((p.lo + p.hi) * 0.5)).or_default().push(out.len());
            out.push(p);
        }
    }
    out
}

/// The gas pass reads every solid fuel box. Ambience and sparks only
/// need the local sources which touch. Merge those once when the brick
/// changes instead of sorting every patch in the world on each refresh.
pub(crate) struct FuelParts {
    pub boxes: Box<[BrickLight]>,
    pub clusters: Box<[Flame]>,
}

impl FuelParts {
    pub fn new(boxes: Box<[BrickLight]>) -> Self {
        let mut clusters = Vec::<Flame>::new();
        for f in boxes.iter().filter_map(|l| l.flame(Vec3::ZERO)) {
            if let Some(other) = clusters.iter_mut().rev().find(|b| b.touches(&f, BRICK as f32)) {
                other.join(&f);
            } else {
                clusters.push(f);
            }
        }
        Self { boxes, clusters: clusters.into_boxed_slice() }
    }
}

fn gather_land(out: &mut Vec<Flame>, grid: &crate::raycast::GpuGrid, accept: impl Fn(IVec3) -> bool) {
    let shift = (grid.origin_brick * BRICK).as_vec3();
    for (&key, l) in &grid.lights {
        if l.wick.is_none() || !accept(key) {
            continue;
        }
        if let Some(parts) = grid.fuel_parts.get(&key) {
            for &f in &parts.clusters {
                let lo = f.lo + shift;
                out.push(Flame { lo, hi: f.hi + shift, beat: beat(lo), ..f });
            }
        } else {
            out.extend(l.flame(shift));
        }
    }
}

/// The whole flames of the land, in world cells: those of `grid`, and of
/// `near` (the land round the eye, where it goes past the grid).
pub fn land_flames(grid: &crate::raycast::GpuGrid, near: Option<&crate::raycast::GpuGrid>) -> Vec<Flame> {
    let origin = grid.origin_brick * BRICK;
    let mut parts = Vec::new();
    gather_land(&mut parts, grid, |_| true);
    if let Some(n) = near {
        let shift = n.origin_brick * BRICK;
        let outside = |b: IVec3| {
            let at = b * BRICK + shift - origin;
            at.cmplt(IVec3::ZERO).any() || at.cmpge(grid.dims * BRICK).any()
        };
        gather_land(&mut parts, n, outside);
    }
    join_flames(parts)
}

/// The aggregate stays available for clients that need one record per
/// brick. Only irregular burning bricks need additional source records.
pub(crate) struct Sources {
    pub light: BrickLight,
    pub parts: Option<Box<[BrickLight]>>,
}

struct Shine {
    lo: IVec3,
    hi: IVec3,
    sum: Vec3,
    radiance: Vec3,
    cells: u32,
}

impl Shine {
    fn new() -> Self {
        Self { lo: IVec3::MAX, hi: IVec3::MIN, sum: Vec3::ZERO, radiance: Vec3::ZERO, cells: 0 }
    }

    fn add(&mut self, c: IVec3, g: Glow) {
        if g.light == [0.; 3] {
            return;
        }
        self.lo = self.lo.min(c);
        self.hi = self.hi.max(c);
        self.sum += c.as_vec3() + Vec3::splat(0.5);
        self.radiance += Vec3::from(g.light);
        self.cells += 1;
    }

    fn light(self, corner: IVec3, wick: Option<Wick>, finish: u8) -> BrickLight {
        if self.cells == 0 {
            let half = Vec3::splat(BRICK as f32 * 0.5);
            return BrickLight { centre: corner.as_vec3() + half, half, radiance: Vec3::ZERO, cells: 0, wick, finish };
        }
        let n = self.cells as f32;
        BrickLight {
            centre: self.sum / n,
            half: (self.hi - self.lo + IVec3::ONE).as_vec3() * 0.5,
            radiance: self.radiance / n,
            cells: self.cells,
            wick,
            finish,
        }
    }
}

/// Scan once. Keep ordinary radiance separate from the burning fuel, so a
/// lamp beside a flame is neither fed to the gas nor made to flicker.
struct Acc<'a> {
    glows: &'a [Glow],
    corner: IVec3,
    all: Shine,
    steady: Shine,
    fuel: Vec<fuel::Fuel>,
    water: bool,
    finish: u8,
    last: (MaterialId, Option<usize>),
}

impl<'a> Acc<'a> {
    fn new(glows: &'a [Glow], corner: IVec3) -> Self {
        Self { glows, corner, all: Shine::new(), steady: Shine::new(), fuel: Vec::new(), water: false, finish: 0, last: (crate::world::AIR, None) }
    }

    #[inline]
    fn add(&mut self, p: IVec3, m: MaterialId) {
        if m == ids::WATER {
            self.water = true;
        }
        if m != self.last.0 {
            self.last = (m, self.glows.iter().position(|g| g.id == m));
        }
        let Some(g) = self.last.1.map(|i| self.glows[i]) else {
            return;
        };
        self.finish |= g.finish;
        self.all.add(self.corner + p, g);
        if g.flame > 0. {
            if let Some(f) = self.fuel.iter_mut().find(|f| f.glow.id == m) {
                f.add(p);
            } else {
                let mut f = fuel::Fuel::new(g);
                f.add(p);
                self.fuel.push(f);
            }
        } else {
            self.steady.add(self.corner + p, g);
        }
    }

    fn finish(mut self, cell: impl Fn(usize) -> MaterialId) -> Option<Sources> {
        let mut wick: Option<Wick> = None;
        let mut parts = Vec::new();
        for mut f in self.fuel {
            if self.water {
                let glow = f.glow;
                f.quench(&cell, |p| self.steady.add(self.corner + p, glow));
            }
            f.boxes(self.corner, |w, radiance| {
                let bounds = wick.get_or_insert(w);
                bounds.lo = bounds.lo.min(w.lo);
                bounds.hi = bounds.hi.max(w.hi);
                bounds.height = bounds.height.max(w.height);
                let size = w.hi - w.lo;
                let cells = if radiance == Vec3::ZERO { 0 } else { size.element_product() as u32 };
                parts.push(BrickLight { centre: (w.lo + w.hi) * 0.5, half: size * 0.5, radiance, cells, wick: Some(w), finish: self.finish });
            });
        }
        if self.all.cells == 0 && self.finish == 0 && wick.is_none() {
            return None;
        }
        let light = self.all.light(self.corner, wick, self.finish);
        if wick.is_some() && self.steady.cells > 0 {
            parts.push(self.steady.light(self.corner, None, self.finish));
        }
        let parts = (parts.len() > 1).then(|| parts.into_boxed_slice());
        Some(Sources { light, parts })
    }
}

/// The light of one world brick whose low corner is the cell `corner`, or
/// `None` if nothing in it glows, burns, or is glass or polished. `glows` is
/// [`crate::material::glows`].
pub fn brick_light(brick: &Brick, corner: IVec3, glows: &[Glow]) -> Option<BrickLight> {
    brick_sources(brick, corner, glows).map(|s| s.light)
}

pub(crate) fn brick_sources(brick: &Brick, corner: IVec3, glows: &[Glow]) -> Option<Sources> {
    if glows.is_empty() {
        return None;
    }
    match brick {
        Brick::Empty => None,
        Brick::Uniform(m) => {
            let g = glows.iter().find(|g| g.id == *m)?;
            let size = Vec3::splat(BRICK as f32);
            let lo = corner.as_vec3();
            let glowing = g.light != [0.0; 3];
            Some(Sources {
                light: BrickLight {
                    centre: lo + size * 0.5,
                    half: size * 0.5,
                    radiance: Vec3::from(g.light),
                    cells: if glowing { CELLS_PER_BRICK as u32 } else { 0 },
                    wick: (g.flame > 0.0).then(|| Wick { lo, hi: lo + size, height: g.flame }),
                    finish: g.finish,
                },
                parts: None,
            })
        }
        Brick::Packed(p) if !glows.iter().any(|g| p.may_contain(g.id)) => None,
        _ => {
            let mut acc = Acc::new(glows, corner);
            for z in 0..BRICK {
                for y in 0..BRICK {
                    for x in 0..BRICK {
                        let l = IVec3::new(x, y, z);
                        acc.add(l, brick.get(cell_index_in_brick(l)));
                    }
                }
            }
            acc.finish(|i| brick.get(i))
        }
    }
}

/// The light of one 8³ block of cells in brick order (x fastest, padded with
/// air), whose low corner is the cell `corner`: a body's cells, for one.
pub fn dense_brick_light(cells: &[MaterialId; CELLS_PER_BRICK], corner: IVec3, glows: &[Glow]) -> Option<BrickLight> {
    dense_sources(cells, corner, glows).map(|s| s.light)
}

pub(crate) fn dense_sources(cells: &[MaterialId; CELLS_PER_BRICK], corner: IVec3, glows: &[Glow]) -> Option<Sources> {
    let mut acc = Acc::new(glows, corner);
    for (i, &m) in cells.iter().enumerate() {
        if m != crate::world::AIR {
            let i = i as i32;
            acc.add(IVec3::new(i % BRICK, (i / BRICK) % BRICK, i / (BRICK * BRICK)), m);
        }
    }
    acc.finish(|i| cells[i])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::{glows, ids};

    #[test]
    fn glowing_cells_make_one_light_per_brick() {
        let e = glows();
        assert!(e.iter().any(|x| x.id == ids::GLOW));
        let mut b = Brick::Empty;
        assert_eq!(brick_light(&b, IVec3::ZERO, &e), None);
        b.set(cell_index_in_brick(IVec3::new(1, 2, 3)), ids::GLOW);
        b.set(cell_index_in_brick(IVec3::new(3, 2, 3)), ids::GLOW);
        b.set(cell_index_in_brick(IVec3::new(5, 5, 5)), ids::STONE);
        let l = brick_light(&b, IVec3::new(8, 0, 0), &e).unwrap();
        // the same cells as a body's dense block
        let mut d = [crate::world::AIR; CELLS_PER_BRICK];
        for (i, c) in d.iter_mut().enumerate() {
            *c = b.get(i);
        }
        assert_eq!(dense_brick_light(&d, IVec3::new(8, 0, 0), &e), Some(l));
        assert_eq!(l.cells, 2);
        assert_eq!(l.centre, Vec3::new(10.5, 2.5, 3.5));
        assert_eq!(l.half, Vec3::new(1.5, 0.5, 0.5));
        assert!(l.intensity().x > 0.0);
        // a packed brick without glow is skipped without a scan
        b.compact();
        assert!(brick_light(&b, IVec3::ZERO, &e).is_some());
        let stone = Brick::Uniform(ids::STONE);
        assert_eq!(brick_light(&stone, IVec3::ZERO, &e), None);
        let glow = brick_light(&Brick::Uniform(ids::GLOW), IVec3::ZERO, &e).unwrap();
        assert_eq!(glow.cells, 512);
    }

    /// A wick across four bricks is one flame, with the light of one lump; a
    /// second one apart from it stays its own, whatever order they come in.
    #[test]
    fn flames_join_across_bricks_and_stand_up_in_tilted_bodies() {
        let e = glows();
        let ember = e.iter().find(|g| g.id == ids::EMBER).unwrap();
        assert!(ember.flame > 0.0);
        let mut world = crate::world::World::new();
        world.fill_box(IVec3::new(6, 8, 6), IVec3::new(10, 10, 10), ids::EMBER);
        world.fill_box(IVec3::new(20, 8, 6), IVec3::new(22, 10, 8), ids::EMBER);
        let mut parts = vec![];
        for x in 0..3 {
            for z in 0..2 {
                let b = IVec3::new(x, 1, z);
                parts.extend(world.brick(b).and_then(|k| brick_light(k, b * BRICK, &e)).and_then(|l| l.flame(Vec3::ZERO)));
            }
        }
        assert_eq!(parts.len(), 5);
        let flames = join_flames(parts.clone());
        parts.reverse();
        assert_eq!(join_flames(parts), flames);
        assert_eq!(flames.len(), 2);
        let f = flames[0];
        assert_eq!((f.lo, f.hi, f.cells), (Vec3::new(6.0, 8.0, 6.0), Vec3::new(10.0, 10.0, 10.0), 32));
        // the glowing lump, and on top of it the light of the flame itself
        let glow = Flame { height: 0.0, ..f }.intensity();
        assert!((glow - Vec3::from(ember.light) * 1.5 * 32f32.powf(2.0 / 3.0)).length() < 1e-3);
        assert!(f.intensity().cmpgt(glow * 1.2).all());
        assert!(f.heart().y > f.hi.y);
        // lying on its side in a body, the flame still rises along y
        let b = IVec3::new(2, 1, 0);
        let l = brick_light(world.brick(b).unwrap(), b * BRICK, &e).unwrap();
        let t = l.flame_on(Vec3::ZERO, Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)).unwrap();
        assert!((t.hi.y - 22.0).abs() < 1e-3 && t.height == l.flame(Vec3::ZERO).unwrap().height);
        assert_eq!(t.beat, l.flame(Vec3::ZERO).unwrap().beat);
    }

    #[test]
    fn indexed_wicks_agree_with_the_full_search_across_negative_buckets() {
        let span = FLAME_SPAN_M * (10 * crate::res()) as f32;
        let mut parts = vec![];
        for y in -9_i32..12 {
            for z in -12_i32..=12 {
                for x in -13_i32..=13 {
                    if (x * 41 + y * 7 - z * 19 + x * y * z).rem_euclid(13) > 3 {
                        continue;
                    }
                    let lo = IVec3::new(x, y, z).as_vec3() * 2.75;
                    let size = Vec3::new(1. + (z * y).rem_euclid(5) as f32, 2.7, 2. + (x * z).rem_euclid(7) as f32);
                    parts.push(Flame { lo, hi: lo + size, height: 4., cells: 1, radiance: Vec3::ONE, beat: beat(lo) });
                }
            }
        }
        // The input loop is already in ascending y, z, x order.
        let mut reference = Vec::<Flame>::new();
        for p in &parts {
            if let Some(f) = reference.iter_mut().rev().find(|f| f.touches(p, span)) {
                f.join(p);
            } else {
                reference.push(*p);
            }
        }
        parts.reverse();
        let joined = join_flames(parts);
        assert_eq!(joined.len(), reference.len());
        for (actual, expected) in joined.iter().zip(reference) {
            assert_eq!(*actual, expected);
        }
    }

    #[test]
    fn other_fires_cannot_split_a_wick_across_layers() {
        let cell = |lo: Vec3| Flame { lo, hi: lo + 1., height: 4.2, cells: 1, radiance: Vec3::ONE, beat: beat(lo) };
        let at = Vec3::new(-1., 3., -1.);
        let mut parts = vec![cell(at), cell(at + Vec3::Y)];
        // Distant, disconnected sources enter the same height band.
        for i in 1..=500 {
            parts.push(cell(at + Vec3::X * (3. * i as f32)));
        }
        let joined = join_flames(parts);
        assert_eq!(joined.len(), 501);
        assert_eq!(joined[0].cells, 2);
        assert_eq!(joined[0].hi, at + Vec3::new(1., 2., 1.));
    }

    #[test]
    fn separated_embers_in_one_brick_leave_the_gap_cold() {
        let mut world = crate::world::World::with_chunks(IVec3::ONE);
        let a = IVec3::new(8, 9, 10);
        let b = a + IVec3::X * 7;
        world.write_cells(&[(a, ids::EMBER), (b, ids::EMBER), (a + IVec3::X * 3, ids::STONE)]);
        let grid = crate::raycast::GpuGrid::from_world(&world, IVec3::ONE, IVec3::splat(2));
        assert_eq!(grid.lights.len(), 1);
        let flames = land_flames(&grid, None);
        assert_eq!(flames.len(), 2, "the empty cells between two fires must not feed gas");
        for (f, c) in flames.iter().zip([a, b]) {
            assert_eq!(f.lo, c.as_vec3());
            assert_eq!(f.hi, (c + IVec3::ONE).as_vec3());
            assert_eq!(f.cells, 1);
        }
    }

    #[test]
    fn swapping_the_inner_embers_updates_even_an_unchanged_light() {
        let mut world = crate::world::World::with_chunks(IVec3::ONE);
        let at = |x| IVec3::new(x, 3, 3);
        let embers = [0, 2, 5, 7].map(|x| (at(x), ids::EMBER));
        world.write_cells(&embers);
        let mut grid = crate::raycast::GpuGrid::from_world(&world, IVec3::ZERO, IVec3::ONE);
        let aggregate = grid.lights[&IVec3::ZERO];
        let before = grid.lights_revision;
        world.write_cells(&[(at(2), 0), (at(5), 0), (at(1), ids::EMBER), (at(6), ids::EMBER)]);
        grid.update(&world, &[IVec3::ZERO]);
        assert_eq!(grid.lights[&IVec3::ZERO], aggregate);
        assert!(grid.lights_revision > before);
        let fires = land_flames(&grid, None);
        assert_eq!(fires.len(), 2);
        assert_eq!((fires[0].hi.x, fires[1].lo.x), (2., 6.));
        let same = grid.lights_revision;
        grid.update(&world, &[IVec3::ZERO]);
        assert_eq!(grid.lights_revision, same);
        world.write_cells(&[(at(6), 0), (at(7), 0)]);
        grid.update(&world, &[IVec3::ZERO]);
        assert_eq!(grid.light_sources().count(), 1);
        world.write_cells(&[(at(0), 0), (at(1), 0)]);
        grid.update(&world, &[IVec3::ZERO]);
        assert_eq!(grid.light_sources().count(), 0);
    }

    #[test]
    fn wet_fuel_and_a_lamp_share_the_steady_light_but_not_the_dry_wick() {
        let origin = IVec3::new(2, 3, 1);
        let cells = [(origin, ids::EMBER), (origin + IVec3::Y, ids::WATER), (origin + IVec3::Z * 4, ids::EMBER), (origin + IVec3::X * 3, ids::GLOW)];
        let mut world = crate::world::World::with_chunks(IVec3::ONE);
        world.write_cells(&cells);
        let grid = crate::raycast::GpuGrid::from_world(&world, IVec3::ZERO, IVec3::ONE);
        let lights: Vec<_> = grid.light_sources().map(|(_, l)| *l).collect();
        assert_eq!(lights.len(), 2);
        let steady = lights.iter().find(|l| l.wick.is_none()).unwrap();
        assert_eq!(steady.cells, 2);
        let f = lights.iter().find_map(|l| l.flame(Vec3::ZERO)).unwrap();
        assert_eq!(f.cells, 1);
        assert_eq!(f.lo, cells[2].0.as_vec3());
        assert_eq!(f.radiance, Vec3::from(glows().iter().find(|g| g.id == ids::EMBER).unwrap().light));
    }

    #[test]
    fn irregular_and_moving_fuel_boxes_cover_every_burning_cell_once() {
        use crate::body::VoxelBody;
        let mut cells = vec![];
        let mut expected = [0u8; CELLS_PER_BRICK];
        for x in 0..BRICK {
            for z in 0..BRICK {
                for y in 0..BRICK {
                    if (y < 2 && z != 3) || (x * y + y * z + z * x) % 5 == 2 {
                        let p = IVec3::new(x, y, z);
                        cells.push((p, ids::EMBER));
                        expected[cell_index_in_brick(p)] = 1;
                    }
                }
            }
        }
        let mut world = crate::world::World::with_chunks(IVec3::ONE);
        world.write_cells(&cells);
        world.compact_all();
        let mut grid = crate::raycast::GpuGrid::from_world(&world, IVec3::ZERO, IVec3::ONE);
        let lights: Vec<_> = grid.light_sources().map(|(_, l)| *l).collect();
        let pos = Vec3::new(14., 3., -8.);
        let rot = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let body = VoxelBody::from_local(1, IVec3::splat(BRICK), &cells, pos, rot);
        grid.set_bodies(&[body]);
        assert_eq!(grid.body_lights(0), lights);
        let mut observed = [0u8; CELLS_PER_BRICK];
        for l in lights {
            let f = l.flame(Vec3::ZERO).unwrap();
            let moved = l.flame_on(pos, rot).unwrap();
            let size = f.hi - f.lo;
            assert!((moved.hi - moved.lo - (rot * size).abs()).length() < 1e-4);
            assert!(((moved.hi + moved.lo) * 0.5 - (pos + rot * l.centre)).length() < 1e-4);
            assert_eq!(f.cells as f32, size.element_product());
            let (lo, hi) = (f.lo.as_ivec3(), f.hi.as_ivec3());
            for x in lo.x..hi.x {
                for y in lo.y..hi.y {
                    for z in lo.z..hi.z {
                        observed[cell_index_in_brick(IVec3::new(x, y, z))] += 1;
                    }
                }
            }
        }
        assert_eq!(expected, observed);
    }

    #[test]
    fn water_over_a_wick_puts_its_flame_out() {
        let e = glows();
        let mut b = Brick::Empty;
        b.set(cell_index_in_brick(IVec3::new(3, 2, 3)), ids::EMBER);
        assert!(brick_light(&b, IVec3::ZERO, &e).unwrap().wick.is_some());
        b.set(cell_index_in_brick(IVec3::new(3, 3, 3)), ids::WATER);
        let l = brick_light(&b, IVec3::ZERO, &e).unwrap();
        assert!(l.wick.is_none() && l.cells == 1);
    }
}
