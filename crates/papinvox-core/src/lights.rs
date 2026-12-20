//! Light sources made of glowing cells. Every brick (8³ cells) that holds
//! cells of a material that gives off light ([`crate::material::Material::light`])
//! becomes one light: the centre and box of its glowing cells, their mean
//! radiance and how many there are. The renderer turns these into lights
//! with ray-traced shadows.
//!
//! The same scan finds the cells flames stand on
//! ([`crate::material::Material::flame`]), joined into whole flames by
//! [`join_flames`], and notes which bricks hold glass or something polished.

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
    let span = FLAME_SPAN_M * (10 * crate::res()) as f32;
    let key = |f: &Flame| (f.lo.y, f.lo.z, f.lo.x);
    parts.sort_by(|a, b| {
        let (a, b) = (key(a), key(b));
        a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2))
    });
    let mut out: Vec<Flame> = vec![];
    for p in parts {
        // sorted upwards: a flame too far below is never joined again
        let near = out.iter_mut().rev().take(256).find(|f| f.touches(&p, span));
        match near {
            Some(f) => f.join(&p),
            None => out.push(p),
        }
    }
    out
}

/// The whole flames of the land, in world cells: those of `grid`, and of
/// `near` (the land round the eye, where it goes past the grid).
pub fn land_flames(grid: &crate::raycast::GpuGrid, near: Option<&crate::raycast::GpuGrid>) -> Vec<Flame> {
    let origin = grid.origin_brick * BRICK;
    let mut parts: Vec<Flame> = grid.lights.values().filter_map(|l| l.flame(origin.as_vec3())).collect();
    if let Some(n) = near {
        let shift = n.origin_brick * BRICK;
        let outside = |b: IVec3| {
            let at = b * BRICK + shift - origin;
            at.cmplt(IVec3::ZERO).any() || at.cmpge(grid.dims * BRICK).any()
        };
        parts.extend(n.lights.iter().filter(|(b, _)| outside(**b)).filter_map(|(_, l)| l.flame(shift.as_vec3())));
    }
    join_flames(parts)
}

/// Collects glowing cells.
struct Acc<'a> {
    glows: &'a [Glow],
    lo: IVec3,
    hi: IVec3,
    sum: Vec3,
    radiance: Vec3,
    cells: u32,
    /// The burning cells and whether the brick holds water.
    wick: (IVec3, IVec3),
    flame: f32,
    water: bool,
    finish: u8,
    /// the last material looked up and where it is in `glows`
    last: (MaterialId, Option<usize>),
}

impl<'a> Acc<'a> {
    fn new(glows: &'a [Glow]) -> Self {
        Self {
            glows,
            lo: IVec3::MAX,
            hi: IVec3::MIN,
            sum: Vec3::ZERO,
            radiance: Vec3::ZERO,
            cells: 0,
            wick: (IVec3::MAX, IVec3::MIN),
            flame: 0.0,
            water: false,
            finish: 0,
            last: (crate::world::AIR, None),
        }
    }

    #[inline]
    fn add(&mut self, c: IVec3, m: MaterialId) {
        if m == ids::WATER {
            self.water = true;
        }
        if m != self.last.0 {
            self.last = (m, self.glows.iter().position(|g| g.id == m));
        }
        let Some(g) = self.last.1.map(|i| self.glows[i]) else { return };
        self.finish |= g.finish;
        if g.flame > 0.0 {
            self.wick = (self.wick.0.min(c), self.wick.1.max(c));
            self.flame = self.flame.max(g.flame);
        }
        if g.light != [0.0; 3] {
            self.lo = self.lo.min(c);
            self.hi = self.hi.max(c);
            self.sum += c.as_vec3() + Vec3::splat(0.5);
            self.radiance += Vec3::from(g.light);
            self.cells += 1;
        }
    }

    fn finish(mut self, corner: IVec3, cell: impl Fn(usize) -> MaterialId) -> Option<BrickLight> {
        // A wet wick in a freshly built brick has no visible flame. Water
        // elsewhere in the brick cannot put out a dry neighbour.
        if self.water && self.flame > 0. {
            let (lo, hi) = self.wick;
            self.wick = (IVec3::MAX, IVec3::MIN);
            self.flame = 0.;
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        let c = IVec3::new(x, y, z);
                        let p = c - corner;
                        let m = cell(cell_index_in_brick(p));
                        let Some(g) = self.glows.iter().find(|g| g.id == m && g.flame > 0.) else { continue };
                        let wet = |d: IVec3| {
                            let n = p + d;
                            n.min_element() >= 0 && n.max_element() < BRICK && cell(cell_index_in_brick(n)) == ids::WATER
                        };
                        if IVec3::AXES.into_iter().any(|d| wet(d) || wet(-d)) {
                            continue;
                        }
                        self.wick = (self.wick.0.min(c), self.wick.1.max(c));
                        self.flame = self.flame.max(g.flame);
                    }
                }
            }
        }
        let wick = (self.flame > 0.).then(|| Wick { lo: self.wick.0.as_vec3(), hi: (self.wick.1 + IVec3::ONE).as_vec3(), height: self.flame });
        if self.cells == 0 {
            let half = Vec3::splat(BRICK as f32 * 0.5);
            let shows = self.finish != 0 || wick.is_some();
            return shows.then(|| BrickLight { centre: corner.as_vec3() + half, half, radiance: Vec3::ZERO, cells: 0, wick, finish: self.finish });
        }
        let n = self.cells as f32;
        Some(BrickLight {
            centre: self.sum / n,
            half: (self.hi - self.lo + IVec3::ONE).as_vec3() * 0.5,
            radiance: self.radiance / n,
            cells: self.cells,
            wick,
            finish: self.finish,
        })
    }
}
/// The light of one world brick whose low corner is the cell `corner`, or
/// `None` if nothing in it glows, burns, or is glass or polished. `glows` is
/// [`crate::material::glows`].
pub fn brick_light(brick: &Brick, corner: IVec3, glows: &[Glow]) -> Option<BrickLight> {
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
            Some(BrickLight {
                centre: lo + size * 0.5,
                half: size * 0.5,
                radiance: Vec3::from(g.light),
                cells: if glowing { CELLS_PER_BRICK as u32 } else { 0 },
                wick: (g.flame > 0.0).then(|| Wick { lo, hi: lo + size, height: g.flame }),
                finish: g.finish,
            })
        }
        Brick::Packed(p) if !glows.iter().any(|g| p.may_contain(g.id)) => None,
        _ => {
            let mut acc = Acc::new(glows);
            for z in 0..BRICK {
                for y in 0..BRICK {
                    for x in 0..BRICK {
                        let l = IVec3::new(x, y, z);
                        acc.add(corner + l, brick.get(cell_index_in_brick(l)));
                    }
                }
            }
            acc.finish(corner, |i| brick.get(i))
        }
    }
}

/// The light of one 8³ block of cells in brick order (x fastest, padded with
/// air), whose low corner is the cell `corner`: a body's cells, for one.
pub fn dense_brick_light(cells: &[MaterialId; CELLS_PER_BRICK], corner: IVec3, glows: &[Glow]) -> Option<BrickLight> {
    let mut acc = Acc::new(glows);
    for (i, &m) in cells.iter().enumerate() {
        if m != crate::world::AIR {
            let i = i as i32;
            acc.add(corner + IVec3::new(i % BRICK, (i / BRICK) % BRICK, i / (BRICK * BRICK)), m);
        }
    }
    acc.finish(corner, |i| cells[i])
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
