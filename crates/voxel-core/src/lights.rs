//! Light sources made of glowing cells. Every brick (8³ cells) that holds
//! cells of a material that gives off light ([`crate::material::Material::light`])
//! becomes one light: the centre and box of its glowing cells, their mean
//! radiance and how many there are. The renderer turns these into lights
//! with ray-traced shadows.

use glam::{IVec3, Vec3};

use crate::body::VoxelBody;
use crate::world::{cell_index_in_brick, Brick, MaterialId, BRICK, CELLS_PER_BRICK};

/// The glowing cells of one brick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrickLight {
    /// Centre of the glowing cells, in the cells of whatever holds the brick
    /// (world cells for the world, local cells for a body).
    pub centre: Vec3,
    /// Half the size of the box around them, cells.
    pub half: Vec3,
    /// Mean radiance of the glowing cells, linear RGB.
    pub radiance: Vec3,
    /// How many glowing cells.
    pub cells: u32,
}

impl BrickLight {
    /// Strength as a point light: radiance times the area the cells show
    /// from afar (cells², about a quarter of the surface of a lump of
    /// `cells` cells). The light a surface `d` cells away receives is
    /// `intensity / d²`.
    pub fn intensity(&self) -> Vec3 {
        self.radiance * (1.5 * (self.cells as f32).powf(2.0 / 3.0))
    }
}

/// Collects glowing cells.
struct Acc<'a> {
    emitters: &'a [(MaterialId, [f32; 3])],
    lo: IVec3,
    hi: IVec3,
    sum: Vec3,
    radiance: Vec3,
    cells: u32,
}

impl<'a> Acc<'a> {
    fn new(emitters: &'a [(MaterialId, [f32; 3])]) -> Self {
        Self { emitters, lo: IVec3::MAX, hi: IVec3::MIN, sum: Vec3::ZERO, radiance: Vec3::ZERO, cells: 0 }
    }

    #[inline]
    fn add(&mut self, c: IVec3, m: MaterialId) {
        if let Some((_, l)) = self.emitters.iter().find(|e| e.0 == m) {
            self.lo = self.lo.min(c);
            self.hi = self.hi.max(c);
            self.sum += c.as_vec3() + Vec3::splat(0.5);
            self.radiance += Vec3::from(*l);
            self.cells += 1;
        }
    }

    fn finish(self) -> Option<BrickLight> {
        (self.cells > 0).then(|| {
            let n = self.cells as f32;
            BrickLight { centre: self.sum / n, half: (self.hi - self.lo + IVec3::ONE).as_vec3() * 0.5, radiance: self.radiance / n, cells: self.cells }
        })
    }
}

/// The light of one world brick whose low corner is the cell `corner`, or
/// `None` if nothing in it glows. `emitters` is [`crate::material::emitters`].
pub fn brick_light(brick: &Brick, corner: IVec3, emitters: &[(MaterialId, [f32; 3])]) -> Option<BrickLight> {
    if emitters.is_empty() {
        return None;
    }
    match brick {
        Brick::Empty => None,
        Brick::Uniform(m) => {
            let (_, l) = emitters.iter().find(|e| e.0 == *m)?;
            let n = CELLS_PER_BRICK as u32;
            Some(BrickLight {
                centre: corner.as_vec3() + Vec3::splat(BRICK as f32 * 0.5),
                half: Vec3::splat(BRICK as f32 * 0.5),
                radiance: Vec3::from(*l),
                cells: n,
            })
        }
        Brick::Packed(p) if !emitters.iter().any(|e| p.may_contain(e.0)) => None,
        _ => {
            let mut acc = Acc::new(emitters);
            for z in 0..BRICK {
                for y in 0..BRICK {
                    for x in 0..BRICK {
                        let l = IVec3::new(x, y, z);
                        acc.add(corner + l, brick.get(cell_index_in_brick(l)));
                    }
                }
            }
            acc.finish()
        }
    }
}

/// The lights of a body, one per 8³ block of its cells, in its local cells.
pub fn body_lights(b: &VoxelBody, emitters: &[(MaterialId, [f32; 3])]) -> Vec<BrickLight> {
    if emitters.is_empty() || !b.cells.iter().any(|m| emitters.iter().any(|e| e.0 == *m)) {
        return vec![];
    }
    let blocks = (b.dims + IVec3::splat(BRICK - 1)) / BRICK;
    let mut out = vec![];
    for bz in 0..blocks.z {
        for by in 0..blocks.y {
            for bx in 0..blocks.x {
                let o = IVec3::new(bx, by, bz) * BRICK;
                let mut acc = Acc::new(emitters);
                for z in o.z..(o.z + BRICK).min(b.dims.z) {
                    for y in o.y..(o.y + BRICK).min(b.dims.y) {
                        for x in o.x..(o.x + BRICK).min(b.dims.x) {
                            let m = b.cells[(x + y * b.dims.x + z * b.dims.x * b.dims.y) as usize];
                            acc.add(IVec3::new(x, y, z), m);
                        }
                    }
                }
                out.extend(acc.finish());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::{emitters, ids};

    #[test]
    fn glowing_cells_make_one_light_per_brick() {
        let e = emitters();
        assert!(e.iter().any(|x| x.0 == ids::GLOW));
        let mut b = Brick::Empty;
        assert_eq!(brick_light(&b, IVec3::ZERO, &e), None);
        b.set(cell_index_in_brick(IVec3::new(1, 2, 3)), ids::GLOW);
        b.set(cell_index_in_brick(IVec3::new(3, 2, 3)), ids::GLOW);
        b.set(cell_index_in_brick(IVec3::new(5, 5, 5)), ids::STONE);
        let l = brick_light(&b, IVec3::new(8, 0, 0), &e).unwrap();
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
}
