//! What presses on a structure from outside: wind from each side, the drop
//! of pressure in a whirlwind, and water. Worked out by the 10 cm brick, on
//! the shape as it stands: what faces the wind is pushed, the rest is
//! sucked at, what stands in the lee of something is spared, and the air
//! that gets in through a hole presses on the walls from inside.

use super::lumps::N;
use crate::material::{is_foliage, is_water};
use crate::world::{World, BRICKS_PER_AXIS, BRICKS_PER_CHUNK};
use crate::BRICK_M;
use glam::{DVec3, IVec3, Vec3};

/// The land around the structure that can shelter it, in bricks.
const AROUND: i32 = 30;
/// Bricks looked at, at most. (A box of 60 x 60 x 25 m has 9 million.)
const MOST: i64 = 24_000_000;
/// A brick with this many solid cells stops the wind: a pane one cell thick.
const STOPS: u32 = 48;
/// The share of the wind's pressure that 10 cm of leaves take out of it.
const LEAVES_TAKE: f32 = 0.11;
/// How far behind something the wind is itself again, metres.
const LEE_M: f32 = 4.0;

/// The ways the wind comes from: it blows towards these.
pub(super) const WINDS: [IVec3; 4] = [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z];
/// A brick sees the sky.
const SKY: u8 = 1 << 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fill {
    Air,
    Solid,
    Leaf,
    Water,
}

/// The bricks round a structure.
pub(super) struct Skin {
    lo: IVec3,
    size: IVec3,
    fill: Vec<Fill>,
    /// By which ways a brick of air is seen from outside: bit i for upwind
    /// of [`WINDS`]\[i\], and [`SKY`].
    open: Vec<u8>,
    /// How much of the wind's pressure gets there, 0..=255.
    reach: [Vec<u8>; 4],
}

/// The loads it puts on something: pascals of wind 10 m up from each side,
/// a pascal less outside than inside, and the water as it is.
pub(super) enum Press {
    Wind(usize),
    Burst,
    Water,
}

/// The pressure of the wind at `h` metres over the ground to that at 10 m:
/// over open land the speed grows with the height to the power 0.14.
fn height_factor(h: f32) -> f32 {
    (h.max(1.0) / 10.0).powf(0.28)
}

impl Skin {
    /// Round the bricks `lo..=hi`; None if that is too much.
    pub fn new(world: &World, lo: IVec3, hi: IVec3) -> Option<Self> {
        let (lo, hi) = (lo - IVec3::new(AROUND, 1, AROUND), hi + IVec3::new(AROUND, 2, AROUND));
        let size = hi - lo + 1;
        if size.as_i64vec3().element_product() > MOST {
            return None;
        }
        let count = size.element_product() as usize;
        let mut out = Self { lo, size, fill: vec![Fill::Air; count], open: vec![0; count], reach: std::array::from_fn(|_| vec![0; count]) };
        out.read(world);
        out.blow();
        Some(out)
    }

    fn at(&self, b: IVec3) -> Option<usize> {
        let p = b - self.lo;
        (p.cmpge(IVec3::ZERO).all() && p.cmplt(self.size).all()).then(|| (p.x + self.size.x * (p.y + self.size.y * p.z)) as usize)
    }

    fn read(&mut self, world: &World) {
        let n = BRICKS_PER_AXIS;
        let (a, b) = (self.lo.div_euclid(IVec3::splat(n)), (self.lo + self.size - 1).div_euclid(IVec3::splat(n)));
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let c = IVec3::new(x, y, z);
                    let Some(chunk) = world.chunk(c) else { continue };
                    if chunk.is_collapsed() && *chunk.brick(0) == crate::world::Brick::Empty {
                        continue;
                    }
                    for slot in 0..BRICKS_PER_CHUNK {
                        let brick = chunk.brick(slot);
                        if *brick == crate::world::Brick::Empty {
                            continue;
                        }
                        let s = slot as i32;
                        let Some(i) = self.at(c * n + IVec3::new(s % n, s / n % n, s / (n * n))) else { continue };
                        let cells = |of: &dyn Fn(crate::world::MaterialId) -> bool| crate::bits::count(&brick.bits_where(of)) as u32;
                        let leaves = cells(&is_foliage);
                        self.fill[i] = if brick.solid_count() - leaves >= STOPS {
                            Fill::Solid
                        } else if leaves >= STOPS {
                            Fill::Leaf
                        } else if cells(&is_water) >= 32 {
                            Fill::Water
                        } else {
                            Fill::Air
                        };
                    }
                }
            }
        }
    }

    /// Let the wind blow through from each side, and the sky look down.
    fn blow(&mut self) {
        let step = IVec3::new(1, self.size.x, self.size.x * self.size.y);
        let back = 1.0 - (-BRICK_M / LEE_M).exp();
        for (w, way) in WINDS.iter().enumerate() {
            let axis = if way.x != 0 { 0 } else { 2 };
            let (other, len) = (2 - axis, self.size[axis]);
            for o in 0..self.size[other] {
                for y in 0..self.size.y {
                    let mut at = IVec3::ZERO;
                    (at.y, at[other]) = (y, o);
                    let mut i = at.dot(step) + if way[axis] < 0 { (len - 1) * step[axis] } else { 0 };
                    let (mut reach, mut open) = (1.0_f32, true);
                    for _ in 0..len {
                        let k = i as usize;
                        match self.fill[k] {
                            Fill::Solid => (reach, open) = (0.0, false),
                            f => {
                                self.reach[w][k] = (reach * 255.0) as u8;
                                self.open[k] |= u8::from(open) << w;
                                reach = if f == Fill::Leaf { reach * (1.0 - LEAVES_TAKE) } else { reach + (1.0 - reach) * back };
                            }
                        }
                        i += way[axis] * step[axis];
                    }
                }
            }
        }
        for z in 0..self.size.z {
            for x in 0..self.size.x {
                for y in (0..self.size.y).rev() {
                    let k = IVec3::new(x, y, z).dot(step) as usize;
                    if self.fill[k] == Fill::Solid {
                        break;
                    }
                    self.open[k] |= SKY;
                }
            }
        }
    }

    /// The pressure inside for the wind towards `w`, to that of the free
    /// wind: what comes in through the holes, by their size. And how much of
    /// a sudden drop outside stays inside.
    fn inside(&self) -> ([f32; 4], f32) {
        // what is not tight lets a little through on every side
        let (mut area, mut sum, mut air) = (4.0, [-0.8_f32; 4], 0.0);
        let step = [1, self.size.x as usize, (self.size.x * self.size.y) as usize];
        for i in 0..self.fill.len() {
            if self.fill[i] == Fill::Solid || self.open[i] != 0 {
                continue;
            }
            air += 1.0;
            for s in step {
                for k in [i.checked_sub(s), Some(i + s)].into_iter().flatten().filter(|&k| k < self.fill.len()) {
                    if self.fill[k] != Fill::Solid && self.open[k] != 0 {
                        area += 1.0;
                        for (w, sum) in sum.iter_mut().enumerate() {
                            let r = f32::from(self.reach[w][k]) / 255.0;
                            *sum += if self.open[k] >> w & 1 != 0 { 0.8 * r } else { -0.4 };
                        }
                    }
                }
            }
        }
        // a room of 50 m3 with its door open is even with the outside at once
        let vent = area / (0.02_f32 * air).max(8.0);
        (sum.map(|s| s / area), (-vent).exp())
    }

    /// Everything that presses on the bricks `own` says are the structure's,
    /// each with `whose` it is: the load, where (metres) and how much
    /// (newtons, for one pascal of wind or drop). `ground`: how high the
    /// ground is, metres; `flow`: how the water runs past, m/s.
    pub fn press<T: Copy>(&self, ground: f32, flow: Vec3, whose: impl Fn(IVec3) -> Option<T>, mut add: impl FnMut(T, Press, DVec3, DVec3)) {
        let (inside, tight) = self.inside();
        let step = [1, self.size.x as usize, (self.size.x * self.size.y) as usize];
        let deep = self.depths();
        let area = BRICK_M * BRICK_M;
        for z in 1..self.size.z - 1 {
            for y in 1..self.size.y - 1 {
                for x in 1..self.size.x - 1 {
                    let i = x as usize + step[1] * y as usize + step[2] * z as usize;
                    if self.fill[i] == Fill::Air || self.fill[i] == Fill::Water {
                        continue;
                    }
                    let b = self.lo + IVec3::new(x, y, z);
                    let middle = (b.as_vec3() + 0.5) * BRICK_M;
                    let gust = height_factor(middle.y - ground) * area;
                    if self.fill[i] == Fill::Leaf {
                        let Some(t) = whose(b) else { continue };
                        for (w, way) in WINDS.iter().enumerate() {
                            let push = LEAVES_TAKE * f32::from(self.reach[w][i]) / 255.0 * gust;
                            add(t, Press::Wind(w), middle.as_dvec3(), (way.as_vec3() * push).as_dvec3());
                        }
                        continue;
                    }
                    let mut owner = None;
                    for (axis, s) in step.into_iter().enumerate() {
                        for side in [-1, 1] {
                            let k = if side < 0 { i - s } else { i + s };
                            if self.fill[k] == Fill::Solid {
                                continue;
                            }
                            let owner = *owner.get_or_insert_with(|| whose(b));
                            let Some(t) = owner else { continue };
                            let mut out = Vec3::ZERO;
                            out[axis] = side as f32;
                            let at = (middle + out * 0.5 * BRICK_M).as_dvec3();
                            if self.fill[k] == Fill::Water {
                                let v = out.dot(flow);
                                let run = if v < 0.0 { 600.0 * v * v } else { -200.0 * v * v };
                                add(t, Press::Water, at, (-out * (9810.0 * deep[k] + run) * area).as_dvec3());
                                continue;
                            }
                            for (w, way) in WINDS.iter().enumerate() {
                                let press = if self.open[k] == 0 { inside[w] } else { self.outside(k, w, out.dot(way.as_vec3()), out) };
                                add(t, Press::Wind(w), at, (-out * press * gust).as_dvec3());
                            }
                            if self.open[k] != 0 {
                                add(t, Press::Burst, at, (out * tight * area).as_dvec3());
                            }
                        }
                    }
                }
            }
        }
    }

    /// The pressure on a face looking `out`, `along` the wind towards `w` (1)
    /// or against it (-1), with the brick of air `k` before it.
    fn outside(&self, k: usize, w: usize, along: f32, out: Vec3) -> f32 {
        let reach = f32::from(self.reach[w][k]) / 255.0;
        if along < 0.0 {
            // (in the lee of something there is a little suction instead)
            0.8 * reach - 0.3 * (1.0 - reach)
        } else if along > 0.0 {
            -0.5
        } else if out.y > 0.0 {
            // over a roof, less behind a parapet
            if self.open[k] & SKY != 0 {
                -0.8 * reach.max(0.4)
            } else {
                -0.3
            }
        } else if out.y < 0.0 {
            // caught under the eaves
            0.7 * reach - 0.2
        } else {
            -0.7 * reach.max(0.4)
        }
    }

    /// How deep under the water's surface the middle of each wet brick is,
    /// metres.
    fn depths(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.fill.len()];
        let (sx, sy) = (self.size.x as usize, (self.size.x * self.size.y) as usize);
        for i in (0..self.fill.len()).rev() {
            if self.fill[i] == Fill::Water {
                let over = i + sx;
                let same = i % sy + sx < sy;
                out[i] = if same && self.fill[over] == Fill::Water { out[over] + BRICK_M } else { 0.5 * BRICK_M };
            }
        }
        out
    }
}

const _: () = assert!(N as i32 == BRICKS_PER_AXIS * crate::world::BRICK);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{BRICK, DIRT, WATER};
    use crate::scene::dm;

    /// The sum of what presses on everything over the ground.
    fn pushed(world: &World, lo: IVec3, hi: IVec3, flow: Vec3) -> ([DVec3; 4], DVec3, DVec3) {
        let skin = Skin::new(world, lo, hi).unwrap();
        let (mut wind, mut burst, mut water) = ([DVec3::ZERO; 4], DVec3::ZERO, DVec3::ZERO);
        let own = |b: IVec3| (b.cmpge(lo).all() && b.cmple(hi).all()).then_some(());
        skin.press(0.4, flow, own, |(), p, _, f| match p {
            Press::Wind(w) => wind[w] += f,
            Press::Burst => burst += f,
            Press::Water => water += f,
        });
        (wind, burst, water)
    }

    fn field() -> World {
        let mut w = World::with_chunks(IVec3::new(40, 14, 40));
        w.fill_box(IVec3::ZERO, dm(160, 4, 160), DIRT);
        w
    }

    /// A closed box of 3 x 3 x 3 m: drag from every side alike, a roof that
    /// is sucked up, and nothing sideways.
    #[test]
    fn the_wind_pushes_a_house_and_lifts_its_roof() {
        let mut w = field();
        w.fill_box(dm(60, 4, 60), dm(90, 34, 90), BRICK);
        let (wind, burst, _) = pushed(&w, IVec3::new(60, 4, 60), IVec3::new(89, 33, 89), Vec3::ZERO);
        for (f, way) in wind.iter().zip(WINDS) {
            let along = f.dot(way.as_dvec3());
            // 9 m2 at 1.3 of a pressure that is 0.5 to 0.7 of that at 10 m
            assert!((5.5..8.5).contains(&along), "{along}");
            assert!((*f - way.as_dvec3() * along).with_y(0.0).length() < 0.01, "{f}");
            assert!((4.0..7.0).contains(&f.y), "{f}");
        }
        assert!(burst.with_y(0.0).length() < 1e-3);
        // a wall in front of it takes the wind off it
        w.fill_box(dm(52, 4, 50), dm(54, 40, 100), BRICK);
        let (lee, ..) = pushed(&w, IVec3::new(60, 4, 60), IVec3::new(89, 33, 89), Vec3::ZERO);
        assert!(lee[0].x < 0.6 * wind[0].x, "{} {}", lee[0], wind[0]);
        assert!((lee[1].x - wind[1].x).abs() < 0.01);
    }

    /// Hollow, with a hole in the wall the wind blows on: it presses on the
    /// roof from below as well.
    #[test]
    fn a_hole_to_windward_lifts_the_roof() {
        let roof = |hole: bool| {
            let mut w = field();
            w.fill_box(dm(60, 4, 60), dm(90, 34, 90), BRICK);
            w.fill_box(dm(62, 4, 62), dm(88, 32, 88), 0);
            if hole {
                w.fill_box(dm(60, 10, 70), dm(62, 24, 80), 0);
            }
            let skin = Skin::new(&w, IVec3::new(60, 4, 60), IVec3::new(89, 33, 89)).unwrap();
            let mut up = [0.0; 4];
            skin.press(
                0.4,
                Vec3::ZERO,
                |b| (b.y >= 32).then_some(()),
                |(), p, _, f| {
                    if let Press::Wind(w) = p {
                        up[w] += f.y;
                    }
                },
            );
            up
        };
        let (shut, open) = (roof(false), roof(true));
        assert!(open[0] > 1.4 * shut[0], "{open:?} {shut:?}");
        assert!(open[1] < shut[1], "{open:?} {shut:?}");
    }

    /// Water 1 m deep on one side of a wall 3 m long.
    #[test]
    fn water_presses_by_its_depth() {
        let mut w = field();
        w.fill_box(dm(60, 4, 60), dm(62, 34, 90), BRICK);
        w.fill_box(dm(50, 4, 60), dm(60, 14, 90), WATER);
        let (.., water) = pushed(&w, IVec3::new(60, 4, 60), IVec3::new(61, 33, 89), Vec3::ZERO);
        assert!((water.x - 9810.0 * 0.5 * 3.0).abs() < 100.0, "{water}");
        let (.., run) = pushed(&w, IVec3::new(60, 4, 60), IVec3::new(61, 33, 89), Vec3::X * 3.0);
        assert!((run.x - water.x - 600.0 * 9.0 * 3.0).abs() < 100.0, "{run}");
    }
}
