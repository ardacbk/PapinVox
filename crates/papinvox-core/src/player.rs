//! Walking player: kinematic AABB vs the voxel grid.
//! Rapier will own dynamic bodies; a kinematic controller is a common, cheap
//! choice for the player itself and keeps the grid as the single truth.

use crate::material::blocks_player;
use crate::world::World;
use glam::{IVec3, Vec3};

pub const HALF_W: f32 = 3.0; // 0.6 m wide
pub const HEIGHT: f32 = 16.5; // 1.65 m
pub const EYE: f32 = 15.0;
/// Crouching: body and eye height.
pub const CROUCH_HEIGHT: f32 = 11.0;
pub const CROUCH_EYE: f32 = 9.5;
/// The highest step walked up without a jump (0.3 m: a stair, a kerb, a low root).
pub const STEP_UP: i32 = 3;
/// Steepest slope walked up without a jump: rise per unit of horizontal
/// distance (tan 50°). A run of steps steeper than this needs jumps.
pub const MAX_SLOPE: f32 = 1.19;
/// Loose bodies are climbed only this high (0.2 m); taller ones get pushed.
pub const STEP_UP_BODY: i32 = 2;
pub const GRAVITY: f32 = 98.1; // cells/s²
pub const JUMP_V: f32 = 42.0; // ≈ 0.9 m jump
/// Swimming: rise speed with jump held, sink speed without (cells/s at 10 cm).
pub const SWIM_UP: f32 = 20.0;
pub const SINK: f32 = 8.0;
/// In water the player moves this fraction of the wished velocity.
pub const SWIM_PACE: f32 = 0.6;
const SUB: f32 = 0.25;

#[derive(Clone, Debug)]
pub struct Player {
    /// Feet centre, global cell units.
    pub pos: Vec3,
    pub vel: Vec3,
    pub on_ground: bool,
    /// Chest in water: slow movement, slow sinking, jump swims up.
    pub swimming: bool,
    /// Crouching (see [`Self::crouch`]): lower box and eye.
    pub crouching: bool,
    /// How high the feet may still step up (cells): a step uses it up, walking
    /// on refills it along [`MAX_SLOPE`] up to [`STEP_UP`].
    climb: f32,
}

/// Does the box [min, max) overlap a cell that stops the player (see
/// [`blocks_player`]) or an unloaded chunk (the sky over the loaded land
/// is open)?
/// Walks the bricks it touches: empty and uniform bricks are decided at once,
/// only mixed ones are read cell by cell over the overlap (at 2.5 cm the
/// player box is ~39 000 cells, mostly in empty or solid bricks).
pub fn box_collides(world: &World, min: Vec3, max: Vec3) -> bool {
    use crate::world::{Brick, BRICK};
    let lo = min.floor().as_ivec3();
    let hi = (max - Vec3::splat(1e-4)).floor().as_ivec3();
    let (blo, bhi) = (lo.div_euclid(IVec3::splat(BRICK)), hi.div_euclid(IVec3::splat(BRICK)));
    for bz in blo.z..=bhi.z {
        for by in blo.y..=bhi.y {
            for bx in blo.x..=bhi.x {
                let gb = IVec3::new(bx, by, bz);
                let b = match world.brick(gb) {
                    None if world.open_sky(gb) => continue,
                    None => return true,
                    Some(Brick::Empty) => continue,
                    Some(Brick::Uniform(m)) => {
                        if blocks_player(*m) {
                            return true;
                        }
                        continue;
                    }
                    Some(b) => b,
                };
                let o = gb * BRICK;
                let (a, z) = (lo.max(o) - o, hi.min(o + IVec3::splat(BRICK - 1)) - o);
                for z_ in a.z..=z.z {
                    for y in a.y..=z.y {
                        for x in a.x..=z.x {
                            if blocks_player(b.get((x + y * BRICK + z_ * BRICK * BRICK) as usize)) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

/// Cell-by-cell reference for [`box_collides`].
#[cfg(test)]
fn box_collides_cells(world: &World, min: Vec3, max: Vec3) -> bool {
    let lo = min.floor().as_ivec3();
    let hi = (max - Vec3::splat(1e-4)).floor().as_ivec3();
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let p = IVec3::new(x, y, z);
                let shut = !world.is_loaded(p) && !world.open_sky(p.div_euclid(IVec3::splat(crate::world::BRICK)));
                if shut || blocks_player(world.material(p)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Eye height above the feet (standing), in cells.
pub fn eye_height() -> f32 {
    EYE * crate::res() as f32
}

fn step_cells() -> f32 {
    (STEP_UP * crate::res()) as f32
}

impl Player {
    pub fn new(pos: Vec3) -> Self {
        Self { pos, vel: Vec3::ZERO, on_ground: false, swimming: false, crouching: false, climb: step_cells() }
    }

    /// Body height in cells (lower when crouching).
    pub fn height(&self) -> f32 {
        if self.crouching {
            CROUCH_HEIGHT
        } else {
            HEIGHT
        }
    }

    pub fn eye(&self) -> Vec3 {
        let e = if self.crouching { CROUCH_EYE } else { EYE };
        self.pos + Vec3::Y * e * crate::res() as f32
    }

    fn bounds_h(p: Vec3, h: f32) -> (Vec3, Vec3) {
        let s = crate::res() as f32;
        (p - Vec3::new(HALF_W * s, 0.0, HALF_W * s), p + Vec3::new(HALF_W * s, h * s, HALF_W * s))
    }

    pub(crate) fn bounds(&self, p: Vec3) -> (Vec3, Vec3) {
        Self::bounds_h(p, self.height())
    }

    pub fn collides_at(&self, world: &World, p: Vec3) -> bool {
        let (a, b) = self.bounds(p);
        box_collides(world, a, b)
    }

    /// Crouch, or stand up again when there is room above the head.
    pub fn crouch(&mut self, world: &World, extra: &dyn Fn(Vec3, Vec3) -> bool, want: bool) {
        if want || !self.crouching {
            self.crouching = want;
            return;
        }
        let (a, b) = Self::bounds_h(self.pos, HEIGHT);
        if !box_collides(world, a, b) && !extra(a, b) {
            self.crouching = false;
        }
    }

    /// Cells touching the interior of the player, half-open.
    pub fn occupied_bounds(&self) -> (IVec3, IVec3) {
        let (lo, hi) = self.body_box();
        (lo.floor().as_ivec3(), hi.ceil().as_ivec3())
    }

    /// Test a placement without allocating a list of all brush cells.
    pub fn overlaps_shape(&self, shape: &crate::world::EditShape) -> bool {
        let (lo, hi) = self.occupied_bounds();
        let (a, b) = shape.bounds();
        if !lo.max(a).cmplt(hi.min(b)).all() {
            return false;
        }
        if let crate::world::EditShape::Sphere { center, .. } = *shape {
            // The nearest occupied cell decides sphere/box intersection.
            return shape.contains(center.clamp(lo, hi - IVec3::ONE));
        }
        true
    }

    /// Would any of these cells overlap the player's body? (Placement guard;
    /// touching a face from outside does not count.)
    pub fn overlaps_cells(&self, cells: &[IVec3]) -> bool {
        let (lo, hi) = self.bounds(self.pos);
        cells.iter().any(|c| {
            let f = c.as_vec3();
            f.x + 1.0 > lo.x && f.x < hi.x && f.y + 1.0 > lo.y && f.y < hi.y && f.z + 1.0 > lo.z && f.z < hi.z
        })
    }

    /// The player's box (min, max corners, global cells).
    pub fn body_box(&self) -> (Vec3, Vec3) {
        self.bounds(self.pos)
    }

    /// The thin box under the feet used to find what the player stands on.
    pub fn feet_box(&self) -> (Vec3, Vec3) {
        let (a, b) = self.bounds(self.pos);
        (Vec3::new(a.x, a.y - 0.1 * crate::res() as f32, a.z), Vec3::new(b.x, a.y, b.z))
    }

    /// `wish`: desired horizontal velocity (cells/s).
    pub fn step(&mut self, world: &World, wish: Vec3, jump: bool, dt: f32) {
        self.step_with(world, &|_, _| false, wish, jump, dt);
    }

    /// [`Self::step`] with extra obstacles: `extra(min, max)` says whether a
    /// box (world cells) overlaps one (moving bodies).
    pub fn step_with(&mut self, world: &World, extra: &dyn Fn(Vec3, Vec3) -> bool, wish: Vec3, jump: bool, dt: f32) {
        let s = crate::res() as f32;
        let h = self.height();
        let blocked = |p: Vec3| {
            let (a, b) = Self::bounds_h(p, h);
            box_collides(world, a, b) || extra(a, b)
        };
        // a body moved into the player: a small lift, else a step back from
        // where it was walking, else out on top of it
        if blocked(self.pos) && !self.collides_at(world, self.pos) {
            let up = |k: i32| self.pos + Vec3::Y * k as f32;
            let back = Vec3::new(-wish.x, 0.0, -wish.z).normalize_or_zero();
            let free = (1..=STEP_UP_BODY * crate::res())
                .map(up)
                .chain((1..=(2.0 * HALF_W * s) as i32).filter(|_| back != Vec3::ZERO).map(|k| self.pos + back * k as f32))
                .chain((1..=(h * s) as i32).map(up))
                .find(|&p| !blocked(p));
            if let Some(p) = free {
                self.pos = p;
                self.vel.y = self.vel.y.max(0.0);
            }
        }
        let chest = (self.pos + Vec3::Y * (HEIGHT * s * 0.6)).floor().as_ivec3();
        if self.swimming {
            self.crouching = false;
        }
        self.swimming = world.material(chest) == crate::material::ids::WATER;
        if self.swimming {
            self.vel.x = wish.x * SWIM_PACE;
            self.vel.z = wish.z * SWIM_PACE;
            let target = if jump { SWIM_UP * s } else { -SINK * s };
            // water drag: ease towards the swim / sink speed within ~0.3 s
            self.vel.y += (target - self.vel.y) * (dt * 3.5).min(1.0);
        } else {
            self.vel.x = wish.x;
            self.vel.z = wish.z;
            if jump && self.on_ground {
                self.vel.y = JUMP_V * s;
            }
            self.vel.y = (self.vel.y - GRAVITY * s * dt).max(-300.0 * s);
        }
        let was_ground = self.on_ground;
        self.on_ground = false;
        // vertical
        let dy = self.vel.y * dt;
        let n = (dy.abs() / (SUB * s)).ceil().max(1.0) as i32;
        for _ in 0..n {
            let np = self.pos + Vec3::Y * (dy / n as f32);
            if blocked(np) {
                if self.vel.y < 0.0 {
                    self.on_ground = true;
                    // settle onto the cell boundary below (on a tilted body
                    // stay where the last free step was)
                    let free = self.pos;
                    self.pos.y = self.pos.y.floor().max(np.y.ceil());
                    if blocked(self.pos) {
                        self.pos.y = np.y.ceil();
                    }
                    if blocked(self.pos) {
                        self.pos = free;
                    }
                }
                self.vel.y = 0.0;
                break;
            }
            self.pos = np;
        }
        // horizontal, per axis, with step-up when grounded
        let mut body_climb = STEP_UP_BODY * crate::res(); // per tick, over all substeps
        for axis in [0usize, 2] {
            let d = self.vel[axis] * dt;
            if d == 0.0 {
                continue;
            }
            let n = (d.abs() / (SUB * s)).ceil().max(1.0) as i32;
            for _ in 0..n {
                let mut np = self.pos;
                np[axis] += d / n as f32;
                // only ground actually covered lets the feet step up again
                // (as on a slope): pushing against a riser does not
                let refill = (d / n as f32).abs() * MAX_SLOPE;
                if !blocked(np) {
                    self.pos = np;
                    self.climb = (self.climb + refill).min(step_cells());
                    continue;
                }
                let mut climbed = false;
                if self.on_ground || was_ground {
                    // blocked by a loose body only: climb low pieces, push the rest
                    let on_body = !self.collides_at(world, np);
                    let limit = if on_body { body_climb } else { self.climb.floor() as i32 };
                    for k in 1..=limit {
                        let up = np + Vec3::Y * k as f32;
                        if !blocked(up) && !blocked(self.pos + Vec3::Y * k as f32) {
                            let snapped = Vec3::new(up.x, up.y.floor(), up.z);
                            self.pos = if blocked(snapped) { up } else { snapped };
                            climbed = true;
                            if on_body {
                                body_climb -= k;
                            } else {
                                self.climb = (self.climb - k as f32 + refill).min(step_cells());
                            }
                            break;
                        }
                    }
                }
                if !climbed {
                    self.vel[axis] = 0.0;
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::*;
    use crate::world::EditShape;

    fn arena() -> World {
        let mut w = World::new();
        for z in 0..3 {
            for y in 0..2 {
                for x in 0..3 {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        w.apply_edit(1, EditShape::Box { min: IVec3::new(0, 0, 0), max: IVec3::new(96, 10, 96) }, STONE);
        // a wall at x = 50..54 across the whole arena, 3 m tall
        w.apply_edit(2, EditShape::Box { min: IVec3::new(50, 10, 0), max: IVec3::new(54, 40, 96) }, STONE);
        w
    }

    fn walk(w: &World, start: Vec3, secs: f32) -> Player {
        let mut p = Player::new(start);
        for _ in 0..(secs * 60.0) as i32 {
            p.step(w, Vec3::new(40.0, 0.0, 0.0), false, 1.0 / 60.0);
        }
        p
    }

    /// A full wall stops the player…
    #[test]
    fn wall_blocks() {
        let w = arena();
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x + HALF_W <= 50.0 + 1e-3, "x = {}", p.pos.x);
        assert!(p.on_ground);
    }

    /// …and a 1 m wide, 2 m tall dug opening lets it through.
    #[test]
    fn opening_lets_through() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: IVec3::new(50, 10, 43), max: IVec3::new(54, 30, 53) }, AIR);
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x > 60.0, "x = {}", p.pos.x);
    }

    /// Foliage does not stop the player: the wall turned to leaves is walked
    /// through, the same wall as logs is not.
    #[test]
    fn walks_through_leaves() {
        use crate::material::ids::{LEAVES, LOG};
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: IVec3::new(50, 10, 0), max: IVec3::new(54, 40, 96) }, LEAVES);
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x > 60.0, "x = {}", p.pos.x);
        w.apply_edit(4, EditShape::Box { min: IVec3::new(50, 10, 0), max: IVec3::new(54, 40, 96) }, LOG);
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x + HALF_W <= 50.0 + 1e-3, "x = {}", p.pos.x);
    }

    /// Brick-level box query = cell-by-cell reference, on generated terrain
    /// with water and trees, boxes of player size and smaller, partly outside
    /// the loaded world.
    #[test]
    fn box_query_matches_cells() {
        use crate::gen::{generate_world, GenParams};
        let p = GenParams { chunks: IVec3::new(4, 6, 4), ..Default::default() };
        let w = generate_world(&p);
        let mut rng = crate::rng::Rng::new(5);
        let size = (p.chunks * 32).as_vec3();
        let (mut hits, mut t_new, mut t_old) = (0, 0u128, 0u128);
        for _ in 0..4000 {
            let c = Vec3::new(rng.f32() * (size.x + 8.0) - 4.0, rng.f32() * size.y, rng.f32() * (size.z + 8.0) - 4.0);
            let e = Vec3::new(1.0 + rng.f32() * 6.0, 1.0 + rng.f32() * 17.0, 1.0 + rng.f32() * 6.0);
            let t = std::time::Instant::now();
            let a = box_collides(&w, c, c + e);
            t_new += t.elapsed().as_nanos();
            let t = std::time::Instant::now();
            let b = box_collides_cells(&w, c, c + e);
            t_old += t.elapsed().as_nanos();
            assert_eq!(a, b, "box {c} + {e}");
            hits += a as i32;
        }
        assert!(hits > 400 && hits < 3600, "a mix of free and blocked boxes: {hits}");
        println!("box query: {hits}/4000 blocked, bricks {} µs, cells {} µs", t_new / 1000, t_old / 1000);
    }

    /// The placement guard covers the whole body (0.6 × 1.7 m) and lets a
    /// block touch it from outside.
    #[test]
    fn placement_guard_covers_body() {
        let p = Player::new(Vec3::new(20.5, 10.0, 20.5)); // box x/z 17.5..23.5, y 10..27
        let c = |x, y, z| [IVec3::new(x, y, z)];
        assert!(p.overlaps_cells(&c(17, 10, 20)), "left shoulder edge cell");
        assert!(p.overlaps_cells(&c(23, 26, 23)), "top corner cell");
        assert!(!p.overlaps_cells(&c(23, 27, 20)), "on the head: only touches");
        assert!(!p.overlaps_cells(&c(16, 12, 20)), "beside the body");
        assert!(!p.overlaps_cells(&c(20, 9, 20)), "under the feet");
        for x in -2..40 {
            let center = IVec3::new(x, 7, 17);
            for shape in [EditShape::Cell(center), EditShape::Box { min: center, max: center + IVec3::splat(6) }, EditShape::Sphere { center, radius: 5.5 }] {
                assert_eq!(p.overlaps_shape(&shape), p.overlaps_cells(&shape.cells()));
            }
        }
    }

    /// In a deep pool the player sinks slowly, swims up with jump held and
    /// bobs at the surface instead of standing on the bottom.
    #[test]
    fn swims_in_deep_water() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: IVec3::new(0, 10, 0), max: IVec3::new(50, 40, 96) }, WATER);
        let mut p = Player::new(Vec3::new(25.0, 20.0, 48.0));
        let dt = 1.0 / 60.0;
        for _ in 0..30 {
            p.step(&w, Vec3::ZERO, false, dt);
        }
        assert!(p.swimming);
        assert!(p.vel.y < 0.0 && p.vel.y > -SINK - 0.5, "sinks slowly: {}", p.vel.y);
        for _ in 0..600 {
            p.step(&w, Vec3::ZERO, true, dt);
        }
        // bobbing with the chest at the surface (y 40): feet around 40 - 0.6 · 17
        let feet = 40.0 - HEIGHT * 0.6;
        assert!((p.pos.y - feet).abs() < 3.0, "feet at {} (expected near {feet})", p.pos.y);
    }

    /// A 0.3 m step is walked up, a 0.4 m one needs a jump; a 35° ramp is
    /// walked up, a wall of 0.3 m steps one cell deep (a cliff) is not, and
    /// pushing against it does not help.
    #[test]
    fn steps_slopes_and_cliffs() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: IVec3::new(50, 10, 0), max: IVec3::new(54, 40, 96) }, AIR);
        w.apply_edit(4, EditShape::Box { min: IVec3::new(40, 10, 0), max: IVec3::new(96, 13, 96) }, DIRT);
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 2.0);
        assert!(p.pos.x > 50.0 && p.pos.y >= 13.0 - 1e-3, "0.3 m step: {}", p.pos);
        w.apply_edit(5, EditShape::Box { min: IVec3::new(40, 13, 0), max: IVec3::new(96, 14, 96) }, DIRT);
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 2.0);
        assert!(p.pos.x + HALF_W <= 40.0 + 1e-3, "0.4 m step: {}", p.pos);
        // …but jumping onto it works
        let mut p = Player::new(Vec3::new(20.5, 10.0, 48.0));
        for i in 0..180 {
            p.step(&w, Vec3::new(40.0, 0.0, 0.0), i > 20 && p.pos.x > 33.0, 1.0 / 60.0);
        }
        assert!(p.pos.x > 50.0 && p.pos.y >= 14.0 - 1e-3, "jumped up: {}", p.pos);
        // a ramp of 0.7 rise per cell (35°) up to 2 m
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: IVec3::new(50, 10, 0), max: IVec3::new(54, 40, 96) }, AIR);
        for i in 0..29 {
            let x = 30 + i;
            w.apply_edit(10 + i as u64, EditShape::Box { min: IVec3::new(x, 10, 0), max: IVec3::new(x + 1, 10 + (i as f32 * 0.7) as i32 + 1, 96) }, DIRT);
        }
        w.apply_edit(50, EditShape::Box { min: IVec3::new(59, 10, 0), max: IVec3::new(96, 30, 96) }, DIRT);
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.y >= 29.0, "ramp walked up: {}", p.pos);
        // a cliff of 0.3 m steps, one cell deep each
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: IVec3::new(50, 10, 0), max: IVec3::new(54, 40, 96) }, AIR);
        for i in 0..6 {
            w.apply_edit(10 + i as u64, EditShape::Box { min: IVec3::new(40 + i, 10, 0), max: IVec3::new(96, 13 + 3 * i, 96) }, DIRT);
        }
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 4.0);
        assert!(p.pos.y <= 13.0 + 1e-3, "cliff not walked up: {}", p.pos);
    }

    /// Crouching lowers the box; under a low roof the player cannot stand up.
    #[test]
    fn crouch_under_a_roof() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: IVec3::new(0, 22, 40), max: IVec3::new(48, 24, 56) }, STONE);
        let mut p = Player::new(Vec3::new(20.5, 10.0, 30.0));
        let none = |_: Vec3, _: Vec3| false;
        p.crouch(&w, &none, true);
        for _ in 0..60 {
            p.step(&w, Vec3::new(0.0, 0.0, 20.0), false, 1.0 / 60.0);
        }
        assert!(p.pos.z > 45.0 && p.pos.z < 52.0, "crouched under the roof: {}", p.pos);
        p.crouch(&w, &none, false);
        assert!(p.crouching, "no room to stand up");
        for _ in 0..120 {
            p.step(&w, Vec3::new(0.0, 0.0, 20.0), false, 1.0 / 60.0);
        }
        p.crouch(&w, &none, false);
        assert!(!p.crouching, "out in the open it stands up: {}", p.pos);
        // standing, the roof stops it
        let p = {
            let mut p = Player::new(Vec3::new(20.5, 10.0, 30.0));
            for _ in 0..120 {
                p.step(&w, Vec3::new(0.0, 0.0, 20.0), false, 1.0 / 60.0);
            }
            p
        };
        assert!(p.pos.z + HALF_W <= 40.0 + 1e-3, "standing it bumps into the roof: {}", p.pos);
    }

    /// 10 cm steps are climbed automatically; a 1 m ledge is not.
    #[test]
    fn steps_and_ledges() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: IVec3::new(50, 10, 0), max: IVec3::new(54, 40, 96) }, AIR);
        for i in 0..4 {
            w.apply_edit(10 + i, EditShape::Box { min: IVec3::new(30 + i as i32 * 4, 10, 0), max: IVec3::new(96, 11 + i as i32, 96) }, DIRT);
        }
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 2.0);
        assert!(p.pos.x > 50.0 && p.pos.y >= 14.0 - 1e-3, "pos {}", p.pos);
        w.apply_edit(20, EditShape::Box { min: IVec3::new(70, 14, 0), max: IVec3::new(96, 24, 96) }, STONE);
        let p = walk(&w, Vec3::new(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x + HALF_W <= 70.0 + 1e-3, "pos {}", p.pos);
    }
}
