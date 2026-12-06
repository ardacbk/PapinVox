//! Walking player: kinematic AABB vs the voxel grid (P06 precursor).
//! Rapier will own dynamic bodies; a kinematic controller is a common, cheap
//! choice for the player itself and keeps the grid as the single truth.

use crate::material::blocks_player;
use crate::world::World;
use glam::{IVec3, Vec3};

pub const HALF_W: f32 = 3.0; // 0.6 m wide
pub const HEIGHT: f32 = 17.0; // 1.7 m
pub const EYE: f32 = 15.5;
pub const STEP_UP: i32 = 5; // auto-climb 0.5 m (10 cm terrain steps)
/// Loose bodies are climbed only this high (0.2 m); taller ones get pushed.
pub const STEP_UP_BODY: i32 = 2;
pub const GRAVITY: f32 = 98.1; // cells/s²
pub const JUMP_V: f32 = 42.0; // ≈ 0.9 m jump
/// Swimming: rise speed with jump held, sink speed without (cells/s at 10 cm).
pub const SWIM_UP: f32 = 20.0;
pub const SINK: f32 = 8.0;
const SUB: f32 = 0.25;

#[derive(Clone, Debug)]
pub struct Player {
    /// Feet centre, global cell units.
    pub pos: Vec3,
    pub vel: Vec3,
    pub on_ground: bool,
    /// Chest in water: slow movement, slow sinking, jump swims up.
    pub swimming: bool,
}

/// Does the box [min, max) overlap a cell that stops the player (see
/// [`blocks_player`]) or an unloaded chunk?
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
                if !world.is_loaded(p) || blocks_player(world.material(p)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Eye height above the feet, in cells.
pub fn eye_height() -> f32 {
    EYE * crate::res() as f32
}

impl Player {
    pub fn new(pos: Vec3) -> Self {
        Self { pos, vel: Vec3::ZERO, on_ground: false, swimming: false }
    }

    pub fn eye(&self) -> Vec3 {
        self.pos + Vec3::Y * eye_height()
    }

    fn bounds(p: Vec3) -> (Vec3, Vec3) {
        let s = crate::res() as f32;
        (p - Vec3::new(HALF_W * s, 0.0, HALF_W * s), p + Vec3::new(HALF_W * s, HEIGHT * s, HALF_W * s))
    }

    pub fn collides_at(&self, world: &World, p: Vec3) -> bool {
        let (a, b) = Self::bounds(p);
        box_collides(world, a, b)
    }

    /// Player box at feet position `p` overlaps the grid or an extra obstacle?
    fn blocked(world: &World, extra: &dyn Fn(Vec3, Vec3) -> bool, p: Vec3) -> bool {
        let (a, b) = Self::bounds(p);
        box_collides(world, a, b) || extra(a, b)
    }

    /// The box under the feet (a tenth of a cell thick), to find what the
    /// player stands on.
    /// Would any of these cells overlap the player's body? (Placement guard;
    /// touching a face from outside does not count.)
    pub fn overlaps_cells(&self, cells: &[IVec3]) -> bool {
        let (lo, hi) = Self::bounds(self.pos);
        cells.iter().any(|c| {
            let f = c.as_vec3();
            f.x + 1.0 > lo.x && f.x < hi.x && f.y + 1.0 > lo.y && f.y < hi.y && f.z + 1.0 > lo.z && f.z < hi.z
        })
    }

    /// The player's box (min, max corners, global cells).
    pub fn body_box(&self) -> (Vec3, Vec3) {
        Self::bounds(self.pos)
    }

    pub fn feet_box(&self) -> (Vec3, Vec3) {
        let (a, b) = Self::bounds(self.pos);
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
        let blocked = |p: Vec3| Self::blocked(world, extra, p);
        // a body moved into the player: a small lift, else a step back from
        // where it was walking, else out on top of it
        if blocked(self.pos) && !self.collides_at(world, self.pos) {
            let up = |k: i32| self.pos + Vec3::Y * k as f32;
            let back = Vec3::new(-wish.x, 0.0, -wish.z).normalize_or_zero();
            let free = (1..=STEP_UP_BODY * crate::res())
                .map(up)
                .chain((1..=(2.0 * HALF_W * s) as i32).filter(|_| back != Vec3::ZERO).map(|k| self.pos + back * k as f32))
                .chain((1..=(HEIGHT * s) as i32).map(up))
                .find(|&p| !blocked(p));
            if let Some(p) = free {
                self.pos = p;
                self.vel.y = self.vel.y.max(0.0);
            }
        }
        let chest = (self.pos + Vec3::Y * (HEIGHT * s * 0.6)).floor().as_ivec3();
        self.swimming = world.material(chest) == crate::material::ids::WATER;
        if self.swimming {
            self.vel.x = wish.x * 0.6;
            self.vel.z = wish.z * 0.6;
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
                if !blocked(np) {
                    self.pos = np;
                    continue;
                }
                let mut climbed = false;
                if self.on_ground || was_ground {
                    // blocked by a loose body only: climb low pieces, push the rest
                    let on_body = !self.collides_at(world, np);
                    let limit = if on_body { body_climb } else { STEP_UP * crate::res() };
                    for k in 1..=limit {
                        let up = np + Vec3::Y * k as f32;
                        if !blocked(up) && !blocked(self.pos + Vec3::Y * k as f32) {
                            let snapped = Vec3::new(up.x, up.y.floor(), up.z);
                            self.pos = if blocked(snapped) { up } else { snapped };
                            climbed = true;
                            if on_body {
                                body_climb -= k;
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

    /// P06-T01 analogue: a full wall stops the player…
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
