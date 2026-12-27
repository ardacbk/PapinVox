//! Walking player: kinematic AABB vs the voxel grid.
//! Rapier will own dynamic bodies; a kinematic controller is a common, cheap
//! choice for the player itself and keeps the grid as the single truth.

use crate::material::blocks_player;
use crate::world::World;
use glam::{IVec3, Vec3};

/// Cells per decimetre: the player's sizes (cells) and speeds (cells/s)
/// are written in decimetres.
const DM: f32 = crate::RES as f32;

/// Half the width of the body: it is 0.6 m wide.
pub const HALF_W: f32 = 3.0 * DM;
pub const HEIGHT: f32 = 16.5 * DM;
pub const EYE: f32 = 15.0 * DM;
/// Crouching: body and eye height.
pub const CROUCH_HEIGHT: f32 = 11.0 * DM;
pub const CROUCH_EYE: f32 = 9.5 * DM;
/// The highest step walked up without a jump (a stair, a kerb, a low root).
pub const STEP_UP: f32 = 3.0 * DM;
/// Steepest slope walked up without a jump: rise per unit of horizontal
/// distance (tan 50°). A run of steps steeper than this needs jumps.
pub const MAX_SLOPE: f32 = 1.19;
/// The highest ledge over the feet the hands pull the player onto, with
/// jump held in the air: from the ground a wall of some 1.8 m.
pub const LEDGE: f32 = 9.5 * DM;
/// The same out of the water, over the feet of a swimmer: a bank 40 cm
/// over the surface.
pub const BANK: f32 = 14.0 * DM;
/// How fast the hands pull the player up.
pub const PULL_UP: f32 = 22.0 * DM;
/// Loose bodies are climbed only this high; taller ones get pushed.
pub const STEP_UP_BODY: i32 = 2 * crate::RES;
pub const GRAVITY: f32 = 98.1 * DM;
pub const JUMP_V: f32 = 42.0 * DM; // ≈ 0.9 m jump
/// Swimming: rise speed with jump held, sink speed without.
pub const SWIM_UP: f32 = 20.0 * DM;
pub const SINK: f32 = 8.0 * DM;
/// In water the player moves this fraction of the wished velocity.
pub const SWIM_PACE: f32 = 0.6;
const FALL_MAX: f32 = 300.0 * DM;
/// Longest move between two looks at what is in the way.
const SUB: f32 = 0.25 * DM;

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
    /// The hands hold a ledge: the height the feet are going to.
    ledge: Option<f32>,
    /// Jump has been held since the last ledge: it is not a new jump.
    held: bool,
}

/// Does the box [min, max) overlap a cell that stops the player (see
/// [`blocks_player`]) or an unloaded chunk (the sky over the loaded land
/// is open)?
pub fn box_collides(world: &World, min: Vec3, max: Vec3) -> bool {
    highest_stop(world, cells_of(min, max)).is_some()
}

/// The cells the box [min, max) overlaps, the last included.
fn cells_of(min: Vec3, max: Vec3) -> (IVec3, IVec3) {
    (min.floor().as_ivec3(), (max - Vec3::splat(1e-4)).floor().as_ivec3())
}

/// The highest row of the cells `lo` to `hi` (included) with a cell that
/// stops the player in it, or in a chunk that is not loaded. A brick is
/// looked at as a whole: most are air, or hold nothing but what the player
/// walks through (grass, leaves, water), and the others' cells are bits.
fn highest_stop(world: &World, (lo, hi): (IVec3, IVec3)) -> Option<i32> {
    use crate::world::{BRICK, BRICKS_PER_AXIS, CHUNK};
    if lo.cmpgt(hi).any() {
        return None;
    }
    let whole = |n: i32| IVec3::splat(n);
    let (from, to) = (lo.div_euclid(whole(CHUNK)), hi.div_euclid(whole(CHUNK)));
    for cy in (from.y..=to.y).rev() {
        let mut top = None;
        for (cz, cx) in (from.z..=to.z).flat_map(|z| (from.x..=to.x).map(move |x| (z, x))) {
            let c = IVec3::new(cx, cy, cz);
            let o = c * CHUNK;
            let (a, b) = (lo.max(o) - o, hi.min(o + CHUNK - 1) - o);
            let Some(chunk) = world.chunk(c) else {
                if !world.open_sky(c * BRICKS_PER_AXIS) {
                    top = top.max(Some(o.y + b.y));
                }
                continue;
            };
            let (first, last) = (a / BRICK, b / BRICK);
            for by in (first.y..=last.y).rev() {
                if top.is_some_and(|y| y >= o.y + (by + 1) * BRICK - 1) {
                    break; // (nothing in it is higher)
                }
                for (bz, bx) in (first.z..=last.z).flat_map(|z| (first.x..=last.x).map(move |x| (z, x))) {
                    let brick = chunk.brick((bx + by * BRICKS_PER_AXIS + bz * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize);
                    if *brick == crate::world::Brick::Empty {
                        continue;
                    }
                    let stops = brick.bits_where(&blocks_player);
                    let base = IVec3::new(bx, by, bz) * BRICK;
                    let (a, b) = ((a - base).max(IVec3::ZERO), (b - base).min(whole(BRICK - 1)));
                    // (a slice's bits: x + 8y)
                    let row = (0xFFu64 >> (7 - (b.x - a.x))) << a.x;
                    let window = (a.y..=b.y).fold(0, |w, y| w | row << (8 * y));
                    let met = stops[a.z as usize..=b.z as usize].iter().fold(0, |m, slice| m | slice) & window;
                    if met != 0 {
                        top = top.max(Some(o.y + base.y + met.ilog2() as i32 / BRICK));
                    }
                }
            }
        }
        if top.is_some() {
            return top;
        }
    }
    None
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

/// What is in the way of a body of one height: the land, and loose bodies.
struct Way<'a> {
    world: &'a World,
    /// Does a loose body overlap the box?
    bodies: &'a dyn Fn(Vec3, Vec3) -> bool,
    height: f32,
    /// A place the body is clear of the land at. From there on only the
    /// cells it moves into need a look.
    clear: Option<Vec3>,
}

impl Way<'_> {
    fn cells(&self, p: Vec3) -> (IVec3, IVec3) {
        let (min, max) = Player::bounds_h(p, self.height);
        cells_of(min, max)
    }

    /// Is the land in the way at `p`?
    fn land(&self, p: Vec3) -> bool {
        let (lo, hi) = self.cells(p);
        let Some((from, to)) = self.clear.map(|c| self.cells(c)) else {
            return highest_stop(self.world, (lo, hi)).is_some();
        };
        if lo.cmpgt(to).any() || hi.cmplt(from).any() {
            return highest_stop(self.world, (lo, hi)).is_some();
        }
        // what of the box at `p` is not in the clear one: a slab at most on
        // either end of each axis
        [IVec3::X, IVec3::Y, IVec3::Z].into_iter().any(|axis| {
            let below = (lo, hi + axis * ((from - 1).min(hi) - hi));
            let above = (lo + axis * ((to + 1).max(lo) - lo), hi);
            [below, above].into_iter().any(|slab| highest_stop(self.world, slab).is_some())
        })
    }

    fn blocked(&self, p: Vec3) -> bool {
        self.land(p) || {
            let (a, b) = Player::bounds_h(p, self.height);
            (self.bodies)(a, b)
        }
    }

    /// The lowest place at most `reach` rows over `p` where nothing is in
    /// the way.
    fn over(&self, p: Vec3, reach: i32) -> Option<f32> {
        let mut k = 1;
        while k <= reach {
            let at = p + Vec3::Y * k as f32;
            let (a, b) = Player::bounds_h(at, self.height);
            match highest_stop(self.world, cells_of(a, b)) {
                // (every place up to that cell has it in the way)
                Some(top) => k = (top + 1 - p.y as i32).max(k + 1),
                None if (self.bodies)(a, b) => k += 1,
                None => return Some(at.y),
            }
        }
        None
    }
}

impl Player {
    pub fn new(pos: Vec3) -> Self {
        Self { pos, vel: Vec3::ZERO, on_ground: false, swimming: false, crouching: false, climb: STEP_UP, ledge: None, held: false }
    }

    /// Pulling up onto a ledge.
    pub fn climbing(&self) -> bool {
        self.ledge.is_some()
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
        self.pos + Vec3::Y * e
    }

    fn bounds_h(p: Vec3, h: f32) -> (Vec3, Vec3) {
        (p - Vec3::new(HALF_W, 0.0, HALF_W), p + Vec3::new(HALF_W, h, HALF_W))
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
        (Vec3::new(a.x, a.y - 0.1 * DM, a.z), Vec3::new(b.x, a.y, b.z))
    }

    /// `wish`: desired horizontal velocity (cells/s).
    pub fn step(&mut self, world: &World, wish: Vec3, jump: bool, dt: f32) {
        self.step_with(world, &|_, _| false, wish, jump, dt);
    }

    /// [`Self::step`] with extra obstacles: `extra(min, max)` says whether a
    /// box (world cells) overlaps one (moving bodies).
    pub fn step_with(&mut self, world: &World, extra: &dyn Fn(Vec3, Vec3) -> bool, wish: Vec3, jump: bool, dt: f32) {
        let h = self.height();
        let mut way = Way { world, bodies: extra, height: h, clear: None };
        way.clear = (!way.land(self.pos)).then_some(self.pos);
        // the land rose round the body (snow, earth that slid, a door that
        // shut): out of it by the shortest way
        if way.clear.is_none() {
            let up = way.over(self.pos.with_y(self.pos.y.floor()), (h + STEP_UP) as i32).map(|y| self.pos.with_y(y));
            let sides = [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z];
            let far = up.map_or(2.0 * HALF_W, |p| p.y - self.pos.y).min(2.0 * HALF_W) as i32;
            let aside = (1..far).flat_map(|k| sides.map(|d| self.pos + d * k as f32)).find(|&p| !way.blocked(p));
            if let Some(p) = aside.or(up) {
                self.pos = p;
                self.vel.y = self.vel.y.max(0.0);
                way.clear = Some(p);
            }
        }
        // a body moved into the player: a small lift, else a step back from
        // where it was walking, else out on top of it
        if way.clear.is_some() && way.blocked(self.pos) {
            let up = |k: i32| self.pos + Vec3::Y * k as f32;
            let back = Vec3::new(-wish.x, 0.0, -wish.z).normalize_or_zero();
            let free = (1..=STEP_UP_BODY)
                .map(up)
                .chain((1..=(2.0 * HALF_W) as i32).filter(|_| back != Vec3::ZERO).map(|k| self.pos + back * k as f32))
                .chain((1..=h as i32).map(up))
                .find(|&p| !way.blocked(p));
            if let Some(p) = free {
                self.pos = p;
                self.vel.y = self.vel.y.max(0.0);
                way.clear = Some(p);
            }
        }
        let chest = (self.pos + Vec3::Y * (HEIGHT * 0.6)).floor().as_ivec3();
        if self.swimming {
            self.crouching = false;
        }
        self.swimming = world.material(chest) == crate::material::ids::WATER;
        self.held &= jump;
        if !jump || (wish.x == 0.0 && wish.z == 0.0) {
            self.ledge = None; // let go
        }
        if let Some(top) = self.ledge {
            self.vel = Vec3::new(wish.x, PULL_UP.min((top - self.pos.y) / dt), wish.z);
        } else if self.swimming {
            self.vel.x = wish.x * SWIM_PACE;
            self.vel.z = wish.z * SWIM_PACE;
            let target = if jump { SWIM_UP } else { -SINK };
            // water drag: ease towards the swim / sink speed within ~0.3 s
            self.vel.y += (target - self.vel.y) * (dt * 3.5).min(1.0);
        } else {
            self.vel.x = wish.x;
            self.vel.z = wish.z;
            if jump && self.on_ground && !self.held {
                self.vel.y = JUMP_V;
            }
            self.vel.y = (self.vel.y - GRAVITY * dt).max(-FALL_MAX);
        }
        let was_ground = self.on_ground;
        self.on_ground = false;
        // vertical
        let dy = self.vel.y * dt;
        let n = (dy.abs() / SUB).ceil().max(1.0) as i32;
        for _ in 0..n {
            let np = self.pos + Vec3::Y * (dy / n as f32);
            if way.blocked(np) {
                if self.vel.y < 0.0 {
                    self.on_ground = true;
                    // settle onto the cell boundary below (on a tilted body
                    // stay where the last free step was)
                    let free = self.pos;
                    self.pos.y = self.pos.y.floor().max(np.y.ceil());
                    if way.blocked(self.pos) {
                        self.pos.y = np.y.ceil();
                    }
                    if way.blocked(self.pos) {
                        self.pos = free;
                    } else {
                        way.clear = Some(self.pos);
                    }
                }
                self.vel.y = 0.0;
                self.ledge = None;
                break;
            }
            self.pos = np;
            way.clear = Some(np);
        }
        if self.ledge.is_some_and(|top| self.pos.y >= top - 1e-3) {
            // up: the step forward below finds the way free
            self.pos.y = self.pos.y.round();
            way.clear = way.clear.filter(|_| !way.land(self.pos));
            (self.ledge, self.held, self.vel.y) = (None, true, 0.0);
        }
        // horizontal, per axis, with step-up when grounded
        let mut body_climb = STEP_UP_BODY; // per tick, over all substeps
        for axis in [0usize, 2] {
            let d = self.vel[axis] * dt;
            if d == 0.0 {
                continue;
            }
            let n = (d.abs() / SUB).ceil().max(1.0) as i32;
            for _ in 0..n {
                let mut np = self.pos;
                np[axis] += d / n as f32;
                // only ground actually covered lets the feet step up again
                // (as on a slope): pushing against a riser does not
                let refill = (d / n as f32).abs() * MAX_SLOPE;
                if !way.blocked(np) {
                    self.pos = np;
                    way.clear = Some(np);
                    self.climb = (self.climb + refill).min(STEP_UP);
                    continue;
                }
                let mut climbed = false;
                if self.on_ground || was_ground {
                    // blocked by a loose body only: climb low pieces, push the rest
                    let on_body = !way.land(np);
                    let limit = if on_body { body_climb } else { self.climb.floor() as i32 };
                    for k in 1..=limit {
                        let up = np + Vec3::Y * k as f32;
                        if !way.blocked(self.pos + Vec3::Y * k as f32) && !way.blocked(up) {
                            let snapped = Vec3::new(up.x, up.y.floor(), up.z);
                            self.pos = if way.blocked(snapped) { up } else { snapped };
                            way.clear = Some(self.pos);
                            climbed = true;
                            if on_body {
                                body_climb -= k;
                            } else {
                                self.climb = (self.climb - k as f32 + refill).min(STEP_UP);
                            }
                            break;
                        }
                    }
                }
                if !climbed {
                    let airborne = !self.on_ground && !was_ground;
                    if jump && airborne && !self.held && self.ledge.is_none() && way.land(np) {
                        let reach = if self.swimming { BANK } else { LEDGE };
                        self.ledge = way.over(np.with_y(self.pos.y.floor()), reach as i32);
                    }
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
    use crate::scene::{dm, dmf};
    use crate::world::EditShape;

    /// A wall across an arena stands at x 5 m and is 3 m tall.
    const WALL: f32 = 50.0 * DM;

    fn arena() -> World {
        let mut w = World::with_chunks(dm(3, 2, 3));
        w.apply_edit(1, EditShape::Box { min: dm(0, 0, 0), max: dm(96, 10, 96) }, STONE);
        w.apply_edit(2, EditShape::Box { min: dm(50, 10, 0), max: dm(54, 40, 96) }, STONE);
        w
    }

    fn walk(w: &World, start: Vec3, secs: f32) -> Player {
        let mut p = Player::new(start);
        for _ in 0..(secs * 60.0) as i32 {
            p.step(w, dmf(40.0, 0.0, 0.0), false, 1.0 / 60.0);
        }
        p
    }

    /// A full wall stops the player…
    #[test]
    fn wall_blocks() {
        let w = arena();
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x + HALF_W <= WALL + 1e-3, "x = {}", p.pos.x);
        assert!(p.on_ground);
    }

    /// …and a 1 m wide, 2 m tall dug opening lets it through.
    #[test]
    fn opening_lets_through() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: dm(50, 10, 43), max: dm(54, 30, 53) }, AIR);
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x > 60.0 * DM, "x = {}", p.pos.x);
    }

    /// Foliage does not stop the player: the wall turned to leaves is walked
    /// through, the same wall as logs is not.
    #[test]
    fn walks_through_leaves() {
        use crate::material::ids::{LEAVES, LOG};
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: dm(50, 10, 0), max: dm(54, 40, 96) }, LEAVES);
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x > 60.0 * DM, "x = {}", p.pos.x);
        w.apply_edit(4, EditShape::Box { min: dm(50, 10, 0), max: dm(54, 40, 96) }, LOG);
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x + HALF_W <= WALL + 1e-3, "x = {}", p.pos.x);
    }

    /// Brick-level box query = cell-by-cell reference, on generated terrain
    /// with water and trees, boxes of player size and smaller, partly outside
    /// the loaded world.
    #[test]
    fn box_query_matches_cells() {
        use crate::gen::{generate_world, GenParams};
        let p = GenParams { chunks: dm(1, 5, 1) * 4, ..Default::default() };
        let w = generate_world(&p);
        let mut rng = crate::rng::Rng::new(5);
        let size = (p.chunks * 32).as_vec3();
        let (mut hits, mut t_new, mut t_old) = (0, 0u128, 0u128);
        for _ in 0..4000 {
            let c = Vec3::new(rng.f32() * (size.x + 8.0) - 4.0, rng.f32() * size.y, rng.f32() * (size.z + 8.0) - 4.0);
            let e = Vec3::new(rng.f32() * 6.0, rng.f32() * 17.0, rng.f32() * 6.0) * DM + 1.0;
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

    /// From a place the body is clear at, a look at only the cells it moves
    /// into finds what a look at its whole box does, and the lowest place
    /// over a ledge is the first one free of all those over it.
    #[test]
    fn moves_look_only_at_what_they_enter() {
        use crate::gen::{generate_world, GenParams};
        let p = GenParams { chunks: dm(1, 5, 1) * 4, ..Default::default() };
        let w = generate_world(&p);
        let mut rng = crate::rng::Rng::new(9);
        let size = (p.chunks * 32).as_vec3();
        let mut way = Way { world: &w, bodies: &|_, _| false, height: HEIGHT, clear: None };
        let (mut free, mut met) = (0, 0);
        for _ in 0..3000 {
            let at = Vec3::new(rng.f32(), rng.f32(), rng.f32()) * size;
            way.clear = None;
            let reach = BANK as i32;
            let over = (1..=reach).map(|k| at + Vec3::Y * k as f32).find(|&p| !way.land(p)).map(|p| p.y);
            assert_eq!(way.over(at.with_y(at.y.floor()), reach).map(|y| y - at.y.floor()), over.map(|y| (y - at.y).round()), "over {at}");
            if way.land(at) {
                continue;
            }
            free += 1;
            for _ in 0..12 {
                let to = at + (Vec3::new(rng.f32(), rng.f32(), rng.f32()) - 0.5) * 8.0 * DM;
                way.clear = None;
                let whole = way.land(to);
                way.clear = Some(at);
                assert_eq!(way.land(to), whole, "from {at} to {to}");
                met += i32::from(whole);
            }
        }
        assert!(free > 300 && met > 300, "{free} places, {met} moves stopped");
    }

    /// Running through a crown costs no more than a look at its bricks: a
    /// body of 300 000 cells was looked at cell by cell, dozens of times a
    /// step (25 ms of it, each held the next frame up further).
    #[test]
    fn a_run_through_leaves_is_as_cheap_as_one_through_air() {
        use crate::material::ids::{GRASS, LEAVES, LEAVES_LIME};
        let mut w = arena();
        let start = dmf(8.0, 10.0, 48.0);
        let run = |w: &World| {
            let mut p = Player::new(start);
            let mut times: Vec<_> = (0..20)
                .map(|_| {
                    let t = std::time::Instant::now();
                    p.step(w, dmf(80.0, 0.0, 0.0), false, 1.0 / 60.0);
                    t.elapsed()
                })
                .collect();
            times.sort_unstable();
            (p, times[10])
        };
        let (open, _) = run(&w);
        // a crown in the way, of two kinds of leaves with air between them
        let cells = (0..48 * crate::RES).flat_map(|x| (0..24 * crate::RES).flat_map(move |y| (0..12 * crate::RES).map(move |z| IVec3::new(x, y, z))));
        let writes: Vec<_> =
            cells.filter(|c| (c.x + c.y + c.z) % 3 != 0).map(|c| (dm(1, 10, 42) + c, if (c.x ^ c.z) & 1 == 0 { LEAVES } else { LEAVES_LIME })).collect();
        w.write_cells(&writes);
        w.apply_edit(4, EditShape::Box { min: dm(1, 9, 0), max: dm(49, 10, 96) }, GRASS);
        let (through, step) = run(&w);
        assert_eq!(through.pos, open.pos, "leaves do not slow it");
        assert!(step < std::time::Duration::from_millis(2), "{step:?} a step");
    }

    /// The placement guard covers the whole body (0.6 × 1.7 m) and lets a
    /// block touch it from outside.
    #[test]
    fn placement_guard_covers_body() {
        let p = Player::new(dmf(20.5, 10.0, 20.5)); // box x/z 17.5..23.5, y 10..26.5 dm
                                                    // a 10 cm block
        let c = |x, y, z| EditShape::Box { min: dm(x, y, z), max: dm(x + 1, y + 1, z + 1) }.cells();
        assert!(p.overlaps_cells(&c(17, 10, 20)), "left shoulder edge cell");
        assert!(p.overlaps_cells(&c(23, 26, 23)), "top corner cell");
        assert!(!p.overlaps_cells(&c(23, 27, 20)), "on the head: only touches");
        assert!(!p.overlaps_cells(&c(16, 12, 20)), "beside the body");
        assert!(!p.overlaps_cells(&c(20, 9, 20)), "under the feet");
        for x in -2..40 {
            let center = dm(x, 7, 17) + IVec3::ONE;
            for shape in [EditShape::Cell(center), EditShape::Box { min: center, max: center + dm(6, 6, 6) }, EditShape::Sphere { center, radius: 5.5 * DM }] {
                assert_eq!(p.overlaps_shape(&shape), p.overlaps_cells(&shape.cells()));
            }
        }
    }

    /// In a deep pool the player sinks slowly, swims up with jump held and
    /// bobs at the surface instead of standing on the bottom.
    #[test]
    fn swims_in_deep_water() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: dm(0, 10, 0), max: dm(50, 40, 96) }, WATER);
        let mut p = Player::new(dmf(25.0, 20.0, 48.0));
        let dt = 1.0 / 60.0;
        for _ in 0..30 {
            p.step(&w, Vec3::ZERO, false, dt);
        }
        assert!(p.swimming);
        assert!(p.vel.y < 0.0 && p.vel.y > -SINK - 0.5 * DM, "sinks slowly: {}", p.vel.y);
        for _ in 0..600 {
            p.step(&w, Vec3::ZERO, true, dt);
        }
        // bobbing with the chest at the surface (4 m)
        let feet = 40.0 * DM - HEIGHT * 0.6;
        assert!((p.pos.y - feet).abs() < 3.0 * DM, "feet at {} (expected near {feet})", p.pos.y);
    }

    /// With jump held against a wall the hands find its edge: 1.7 m is
    /// climbed from the ground, 2.1 m is not, nor either without jump. A
    /// ceiling over the edge keeps the player down. The jump that climbed
    /// does not go on into another.
    #[test]
    fn pulls_up_onto_a_ledge() {
        let run = |wall: i32, roof: Option<i32>, jump: bool| {
            let mut w = arena();
            w.apply_edit(3, EditShape::Box { min: dm(50, 10, 0), max: dm(54, 40, 96) }, AIR);
            w.apply_edit(4, EditShape::Box { min: dm(40, 10, 0), max: dm(96, 10 + wall, 96) }, STONE);
            if let Some(over) = roof {
                w.apply_edit(5, EditShape::Box { min: dm(40, 10 + wall + over, 0), max: dm(96, 13 + wall + over, 96) }, STONE);
            }
            let mut p = Player::new(dmf(30.5, 10.0, 48.0));
            let (mut climbed, mut after) = (0, 0f32);
            for i in 0..240 {
                p.step(&w, dmf(40.0, 0.0, 0.0), jump && i > 20, 1.0 / 60.0);
                climbed += i32::from(p.climbing());
                if climbed > 0 && !p.climbing() && p.pos.x > 40.0 * DM {
                    after = after.max(p.pos.y - (10 + wall) as f32 * DM);
                }
            }
            (p, climbed, after)
        };
        let (p, climbed, after) = run(17, None, true);
        assert!(p.pos.x > 60.0 * DM && p.on_ground, "over the edge: {}", p.pos);
        assert!((20..60).contains(&climbed), "pulled up over {climbed} ticks");
        assert!(after < 1.0, "it stands on the edge, {after} cells over it");
        for (wall, roof, jump) in [(17, None, false), (21, None, true), (17, Some(12), true)] {
            let (p, ..) = run(wall, roof, jump);
            assert!(p.pos.x + HALF_W <= 40.0 * DM + 1e-3 && p.pos.y < 20.0 * DM, "wall {wall}, roof {roof:?}, jump {jump}: {}", p.pos);
        }
    }

    /// A swimmer climbs out onto a bank 30 cm over the water.
    #[test]
    fn climbs_out_of_the_water() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: dm(50, 10, 0), max: dm(96, 33, 96) }, DIRT);
        w.apply_edit(4, EditShape::Box { min: dm(50, 33, 0), max: dm(96, 40, 96) }, AIR);
        w.apply_edit(5, EditShape::Box { min: dm(0, 10, 0), max: dm(50, 30, 96) }, WATER);
        let mut p = Player::new(dmf(40.0, 15.0, 48.0));
        for _ in 0..600 {
            p.step(&w, dmf(24.0, 0.0, 0.0), true, 1.0 / 60.0);
        }
        assert!(p.pos.x > 55.0 * DM && p.pos.y >= 33.0 * DM - 1e-3, "out on the bank: {}", p.pos);
    }

    /// A 0.3 m step is walked up, a 0.4 m one needs a jump; a 35° ramp is
    /// walked up, a wall of 0.3 m steps one cell deep (a cliff) is not, and
    /// pushing against it does not help.
    #[test]
    fn steps_slopes_and_cliffs() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: dm(50, 10, 0), max: dm(54, 40, 96) }, AIR);
        w.apply_edit(4, EditShape::Box { min: dm(40, 10, 0), max: dm(96, 13, 96) }, DIRT);
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 2.0);
        assert!(p.pos.x > 50.0 * DM && p.pos.y >= 13.0 * DM - 1e-3, "0.3 m step: {}", p.pos);
        w.apply_edit(5, EditShape::Box { min: dm(40, 13, 0), max: dm(96, 14, 96) }, DIRT);
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 2.0);
        assert!(p.pos.x + HALF_W <= 40.0 * DM + 1e-3, "0.4 m step: {}", p.pos);
        // …but jumping onto it works
        let mut p = Player::new(dmf(20.5, 10.0, 48.0));
        for i in 0..180 {
            p.step(&w, dmf(40.0, 0.0, 0.0), i > 20 && p.pos.x > 33.0 * DM, 1.0 / 60.0);
        }
        assert!(p.pos.x > 50.0 * DM && p.pos.y >= 14.0 * DM - 1e-3, "jumped up: {}", p.pos);
        // a ramp of 0.7 rise per cell (35°) up to 2 m
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: dm(50, 10, 0), max: dm(54, 40, 96) }, AIR);
        for i in 0..29 {
            let x = 30 + i;
            w.apply_edit(10 + i as u64, EditShape::Box { min: dm(x, 10, 0), max: dm(x + 1, 10 + (i as f32 * 0.7) as i32 + 1, 96) }, DIRT);
        }
        w.apply_edit(50, EditShape::Box { min: dm(59, 10, 0), max: dm(96, 30, 96) }, DIRT);
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.y >= 29.0 * DM, "ramp walked up: {}", p.pos);
        // a cliff of 0.3 m steps, one cell deep each
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: dm(50, 10, 0), max: dm(54, 40, 96) }, AIR);
        for i in 0..6 {
            let min = dm(40, 10, 0) + IVec3::X * i;
            w.apply_edit(10 + i as u64, EditShape::Box { min, max: dm(96, 13 + 3 * i, 96) }, DIRT);
        }
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 4.0);
        assert!(p.pos.y <= 13.0 * DM + 1e-3, "cliff not walked up: {}", p.pos);
    }

    /// Snow that falls on who stands still, or a heap of earth, does not hold
    /// them fast: they come up with it. A wall that closes on them from the
    /// side puts them beside it.
    #[test]
    fn the_land_rises_round_the_feet() {
        let mut w = arena();
        let mut p = Player::new(dmf(20.5, 10.0, 30.0));
        for k in 0..60 {
            w.apply_edit(10 + k as u64, EditShape::Box { min: dm(0, 10, 0) + IVec3::Y * k, max: dm(48, 10, 96) + IVec3::Y * (k + 1) }, SNOW);
            p.step(&w, Vec3::ZERO, false, 1.0 / 60.0);
            assert!((p.pos.y - (10.0 * DM + k as f32 + 1.0)).abs() < 1.5, "{} at {k}", p.pos);
        }
        w.apply_edit(90, EditShape::Box { min: dm(0, 10, 0), max: dm(48, 26, 96) }, DIRT);
        for _ in 0..30 {
            p.step(&w, Vec3::ZERO, false, 1.0 / 60.0);
        }
        assert!((p.pos.y - 26.0 * DM).abs() < 1.5 && p.on_ground, "on the heap: {}", p.pos);
        w.apply_edit(91, EditShape::Box { min: dm(22, 26, 0), max: dm(24, 50, 96) }, STONE);
        p.step(&w, Vec3::ZERO, false, 1.0 / 60.0);
        assert!(p.pos.x + HALF_W <= 22.0 * DM + 1e-3 && (p.pos.y - 26.0 * DM).abs() < 1.5, "beside the wall: {}", p.pos);
    }

    /// Crouching lowers the box; under a low roof the player cannot stand up.
    #[test]
    fn crouch_under_a_roof() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: dm(0, 22, 40), max: dm(48, 24, 56) }, STONE);
        let mut p = Player::new(dmf(20.5, 10.0, 30.0));
        let none = |_: Vec3, _: Vec3| false;
        p.crouch(&w, &none, true);
        for _ in 0..60 {
            p.step(&w, dmf(0.0, 0.0, 20.0), false, 1.0 / 60.0);
        }
        assert!(p.pos.z > 45.0 * DM && p.pos.z < 52.0 * DM, "crouched under the roof: {}", p.pos);
        p.crouch(&w, &none, false);
        assert!(p.crouching, "no room to stand up");
        for _ in 0..120 {
            p.step(&w, dmf(0.0, 0.0, 20.0), false, 1.0 / 60.0);
        }
        p.crouch(&w, &none, false);
        assert!(!p.crouching, "out in the open it stands up: {}", p.pos);
        // standing, the roof stops it
        let p = {
            let mut p = Player::new(dmf(20.5, 10.0, 30.0));
            for _ in 0..120 {
                p.step(&w, dmf(0.0, 0.0, 20.0), false, 1.0 / 60.0);
            }
            p
        };
        assert!(p.pos.z + HALF_W <= 40.0 * DM + 1e-3, "standing it bumps into the roof: {}", p.pos);
    }

    /// 10 cm steps are climbed automatically; a 1 m ledge is not.
    #[test]
    fn steps_and_ledges() {
        let mut w = arena();
        w.apply_edit(3, EditShape::Box { min: dm(50, 10, 0), max: dm(54, 40, 96) }, AIR);
        for i in 0..4 {
            w.apply_edit(10 + i, EditShape::Box { min: dm(30 + i as i32 * 4, 10, 0), max: dm(96, 11 + i as i32, 96) }, DIRT);
        }
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 2.0);
        assert!(p.pos.x > 50.0 * DM && p.pos.y >= 14.0 * DM - 1e-3, "pos {}", p.pos);
        w.apply_edit(20, EditShape::Box { min: dm(70, 14, 0), max: dm(96, 24, 96) }, STONE);
        let p = walk(&w, dmf(20.5, 10.0, 48.0), 3.0);
        assert!(p.pos.x + HALF_W <= 70.0 * DM + 1e-3, "pos {}", p.pos);
    }
}
