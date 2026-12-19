//! What a hard collision breaks.
//!
//! A contact that closes faster than [`crate::physics::IMPACT_SPEED_MS`]
//! takes energy out of the motion (half the contact impulse times the
//! closing speed). That energy is shared between the two sides, the weaker
//! one taking more, and crushes material where they met: the volume it pays
//! for at the material's [`crate::material::toughness`]. A
//! [`crate::material::brittle`] material also cracks around the crushed
//! spot, along the faces of a cell pattern, so that a block of stone
//! dropped from high up lands in pieces and a wall hit by something heavy
//! comes down in lumps. What only dents (soil, wood) keeps its shape around
//! the dent.
//!
//! Everything here is a pure function of the cells and the hit, so the
//! simulation stays deterministic and nothing new is kept between ticks.

use crate::material::{blocks_ray, brittle, toughness};
use crate::world::MaterialId;
use glam::{IVec3, Vec3};

/// Less crushed volume than this (m³, a ball 9 cm across) leaves no mark.
pub const MIN_CRUSH_M3: f32 = 4e-4;
/// The largest crushed ball, metres.
pub const MAX_CRUSH_M: f32 = 0.5;
/// Cracks reach this many crush radii from the blow, and never further
/// than [`MAX_CRACK_M`].
pub const CRACK_REACH: f32 = 3.0;
pub const MAX_CRACK_M: f32 = 1.0;

/// A hard contact as the game sees it: for a thud, dust, a camera shake.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blow {
    /// Where, global cells.
    pub at: Vec3,
    /// Energy the contact took, J.
    pub energy: f32,
    /// What was hit there (the terrain's or the other body's material).
    pub material: MaterialId,
    /// Cells it broke out of the terrain and out of bodies.
    pub broken: u32,
}

/// How the energy of a blow is spent on one side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Damage {
    /// Radius of the crushed ball, cells; 0 for none.
    pub crush: f32,
    /// Radius out to which the material cracks, cells; 0 for none.
    pub crack: f32,
    /// Distance between crack faces, cells.
    pub spacing: i32,
    /// The toughness the radius was worked out for, J/m³.
    pub toughness: f32,
}

impl Damage {
    pub const NONE: Self = Self { crush: 0.0, crack: 0.0, spacing: 1, toughness: f32::INFINITY };

    /// What `energy` (J) does to material `m`.
    pub fn of(energy: f32, m: MaterialId) -> Self {
        let g = toughness(m);
        if !g.is_finite() || !energy.is_finite() || energy <= 0.0 {
            return Self::NONE;
        }
        let volume = energy / g;
        if volume < MIN_CRUSH_M3 {
            return Self::NONE;
        }
        let cm = crate::body::cell_m();
        let r = (volume * 3.0 / (4.0 * std::f32::consts::PI)).cbrt().min(MAX_CRUSH_M);
        let crack = if brittle(m) { (r * CRACK_REACH).min(MAX_CRACK_M) } else { 0.0 };
        // pieces of 15 to 40 cm, larger for a heavier blow
        let spacing = (r * 1.5).clamp(0.15, 0.4);
        Self { crush: r / cm, crack: crack / cm, spacing: ((spacing / cm).round() as i32).max(2), toughness: g }
    }

    pub fn is_none(&self) -> bool {
        self.crush <= 0.0
    }
}

/// The shares of a blow's energy that the two sides of materials `a` and
/// `b` take: the weaker one more, an unbreakable one nothing.
pub fn shares(a: MaterialId, b: MaterialId) -> (f32, f32) {
    let (ga, gb) = (toughness(a), toughness(b));
    match (ga.is_finite(), gb.is_finite()) {
        (false, false) => (0.0, 0.0),
        (true, false) => (1.0, 0.0),
        (false, true) => (0.0, 1.0),
        (true, true) => (gb / (ga + gb), ga / (ga + gb)),
    }
}

/// Energy it took to break these cells, J.
pub fn spent(cells: &[(IVec3, MaterialId)]) -> f32 {
    let cm = crate::body::cell_m();
    cells.iter().map(|c| toughness(c.1)).filter(|g| g.is_finite()).sum::<f32>() * cm * cm * cm
}

fn hash3(seed: u32, p: IVec3) -> u32 {
    crate::rng::hash2(crate::rng::hash2(seed, p.x, p.y), p.z, 0x1f3d)
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// The cells a blow breaks out of a grid read through `get`, in (z, y, x)
/// order: those in the crushed ball round `centre` (cells; a tougher
/// material than the damage was worked out for gives way less far, the
/// edge ragged by a hash of `seed`), and those on the crack faces round it.
/// Only cells in `lo..=hi` are looked at.
///
/// Finer than 10 cm the break is worked out on the 10 cm grid the physics
/// collides on, and whole blocks of it go: a crack thinner than that
/// would leave pieces the colliders cannot tell apart.
pub fn broken_cells(get: impl Fn(IVec3) -> MaterialId, centre: Vec3, d: &Damage, seed: u32, lo: IVec3, hi: IVec3) -> Vec<(IVec3, MaterialId)> {
    let r = crate::res();
    if r <= 1 || d.is_none() {
        return broken_grid(get, centre, d, seed, lo, hi);
    }
    let (rv, rf) = (IVec3::splat(r), r as f32);
    // a block is of the material at its middle, or of any cell in it
    let block = |q: IVec3| {
        let m = get(q * r + rv / 2);
        if blocks_ray(m) {
            return m;
        }
        (0..r * r * r).map(|i| get(q * r + IVec3::new(i % r, (i / r) % r, i / (r * r)))).find(|&m| blocks_ray(m)).unwrap_or(m)
    };
    let coarse = Damage { crush: d.crush / rf, crack: d.crack / rf, spacing: (d.spacing / r).max(2), toughness: d.toughness };
    let mut out = vec![];
    for (q, _) in broken_grid(block, centre / rf, &coarse, seed, lo.div_euclid(rv), hi.div_euclid(rv)) {
        for i in 0..r * r * r {
            let c = q * r + IVec3::new(i % r, (i / r) % r, i / (r * r));
            let m = get(c);
            if c.cmpge(lo).all() && c.cmple(hi).all() && blocks_ray(m) && toughness(m).is_finite() {
                out.push((c, m));
            }
        }
    }
    out.sort_unstable_by_key(|c| (c.0.z, c.0.y, c.0.x));
    out
}

fn broken_grid(get: impl Fn(IVec3) -> MaterialId, centre: Vec3, d: &Damage, seed: u32, lo: IVec3, hi: IVec3) -> Vec<(IVec3, MaterialId)> {
    let mut out = vec![];
    if d.is_none() {
        return out;
    }
    let reach = d.crush.max(d.crack);
    let a = (centre - Vec3::splat(reach)).floor().as_ivec3().max(lo);
    let b = (centre + Vec3::splat(reach)).ceil().as_ivec3().min(hi);
    if a.cmpgt(b).any() {
        return out;
    }
    // the piece each brittle cell belongs to, with a border of one cell
    let size = b - a + IVec3::splat(2);
    let s = d.spacing.max(2);
    let pieces = if d.crack > 0.0 {
        let g0 = a.div_euclid(IVec3::splat(s)) - IVec3::ONE;
        let gn = (b + IVec3::ONE).div_euclid(IVec3::splat(s)) + IVec3::ONE - g0 + IVec3::ONE;
        // one jittered point in every block of `s` cells
        let sites: Vec<Vec3> = (0..gn.x * gn.y * gn.z)
            .map(|i| {
                let g = g0 + IVec3::new(i % gn.x, (i / gn.x) % gn.y, i / (gn.x * gn.y));
                let h = hash3(seed, g);
                (g.as_vec3() + Vec3::new(unit(h), unit(h.wrapping_mul(0x9E37_79B1)), unit(h.wrapping_mul(0x85EB_CA6B)))) * s as f32
            })
            .collect();
        let mut piece = vec![0u32; (size.x * size.y * size.z) as usize];
        let limit = (d.crack + 1.5) * (d.crack + 1.5);
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    let c = a + IVec3::new(x, y, z);
                    let p = c.as_vec3() + Vec3::splat(0.5);
                    if (p - centre).length_squared() > limit || c.cmpgt(hi).any() || !brittle(get(c)) {
                        continue;
                    }
                    let g = c.div_euclid(IVec3::splat(s)) - g0;
                    let (mut best, mut near) = (0u32, f32::MAX);
                    for k in 0..27 {
                        let q = g + IVec3::new(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
                        let i = q.x + gn.x * (q.y + gn.y * q.z);
                        let dist = (sites[i as usize] - p).length_squared();
                        if dist < near {
                            (best, near) = (i as u32 + 1, dist);
                        }
                    }
                    piece[(x + size.x * (y + size.y * z)) as usize] = best;
                }
            }
        }
        piece
    } else {
        vec![]
    };
    let at = |l: IVec3| pieces[(l.x + size.x * (l.y + size.y * l.z)) as usize];
    let (crush2, crack2) = (d.crush * d.crush, d.crack * d.crack);
    for z in a.z..=b.z {
        for y in a.y..=b.y {
            for x in a.x..=b.x {
                let c = IVec3::new(x, y, z);
                let dist2 = (c.as_vec3() + Vec3::splat(0.5) - centre).length_squared();
                if dist2 > crush2.max(crack2) {
                    continue;
                }
                let m = get(c);
                if !blocks_ray(m) {
                    continue;
                }
                let g = toughness(m);
                if !g.is_finite() {
                    continue;
                }
                // the same energy crushes less of a tougher material
                let k = (d.toughness / g).cbrt().min(1.25) * (0.85 + 0.3 * unit(hash3(seed ^ 0x51ed, c)));
                let crushed = dist2 <= crush2 * k * k;
                let cracked = !crushed && dist2 <= crack2 && {
                    let l = c - a;
                    let own = at(l);
                    own != 0
                        && [IVec3::X, IVec3::Y, IVec3::Z].iter().any(|&n| {
                            let other = at(l + n);
                            other != 0 && other != own
                        })
                };
                if crushed || cracked {
                    out.push((c, m));
                }
            }
        }
    }
    out
}

impl crate::body::VoxelBody {
    /// The material of the solid cell nearest to the world point `at`
    /// (cells), looking `reach` cells each way.
    pub fn material_near(&self, at: Vec3, reach: i32) -> Option<MaterialId> {
        let c = self.to_local(at).floor().as_ivec3();
        let mut best: Option<(i32, MaterialId)> = None;
        for z in -reach..=reach {
            for y in -reach..=reach {
                for x in -reach..=reach {
                    let d = IVec3::new(x, y, z);
                    let m = self.get(c + d);
                    if blocks_ray(m) && best.is_none_or(|(n, _)| d.length_squared() < n) {
                        best = Some((d.length_squared(), m));
                    }
                }
            }
        }
        best.map(|b| b.1)
    }

    /// Break the cells a blow of damage `d` round the world point `centre`
    /// (cells) takes out of this body; returns them (local cell, material)
    /// for [`crate::body::VoxelBody::rebuild_after_carve`].
    pub fn shatter(&mut self, centre: Vec3, d: &Damage, seed: u32) -> Vec<(IVec3, MaterialId)> {
        let local = self.to_local(centre);
        let gone = broken_cells(|c| self.get(c), local, d, seed, IVec3::ZERO, self.dims - IVec3::ONE);
        for &(c, _) in &gone {
            self.cells.set(c, crate::world::AIR);
        }
        self.solid -= gone.len();
        gone
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::*;

    #[test]
    fn the_weaker_side_takes_more_of_a_blow_and_what_never_breaks_takes_none() {
        let (stone, dirt) = shares(STONE, DIRT);
        assert!(dirt > 0.8 && (stone + dirt - 1.0).abs() < 1e-6, "{stone} {dirt}");
        assert_eq!(shares(STONE, AIR), (1.0, 0.0));
        let (a, b) = shares(BRICK, BRICK);
        assert_eq!(a, b);
    }

    #[test]
    fn a_light_blow_leaves_no_mark_and_a_heavy_one_cracks_stone_but_only_dents_wood() {
        assert!(Damage::of(50.0, STONE).is_none());
        let stone = Damage::of(5000.0, STONE);
        assert!(stone.crush > 0.0 && stone.crack > stone.crush, "{stone:?}");
        let wood = Damage::of(5000.0, PLANKS);
        assert!(wood.crush > 0.0 && wood.crush < stone.crush && wood.crack == 0.0, "{wood:?}");
        assert!(Damage::of(1e9, AIR).is_none());
    }

    #[test]
    fn cracks_cut_a_solid_block_into_separate_pieces() {
        let d = Damage { crush: 1.0, crack: 12.0, spacing: 6, toughness: toughness(STONE) };
        let (lo, hi) = (IVec3::ZERO, IVec3::splat(23));
        let centre = Vec3::splat(12.0);
        let gone = broken_cells(|_| STONE, centre, &d, 7, lo, hi);
        assert!(!gone.is_empty());
        // in order, and no more than a third of the block is lost to cracks
        assert!(gone.windows(2).all(|w| (w[0].0.z, w[0].0.y, w[0].0.x) < (w[1].0.z, w[1].0.y, w[1].0.x)));
        assert!(gone.len() < 24 * 24 * 24 / 3, "{}", gone.len());
        // what is left falls into several parts
        let cells: Vec<(IVec3, MaterialId)> = (0..24 * 24 * 24)
            .map(|i| IVec3::new(i % 24, (i / 24) % 24, i / 576))
            .filter(|c| gone.binary_search_by_key(&(c.z, c.y, c.x), |g| (g.0.z, g.0.y, g.0.x)).is_err())
            .map(|c| (c, STONE))
            .collect();
        let body = crate::body::VoxelBody::from_world_cells(1, &cells);
        let parts = body.components();
        assert!(parts.len() >= 4, "{} parts", parts.len());
        // the same blow breaks the same cells
        assert_eq!(gone, broken_cells(|_| STONE, centre, &d, 7, lo, hi));
        assert_ne!(gone, broken_cells(|_| STONE, centre, &d, 8, lo, hi));
    }

    #[test]
    fn wood_in_the_way_of_a_crack_is_left_whole() {
        let d = Damage { crush: 0.0001, crack: 10.0, spacing: 5, toughness: toughness(STONE) };
        let gone = broken_cells(|c| if c.x < 8 { PLANKS } else { STONE }, Vec3::new(8.0, 8.0, 8.0), &d, 3, IVec3::ZERO, IVec3::splat(15));
        assert!(gone.iter().any(|c| c.1 == STONE));
        assert!(gone.iter().all(|c| c.1 != PLANKS || (c.0.as_vec3() + Vec3::splat(0.5) - Vec3::splat(8.0)).length() < 1.0));
    }

    use crate::sim::Sim;
    use crate::world::{EditShape, World};

    /// 2x4x2 chunks with a stone floor 4 cells thick.
    fn floor() -> World {
        let mut w = World::with_chunks(IVec3::new(2, 4, 2));
        w.apply_edit(1, EditShape::Box { min: IVec3::ZERO, max: IVec3::new(64, 4, 64) }, STONE);
        w
    }

    fn block(m: MaterialId, at: IVec3, size: IVec3) -> crate::body::VoxelBody {
        let cells: Vec<(IVec3, MaterialId)> =
            (0..size.x * size.y * size.z).map(|i| (at + IVec3::new(i % size.x, (i / size.x) % size.y, i / (size.x * size.y)), m)).collect();
        crate::body::VoxelBody::from_world_cells(0, &cells)
    }

    /// Drop a block of `m`, `size` cells a side, from `height` cells above
    /// the floor; returns the simulation two seconds after it lands.
    fn drop_block(m: MaterialId, size: i32, height: i32) -> Sim {
        let mut sim = Sim::new(floor());
        sim.spawn_body(block(m, IVec3::new(30, 4 + height, 30), IVec3::splat(size)));
        let fall = ((2.0 * height as f32 * 0.1 / 9.81).sqrt() * 60.0) as usize;
        for _ in 0..fall + 120 {
            sim.step();
        }
        sim
    }

    #[test]
    fn a_stone_block_survives_a_short_drop_and_breaks_up_after_a_long_one() {
        let low = drop_block(STONE, 3, 8);
        assert_eq!(low.bodies.len(), 1);
        assert_eq!(low.bodies[0].solid, 27, "a drop of 80 cm chips nothing");
        assert_eq!(low.world.material_counts()[&STONE], 64 * 64 * 4);
        let high = drop_block(STONE, 6, 110);
        let left: usize = high.bodies.iter().map(|b| b.solid).sum();
        assert!(high.bodies.len() >= 2, "{} bodies, {left} cells", high.bodies.len());
        assert!(left < 216 && left > 60, "{left}");
        assert!(high.counters.body_cells_dug > 0);
        assert!(high.world.material_counts()[&STONE] < 64 * 64 * 4, "the floor is chipped too");
    }

    #[test]
    fn a_wooden_crate_lands_whole_where_stone_broke() {
        let sim = drop_block(PLANKS, 6, 110);
        // (the floor may have lost a lump under it)
        let crate_ = sim.bodies.iter().map(|b| b.solid).max().unwrap();
        assert!(crate_ >= 200, "{crate_}");
    }

    #[test]
    fn a_hard_landing_is_reported_and_a_soft_one_is_not() {
        let mut sim = Sim::new(floor());
        sim.spawn_body(block(STONE, IVec3::new(30, 54, 30), IVec3::splat(3)));
        let mut blows = vec![];
        for _ in 0..90 {
            sim.step();
            blows.extend(sim.blows.iter().copied());
        }
        assert!(!blows.is_empty());
        assert!(blows[0].energy > 1000.0 && blows[0].material == STONE, "{:?}", blows[0]);
        assert!((blows[0].at.y - 4.0).abs() < 1.0, "{:?}", blows[0]);
        let mut sim = Sim::new(floor());
        sim.spawn_body(block(STONE, IVec3::new(30, 6, 30), IVec3::splat(3)));
        for _ in 0..90 {
            sim.step();
            assert!(sim.blows.is_empty());
        }
    }

    #[test]
    fn something_heavy_goes_through_a_thin_wall_and_stops_at_a_thick_one() {
        let run = |thick: i32| {
            let mut w = floor();
            w.apply_edit(2, EditShape::Box { min: IVec3::new(40, 4, 10), max: IVec3::new(40 + thick, 30, 54) }, BRICK);
            let mut sim = Sim::new(w);
            let mut b = block(STONE, IVec3::new(20, 12, 28), IVec3::splat(5));
            b.linvel = Vec3::new(14.0, 1.5, 0.0);
            sim.spawn_body(b);
            for _ in 0..45 {
                sim.step();
            }
            let far = sim.bodies.iter().map(|b| b.com_world().x).fold(f32::MIN, f32::max);
            (far, sim.world.material_counts().get(&BRICK).copied().unwrap_or(0))
        };
        let (far, bricks) = run(1);
        assert!(far > 48.0, "it came out the other side: {far}");
        assert!(bricks < 26 * 44, "{bricks}");
        let (far, bricks) = run(12);
        assert!(far < 44.0, "it did not pass 1.2 m of brick: {far}");
        assert!(bricks < 12 * 26 * 44, "but left a dent: {bricks}");
    }

    #[test]
    fn breaking_is_the_same_every_time() {
        let (a, b) = (drop_block(STONE, 6, 110), drop_block(STONE, 6, 110));
        assert_eq!(a.digest(), b.digest());
        assert_eq!(a.bodies.len(), b.bodies.len());
    }

    #[test]
    fn a_world_under_the_old_rule_breaks_nothing() {
        let mut sim = Sim::new(floor());
        sim.support_rev = 6;
        sim.spawn_body(block(STONE, IVec3::new(30, 114, 30), IVec3::splat(3)));
        for _ in 0..240 {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 1);
        assert_eq!(sim.bodies[0].solid, 27);
        assert_eq!(sim.world.material_counts()[&STONE], 64 * 64 * 4);
    }
}
