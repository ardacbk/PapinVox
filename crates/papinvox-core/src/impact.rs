//! What a hard collision breaks.
//!
//! A contact loses the kinetic energy of its normal motion. The weaker
//! side takes the larger share. Hardness sets the volume that can be
//! crushed. Brittle stone fractures into lumps, masonry parts along
//! courses, fibres part along the grain and cracks travel within the
//! connected sheet of glass they started in.
//!
//! These functions use the material grid, contact and seed only.
mod fibre;
mod front;
mod lumps;
mod pane;
use crate::bits::{and, any, less, or, Bits, ALL, NONE};
use crate::body_cells::BodyCells;
use crate::material::{blocks_ray, fracture, toughness, Fracture};
use crate::rng::unit;
use crate::world::{Brick, Cells, MaterialId, World, AIR, BRICK, CELLS_PER_BRICK};
use crate::VOXEL_M;
use glam::{IVec3, Vec3};

/// Less crushed volume than this (m³, a ball 9 cm across) leaves no mark.
pub const MIN_CRUSH_M3: f32 = 4e-4;
/// The largest crushed ball, metres.
pub const MAX_CRUSH_M: f32 = 0.5;
/// Cracks reach this many crush radii from the blow, and never further
/// than [`MAX_CRACK_M`].
pub const CRACK_REACH: f32 = 3.0;
pub const MAX_CRACK_M: f32 = 1.0;
/// Wood splits along its grain only when the crushed ball is at least
/// this large, metres; a lighter blow dents it.
pub const SPLIT_FROM_M: f32 = 0.1;

/// Thickness of material crushed as a brittle fracture advances.
const PROCESS_ZONE_M: f32 = 0.01;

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
    /// The way the material hit breaks; only material that breaks the
    /// same way cracks with it.
    pub style: Fracture,
    /// The way the blow went, a unit vector in the frame of the cells: the
    /// spokes of shattered glass stand round it.
    pub axis: Vec3,
}

impl Damage {
    pub const NONE: Self = Self { crush: 0.0, crack: 0.0, spacing: 1, toughness: f32::INFINITY, style: Fracture::Dent, axis: Vec3::Y };

    /// What `energy` (J) of a blow going along `axis` does to material `m`,
    /// each material breaking its own way ([`crate::material::fracture`]):
    /// stone into lumps of 15 to 40 cm, glass in spokes that run four
    /// times as far, brick along courses 10 cm high, wood in splinters
    /// 7.5 cm thick along its grain (from [`SPLIT_FROM_M`]).
    pub fn of(energy: f32, m: MaterialId, axis: Vec3) -> Self {
        let toughness = toughness(m);
        let volume = energy / toughness;
        if !energy.is_finite() || volume < MIN_CRUSH_M3 {
            return Self::NONE;
        }
        let r = (volume * 3.0 / (4.0 * std::f32::consts::PI)).cbrt().min(MAX_CRUSH_M);
        // A fibre bundle loaded across the grain shares work along the
        // fibres. Its length is three times its width at the onset of
        // tearing. Equate its ellipsoidal volume to the crushed volume.
        let onset = SPLIT_FROM_M * 3.0f32.cbrt();
        let style = fracture(m);
        let splits = style == Fracture::Splinter && r > onset;
        // After fibres separate most of the remaining work opens the
        // split. Little of it goes into further indentation.
        let crush = if splits { onset + 0.08 * (r - onset) } else { r };
        let reach = |times: f32| (r * times * CRACK_REACH).min(times.min(3.0) * MAX_CRACK_M);
        let (crack, spacing) = match style {
            Fracture::Dent => (0.0, 0.1),
            Fracture::Chunks => {
                // For brittle grains a crack front needs work per unit
                // area. Model it as crushing a 1 cm layer at the same
                // resistance. Growth of a spherical front costs
                // 4 pi (R² - r²) times that surface work. At low energy
                // this arrests cracks well inside the geometric reach.
                let area = energy / (toughness * PROCESS_ZONE_M);
                (reach(1.0).min((r * r + area / (4. * std::f32::consts::PI)).sqrt()), (r * 1.5).clamp(0.15, 0.4))
            }
            Fracture::Shatter => (reach(4.0), (r * 2.0).clamp(0.1, 0.3)),
            Fracture::Courses => (reach(1.0), 0.1),
            Fracture::Splinter if splits => ((r * 2.0 * CRACK_REACH).min(1.5 * MAX_CRACK_M), 0.075),
            Fracture::Splinter => (0.0, 0.075),
        };
        Self {
            crush: crush / VOXEL_M,
            crack: crack / VOXEL_M,
            spacing: (spacing / VOXEL_M).round() as i32,
            toughness,
            style,
            axis: axis.try_normalize().unwrap_or(Vec3::Y),
        }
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
    cells.iter().map(|c| toughness(c.1)).filter(|g| g.is_finite()).sum::<f32>() * VOXEL_M.powi(3)
}

/// Fibres distribute the work of a broad landing along the grain. Use
/// the measured spread of the manifold about its centroid in m². A point
/// tool puts all its work into one local fracture.
pub(crate) fn local_work(energy: f32, m: MaterialId, spread: f32) -> f32 {
    if fracture(m) == Fracture::Splinter {
        energy / (1. + spread / SPLIT_FROM_M.powi(2))
    } else {
        energy
    }
}

impl Damage {
    /// A broad contact can shear flakes off the surface around its loaded
    /// area. A point blow only has the radial front. The crack is one voxel
    /// wide and cannot cross a gap or turn into another material. Charge
    /// each new interface by its area, including the back of a supported
    /// flake. Never spend more than crushing it would cost.
    pub(crate) fn spall(
        &self,
        world: &crate::world::World,
        loaded: &[(IVec3, MaterialId)],
        centre: Vec3,
        budget: f32,
        cells: &mut Vec<(IVec3, MaterialId)>,
    ) -> f32 {
        use crate::fasthash::FastSet;
        if budget <= 0. || loaded.len() < 2 || !matches!(self.style, Fracture::Chunks | Fracture::Courses) {
            return 0.;
        }
        let land = Land::new(world);
        let mut touched: FastSet<_> = cells.iter().map(|&(p, _)| p).collect();
        let dirs = [IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z];
        let normal = (self.axis / self.axis.abs().max_element()).trunc().as_ivec3();
        let mut flake = vec![];
        for &(p, m) in loaded {
            if fracture(m) != self.style || !toughness(m).is_finite() {
                continue;
            }
            for offset in std::iter::once(IVec3::ZERO).chain(dirs.into_iter().filter(|q| q.dot(normal) == 0)) {
                let q = p + offset;
                if (q.as_vec3() + 0.5 - centre).length_squared() > self.crack * self.crack || land.cell(q) != m || blocks_ray(land.cell(q - normal)) {
                    continue;
                }
                if touched.insert(q) {
                    flake.push((q, m));
                }
            }
        }
        let mut work = 0.;
        for &(p, m) in &flake {
            let bonds = dirs.into_iter().map(|d| p + d).filter(|q| !touched.contains(q) && blocks_ray(land.cell(*q))).count();
            work += toughness(m) * VOXEL_M * VOXEL_M * (PROCESS_ZONE_M * bonds as f32).min(VOXEL_M);
            if work > budget {
                return 0.;
            }
        }
        if !flake.is_empty() {
            cells.extend(flake);
            cells.sort_unstable_by_key(|(p, _)| (p.z, p.y, p.x));
        }
        work
    }
}

fn hash3(seed: u32, p: IVec3) -> u32 {
    crate::rng::hash2(crate::rng::hash2(seed, p.x, p.y), p.z, 0x1f3d)
}

/// What a blow falls on: the land, a body, or anything that can say what each
/// of its cells is.
pub trait Matter {
    fn cell(&self, c: IVec3) -> MaterialId;

    /// Reads the cells of the brick at a place (bricks) into what it is given,
    /// on any thread. False if they are all air.
    fn bricks(&self) -> impl Fn(IVec3, &mut [MaterialId; CELLS_PER_BRICK]) -> bool + Sync;
}

impl<F: Fn(IVec3) -> MaterialId + Sync> Matter for F {
    fn cell(&self, c: IVec3) -> MaterialId {
        self(c)
    }

    fn bricks(&self) -> impl Fn(IVec3, &mut [MaterialId; CELLS_PER_BRICK]) -> bool + Sync {
        |b, out| {
            for (i, m) in (0..).zip(out.iter_mut()) {
                *m = self(b * BRICK + IVec3::new(i % BRICK, i / BRICK % BRICK, i / (BRICK * BRICK)));
            }
            true
        }
    }
}

/// The land, read a cell or a brick at a time.
pub(crate) struct Land<'a> {
    world: &'a World,
    cells: std::cell::RefCell<Cells<'a>>,
}

impl<'a> Land<'a> {
    pub(crate) fn new(world: &'a World) -> Self {
        Self { world, cells: Cells::new(world).into() }
    }
}

impl Matter for Land<'_> {
    fn cell(&self, c: IVec3) -> MaterialId {
        self.cells.borrow_mut().material(c)
    }

    fn bricks(&self) -> impl Fn(IVec3, &mut [MaterialId; CELLS_PER_BRICK]) -> bool + Sync {
        let world = self.world;
        move |b, out| {
            let Some(brick) = world.brick(b).filter(|k| **k != Brick::Empty) else { return false };
            *out = brick.cells_of(&ALL);
            true
        }
    }
}

/// The cells of a body.
struct Flesh<'a>(&'a BodyCells);

impl Matter for Flesh<'_> {
    fn cell(&self, c: IVec3) -> MaterialId {
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(self.0.dims()).any() {
            return AIR;
        }
        self.0.get(c)
    }

    fn bricks(&self) -> impl Fn(IVec3, &mut [MaterialId; CELLS_PER_BRICK]) -> bool + Sync {
        |b, out| {
            let o = b * BRICK;
            if o.cmplt(IVec3::ZERO).any() || o.cmpge(self.0.dims()).any() {
                return false;
            }
            let Some(cells) = self.0.brick(o) else { return false };
            *out = *cells;
            true
        }
    }
}

/// The cells a blow breaks out of `matter`, in (z, y, x) order: those in
/// the crushed ball round `centre` (cells; a tougher
/// material than the damage was worked out for gives way less far, the
/// edge ragged by a hash of `seed`), and those on the crack faces round it.
/// Only cells in `lo..=hi` are looked at. A blow stays in the connected
/// material it lands on: another object across a gap needs its own.
pub fn broken_cells(matter: impl Matter, centre: Vec3, d: &Damage, seed: u32, lo: IVec3, hi: IVec3) -> Vec<(IVec3, MaterialId)> {
    if d.is_none() {
        return vec![];
    }
    // A pane has its own connected, two-dimensional front.
    if d.style == Fracture::Shatter {
        return pane::shatter(|c| matter.cell(c), centre, d, seed, lo, hi);
    }
    let Some(region) = front::Region::at(&matter, centre, d, lo, hi) else {
        return vec![];
    };
    match region.grain {
        Some(grain) => fibre::split(&region, centre, d, seed, grain),
        None => crushed_and_cracked(&region, centre, d, seed),
    }
}

/// How far the crushed ball reaches in the cell `c` of material `m`, as a
/// part of [`Damage::crush`]: the same energy crushes less of a tougher
/// material, and the edge is ragged.
fn give(d: &Damage, m: MaterialId, seed: u32, c: IVec3) -> f32 {
    (d.toughness / toughness(m)).cbrt().min(1.25) * (0.85 + 0.3 * unit(hash3(seed ^ 0x51ed, c)))
}

/// Soil dents, stone comes apart into lumps and brick along its joints.
fn crushed_and_cracked(region: &front::Region, centre: Vec3, d: &Damage, seed: u32) -> Vec<(IVec3, MaterialId)> {
    let lumps = (d.style == Fracture::Chunks).then(|| lumps::Lumps::new(region, centre, d, seed));
    let crack2 = d.crack * d.crack;
    let all: Vec<usize> = (0..region.bricks.len()).collect();
    let gone = crate::crew::batches(&all, |some| {
        let of = |&i: &usize| {
            let held = &region.bricks[i];
            let near = and(&held.joined, &front::ball(held.at, centre, crack2));
            let cracked = match &lumps {
                _ if !any(&near) => NONE,
                Some(lumps) => and(&near, &lumps.faces(region, i)),
                None if d.style == Fracture::Courses => and(&near, &joints(held.at, d.spacing)),
                None => NONE,
            };
            or(&cracked, &less(&crushed(held, centre, d, seed), &cracked))
        };
        some.iter().map(of).collect::<Vec<Bits>>()
    });
    region.cells(&gone.concat())
}

/// What of a brick is in the crushed ball.
fn crushed(held: &front::Held, centre: Vec3, d: &Damage, seed: u32) -> Bits {
    let crush2 = d.crush * d.crush;
    // (nothing gives further than this, see `give`)
    let mut may = and(&held.joined, &front::ball(held.at, centre, crush2 * 2.1));
    if !any(&may) {
        return NONE;
    }
    for (m, own) in crate::bits::kinds(&held.cells) {
        // only the ragged edge has to be looked at by the cell
        let k = (d.toughness / toughness(m)).cbrt().min(1.25);
        let [sure, most] = [0.84 * k, 1.16 * k].map(|r| crush2 * r * r);
        let own = and(&may, &own);
        may = less(&may, &own);
        let inside = and(&own, &front::ball(held.at, centre, sure));
        may = or(&may, &inside);
        for l in crate::bits::cells(less(&and(&own, &front::ball(held.at, centre, most)), &inside)) {
            let c = held.at * BRICK + l;
            let dist2 = (c.as_vec3() + Vec3::splat(0.5) - centre).length_squared();
            if dist2 <= crush2 * give(d, m, seed, c).powi(2) {
                may[l.z as usize] |= 1 << (l.x + BRICK * l.y);
            }
        }
    }
    may
}

/// The joints of brickwork in the brick at `b`: blocks of two courses of `s`
/// cells long, every other course half a block on.
fn joints(b: IVec3, s: i32) -> Bits {
    let o = b * BRICK;
    let ends = |at: i32, shift: i32| (at + shift + 1).rem_euclid(2 * s) == 0;
    let rows: [[u64; 2]; BRICK as usize] = std::array::from_fn(|y| {
        let y = o.y + y as i32;
        if (y + 1).rem_euclid(s) == 0 {
            return [0xFF; 2];
        }
        let shift = y.div_euclid(s).rem_euclid(2) * s;
        // (where z is at the end of a block all of the row is, else every end)
        [(0..BRICK).fold(0, |all, x| all | u64::from(ends(o.x + x, shift)) << x), 0xFF]
    });
    std::array::from_fn(|z| {
        let row = |y: usize| {
            let y0 = o.y + y as i32;
            rows[y][usize::from(ends(o.z + z as i32, y0.div_euclid(s).rem_euclid(2) * s))]
        };
        (0..BRICK as usize).fold(0, |all, y| all | row(y) << (8 * y))
    })
}

/// The grain of the wood round `centre`, an axis (0, 1 or 2): the way a
/// post or a beam is turned, else the way the wood runs furthest, lying
/// rather than upright unless it is half as tall again as it is long
/// (boards are laid lying, trunks stand). Upright when nothing tells.
fn grain(get: &impl Fn(IVec3) -> MaterialId, centre: Vec3, a: IVec3, b: IVec3) -> usize {
    let wood = |c: IVec3| c.cmpge(a).all() && c.cmple(b).all() && fracture(get(c)) == Fracture::Splinter;
    let c0 = centre.floor().as_ivec3();
    // the nearest wood to the blow
    let mut start = None;
    'find: for reach in 0..=3 {
        for i in 0..27 {
            let c = c0 + IVec3::new(i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1) * reach;
            if wood(c) {
                start = Some(c);
                break 'find;
            }
        }
    }
    let Some(start) = start else { return 1 };
    match get(start) {
        crate::material::ids::POST => return 1,
        crate::material::ids::BEAM_X => return 0,
        crate::material::ids::BEAM_Z => return 2,
        _ => {}
    }
    let run = |axis: usize| {
        let mut n = 0;
        for dir in [1, -1] {
            let mut c = start;
            loop {
                c[axis] += dir;
                if !wood(c) {
                    break;
                }
                n += 1;
            }
        }
        n
    };
    let (x, y, z) = (run(0), run(1), run(2));
    if 2 * y >= 3 * x.max(z) {
        1
    } else if x >= z {
        0
    } else {
        2
    }
}

/// The cracks of shattered glass in the plane across the blow: spokes out
/// from it that wander and fork, and rings between neighbouring spokes.
struct Spokes {
    /// Crack segments in the plane, cells from the blow.
    lines: Vec<(glam::Vec2, glam::Vec2)>,
    /// The segments near each square of `cell` cells, `side` squares a side.
    near: Vec<Vec<u32>>,
    cell: f32,
    side: i32,
}

impl Spokes {
    fn new(d: &Damage, seed: u32) -> Self {
        use glam::Vec2;
        let step = d.spacing as f32;
        let mut n = 0u32;
        let mut rnd = || {
            n += 1;
            unit(crate::rng::hash2(seed ^ 0x5bd1, n as i32, 0x2f))
        };
        let mut lines = vec![];
        let count = 6 + (rnd() * 4.0) as usize;
        let turn = std::f32::consts::TAU / count as f32;
        // cracks still to run: from, heading, length, how often forked
        let mut ahead: Vec<(Vec2, f32, f32, u8)> =
            (0..count).map(|i| (Vec2::ZERO, (i as f32 + (rnd() - 0.5) * 0.6) * turn, d.crack * (0.55 + 0.45 * rnd()), 0)).collect();
        ahead.reverse();
        let mut main: Vec<Vec<Vec2>> = vec![];
        while let Some((from, mut heading, length, forked)) = ahead.pop() {
            let mut points = vec![from];
            let mut gone = 0.0;
            while gone < length {
                let last = *points.last().expect("a point");
                // it wanders, and now and then a crack forks off it
                heading += (rnd() - 0.5) * 0.5;
                let next = last + Vec2::from_angle(heading) * step;
                lines.push((last, next));
                points.push(next);
                gone += step;
                let left = length - gone;
                if forked < 2 && points.len() > 2 && left > step && rnd() < 0.4 {
                    let aside = if rnd() < 0.5 { 1.0 } else { -1.0 } * (0.4 + 0.4 * rnd());
                    ahead.push((next, heading + aside, left * (0.5 + 0.5 * rnd()), forked + 1));
                }
            }
            if forked == 0 {
                main.push(points);
            }
        }
        // rings: here and there a crack from one spoke across to the next
        for i in 0..count {
            let (p, q) = (&main[i], &main[(i + 1) % count]);
            for k in 2..p.len().min(q.len()) {
                if rnd() < 0.3 {
                    lines.push((p[k], q[k]));
                }
            }
        }
        let cell = step * 2.0;
        let half = (d.crack * 1.5 / cell).ceil() as i32 + 2;
        let side = 2 * half;
        let mut near = vec![vec![]; (side * side) as usize];
        for (i, (p, q)) in lines.iter().enumerate() {
            let lo = ((p.min(*q) - Vec2::splat(1.0)) / cell).floor().as_ivec2() + half;
            let hi = ((p.max(*q) + Vec2::splat(1.0)) / cell).floor().as_ivec2() + half;
            for y in lo.y.max(0)..=hi.y.min(side - 1) {
                for x in lo.x.max(0)..=hi.x.min(side - 1) {
                    near[(x + side * y) as usize].push(i as u32);
                }
            }
        }
        Self { lines, near, cell, side }
    }

    /// Is the cell whose middle is `p` cells from the blow on a crack? The
    /// cells of a crack touch at least corner to corner, so that no face
    /// of a cell leads across it.
    fn on_crack(&self, p: glam::Vec2) -> bool {
        let q = (p / self.cell).floor().as_ivec2() + self.side / 2;
        if q.cmplt(glam::IVec2::ZERO).any() || q.cmpge(glam::IVec2::splat(self.side)).any() {
            return false;
        }
        self.near[(q.x + self.side * q.y) as usize].iter().any(|&i| {
            let (a, b) = self.lines[i as usize];
            let length = (b - a).length().max(1e-3);
            let dir = (b - a) / length;
            let along = (p - a).dot(dir);
            // a little past both ends, so that it meets the next piece
            (-0.75..=length + 0.75).contains(&along) && (p - a).perp_dot(dir).abs() <= 0.5 * dir.abs().max_element() + 0.01
        })
    }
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
        let d = &Damage { axis: self.rot.inverse() * d.axis, ..*d };
        let gone = broken_cells(Flesh(&self.cells), local, d, seed, IVec3::ZERO, self.dims - IVec3::ONE);
        self.take_cells(&gone);
        gone
    }
}

#[cfg(test)]
mod tests {
    use super::{AIR, *};
    use crate::material::ids::BRICK;
    use crate::material::ids::*;
    use crate::scene::{self, dm, dmf};
    use crate::RES;

    /// Cells of a cubic decimetre.
    const DM3: usize = (RES * RES * RES) as usize;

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
        assert!(Damage::of(50.0, STONE, Vec3::Y).is_none());
        let stone = Damage::of(5000.0, STONE, Vec3::Y);
        assert!(stone.crush > 0.0 && stone.crack > stone.crush, "{stone:?}");
        let plank = Damage::of(3000.0, PLANKS, Vec3::Y);
        assert!(plank.crush > stone.crush && plank.crack == 0.0, "{plank:?}");
        assert_eq!(plank.toughness, toughness(PLANKS));
        assert!(Damage::of(1e9, AIR, Vec3::Y).is_none());
    }

    #[test]
    fn cracks_cut_a_solid_block_into_separate_pieces() {
        let d = Damage { crush: 1.0, crack: 12.0, spacing: 6, toughness: toughness(STONE), ..Damage::of(1e5, STONE, Vec3::Y) };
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
        let d = Damage { crush: 0.0001, crack: 10.0, spacing: 5, toughness: toughness(STONE), ..Damage::of(1e5, STONE, Vec3::Y) };
        let gone = broken_cells(|c: IVec3| if c.x < 8 { PLANKS } else { STONE }, Vec3::new(8.0, 8.0, 8.0), &d, 3, IVec3::ZERO, IVec3::splat(15));
        assert!(gone.iter().any(|c| c.1 == STONE));
        assert!(gone.iter().all(|c| c.1 != PLANKS || (c.0.as_vec3() + Vec3::splat(0.5) - Vec3::splat(8.0)).length() < 1.0));
    }

    use crate::sim::Sim;
    use crate::world::{EditShape, World};

    /// 6.4 m wide with a stone floor 0.4 m thick.
    fn floor() -> World {
        let mut w = World::with_chunks(dm(2, 4, 2));
        w.apply_edit(1, EditShape::Box { min: IVec3::ZERO, max: dm(64, 4, 64) }, STONE);
        w
    }

    fn block(m: MaterialId, at: IVec3, size: IVec3) -> crate::body::VoxelBody {
        let cells: Vec<_> = scene::block(size, m).iter().map(|c| (at + c.0, m)).collect();
        crate::body::VoxelBody::from_world_cells(0, &cells)
    }

    /// Drop a block of `m`, `size` dm a side, from `height` dm above
    /// the floor; returns the simulation two seconds after it lands.
    fn drop_block(m: MaterialId, size: i32, height: i32) -> Sim {
        let mut sim = Sim::new(floor());
        sim.spawn_body(block(m, dm(30, 4 + height, 30), dm(size, size, size)));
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
        assert_eq!(low.bodies[0].solid, 27 * DM3, "a drop of 80 cm chips nothing");
        assert_eq!(low.world.material_counts()[&STONE], (64 * 64 * 4 * DM3) as u64);
        let high = drop_block(STONE, 6, 110);
        let left: usize = high.bodies.iter().map(|b| b.solid).sum();
        assert!(high.bodies.len() >= 2, "{} bodies, {left} cells", high.bodies.len());
        assert!(left < 216 * DM3 && left > 60 * DM3, "{left}");
        assert!(high.counters.body_cells_dug > 0);
        assert!(high.world.material_counts()[&STONE] < (64 * 64 * 4 * DM3) as u64, "the floor is chipped too");
    }

    #[test]
    fn a_wooden_crate_lands_whole_where_stone_broke() {
        let sim = drop_block(PLANKS, 6, 110);
        // (the floor may have lost a lump under it)
        let crate_ = sim.bodies.iter().map(|b| b.solid).max().unwrap();
        assert!(crate_ >= 200 * DM3, "{crate_}");
    }

    #[test]
    fn a_hard_landing_is_reported_and_a_soft_one_is_not() {
        let mut sim = Sim::new(floor());
        sim.spawn_body(block(STONE, dm(30, 54, 30), dm(3, 3, 3)));
        let mut blows = vec![];
        for _ in 0..90 {
            sim.step();
            blows.extend(sim.blows.iter().copied());
        }
        assert!(!blows.is_empty());
        assert!(blows[0].energy > 1000.0 && blows[0].material == STONE, "{:?}", blows[0]);
        assert!((blows[0].at.y / RES as f32 - 4.0).abs() < 1.0, "{:?}", blows[0]);
        let mut sim = Sim::new(floor());
        sim.spawn_body(block(STONE, dm(30, 6, 30), dm(3, 3, 3)));
        for _ in 0..90 {
            sim.step();
            assert!(sim.blows.is_empty());
        }
    }

    #[test]
    fn a_surface_flake_costs_work_on_all_new_faces() {
        let p = IVec3::new(20, 45, 18);
        let blow = Damage::of(20000., BRICK, Vec3::X);
        let centre = p.as_vec3() + Vec3::new(0., 1., 0.5);
        let loaded = [(p, BRICK), (p + IVec3::Y, BRICK)];
        let run = |depth, budget| {
            let mut w = floor();
            w.apply_edit(2, EditShape::Box { min: IVec3::new(20, 32, 10), max: IVec3::new(20 + depth, 60, 30) }, BRICK);
            let mut cells = vec![];
            let work = blow.spall(&w, &loaded, centre, budget, &mut cells);
            assert!(cells.windows(2).all(|ab| {
                let k = |x: IVec3| (x.z, x.y, x.x);
                k(ab[0].0) < k(ab[1].0)
            }));
            assert!(cells.iter().all(|&(q, m)| q.x == p.x && m == BRICK));
            (work, cells)
        };
        let (thin, cells) = run(1, 20000.);
        let (backed, others) = run(2, 20000.);
        assert_eq!(cells, others);
        assert!(thin > 0. && thin < backed);
        // a flake is never dearer than crushing it
        let crushed = cells.len() as f32 * VOXEL_M.powi(3) * toughness(BRICK);
        assert!(backed <= crushed * 1.0001, "{backed} of {crushed}");
        assert_eq!(run(2, thin), (0., vec![]));
    }

    #[test]
    fn something_heavy_goes_through_a_thin_wall_and_stops_at_a_thick_one() {
        let run = |thick: i32| {
            let mut w = floor();
            w.apply_edit(2, EditShape::Box { min: dm(40, 4, 10), max: dm(40 + thick, 30, 54) }, BRICK);
            let mut sim = Sim::new(w);
            let mut b = block(STONE, dm(20, 12, 28), dm(5, 5, 5));
            b.linvel = Vec3::new(14.0, 1.5, 0.0);
            sim.spawn_body(b);
            let mut impacts = 0;
            for _ in 0..45 {
                sim.step();
                // The struck collider can have been split or removed by now.
                // Contacts must still describe the step that just finished.
                impacts += sim.rigid.impacts().iter().filter(|hit| hit.other.is_none()).count();
            }
            assert!(impacts > 0);
            let far = sim.bodies.iter().map(|b| b.com_world().x).fold(f32::MIN, f32::max) / RES as f32;
            let projectile = sim.bodies.iter().filter(|b| b.solid_cells().any(|(_, m)| m == STONE)).max_by_key(|b| b.solid).unwrap();
            eprintln!("thickness {thick}: largest piece at {}, {} cells, farthest {far}", projectile.com_world().x / RES as f32, projectile.solid);
            (far, projectile.com_world().x / RES as f32, sim.world.material_counts().get(&BRICK).copied().unwrap_or(0) / DM3 as u64)
        };
        let (far, stone, bricks) = run(1);
        assert!(stone > 48., "the main piece of the projectile should pass through: {stone}");
        assert!(far > 48.0, "it came out the other side: {far}");
        assert!(bricks < 26 * 44, "{bricks}");
        let (far, stone, bricks) = run(12);
        assert!(stone < 44., "the thick wall stopped the projectile: {stone}");
        // (what it broke loose lies in the dent)
        assert!(far < 52.0, "nothing comes out behind 1.2 m of brick: {far}");
        assert!(bricks < 12 * 26 * 44, "but left a dent: {bricks}");
    }

    #[test]
    fn breaking_is_the_same_every_time() {
        let (a, b) = (drop_block(STONE, 6, 110), drop_block(STONE, 6, 110));
        assert_eq!(a.digest(), b.digest());
        assert_eq!(a.bodies.len(), b.bodies.len());
    }

    /// What is left of a box of `m` after a blow, as separate parts.
    fn parts_left(m: MaterialId, size: IVec3, gone: &[(IVec3, MaterialId)]) -> Vec<Vec<(IVec3, MaterialId)>> {
        let cells: Vec<(IVec3, MaterialId)> = (0..size.x * size.y * size.z)
            .map(|i| IVec3::new(i % size.x, (i / size.x) % size.y, i / (size.x * size.y)))
            .filter(|c| gone.binary_search_by_key(&(c.z, c.y, c.x), |g| (g.0.z, g.0.y, g.0.x)).is_err())
            .map(|c| (c, m))
            .collect();
        crate::body::VoxelBody::from_world_cells(1, &cells).components()
    }

    #[test]
    fn brick_parts_along_its_courses_into_whole_bricks() {
        assert_eq!(fracture(BRICK), Fracture::Courses);
        let size = IVec3::new(60, 36, 6);
        let centre = Vec3::new(30.0, 18.0, 3.0);
        let d = Damage { crush: 4.0, crack: 16.0, spacing: 4, ..Damage::of(4.0e4, BRICK, Vec3::Z) };
        assert_eq!(d.style, Fracture::Courses);
        let s = d.spacing;
        let gone = broken_cells(|_| BRICK, centre, &d, 5, IVec3::ZERO, size - 1);
        // away from the crushed middle only joints went
        let reach = (d.crush * 1.5 + 1.0) * (d.crush * 1.5 + 1.0);
        let joints: Vec<_> = gone.iter().filter(|c| (c.0.as_vec3() + 0.5 - centre).length_squared() > reach).collect();
        assert!(joints.len() > 100, "{} joint cells", joints.len());
        for (c, _) in &joints {
            let shift = (c.y / s % 2) * s;
            assert!((c.y + 1) % s == 0 || (c.x + shift + 1) % (2 * s) == 0 || (c.z + shift + 1) % (2 * s) == 0, "{c} is in a brick");
        }
        // the upright joints of one course stand over the middle of the bricks below
        let upright =
            |row: i32| -> std::collections::BTreeSet<i32> { joints.iter().filter(|c| c.0.y == row * s && c.0.z == 1).map(|c| (c.0.x + 1) % (2 * s)).collect() };
        let rows = (centre.y as i32) / s;
        let (here, above) = (upright(rows), upright(rows + 1));
        assert!(here.len() == 1 && above.len() == 1 && (here.first().unwrap() - above.first().unwrap()).rem_euclid(2 * s) == s, "{here:?} {above:?}");
        // what came loose is bricks: no part larger than one
        let parts = parts_left(BRICK, size, &gone);
        let bricks = parts.iter().filter(|p| p.len() <= ((s - 1) * (2 * s - 1) * (2 * s - 1)) as usize).count();
        assert!(bricks >= 8 && parts.len() <= bricks + 2, "{bricks} bricks of {} parts", parts.len());
        println!("brick: course {s} cells, {} joint cells, {bricks} bricks loose", joints.len());
    }

    #[test]
    fn wood_splits_along_its_grain_whichever_way_it_lies() {
        assert_eq!(fracture(PLANKS), Fracture::Splinter);
        assert_eq!(fracture(LEAVES), Fracture::Dent);
        // a wall of boards a little taller than wide splits lying, a post upright
        let wall = |m: MaterialId| grain(&|_| m, Vec3::new(20.0, 22.0, 2.0), IVec3::ZERO, IVec3::new(39, 43, 3));
        assert_eq!((wall(PLANKS), wall(POST), wall(BEAM_Z)), (0, 1, 2));
        for axis in 0..3 {
            let mut size = IVec3::splat(9);
            size[axis] = 80;
            let centre = size.as_vec3() * 0.5;
            let mut blow = Vec3::ZERO;
            blow[(axis + 1) % 3] = 1.0;
            let light = Damage::of(3000.0, PLANKS, blow);
            assert!(light.crush > 0.0 && light.crack == 0.0, "a light blow only dents: {light:?}");
            let d = Damage { crush: 7.0, crack: 40.0, spacing: 3, ..Damage::of(1.0e5, PLANKS, blow) };
            assert!(d.style == Fracture::Splinter && Damage::of(1.0e5, PLANKS, blow).crack > 0.0);
            let gone = broken_cells(|_| PLANKS, centre, &d, 3, IVec3::ZERO, size - 1);
            let along = gone.iter().map(|c| (c.0.as_vec3() + 0.5 - centre)[axis].abs()).fold(0.0, f32::max);
            assert!(along > 4.0 * d.crush && along <= d.crack + 1.0, "axis {axis}: splits run {along}, crush {}", d.crush);
            // the splits are sheets along the grain: beyond the crushed
            // middle a cell that went has gone neighbours up and down the grain
            let mut step = IVec3::ZERO;
            step[axis] = 1;
            let has = |c: IVec3| gone.binary_search_by_key(&(c.z, c.y, c.x), |g| (g.0.z, g.0.y, g.0.x)).is_ok();
            let outer: Vec<IVec3> = gone.iter().map(|c| c.0).filter(|c| (c.as_vec3() + 0.5 - centre)[axis].abs() > 3.0 * d.crush).collect();
            let runs = outer.iter().filter(|&&c| has(c + step) || has(c - step)).count();
            assert!(outer.len() > 20 && runs * 10 >= outer.len() * 9, "axis {axis}: {runs} of {} in runs", outer.len());
            // the beam is broken through, its ends ragged
            let parts = parts_left(PLANKS, size, &gone);
            let big: Vec<_> = parts.iter().filter(|p| p.len() > 800).collect();
            assert_eq!(big.len(), 2, "axis {axis}: {:?}", parts.iter().map(|p| p.len()).collect::<Vec<_>>());
            let ends: std::collections::BTreeSet<i32> = big[0].iter().map(|c| c.0[axis]).filter(|&v| (v as f32 - centre[axis]).abs() < d.crack).collect();
            assert!(ends.len() > 3, "axis {axis}: a clean cut");
            if axis == 0 {
                println!("wood: crush {:.1}, splits run {along:.1} cells, parts {:?}", d.crush, parts.iter().map(|p| p.len()).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn soil_only_dents() {
        let soil = Damage::of(5000.0, DIRT, Vec3::Y);
        assert!(soil.crush > 0.0 && soil.crack == 0.0, "{soil:?}");
    }

    #[test]
    fn a_strike_breaks_the_land_or_the_body_it_lands_on_and_is_in_the_log() {
        use crate::sim::Command;
        // the land, with no body about
        let mut sim = Sim::new(floor());
        sim.submit(Command::Strike { at: dmf(20.0, 4.0, 44.0), dir: Vec3::NEG_Y, energy: 4.0e4 });
        sim.step();
        assert!(sim.blows.len() == 1 && sim.blows[0].broken > 20, "{:?}", sim.blows);
        let id = sim.spawn_body(block(STONE, dm(8, 4, 8), dm(10, 10, 10)));
        for _ in 0..30 {
            sim.step();
        }
        // the land beside a body
        sim.submit(Command::Strike { at: dmf(40.0, 4.0, 40.0), dir: Vec3::NEG_Y, energy: 4.0e4 });
        sim.step();
        assert_eq!(sim.blows.len(), 1);
        assert!(sim.blows[0].broken > 20 && sim.blows[0].material == STONE, "{:?}", sim.blows);
        assert!(sim.world.material_counts()[&STONE] < (64 * 64 * 4 * DM3) as u64);
        assert_eq!(sim.bodies.iter().filter(|b| b.id == id).map(|b| b.solid).sum::<usize>(), 1000 * DM3);
        // the body
        sim.submit(Command::Strike { at: dmf(13.0, 14.0, 13.0), dir: Vec3::NEG_Y, energy: 4.0e4 });
        sim.step();
        assert!(sim.bodies.len() > 1 && sim.bodies.iter().map(|b| b.solid).sum::<usize>() < 1000 * DM3, "{} bodies", sim.bodies.len());
        // a tap leaves no mark
        for _ in 0..120 {
            sim.step();
        }
        let before = sim.world.material_counts()[&STONE];
        sim.submit(Command::Strike { at: dmf(50.0, 4.0, 20.0), dir: Vec3::NEG_Y, energy: 20.0 });
        sim.step();
        assert_eq!(sim.world.material_counts()[&STONE], before);
    }

    /// Looking at whole bricks finds what looking at every cell does: the
    /// cells a blow is joined to, those it crushes, and the cracks.
    #[test]
    fn a_blow_breaks_the_same_cells_however_they_are_looked_at() {
        const WAYS: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
        let plainly = |get: &dyn Fn(IVec3) -> MaterialId, centre: Vec3, d: &Damage, seed: u32, lo: IVec3, hi: IVec3| {
            let radius = d.crush.max(d.crack);
            let (a, b) = ((centre - radius).floor().as_ivec3().max(lo), (centre + radius).ceil().as_ivec3().min(hi));
            let gives = |c: IVec3| c.cmpge(a).all() && c.cmple(b).all() && blocks_ray(get(c)) && toughness(get(c)).is_finite() && fracture(get(c)) == d.style;
            let far = |c: IVec3| (c.as_vec3() + 0.5 - centre).length_squared();
            let Some(first) = front::entry(centre - d.axis * (0.4 * d.crush), d, a, b, gives) else { return vec![] };
            let mut joined = std::collections::BTreeSet::new();
            let mut open = vec![first];
            while let Some(c) = open.pop() {
                if gives(c) && far(c) <= (radius + 1.5).powi(2) && joined.insert((c.z, c.y, c.x)) {
                    open.extend(WAYS.map(|w| c + w));
                }
            }
            let s = d.spacing;
            let lump = |c: IVec3| {
                if !joined.contains(&(c.z, c.y, c.x)) || far(c) > (d.crack + 1.5).powi(2) {
                    return None;
                }
                let near = (0..27).map(|k| c.div_euclid(IVec3::splat(s)) + IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1));
                let point = |g: IVec3| {
                    let h = hash3(seed, g);
                    (g.as_vec3() + Vec3::new(unit(h), unit(h.wrapping_mul(0x9E37_79B1)), unit(h.wrapping_mul(0x85EB_CA6B)))) * s as f32
                };
                near.min_by(|&g, &k| (point(g) - (c.as_vec3() + 0.5)).length_squared().total_cmp(&(point(k) - (c.as_vec3() + 0.5)).length_squared()))
            };
            let cracked = |c: IVec3| match d.style {
                Fracture::Chunks => [IVec3::X, IVec3::Y, IVec3::Z].iter().any(|&n| lump(c).is_some() && lump(c + n).is_some_and(|o| Some(o) != lump(c))),
                Fracture::Courses => {
                    let shift = c.y.div_euclid(s).rem_euclid(2) * s;
                    (c.y + 1).rem_euclid(s) == 0 || (c.x + shift + 1).rem_euclid(2 * s) == 0 || (c.z + shift + 1).rem_euclid(2 * s) == 0
                }
                _ => false,
            };
            let goes = |c: IVec3| far(c) <= d.crush * d.crush * give(d, get(c), seed, c).powi(2) || (far(c) <= d.crack * d.crack && cracked(c));
            joined.iter().map(|&(z, y, x)| IVec3::new(x, y, z)).filter(|&c| goes(c)).map(|c| (c, get(c))).collect::<Vec<_>>()
        };
        let mut cells = 0;
        for (k, (m, other, energy)) in
            [(STONE, BRICK, 9e3), (STONE, STONE, 40e3), (BRICK, STONE, 6e3), (BRICK, PLANKS, 15e3), (DIRT, SAND, 4e3), (GRASS, DIRT, 20e3)]
                .into_iter()
                .enumerate()
        {
            let k = k as i32;
            // rubble: walls with holes of all sizes in them, over a border
            let get = move |c: IVec3| {
                let hole = |s: i32, of: u32| hash3(s as u32 + 77, c.div_euclid(IVec3::splat(s))).is_multiple_of(of);
                if hole(5, 4) || hole(1, 9) || c.y > 20 {
                    AIR
                } else if c.x > 6 * k - 9 {
                    m
                } else {
                    other
                }
            };
            let d = Damage::of(energy, m, Vec3::new(0.2, -1.0, 0.1 * k as f32));
            assert!(!d.is_none());
            let centre = Vec3::new(3.3 * k as f32 - 4.0, 12.6, -5.2 + k as f32);
            let (lo, hi) = (IVec3::new(-60, -40, -23), IVec3::splat(60));
            let gone = broken_cells(get, centre, &d, 5 + k as u32, lo, hi);
            assert_eq!(gone, plainly(&get, centre, &d, 5 + k as u32, lo, hi), "blow {k}");
            cells += gone.len();
        }
        assert!(cells > 5_000, "{cells} cells");
    }
}
