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
mod pane;
use crate::material::{blocks_ray, brittle, fracture, toughness, Fracture};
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
    /// Work the break out cell by cell at any resolution, with cracks one
    /// cell wide (see [`broken_cells`]).
    pub fine: bool,
}

impl Damage {
    pub const NONE: Self = Self { crush: 0.0, crack: 0.0, spacing: 1, toughness: f32::INFINITY, style: Fracture::Dent, axis: Vec3::Y, fine: false };

    /// A coarse dent or crush at 10 cm resolution. Use [`Damage::natural`]
    /// for directed blows with material-specific cracks at full resolution.
    pub fn of(energy: f32, m: MaterialId) -> Self {
        Self::crushing(energy, m, toughness(m), true)
    }

    pub(crate) fn legacy(energy: f32, m: MaterialId) -> Self {
        Self::crushing(energy, m, crate::material::old_toughness(m), false)
    }

    fn crushing(energy: f32, m: MaterialId, g: f32, limit_area: bool) -> Self {
        if !g.is_finite() || !energy.is_finite() || energy <= 0.0 {
            return Self::NONE;
        }
        let volume = energy / g;
        if volume < MIN_CRUSH_M3 {
            return Self::NONE;
        }
        let cm = crate::body::cell_m();
        let r = (volume * 3.0 / (4.0 * std::f32::consts::PI)).cbrt().min(MAX_CRUSH_M);
        let chunks = limit_area && fracture(m) == Fracture::Chunks;
        let style = if chunks || brittle(m) { Fracture::Chunks } else { Fracture::Dent };
        let mut crack = if style == Fracture::Chunks { (r * CRACK_REACH).min(MAX_CRACK_M) } else { 0.0 };
        if chunks {
            // For brittle grains a crack front needs work per unit area.
            // Model it as crushing a 1 cm layer at the same resistance,
            // independently of voxel pitch. Growth of a spherical front
            // costs 4 pi (R² - r²) times that surface work. At low energy
            // this arrests cracks well inside the geometric reach.

            let front_work = g * PROCESS_ZONE_M;
            let area = energy / front_work;
            crack = crack.min((r * r + area / (4. * std::f32::consts::PI)).sqrt());
        }
        // pieces of 15 to 40 cm, larger for a heavier blow
        let spacing = (r * 1.5).clamp(0.15, 0.4);

        Self { crush: r / cm, crack: crack / cm, spacing: ((spacing / cm).round() as i32).max(2), toughness: g, style, axis: Vec3::Y, fine: false }
    }

    /// What `energy` (J) of a blow going along `axis` does to material `m`,
    /// each material breaking its own way ([`crate::material::fracture`]):
    /// stone into lumps of 15 to 40 cm, glass in spokes that run four
    /// times as far, brick along courses 10 cm high, wood in splinters
    /// 7.5 cm thick along its grain (from [`SPLIT_FROM_M`]).
    pub fn natural(energy: f32, m: MaterialId, axis: Vec3) -> Self {
        Self::directed(energy, m, axis, crate::sim::SUPPORT_REV)
    }

    pub(crate) fn directed(energy: f32, m: MaterialId, axis: Vec3, rev: u8) -> Self {
        let legacy = rev < 10;
        let mut d = if legacy { Self::legacy(energy, m) } else { Self::crushing(energy, m, toughness(m), rev >= 12) };
        if d.is_none() {
            return d;
        }
        let cm = crate::body::cell_m();
        let r = d.crush * cm;
        let cells = |metres: f32, least: i32| ((metres / cm).round() as i32).max(least);
        let style = fracture(m);
        // A fibre bundle loaded across the grain shares work along the
        // fibres. Its length is three times its width at the onset of
        // tearing. Equate its ellipsoidal volume to the crushed volume.
        let onset = if legacy { SPLIT_FROM_M } else { SPLIT_FROM_M * 3.0f32.cbrt() };
        if !legacy && style == Fracture::Splinter && r > onset {
            // After fibres separate most of the remaining work opens
            // the split. Little of it goes into further indentation.
            d.crush = (onset + 0.08 * (r - onset)) / cm;
        }
        // Both lengths below are in cells. Chunks use the same front as a coarse hit.
        let (crack, spacing) = match style {
            Fracture::Dent => (0.0, 2),
            Fracture::Chunks if rev >= 12 => (d.crack, d.spacing),
            Fracture::Chunks => ((r * CRACK_REACH).min(MAX_CRACK_M) / cm, cells((r * 1.5).clamp(0.15, 0.4), 2)),
            Fracture::Shatter => ((r * 4.0 * CRACK_REACH).min(3.0 * MAX_CRACK_M) / cm, cells((r * 2.0).clamp(0.1, 0.3), 3)),
            Fracture::Courses => ((r * CRACK_REACH).min(MAX_CRACK_M) / cm, cells(0.1, 3)),
            Fracture::Splinter if r < onset => (0.0, cells(0.075, 3)),
            Fracture::Splinter => ((r * 2.0 * CRACK_REACH).min(1.5 * MAX_CRACK_M) / cm, cells(0.075, 3)),
        };
        Self { crack, spacing, style, axis: axis.try_normalize().unwrap_or(Vec3::Y), fine: true, ..d }
    }

    pub fn is_none(&self) -> bool {
        self.crush <= 0.0
    }
}

/// The shares of a blow's energy that the two sides of materials `a` and
/// `b` take: the weaker one more, an unbreakable one nothing.
pub fn shares(a: MaterialId, b: MaterialId) -> (f32, f32) {
    energy_shares(a, b, toughness)
}

pub(crate) fn energy_shares(a: MaterialId, b: MaterialId, work: fn(MaterialId) -> f32) -> (f32, f32) {
    let (ga, gb) = (work(a), work(b));
    match (ga.is_finite(), gb.is_finite()) {
        (false, false) => (0.0, 0.0),
        (true, false) => (1.0, 0.0),
        (false, true) => (0.0, 1.0),
        (true, true) => (gb / (ga + gb), ga / (ga + gb)),
    }
}

/// Energy it took to break these cells, J.
pub fn spent(cells: &[(IVec3, MaterialId)]) -> f32 {
    crush_work(cells, toughness)
}

pub(crate) fn crush_work(cells: &[(IVec3, MaterialId)], work: fn(MaterialId) -> f32) -> f32 {
    let cm = crate::body::cell_m();
    cells.iter().map(|c| work(c.1)).filter(|g| g.is_finite()).sum::<f32>() * cm * cm * cm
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

/// A broad contact can shear flakes off the surface around its loaded
/// area. A point blow only has the radial front. The crack is one voxel
/// wide and cannot cross a gap or turn into another material. Charge
/// each new interface by its area, including the back of a supported
/// flake. Never spend more than crushing it would cost.
impl Damage {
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
        let cm = crate::body::cell_m();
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
                if (q.as_vec3() + 0.5 - centre).length_squared() > self.crack * self.crack || world.material(q) != m || blocks_ray(world.material(q - normal)) {
                    continue;
                }
                if touched.insert(q) {
                    flake.push((q, m));
                }
            }
        }
        let mut work = 0.;
        for &(p, m) in &flake {
            let bonds = dirs.into_iter().map(|d| p + d).filter(|q| !touched.contains(q) && blocks_ray(world.material(*q))).count();
            work += toughness(m) * cm * cm * (PROCESS_ZONE_M * bonds as f32).min(cm);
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

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// The cells a blow breaks out of a grid read through `get`, in (z, y, x)
/// order: those in the crushed ball round `centre` (cells; a tougher
/// material than the damage was worked out for gives way less far, the
/// edge ragged by a hash of `seed`), and those on the crack faces round it.
/// Only cells in `lo..=hi` are looked at.
///
/// Directed blows are cut on the material grid, including at fine
/// resolutions. The coarse model keeps 10 cm cells intact.
pub fn broken_cells(get: impl Fn(IVec3) -> MaterialId, centre: Vec3, d: &Damage, seed: u32, lo: IVec3, hi: IVec3) -> Vec<(IVec3, MaterialId)> {
    broken_under(get, centre, d, seed, lo, hi, crate::sim::SUPPORT_REV)
}

pub(crate) fn broken_under(get: impl Fn(IVec3) -> MaterialId, centre: Vec3, d: &Damage, seed: u32, lo: IVec3, hi: IVec3, rev: u8) -> Vec<(IVec3, MaterialId)> {
    let legacy = rev < 10;
    let work = if legacy { crate::material::old_toughness } else { toughness };
    let r = crate::res();
    if d.is_none() {
        return vec![];
    }
    // A pane has its own connected, two-dimensional front.
    let domain = if rev >= 12 && !(d.fine && d.style == Fracture::Shatter) {
        let Some(region) = front::Region::at(&get, centre, d, lo, hi) else {
            return vec![];
        };
        Some(region)
    } else {
        None
    };
    let get = |cell| if let Some(r) = &domain { r.get(cell) } else { get(cell) };
    if d.fine {
        return match d.style {
            Fracture::Dent | Fracture::Chunks => broken_grid(get, centre, d, seed, lo, hi, work),
            Fracture::Shatter if !legacy => pane::shatter(get, centre, d, seed, lo, hi),
            Fracture::Splinter if !legacy => fibre::split(get, centre, d, seed, lo, hi, domain.as_ref().and_then(|r| r.grain)),
            Fracture::Shatter => shattered(get, centre, d, seed, lo, hi),
            _ => broken_along(get, centre, d, seed, lo, hi, work),
        };
    }
    if r <= 1 {
        return broken_grid(get, centre, d, seed, lo, hi, work);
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
    let coarse = Damage { crush: d.crush / rf, crack: d.crack / rf, spacing: (d.spacing / r).max(2), ..*d };
    let mut out = vec![];
    for (q, _) in broken_grid(block, centre / rf, &coarse, seed, lo.div_euclid(rv), hi.div_euclid(rv), work) {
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

fn broken_grid(
    get: impl Fn(IVec3) -> MaterialId,
    centre: Vec3,
    d: &Damage,
    seed: u32,
    lo: IVec3,
    hi: IVec3,
    work: fn(MaterialId) -> f32,
) -> Vec<(IVec3, MaterialId)> {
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
                    if (p - centre).length_squared() > limit
                        || c.cmpgt(hi).any()
                        || !(if d.fine { fracture(get(c)) == Fracture::Chunks } else { brittle(get(c)) })
                    {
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
                let g = work(m);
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

/// [`broken_cells`] for glass: the crushed ball, and the cracks of
/// [`Spokes`] in the plane across the grid axis the blow went along most,
/// cut through as deep as the glass goes.
fn shattered(get: impl Fn(IVec3) -> MaterialId, centre: Vec3, d: &Damage, seed: u32, lo: IVec3, hi: IVec3) -> Vec<(IVec3, MaterialId)> {
    let mut out = vec![];
    let reach = d.crush.max(d.crack);
    let a = (centre - Vec3::splat(reach)).floor().as_ivec3().max(lo);
    let b = (centre + Vec3::splat(reach)).ceil().as_ivec3().min(hi);
    if a.cmpgt(b).any() {
        return out;
    }
    let across = d.axis.abs();
    let w = if across.x > across.y && across.x > across.z {
        0
    } else if across.y >= across.z {
        1
    } else {
        2
    };
    let (u, v) = ((w + 1) % 3, (w + 2) % 3);
    let work = crate::material::old_toughness;
    let spokes = Spokes::new(d, seed);
    let (crush2, crack2) = (d.crush * d.crush, d.crack * d.crack);
    // the crushed ball of the softest material reaches this far
    let ball2 = crush2 * (1.25 * 1.15) * (1.25 * 1.15);
    for cv in a[v]..=b[v] {
        for cu in a[u]..=b[u] {
            let flat = glam::Vec2::new(cu as f32 + 0.5 - centre[u], cv as f32 + 0.5 - centre[v]);
            let flat2 = flat.length_squared();
            let crack = flat2 <= crack2 && spokes.on_crack(flat);
            if !crack && flat2 > ball2 {
                continue;
            }
            for cw in a[w]..=b[w] {
                let mut c = IVec3::ZERO;
                (c[u], c[v], c[w]) = (cu, cv, cw);
                let deep = cw as f32 + 0.5 - centre[w];
                let dist2 = flat2 + deep * deep;
                if dist2 > crush2.max(crack2) {
                    continue;
                }
                let m = get(c);
                let g = work(m);
                if !blocks_ray(m) || !g.is_finite() {
                    continue;
                }
                let k = (d.toughness / g).cbrt().min(1.25) * (0.85 + 0.3 * unit(hash3(seed ^ 0x51ed, c)));
                if dist2 <= crush2 * k * k || (crack && dist2 <= crack2 && fracture(m) == Fracture::Shatter) {
                    out.push((c, m));
                }
            }
        }
    }
    out.sort_unstable_by_key(|c| (c.0.z, c.0.y, c.0.x));
    out
}

/// [`broken_cells`] for what breaks along the lines it was built on: the
/// joints of brick, the grain of wood.
fn broken_along(
    get: impl Fn(IVec3) -> MaterialId,
    centre: Vec3,
    d: &Damage,
    seed: u32,
    lo: IVec3,
    hi: IVec3,
    work: fn(MaterialId) -> f32,
) -> Vec<(IVec3, MaterialId)> {
    let mut out = vec![];
    let reach = d.crush.max(d.crack);
    let a = (centre - Vec3::splat(reach)).floor().as_ivec3().max(lo);
    let b = (centre + Vec3::splat(reach)).ceil().as_ivec3().min(hi);
    if a.cmpgt(b).any() {
        return out;
    }
    let s = d.spacing.max(2);
    let grain = if d.style == Fracture::Splinter { grain(&get, centre, a, b) } else { 1 };
    let (crush2, crack2) = (d.crush * d.crush, d.crack * d.crack);
    // the crushed ball of the softest material reaches this far
    let ball2 = crush2 * (1.25 * 1.15) * (1.25 * 1.15);
    let (u, v) = ((grain + 1) % 3, (grain + 2) % 3);
    let wide = d.crush * 1.5 + s as f32;
    for z in a.z..=b.z {
        for y in a.y..=b.y {
            for x in a.x..=b.x {
                let c = IVec3::new(x, y, z);
                let off = c.as_vec3() + Vec3::splat(0.5) - centre;
                let dist2 = off.length_squared();
                if dist2 > crush2.max(crack2) {
                    continue;
                }
                // (crushed across the grain and how far along, on a line it parts along)
                let (crushed, parted) = if d.style == Fracture::Courses {
                    // blocks two courses long, every other course half a block on
                    let shift = c.y.div_euclid(s).rem_euclid(2) * s;
                    let joint = (c.y + 1).rem_euclid(s) == 0 || (c.x + shift + 1).rem_euclid(2 * s) == 0 || (c.z + shift + 1).rem_euclid(2 * s) == 0;
                    (dist2 <= ball2, joint && dist2 <= crack2)
                } else {
                    // splinters: columns along the grain, each of its own length
                    let row = c[v].div_euclid(s);
                    let shift = (hash3(seed ^ 0x6a09, IVec3::new(row, 0, 0)) % s as u32) as i32;
                    let column = IVec3::new((c[u] + shift).div_euclid(s), row, 7);
                    let long = unit(hash3(seed ^ 0x3c6e, column));
                    let (along, across2) = (off[grain].abs(), off[u] * off[u] + off[v] * off[v]);
                    // every other face between two columns splits
                    let face = |side: i32| unit(hash3(seed ^ 0x1f83, IVec3::new(column.x, row, side))) < 0.5;
                    let split = ((c[u] + shift + 1).rem_euclid(s) == 0 && face(1)) || ((c[v] + 1).rem_euclid(s) == 0 && face(2));
                    (
                        across2 <= ball2 && along <= d.crush * 1.25 * 1.15 * (0.5 + 2.0 * long),
                        split && across2 <= wide * wide && along <= d.crack * (0.35 + 0.65 * long),
                    )
                };
                if !crushed && !parted {
                    continue;
                }
                let m = get(c);
                let g = work(m);
                if !blocks_ray(m) || !g.is_finite() {
                    continue;
                }
                let k = (d.toughness / g).cbrt().min(1.25) * (0.85 + 0.3 * unit(hash3(seed ^ 0x51ed, c)));
                let same = fracture(m) == d.style;
                let crushed = crushed
                    && if same && d.style == Fracture::Splinter {
                        let long = {
                            let row = c[v].div_euclid(s);
                            let shift = (hash3(seed ^ 0x6a09, IVec3::new(row, 0, 0)) % s as u32) as i32;
                            unit(hash3(seed ^ 0x3c6e, IVec3::new((c[u] + shift).div_euclid(s), row, 7)))
                        };
                        off[u] * off[u] + off[v] * off[v] <= crush2 * k * k && off[grain].abs() <= d.crush * k * (0.5 + 2.0 * long)
                    } else {
                        dist2 <= crush2 * k * k
                    };
                if crushed || (parted && same) {
                    out.push((c, m));
                }
            }
        }
    }
    out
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
        let step = d.spacing.max(2) as f32;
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
        self.shatter_under(centre, d, seed, crate::sim::SUPPORT_REV)
    }
    pub(crate) fn shatter_under(&mut self, centre: Vec3, d: &Damage, seed: u32, rev: u8) -> Vec<(IVec3, MaterialId)> {
        let local = self.to_local(centre);
        let d = &Damage { axis: self.rot.inverse() * d.axis, ..*d };
        let gone = broken_under(|c| self.get(c), local, d, seed, IVec3::ZERO, self.dims - IVec3::ONE, rev);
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
        let plank = Damage::of(5000.0, PLANKS);
        assert!(plank.crush > stone.crush && plank.crack == 0.0, "{plank:?}");
        assert_eq!(plank.toughness, toughness(PLANKS));
        // Recordings through rule 9 used the old burn multiplier.
        let wood = Damage::legacy(5000.0, PLANKS);
        assert!(wood.crush > 0.0 && wood.crush < stone.crush && wood.crack == 0.0, "{wood:?}");
        assert!(Damage::of(1e9, AIR).is_none());
    }

    #[test]
    fn cracks_cut_a_solid_block_into_separate_pieces() {
        let d = Damage { crush: 1.0, crack: 12.0, spacing: 6, toughness: toughness(STONE), ..Damage::of(1e5, STONE) };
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
        let d = Damage { crush: 0.0001, crack: 10.0, spacing: 5, toughness: toughness(STONE), ..Damage::of(1e5, STONE) };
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
    fn a_surface_flake_costs_work_on_all_new_faces() {
        let p = IVec3::new(20, 15, 18);
        let blow = Damage::natural(20000., BRICK, Vec3::X);
        let centre = p.as_vec3() + Vec3::new(0., 1., 0.5);
        let loaded = [(p, BRICK), (p + IVec3::Y, BRICK)];
        let run = |depth, budget| {
            let mut w = floor();
            w.apply_edit(2, EditShape::Box { min: IVec3::new(20, 4, 10), max: IVec3::new(20 + depth, 30, 30) }, BRICK);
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
        let want = cells.len() as f32 * crate::body::cell_m().powi(2) * PROCESS_ZONE_M * toughness(BRICK);
        assert!((backed - thin - want).abs() < want * 1e-4);
        assert_eq!(run(2, thin), (0., vec![]));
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
            let mut impacts = 0;
            for _ in 0..45 {
                sim.step();
                // The struck collider can have been split or removed by now.
                // Contacts must still describe the step that just finished.
                impacts += sim.rigid.impacts().iter().filter(|hit| hit.other.is_none()).count();
            }
            assert!(impacts > 0);
            let far = sim.bodies.iter().map(|b| b.com_world().x).fold(f32::MIN, f32::max);
            let projectile = sim.bodies.iter().filter(|b| b.solid_cells().any(|(_, m)| m == STONE)).max_by_key(|b| b.solid).unwrap();
            eprintln!("thickness {thick}: largest piece at {}, {} cells, farthest {far}", projectile.com_world().x, projectile.solid);
            (far, projectile.com_world().x, sim.world.material_counts().get(&BRICK).copied().unwrap_or(0))
        };
        let (far, stone, bricks) = run(1);
        assert!(stone > 48., "the main piece of the projectile should pass through: {stone}");
        assert!(far > 48.0, "it came out the other side: {far}");
        assert!(bricks < 26 * 44, "{bricks}");
        let (far, stone, bricks) = run(12);
        assert!(stone < 44., "the thick wall stopped the projectile: {stone}");
        assert!(far < 44.0, "it did not pass 1.2 m of brick: {far}");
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
        let d = Damage { crush: 4.0, crack: 16.0, spacing: 4, ..Damage::natural(4.0e4, BRICK, Vec3::Z) };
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
            let light = Damage::natural(3000.0, PLANKS, blow);
            assert!(light.crush > 0.0 && light.crack == 0.0, "a light blow only dents: {light:?}");
            let d = Damage { crush: 7.0, crack: 40.0, spacing: 3, ..Damage::natural(1.0e5, PLANKS, blow) };
            assert!(d.style == Fracture::Splinter && Damage::natural(1.0e5, PLANKS, blow).crack > 0.0);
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
    fn stone_breaks_into_lumps_as_before_and_soil_only_dents() {
        let d = Damage::natural(5000.0, STONE, Vec3::Y);
        assert_eq!(Damage { fine: false, ..d }, Damage::of(5000.0, STONE));
        let cells = |d: &Damage| broken_cells(|_| STONE, Vec3::splat(12.0), d, 7, IVec3::ZERO, IVec3::splat(23));
        assert_eq!(cells(&d), cells(&Damage::of(5000.0, STONE)));
        let soil = Damage::natural(5000.0, DIRT, Vec3::Y);
        assert!(soil.crush > 0.0 && soil.crack == 0.0, "{soil:?}");
    }

    #[test]
    fn a_strike_breaks_the_land_or_the_body_it_lands_on_and_is_in_the_log() {
        use crate::sim::Command;
        // the land, with no body about
        let mut sim = Sim::new(floor());
        sim.submit(Command::Strike { at: Vec3::new(20.0, 4.0, 44.0), dir: Vec3::NEG_Y, energy: 4.0e4 });
        sim.step();
        assert!(sim.blows.len() == 1 && sim.blows[0].broken > 20, "{:?}", sim.blows);
        let id = sim.spawn_body(block(STONE, IVec3::new(8, 4, 8), IVec3::new(10, 10, 10)));
        for _ in 0..30 {
            sim.step();
        }
        // the land beside a body
        sim.submit(Command::Strike { at: Vec3::new(40.0, 4.0, 40.0), dir: Vec3::NEG_Y, energy: 4.0e4 });
        sim.step();
        assert_eq!(sim.blows.len(), 1);
        assert!(sim.blows[0].broken > 20 && sim.blows[0].material == STONE, "{:?}", sim.blows);
        assert!(sim.world.material_counts()[&STONE] < 64 * 64 * 4);
        assert_eq!(sim.bodies.iter().filter(|b| b.id == id).map(|b| b.solid).sum::<usize>(), 1000);
        // the body
        sim.submit(Command::Strike { at: Vec3::new(13.0, 14.0, 13.0), dir: Vec3::NEG_Y, energy: 4.0e4 });
        sim.step();
        assert!(sim.bodies.len() > 1 && sim.bodies.iter().map(|b| b.solid).sum::<usize>() < 1000, "{} bodies", sim.bodies.len());
        // a tap leaves no mark, and the old rule knows no strikes
        for _ in 0..120 {
            sim.step();
        }
        let before = sim.world.material_counts()[&STONE];
        sim.submit(Command::Strike { at: Vec3::new(50.0, 4.0, 20.0), dir: Vec3::NEG_Y, energy: 20.0 });
        sim.step();
        sim.support_rev = 8;
        sim.submit(Command::Strike { at: Vec3::new(50.0, 4.0, 20.0), dir: Vec3::NEG_Y, energy: 4.0e4 });
        sim.step();
        assert_eq!(sim.world.material_counts()[&STONE], before);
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
