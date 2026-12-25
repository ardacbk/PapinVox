//! Small, reusable voxel plans. All dimensions scale from decimetres.
//! Check every occupied cell before submitting a multi-part placement.
use super::*;
use ids::{AIR, *};

pub(super) const TREES: [(&str, MaterialId, MaterialId); 5] = [
    ("Blossom", LOG, LEAVES_PINK),
    ("Spruce", BARK_PINE, LEAVES_PINE),
    ("Birch", BARK_BIRCH, LEAVES_BIRCH),
    ("Copper", BARK_PLANE, LEAVES_COPPER),
    ("Lime", LOG, LEAVES_LIME),
];
pub(super) const FLOWERS: [(&str, MaterialId); 6] = [
    ("Poppy", FLOWER_RED),
    ("Daisy", FLOWER_WHITE),
    ("Cornflower", FLOWER_BLUE),
    ("Clover", FLOWER_PINK),
    ("Buttercup", FLOWER_YELLOW),
    ("Violet", FLOWER_PURPLE),
];

type Assembly = Vec<(IVec3, Arc<Prefab>)>;

/// The guide, deck, and handrails all sample the same arch. Dimensions
/// in cells are snapped only at the last step so diagonals meet both banks.
pub(in crate::engine) struct Span {
    origin: IVec3,
    forward: IVec3,
    across: IVec3,
    side: i32,
    rise: i32,
    half: i32,
    pub(in crate::engine) length: i32,
}

impl Span {
    fn centre(&self, i: i32) -> IVec3 {
        let len = self.length;
        let height = (len / 10).min(12 * RES);
        let camber = (4 * height * i * (len - i) + len * len / 2) / (len * len);
        self.origin + self.forward * i + self.across * ((i * self.side).div_euclid(len)) + IVec3::Y * (1 + (i * self.rise).div_euclid(len) + camber)
    }

    pub(in crate::engine) fn edges(&self, i: i32) -> [Vec3; 2] {
        let c = self.centre(i).as_vec3() + Vec3::new(0.5, (2 * RES) as f32, 0.5);
        let side = self.across.as_vec3() * (self.half as f32 + 0.5);
        [c - side, c + side]
    }
}

use super::nursery::tree;

/// Where a shape goes to stand on `cell` with its middle over it.
fn over(p: &Prefab, cell: IVec3) -> IVec3 {
    cell + IVec3::new(-p.size.x / 2, 1, -p.size.z / 2)
}

fn blossom(color: MaterialId, height: i32) -> Prefab {
    let mut p = Prefab::new(IVec3::new(3, height + 1, 3) * RES);
    let c = IVec3::new(1, 0, 1) * RES + IVec3::new(RES / 2, 0, RES / 2);
    let stem = RES / 4;
    let head = c + IVec3::Y * (height * RES);
    p.fill_box(c, head + IVec3::splat(stem), STEM);
    let leaf = c + IVec3::Y * (height * RES / 2);
    p.fill_box(leaf - IVec3::X * RES, leaf + IVec3::splat(stem), LEAVES_LIME);
    p.fill_box(leaf, leaf + IVec3::new(stem, stem, RES + stem), LEAVES_LIME);
    let width = RES / 2;
    for dir in [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z] {
        let petal = head + dir * width;
        p.fill_box(petal, petal + IVec3::splat(width), color);
    }
    p.fill_box(head, head + IVec3::new(width, RES, width), FLOWER_CENTRE);
    p
}

impl Engine {
    /// Three faceted light crystals on a single stepped stone socket, `r`
    /// cells to a tenth of its width (less for the icon of the tool).
    pub fn glowstone_plan(r: i32) -> Prefab {
        let mut plan = Prefab::new(IVec3::new(6 * r + 1, 7 * r + 1, 6 * r + 1));
        for y in 0..=7 * r {
            for z in -3 * r..=3 * r {
                for x in -3 * r..=3 * r {
                    let p = IVec3::new(x + 3 * r, y, z + 3 * r);
                    if y < 2 * r {
                        let d = x.abs().max(z.abs()) * 2 + x.abs().min(z.abs());
                        if d <= if y < r { 6 * r } else { 5 * r } {
                            plan.set(p, if y == r { SANDSTONE } else { STONE });
                        }
                        continue;
                    }
                    for (dx, dz, top) in [(0, -r, 7 * r), (-r, r, 4 * r), (r, r, 5 * r)] {
                        let reach = (top - y).min(r);
                        let lean = dx.signum() * (y - 2 * r) / 4;
                        if (x - dx - lean).abs() + (z - dz).abs() <= reach {
                            plan.set(p, GLOW);
                        }
                    }
                }
            }
        }
        plan
    }

    /// A hooded light on a timber post with a low stone foot.
    pub fn lantern_plan() -> Prefab {
        let mut p = Prefab::new(IVec3::new(6, 19, 6) * RES);
        let mut fill = |a: [i32; 3], b: [i32; 3], m| p.fill_box(IVec3::from(a) * RES, IVec3::from(b) * RES, m);
        fill([1, 0, 1], [5, 2, 5], STONE);
        fill([2, 2, 2], [4, 13, 4], LOG);
        fill([0, 13, 0], [6, 14, 6], BARK_PINE);
        fill([1, 14, 1], [5, 18, 5], GLOW);
        for x in [1, 4] {
            for z in [1, 4] {
                fill([x, 14, z], [x + 1, 18, z + 1], LOG);
            }
        }
        fill([0, 18, 0], [6, 19, 6], BARK_PINE);
        p
    }

    /// Query a cell in the active world or the surrounding fine terrain
    /// before it has been streamed into the simulation. Water that falls
    /// there gives way to what is built, so it reads as air.
    pub fn site_material(&self, cell: IVec3) -> MaterialId {
        let world = if self.sim.world.is_loaded(cell) { Some(&self.sim.world) } else { self.near().map(|n| &n.world) };
        world.map(|w| w.material(cell)).filter(|&m| !is_empty(m)).unwrap_or(AIR)
    }

    pub(super) fn clear_site(&self, p: &Prefab, at: IVec3, wet: bool) -> bool {
        let hi = at + p.size;
        if self.sim.bodies.iter().any(|b| {
            let (l, h) = b.world_aabb();
            l.cmplt(hi.as_vec3()).all() && h.cmpgt(at.as_vec3()).all()
        }) {
            return false;
        }
        for (i, &m) in p.cells.iter().enumerate() {
            if m == AIR {
                continue;
            }
            let i = i as i32;
            let row = i / p.size.x;
            let q = at + IVec3::new(i % p.size.x, row % p.size.y, row / p.size.y);
            if !self.sim.world.is_loaded(q) && self.near().is_none_or(|n| !n.world.is_loaded(q)) {
                return false;
            }
            let old = self.site_material(q);
            if old != AIR && !(wet && old == WATER || self.tool() == Tool::Glow && papinvox_core::field::wildflower(old)) {
                return false;
            }
        }
        true
    }

    fn cluster(&self, cell: IVec3, single: bool) -> Assembly {
        let mut beds = vec![];
        let r = RES;
        for (i, (x, z)) in [(0, 0), (3, 2), (-2, 4), (0, -4), (-4, -2), (5, -2), (2, 6)].into_iter().enumerate() {
            if single && i > 0 {
                break;
            }
            let base = cell + IVec3::new(x, 0, z) * r;
            let Some(p) = (-3 * r..=3 * r).rev().map(|y| base + IVec3::Y * y).find(|&q| self.site_material(q) != AIR) else { continue };
            if !terrain(self.site_material(p)) {
                continue;
            }
            let color = FLOWERS[(self.field.flower + usize::from(i == 1 || i == 4)) % FLOWERS.len()].1;
            let flower = blossom(color, 3 + (i as i32 * 7) % 3);
            let at = p + IVec3::Y - IVec3::new(flower.size.x / 2, 0, flower.size.z / 2);
            if !self.stamp_blocked(&flower, at) && self.clear_site(&flower, at, false) {
                beds.push((at, Arc::new(flower)));
            }
        }
        beds
    }

    // A hill is made of steps. Aiming at the side of a shallow step
    // should plant on that step, while a wall or ceiling stays off limits.
    pub(in crate::engine) fn landing(&self) -> Option<IVec3> {
        let h = self.pick_unblocked()?;
        use papinvox_core::material::is_foliage;
        let r = RES;
        let mut p = h.cell;
        if is_foliage(h.material) {
            p = (1..=7 * r).map(|y| h.cell - IVec3::Y * y).find(|&q| {
                let m = self.site_material(q);
                m != AIR && !is_foliage(m)
            })?;
            if !terrain(self.site_material(p)) {
                return None;
            }
        } else if h.normal != IVec3::Y {
            if h.normal.y != 0 || !terrain(h.material) {
                return None;
            }
            while p.y < h.cell.y + 2 * r && terrain(self.site_material(p + IVec3::Y)) {
                p.y += 1;
            }
            if self.site_material(p + IVec3::Y) != AIR {
                return None;
            }
        }
        if !matches!(self.tool(), Tool::Grove | Tool::Lantern | Tool::Glow) {
            return Some(p);
        }
        // A stem across the edge of a trunk is common in a meadow. Find
        // the nearest space for the foot in a 20 cm neighbourhood. The
        // preview and the placement share this exact snap.
        let lamp = matches!(self.tool(), Tool::Lantern | Tool::Glow);
        let fits = |q: IVec3| {
            let m = self.site_material(q);
            if !(terrain(m) || lamp && papinvox_core::material::blocks_player(m)) {
                return false;
            }
            let above = self.site_material(q + IVec3::Y);
            if above != AIR && !(self.tool() == Tool::Glow && papinvox_core::field::wildflower(above)) {
                return false;
            }
            for y in 1..=8 * r {
                let w = if lamp && y <= 2 * r { 2 * r } else { r };
                for z in -w..w {
                    for x in -w..w {
                        let old = self.site_material(q + IVec3::new(x, y, z));
                        if old != AIR && !(terrain(old) && y <= 3 * r || self.tool() == Tool::Glow && papinvox_core::field::wildflower(old)) {
                            return false;
                        }
                    }
                }
            }
            true
        };
        if fits(p) {
            return Some(p);
        }
        for (a, b) in [(1, 0), (1, 1), (2, 0)] {
            for (x, z) in [(a, b), (-b, a), (-a, -b), (b, -a)] {
                let q = p + IVec3::new(x * r, 0, z * r);
                let top = (-2 * r..=2 * r).rev().map(|dy| q + IVec3::Y * dy).find(|&q| terrain(self.site_material(q)));
                if let Some(found) = top.filter(|&q| fits(q)) {
                    return Some(found);
                }
            }
        }
        None
    }

    // Seat only the foot in the hillside. AIR in a stamp keeps the
    // previous cell, including the grass underneath an uphill root.
    fn footing(&self, plan: &mut Prefab, at: IVec3, depth: i32) {
        for z in 0..plan.size.z {
            for x in 0..plan.size.x {
                let bottom = IVec3::new(x, 0, z);
                if plan.get(bottom) == AIR {
                    continue;
                }
                for y in 0..depth {
                    let q = bottom + IVec3::Y * y;
                    if !terrain(self.site_material(at + q)) {
                        break;
                    }
                    plan.set(q, AIR);
                }
            }
        }
    }

    pub(super) fn construct(&mut self, tool: Tool, left: bool) {
        match (tool, left) {
            (Tool::Glow, false) => {}
            (Tool::Bridge, false) => {
                self.field.bridge = None;
                self.status = "Span cancelled".into();
            }
            _ => {
                if let Err(why) = self.put_up(tool, left) {
                    self.status = why.into();
                }
            }
        }
    }

    /// Put up what `tool` builds on the ground under the crosshair, or say
    /// why not.
    fn put_up(&mut self, tool: Tool, left: bool) -> Result<(), &'static str> {
        let r = RES;
        let cell = self.landing().ok_or("Aim at the top of a surface")?;
        let ground = self.site_material(cell);
        if matches!(tool, Tool::Bridge | Tool::Lantern) && !papinvox_core::material::blocks_player(ground) {
            return Err("Choose a solid footing");
        }
        // a shape with its middle over the cell, let into soft ground
        let founded = |e: &Self, mut p: Prefab| {
            let at = over(&p, cell);
            e.footing(&mut p, at, 3 * r);
            vec![(at, Arc::new(p))]
        };
        let mut planting = None;
        let parts = match tool {
            Tool::Bridge => {
                let Some(a) = self.field.bridge else {
                    self.field.bridge = Some(cell);
                    self.status = "Now pick the other bank".into();
                    return Ok(());
                };
                self.bridge_plan(a, cell)?
            }
            Tool::Garden => self.cluster(cell, !left),
            Tool::Glow => {
                if !terrain(ground) || (0..=2 * r).any(|i| self.site_material(cell - IVec3::Y * i) == GLOW) {
                    return Err("Set the crystal on bare ground");
                }
                founded(self, Self::glowstone_plan(r))
            }
            Tool::Grove => {
                if !terrain(ground) {
                    return Err("Plant on natural ground");
                }
                let kind = if left { self.field.planted } else { 1 };
                let (size, turn) = (self.field.sapling.unwrap_or(r), (cell.x ^ cell.z).rem_euclid(4));
                let parts = founded(self, tree(kind, size, turn));
                planting = Some(Planting { op_id: 0, ground: cell, at: parts[0].0, kind, size, turn });
                parts
            }
            Tool::Lantern if left => founded(self, Self::lantern_plan()),
            Tool::Lantern => {
                // the head of it alone, to stand on anything
                let mut head = Prefab::new(IVec3::splat(6 * r));
                for (pos, m) in Self::lantern_plan().cells_at(-IVec3::Y * 13 * r) {
                    head.set(pos, m);
                }
                vec![(over(&head, cell), Arc::new(head))]
            }
            _ => return Ok(()),
        };
        if parts.is_empty() || parts.iter().any(|(at, p)| self.stamp_blocked(p, *at) || !self.clear_site(p, *at, false)) {
            return Err("Choose a clear patch of ground");
        }
        // Stamp checks the whole bounding box against water. Preflight
        // every section before queuing the first part of a single action.
        if parts.len() > 1 && parts.iter().any(|(at, p)| !papinvox_core::water::can_fill(&self.sim.world, &EditShape::Box { min: *at, max: *at + p.size })) {
            return Err("Choose a crossing above water");
        }
        if !self.supplied(&Self::need_of(&parts)) {
            return Ok(()); // (it says what is missing)
        }
        self.field.bridge = None;
        if tool == Tool::Glow {
            self.field.swing = Some(self.clock());
            let at = cell.as_vec3() + Vec3::Y * (4 * r) as f32;
            self.effects.place(&self.sim.world, &EditShape::Sphere { center: at.as_ivec3(), radius: (3 * r) as f32 }, GLOW);
        }
        let mark = self.history.len();
        for (at, prefab) in parts {
            let op_id = self.next_op();
            self.field.plantings.extend(planting.map(|p| Planting { op_id, ..p }));
            self.sim.submit(Command::Stamp { op_id, at, prefab });
            self.history.push(op_id);
        }
        self.group_since(mark);
        self.builtin_sound(Sound::Place, Some(cell.as_vec3()), 0.82);
        self.brush_pulse = Some((self.clock(), false));
        Ok(())
    }

    pub(in crate::engine) fn planting_label(&self) -> &'static str {
        if self.menu.tool == Tool::Grove {
            TREES[self.field.planted].0
        } else {
            FLOWERS[self.field.flower].0
        }
    }
}

impl Engine {
    pub(in crate::engine) fn bridge_span(&self, start: IVec3, end: IVec3) -> Result<Span, &'static str> {
        let r = RES;
        let d = end - start;
        let (forward, across, length, side) =
            if d.x.abs() >= d.z.abs() { (IVec3::X * d.x.signum(), IVec3::Z, d.x.abs(), d.z) } else { (IVec3::Z * d.z.signum(), IVec3::X, d.z.abs(), d.x) };
        if length < 8 * r {
            return Err("Pick a bank at least 80 cm away");
        }
        if length > 180 * r || d.with_y(0).length_squared() > (180 * r).pow(2) {
            return Err("A bridge spans up to 18 m");
        }
        if d.y.abs() * 3 > length {
            return Err("Choose banks closer in height");
        }
        if !papinvox_core::material::blocks_player(self.site_material(start)) {
            return Err("Start on solid ground or a pier");
        }
        if !papinvox_core::material::blocks_player(self.site_material(end)) {
            return Err("Choose a solid footing");
        }
        let half = 6 * r + 2 * r * side.abs() / length;
        Ok(Span { origin: start, forward, across, side, rise: d.y, half, length })
    }

    /// Sweep a plank across the span for each slice of its major axis.
    /// Short disjoint sections bound memory even on a diagonal at 1.25 cm.
    fn bridge_plan(&self, start: IVec3, end: IVec3) -> Result<Assembly, &'static str> {
        let span = self.bridge_span(start, end)?;
        let Span { length, half, forward, across, .. } = span;
        let centre = |i| span.centre(i);
        let r = RES;
        let rails = self.field.rails;
        let up = if rails { 13 * r } else { 2 * r };
        let mut parts = vec![];
        for first in (0..=length).step_by((10 * r) as usize) {
            let stop = (first + 10 * r).min(length + 1);
            let mut min = start + IVec3::splat(300 * r);
            let mut max = start - IVec3::splat(300 * r);
            for i in first..stop {
                let p = centre(i);
                min = min.min(p - across * half);
                max = max.max(p + across * half + IVec3::Y * (up - 1));
            }
            let size = max - min + IVec3::ONE;
            if size.x * size.y * size.z > papinvox_core::prefab::MAX_CELLS as i32 {
                return Err("Choose a shallower span");
            }
            let mut tile = Prefab::new(size);
            for i in first..stop {
                let c = centre(i) - min;
                let w = across * half;
                let board = if (i / (2 * r)) % 6 == 0 { BARK_PLANE } else { PLANKS };
                tile.fill_box(c - w, c + w + IVec3::ONE + IVec3::Y * (2 * r - 1), board);
                if rails {
                    for edge in [-half, half - r + 1] {
                        let foot = c + across * edge;
                        let cap = i < r || length - i < r;
                        let post = i % (10 * r) < r || cap;
                        let base = if post { 0 } else { 9 * r - 1 };
                        let top = |h| foot + IVec3::ONE + across * (r - 1) + IVec3::Y * (h - 1);
                        tile.fill_box(foot + IVec3::Y * base, top(10 * r), LOG);
                        if cap {
                            tile.fill_box(foot + IVec3::Y * 10 * r, top(12 * r), GLOW);
                            tile.fill_box(foot + IVec3::Y * 12 * r, top(13 * r), BARK_PINE);
                        } else if post {
                            tile.fill_box(foot + IVec3::Y * 10 * r, top(11 * r), BARK_PINE);
                        }
                    }
                }
            }
            // Sink the ends into small irregular banks without replacing
            // any of their voxels. Higher obstacles still block the plan.
            for (i, mat) in tile.cells.iter_mut().enumerate() {
                if *mat == AIR {
                    continue;
                }
                let q = i as i32;
                let local = IVec3::new(q % size.x, q / size.x % size.y, q / (size.x * size.y));
                let p = local + min;
                let t = (p - start).dot(forward);
                let old = self.site_material(p);
                if old == AIR {
                    continue;
                }
                // A flared bank can meet a post much higher than the
                // landing. End the railing at the stone, never erase the
                // stone to fit the beam. Keep houses and tree trunks intact.
                let c = centre(t);
                let edge = (p - c).dot(across).abs() >= 3 * r;
                let bank = t.min(length - t) <= 15 * r;
                if (terrain(old) && (edge || bank && p.y < c.y + 2 * r)) || papinvox_core::material::is_foliage(old) || papinvox_core::field::wildflower(old) {
                    *mat = AIR;
                } else if matches!(old, LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE | HEARTWOOD) {
                    return Err("A trunk or post is in the way");
                } else if terrain(old) {
                    return Err("Raise the crossing above the ground");
                } else if old == WATER {
                    return Err("Choose a crossing above water");
                } else {
                    return Err("The bridge would hit a structure");
                }
            }
            if tile.cells.iter().any(|&m| m != AIR) {
                parts.push((min, Arc::new(tile)));
            }
        }
        Ok(parts)
    }
}
