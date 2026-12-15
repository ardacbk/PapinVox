//! Construction plans are small lists of disjoint, half-open boxes. Preview
//! and placement share the same snapped geometry. Only a click allocates
//! the dense stamp that enters the command log.
use super::*;
use ids::{BEAM_X, BEAM_Z, PLANKS, POST};
use papinvox_core::world::{brick_of, cell_index_in_brick, Brick};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::engine) enum Part {
    Floor,
    Wall,
    Door,
    Window,
    Stairs,
    Roof,
    Gable,
    Rail,
    Post,
    Beam,
    Detail,
    Platform,
    LowWall,
    Arch,
    Screen,
    Steps,
    Hip,
    Valley,
    Awning,
    Pergola,
}
use Part::*;
mod reuse;
mod span;

pub(in crate::engine) const PARTS: [(Part, &str); 20] = [
    (Floor, "Floor"),
    (Wall, "Wall"),
    (Door, "Doorway"),
    (Window, "Window"),
    (Stairs, "Stairs"),
    (Roof, "Roof"),
    (Gable, "Gable"),
    (Rail, "Railing"),
    (Post, "Post"),
    (Beam, "Beam"),
    (Detail, "Chisel"),
    (Platform, "Raised deck"),
    (LowWall, "Low wall"),
    (Arch, "Arch"),
    (Screen, "Slatted wall"),
    (Steps, "Porch steps"),
    (Hip, "Hip roof"),
    (Valley, "Roof valley"),
    (Awning, "Awning"),
    (Pergola, "Pergola"),
];

const PAGE: usize = 11;
impl Part {
    fn panel(self) -> bool {
        matches!(self, Wall | Window | Door | Rail | LowWall | Arch | Screen)
    }
    fn follows_edge(self) -> bool {
        self.panel() || matches!(self, Beam | Gable | Awning)
    }
    pub(in crate::engine) fn spans(self) -> bool {
        self.panel() || matches!(self, Floor | Beam)
    }
}

const FINISHES: [(MaterialId, &str); 3] = [(PLANKS, "Timber"), (ids::BRICK, "Brick"), (ids::SANDSTONE, "Sandstone")];

#[derive(Default)]
pub(in crate::engine) struct Kit {
    pub(in crate::engine) index: usize,
    library: reuse::Library,
    line: Option<span::Start>,
    pub(in crate::engine) dimensions: Option<(i32, i32)>,
    pub(in crate::engine) target: Option<(usize, usize)>,
    turns: i32,
    edge_lock: bool,
    stamped_at: Option<u64>,
    finish: usize,
    mirrored: bool,
    /// Last op in a held gesture, replaced after every successful stamp.
    pub(in crate::engine) stroke: Option<u64>,
    resolved: Option<i32>,
    lift: i32,
    level: Option<i32>,
    sample: Option<MaterialId>,
    pub(in crate::engine) replacing: bool,
    pub(in crate::engine) reason: Option<&'static str>,
}

impl Kit {
    pub(in crate::engine) fn page(index: usize) -> std::ops::Range<usize> {
        if index < PAGE {
            0..PAGE
        } else {
            PAGE..PARTS.len()
        }
    }

    pub(in crate::engine) fn slot(&mut self, i: usize) {
        self.select(if i < 9 { Self::page(self.index).start + i } else { i });
    }

    pub(in crate::engine) fn scroll(&mut self, step: i32, shift: bool) {
        self.stroke = None;
        self.line = None;
        if shift {
            self.lift = (self.lift + step).clamp(-26, 52)
        } else {
            let page = Self::page(self.index);
            self.select(page.start + ((self.index - page.start) as i32 - step).rem_euclid(page.len() as i32) as usize);
        }
    }

    pub(in crate::engine) fn reset_level(&mut self) {
        self.level = None;
        self.line = None;
        self.edge_lock = false;
        self.stroke = None;
        self.lift = 0;
    }

    pub(in crate::engine) fn locked_edge(&self) -> bool {
        self.edge_lock && PARTS[self.index].0.follows_edge()
    }

    pub(in crate::engine) fn gable(&self) -> bool {
        PARTS[self.index].0 == Gable
    }

    pub(in crate::engine) fn repeats(&self, left: bool) -> bool {
        self.stroke.is_some() && (self.detail() || left && PARTS[self.index].0 == Floor && self.level.is_some())
    }

    pub(in crate::engine) fn select(&mut self, index: usize) {
        self.index = index;
        self.line = None;
        self.stroke = None;
        self.lift = 0;
        self.resolved = None;
        self.replacing = false;
        self.reason = None;
    }

    pub(in crate::engine) fn target_stock(&self) -> Option<(MaterialId, &'static str)> {
        self.target.map(|(_, finish)| FINISHES[finish])
    }

    pub(in crate::engine) fn stock(&self) -> MaterialId {
        match PARTS[self.index].0 {
            Detail => self.detail_material(),
            Post | Beam => POST,
            _ => FINISHES[self.finish].0,
        }
    }

    pub(in crate::engine) fn finish(&self) -> &'static str {
        if self.stock() == POST {
            "Timber"
        } else {
            FINISHES[self.finish].1
        }
    }
    pub(in crate::engine) fn detail(&self) -> bool {
        PARTS[self.index].0 == Detail
    }
    pub(in crate::engine) fn detail_material(&self) -> MaterialId {
        self.sample.unwrap_or(FINISHES[self.finish].0)
    }
    pub(in crate::engine) fn adjustment(&self) -> (i32, i32, bool) {
        (self.resolved.unwrap_or(self.turns) * 90, self.lift * 10, self.level.is_some() && PARTS[self.index].0 == Floor)
    }
}

#[derive(Clone, Copy, Debug)]
struct Block {
    lo: IVec3,
    hi: IVec3,
    mat: MaterialId,
}
impl Block {
    fn crosses(&self, lo: IVec3, hi: IVec3) -> bool {
        self.lo.cmplt(hi).all() && self.hi.cmpgt(lo).all()
    }
}

fn plan(part: Part, at: IVec3, turns: i32, mirrored: bool, mat: MaterialId, r: i32) -> Vec<Block> {
    let beam = if turns % 2 == 0 { BEAM_X } else { BEAM_Z };
    let mut blocks = Vec::new();
    let mut add = |a: [i32; 3], b: [i32; 3], m| {
        let rotate = |[mut x, y, mut z]: [i32; 3]| {
            if part == Gable && mirrored {
                x = 20 - x;
            }
            for _ in 0..turns {
                (x, z) = (20 - z, x);
            }
            at + IVec3::new(x, y, z) * r
        };
        let (p, q) = (rotate(a), rotate(b));
        blocks.push(Block { lo: p.min(q), hi: p.max(q), mat: m });
    };
    match part {
        Floor => {
            add([0, 0, 0], [20, 2, 2], beam);
            add([0, 0, 18], [20, 2, 20], beam);
            add([0, 0, 2], [20, 2, 18], mat);
        }
        Wall | Door | Window | Rail | LowWall | Arch | Screen => {
            let h = match part {
                Rail => 10,
                LowWall => 12,
                _ => 24,
            };
            for x in [0, 18] {
                add([x, 0, 0], [x + 2, h, 2], POST);
            }
            add([2, h - 2, 0], [18, h, 2], beam);
            match part {
                Wall | LowWall => add([2, 0, 0], [18, h - 2, 2], mat),
                Arch => {
                    for i in 0..5 {
                        let y = [0, 17, 19, 20, 21][i as usize];
                        add([2 + i, y, 0], [3 + i, 22, 2], mat);
                        add([17 - i, y, 0], [18 - i, 22, 2], mat);
                    }
                }
                Screen => {
                    add([2, 0, 0], [18, 2, 2], beam);
                    for x in (3..18).step_by(2) {
                        add([x, 2, 0], [x + 1, 22, 2], mat);
                    }
                }
                Rail => {
                    add([2, 1, 0], [18, 2, 2], mat);
                    for x in [5, 9, 13] {
                        add([x, 2, 0], [x + 2, 8, 2], mat);
                    }
                }
                Door | Window => {
                    for x in [2, 16] {
                        add([x, 0, 0], [x + 2, 22, 2], mat);
                    }
                    for x in [4, 15] {
                        add([x, 0, 0], [x + 1, 22, 2], POST);
                    }
                    if part == Window {
                        add([5, 0, 0], [15, 8, 2], mat);
                        add([5, 8, 0], [15, 9, 2], beam);
                        add([5, 19, 0], [15, 20, 2], beam);
                        add([5, 20, 0], [15, 22, 2], mat);
                    } else {
                        add([5, 21, 0], [15, 22, 2], beam);
                    }
                }
                _ => unreachable!(),
            }
        }
        Post => add([0, 0, 0], [2, 24, 2], POST),
        Beam => add([0, 0, 0], [20, 2, 2], beam),
        Stairs => {
            // A 2.4 m run keeps the flight under the walking slope limit.
            // The first two treads extend over the approach. The last one
            // meets the edge of the upper floor without blocking it.
            for i in 0_i32..12 {
                add([4, (2 * i - 1).max(0), 2 * i - 4], [16, 2 * i + 3, 2 * i - 2], mat);
            }
        }
        Roof | Gable => {
            for i in 0..10 {
                if part == Roof {
                    add([0, i, 2 * i], [20, i + 2, 2 * i + 2], if i == 0 || i == 9 { beam } else { mat });
                } else if i > 0 {
                    add([2 * i, 0, 0], [2 * i + 2, i, 2], mat);
                }
            }
        }
        Platform => {
            for x in [0, 18] {
                for z in [0, 18] {
                    add([x, 0, z], [x + 2, 10, z + 2], POST);
                }
            }
            add([0, 10, 0], [20, 12, 2], beam);
            add([0, 10, 2], [20, 12, 18], mat);
            add([0, 10, 18], [20, 12, 20], beam);
        }
        Steps => {
            for i in 0..6 {
                add([2, 0, 2 + 3 * i], [18, 2 * i + 2, 5 + 3 * i], mat);
            }
        }
        Hip | Valley => {
            // Two perpendicular roof slopes, joined in L-shaped courses.
            for i in 0..10 {
                let t = 2 * i;
                let m = if i == 0 || i == 9 { beam } else { mat };
                if part == Hip {
                    add([t, i, t], [20, i + 2, t + 2], m);
                    if t + 2 < 20 {
                        add([t, i, t + 2], [t + 2, i + 2, 20], mat);
                    }
                } else {
                    add([0, i, t], [t + 2, i + 2, t + 2], m);
                    if t > 0 {
                        add([t, i, 0], [t + 2, i + 2, t], mat);
                    }
                }
            }
        }
        Awning => {
            // The mounting beam sits on the lintel and the slope falls
            // away from the selected tile, leaving the inside unobstructed.
            add([0, 0, 0], [20, 2, 2], beam);
            for i in 0..5 {
                add([0, -i - 1, -2 * i - 2], [20, 1 - i, -2 * i], mat);
            }
        }
        Pergola => {
            for z in [0, 18] {
                add([0, 0, z], [20, 2, z + 2], beam);
            }
            for x in (0..20).step_by(3) {
                add([x, 0, 2], [x + 2, 2, 18], mat);
            }
        }
        Detail => unreachable!(),
    }
    blocks
}

fn bounds(blocks: &[Block]) -> (IVec3, IVec3) {
    blocks.iter().fold((IVec3::MAX, IVec3::MIN), |(a, b), p| (a.min(p.lo), b.max(p.hi)))
}

struct Site {
    blocks: Vec<Block>,
    reason: Option<&'static str>,
    base: i32,
    turns: i32,
    replacing: bool,
    opening: Option<Block>,
}

/// The opening runs through both faces of the panel. Half turns give
/// the same centred cut, so only the wall axis matters.
fn opening(part: Part, lo: IVec3, turns: i32, r: i32) -> Option<Block> {
    let (bottom, top) = match part {
        Door => (0, 21),
        Window => (9, 19),
        _ => return None,
    };
    let point = |x, y, z| lo + if turns % 2 == 0 { IVec3::new(x, y, z) } else { IVec3::new(z, y, x) } * r;
    Some(Block { lo: point(5, bottom, 0), hi: point(15, top, 2), mat: AIR })
}

impl Engine {
    pub(in crate::engine) fn unsnapped(&self) -> bool {
        self.input.down(KeyCode::AltLeft) || self.input.down(KeyCode::AltRight)
    }

    fn clear_of_actors(&self, b: Block) -> Result<(), &'static str> {
        let eye = self.camera.pos.floor().as_ivec3();
        if b.crosses(eye, eye + IVec3::ONE)
            || self.player.as_ref().is_some_and(|p| {
                let (a, c) = p.occupied_bounds();
                b.crosses(a, c)
            })
        {
            return Err("Step out of the plan");
        }
        if self.sim.bodies.iter().any(|body| {
            let (lo, hi) = body.world_aabb();
            b.lo.as_vec3().cmplt(hi).all() && b.hi.as_vec3().cmpgt(lo).all()
        }) {
            return Err("Moving object in the way");
        }
        Ok(())
    }

    fn site_brick(&self, k: IVec3) -> Option<&Brick> {
        self.sim.world.brick(k).or_else(|| self.near.as_ref()?.world.brick(k)).or_else(|| {
            let chunk = k.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
            self.sim.stream.as_ref()?.above_loaded(chunk).then_some(&Brick::Empty)
        })
    }

    // A single fallen leaf at ground level should not block a whole
    // floor. Never use this exception for a crown or a custom material.
    fn ground_cover(&self, mat: MaterialId, p: IVec3) -> bool {
        use papinvox_core::material::{is_foliage, FIRST_CUSTOM};
        papinvox_core::field::wildflower(mat)
            || mat < FIRST_CUSTOM && is_foliage(mat) && terrain(self.site_material(p - IVec3::Y)) && self.site_material(p + IVec3::Y) == AIR
    }

    // A uniform brick needs just one comparison, including when
    // matching an entire panel for a replacement.
    fn scan_block(&self, b: Block, mut visit: impl FnMut(MaterialId, IVec3) -> Result<(), &'static str>) -> Result<(), &'static str> {
        let (a, c) = (brick_of(b.lo), brick_of(b.hi - IVec3::ONE));
        for z in a.z..=c.z {
            for y in a.y..=c.y {
                for x in a.x..=c.x {
                    let k = IVec3::new(x, y, z);
                    let brick = self.site_brick(k).ok_or("Waiting for terrain")?;
                    if matches!(brick, Brick::Empty | Brick::Uniform(_)) {
                        visit(brick.get(0), (k * BRICK).max(b.lo))?;
                        continue;
                    }
                    let o = k * BRICK;
                    let lo = b.lo.max(o);
                    let hi = b.hi.min(o + IVec3::splat(BRICK));
                    for dz in lo.z..hi.z {
                        for dy in lo.y..hi.y {
                            for dx in lo.x..hi.x {
                                let p = IVec3::new(dx, dy, dz);
                                visit(brick.get(cell_index_in_brick(p)), p)?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn check_block(&self, b: Block, shared: bool) -> Result<bool, &'static str> {
        self.clear_of_actors(b)?;
        let mut space = false;
        self.scan_block(b, |m, p| {
            if m == AIR || self.ground_cover(m, p) {
                space = true;
            } else if !(shared && m == POST && b.mat == POST) {
                return Err("Space occupied");
            }
            Ok(())
        })?;
        Ok(space)
    }

    // A panel can be refitted after a reload without a registry of placed
    // pieces. Locate the lintel by its outer jamb, then verify *all* cells
    // of the old shape, including the air inside the opening.
    fn refit(&self, h: Hit, part: Part, r: i32) -> Option<Site> {
        let along_x = h.normal.z != 0;
        let (along, across, beam) = if along_x { (IVec3::X, IVec3::Z, BEAM_X) } else { (IVec3::Z, IVec3::X, BEAM_Z) };
        let mut at = h.cell.div_euclid(IVec3::splat(20 * r)) * 20 * r;
        let cross = (h.cell - at).dot(across);
        let back = cross >= 18 * r;
        if !back && cross >= 2 * r {
            return None;
        }
        let turns = match (along_x, back) {
            (true, false) => 0,
            (true, true) => 2,
            (false, false) => 3,
            (false, true) => 1,
        };
        let edge = across * if back { 18 * r } else { 0 };
        let jamb = at + edge + along * (3 * r) + across * r;
        let mut last = self.site_material(jamb.with_y(h.cell.y - 2 * r));
        for y in (h.cell.y - 2 * r + 1)..=h.cell.y + 22 * r {
            let m = self.site_material(jamb.with_y(y));
            if m == beam && FINISHES.iter().any(|&(mat, _)| mat == last) {
                at.y = y - 22 * r;
                let lo = at + edge;
                let centre = lo + along * (10 * r) + across * r;
                let old = if self.site_material(centre + IVec3::Y * 12 * r) != AIR {
                    Wall
                } else if self.site_material(centre + IVec3::Y * 4 * r) == AIR {
                    Door
                } else {
                    Window
                };
                let prev = plan(old, at, turns, false, last, r);
                let mat = self.field.kit.stock();
                let blocks = plan(part, at, turns, false, mat, r);
                let check = || {
                    for b in prev.into_iter().chain(opening(old, lo, turns, r)) {
                        self.scan_block(b, |cell, _| if cell == b.mat { Ok(()) } else { Err("Wall was edited") })?;
                    }
                    if part == old && mat == last {
                        return Err("Already built");
                    }
                    for &b in &blocks {
                        self.clear_of_actors(b)?;
                    }
                    Ok(())
                };
                let reason = check().err();
                let opening = if old == Wall || (old == Window && part == Door) { opening(part, lo, turns, r) } else { None };
                return Some(Site { blocks, reason, base: at.y, turns, replacing: true, opening });
            }
            last = m;
        }
        None
    }

    fn kit_site(&self) -> Option<Site> {
        let kit = &self.field.kit;
        let part = PARTS[kit.index].0;
        let r = res();
        let side = 20 * r;
        let free = self.unsnapped();
        let hit = self.pick_unblocked();
        if !free && matches!(part, Wall | Window | Door) && kit.lift == 0 && (self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight)) {
            if let Some(site) = hit.filter(|h| h.normal.y == 0).and_then(|h| self.refit(h, part, r)) {
                return Some(site);
            }
        }
        // An explicit aim at an upper lintel starts the next storey.
        // Never let a held run jump levels as it crosses a wall.
        let plane = kit.level.filter(|&level| {
            part == Floor && !free && (kit.stroke.is_some() || !hit.is_some_and(|h| matches!(h.material, BEAM_X | BEAM_Z) && h.cell.y >= level + 24 * r))
        });
        let mut at = if let Some(y) = plane {
            let dir = self.camera.forward();
            let t = ((y + 2 * r) as f32 - self.camera.pos.y) / dir.y;
            if !(0.0..self.controls.reach_m * Self::cells_per_metre()).contains(&t)
                || hit.is_some_and(|h| h.t + 0.5 < t && !self.ground_cover(h.material, h.cell))
                || self.pick_body(self.controls.reach_m).is_some_and(|(_, d, _)| d < t)
            {
                return None;
            }
            (self.camera.pos + dir * t).floor().as_ivec3().with_y(y)
        } else {
            let h = hit?;
            let mut p = h.cell;
            if self.ground_cover(h.material, h.cell) {
                for _ in 0..7 * r {
                    if terrain(self.site_material(p)) {
                        break;
                    }
                    p.y -= 1;
                }
            }
            if !free {
                p.y += 1;
                if h.normal.y == 0 && (!terrain(h.material) || h.material == ids::SANDSTONE) && !self.ground_cover(h.material, h.cell) {
                    // Find the top of a rim from its side face.
                    for _ in 0..24 * r {
                        if !papinvox_core::material::blocks_player(self.site_material(p)) {
                            break;
                        }
                        p.y += 1;
                    }
                    // From ground level the lintel, not the empty tile
                    // between the camera and the wall, carries the roof.
                    let frame = matches!(h.material, PLANKS | POST | BEAM_X | BEAM_Z | ids::BRICK | ids::SANDSTONE);
                    let top = frame
                        && (matches!(part, Roof | Beam | Gable | Post | Hip | Valley | Awning | Pergola)
                            || (part == Floor && papinvox_core::material::blocks_player(self.site_material(p - IVec3::Y * (2 * r + 1)))));
                    if !top {
                        p += h.normal;
                        if part == Floor && frame {
                            p.y -= 2 * r;
                        }
                    }
                }
            }
            p
        };
        let mut turns = kit.turns;
        if !free {
            let local = at.rem_euclid(IVec3::splat(side)).with_y(0);
            at -= local;
            if part.follows_edge() {
                // Follow all four edges until a deliberate rotation locks
                // the axis for laying a run of parallel walls.
                let across = if kit.locked_edge() { turns % 2 == 0 } else { local.z.min(side - 1 - local.z) <= local.x.min(side - 1 - local.x) };
                turns = if across {
                    if local.z < side / 2 {
                        0
                    } else {
                        2
                    }
                } else if local.x < side / 2 {
                    3
                } else {
                    1
                };
            } else if part == Post {
                turns = match (local.x < side / 2, local.z < side / 2) {
                    (true, true) => 0,
                    (false, true) => 1,
                    (false, false) => 2,
                    (true, false) => 3,
                };
            }
        }
        if matches!(part, Floor | Platform) && plane.is_none() && !free && hit.is_some_and(|h| terrain(h.material) || self.ground_cover(h.material, h.cell)) {
            // Seat the first tile on the highest patch under its footprint.
            // Walk brick layers downward and stop after the first solid layer.
            let cap = at.y + 6 * r;
            let a = brick_of(at);
            let end = brick_of(at + IVec3::new(side - 1, 6 * r - 1, side - 1));
            for y in (a.y..=end.y).rev() {
                for z in a.z..=end.z {
                    for x in a.x..=end.x {
                        let k = IVec3::new(x, y, z);
                        let Some(b) = self.site_brick(k) else { continue };
                        if matches!(b, Brick::Empty) {
                            continue;
                        }
                        let o = k * BRICK;
                        let lo = o.max(at);
                        let hi = (o + IVec3::splat(BRICK)).min(IVec3::new(at.x + side, cap, at.z + side));
                        for dy in (lo.y..hi.y).rev() {
                            if (lo.z..hi.z).any(|dz| (lo.x..hi.x).any(|dx| terrain(b.get(cell_index_in_brick(IVec3::new(dx, dy, dz)))))) {
                                at.y = dy + 1;
                                break;
                            }
                        }
                    }
                }
                if at.y > y * BRICK {
                    break;
                }
            }
        }
        at.y += kit.lift * r;
        let mut blocks = plan(part, at, turns, kit.mirrored, FINISHES[kit.finish].0, r);
        if free {
            // The anchor is the face under the pointer. Align the rotated
            // piece flush with it, even under a ceiling or on a wall.
            let h = hit?;
            let (lo, hi) = bounds(&blocks);
            let centre = lo + (hi - lo) / 2;
            let mut delta = (at - centre).with_y(0);
            let normal = if self.ground_cover(h.material, h.cell) { IVec3::Y } else { h.normal };
            for axis in 0..3 {
                if normal[axis] > 0 {
                    delta[axis] = at[axis] + 1 - lo[axis];
                } else if normal[axis] < 0 {
                    delta[axis] = at[axis] - hi[axis];
                }
            }
            for b in &mut blocks {
                b.lo += delta;
                b.hi += delta;
            }
        }
        let shared = part.panel();
        let mut space = false;
        let mut reason = None;
        for &b in &blocks {
            match self.check_block(b, shared) {
                Ok(any) => space |= any,
                Err(why) => {
                    reason = Some(why);
                    break;
                }
            }
        }
        if !space && reason.is_none() {
            reason = Some("Space occupied")
        }
        Some(Site { blocks, reason, base: at.y, turns, replacing: false, opening: None })
    }

    pub(in crate::engine) fn kit_finish(&mut self) {
        self.field.kit.stroke = None;
        if self.kit_targeting() {
            self.match_piece();
            return;
        }
        if self.field.kit.detail() {
            if let Some(h) = self.pick_unblocked().filter(|h| h.material != ids::WATER) {
                self.field.kit.sample = Some(h.material);
            }
        } else if !matches!(PARTS[self.field.kit.index].0, Post | Beam) {
            let k = &mut self.field.kit;
            k.finish = (k.finish + 1) % FINISHES.len();
        }
    }

    fn continue_kit_stroke(&mut self, op: u64) {
        if let Some(prev) = self.field.kit.stroke.replace(op) {
            self.join_edits(prev, op);
        }
    }

    pub(super) fn use_kit(&mut self, left: bool) {
        if self.kit_targeting() {
            if left && self.field.kit.stamped_at != Some(self.sim.tick) {
                self.remove_piece();
            }
            return;
        }
        if let Some(start) = self.field.kit.line {
            if left {
                self.place_span(start);
            } else {
                self.field.kit.line = None;
            }
            return;
        }
        if self.field.kit.detail() {
            if let Some(h) = self.pick_unblocked() {
                if left && h.material != ids::WATER {
                    let op = self.edit(EditShape::Cell(h.cell), AIR);
                    self.continue_kit_stroke(op);
                } else if !left {
                    let p = h.cell + h.normal;
                    let mat = self.field.kit.detail_material();
                    if self.check_block(Block { lo: p, hi: p + IVec3::ONE, mat }, false).is_ok() {
                        let op = self.edit(EditShape::Cell(p), mat);
                        self.continue_kit_stroke(op);
                    }
                }
            }
            return;
        }
        if !left {
            if self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight) {
                if self.field.kit.gable() {
                    self.field.kit.mirrored = !self.field.kit.mirrored;
                } else {
                    self.field.kit.reset_level();
                }
            } else {
                let k = &mut self.field.kit;
                k.turns = (k.resolved.take().unwrap_or(k.turns) + 1) % 4;
                k.edge_lock = true;
            }
            return;
        }
        // Two clicks before the world consumes its queued command still
        // refer to the same pre-edit scene.
        if self.field.kit.stamped_at == Some(self.sim.tick) {
            return;
        }
        let Some(site) = self.kit_site() else {
            if self.field.kit.stroke.is_none() {
                self.status = self.ui_text("Aim at a surface").into();
            }
            return;
        };
        if let Some(why) = site.reason {
            if self.field.kit.stroke.is_none() {
                self.status = self.ui_text(why).into();
            }
            return;
        }
        let (lo, hi) = bounds(&site.blocks);
        let size = hi - lo;
        if size.as_i64vec3().element_product() > papinvox_core::prefab::MAX_CELLS as i64 {
            self.status = self.ui_text("Plan exceeds the stamp limit").into();
            return;
        }
        let prefab = self.field.kit.prefab(&site);
        if PARTS[self.field.kit.index].0 == Floor && !self.unsnapped() {
            self.field.kit.level = Some(site.base);
            self.field.kit.lift = 0;
        }
        let op_id = self.next_op();
        self.sim.submit(Command::Stamp { op_id, at: lo, prefab });
        self.field.kit.stamped_at = Some(self.sim.tick);
        self.history.push(op_id);
        if let Some(cut) = site.opening {
            // Build the new framing before removing any infill. Both
            // commands are published in the same tick and undo together.
            let cut_id = self.next_op();
            self.sim.submit(Command::Edit { op_id: cut_id, shape: EditShape::Box { min: cut.lo, max: cut.hi }, material: AIR });
            self.history.push(cut_id);
            self.join_edits(op_id, cut_id);
        }
        if PARTS[self.field.kit.index].0 == Floor && !self.unsnapped() {
            self.continue_kit_stroke(op_id);
        }
        self.builtin_sound(Sound::Place, Some(lo.as_vec3()), 0.8);
        self.brush_pulse = Some((self.sim.tick, false));
    }

    pub(in crate::engine) fn kit_preview(&mut self) {
        self.field.kit.resolved = None;
        self.field.kit.replacing = false;
        self.field.kit.target = None;
        self.field.kit.dimensions = None;
        if self.kit_targeting() {
            self.preview_removal();
            return;
        }
        if let Some(start) = self.field.kit.line {
            self.preview_span(start);
            return;
        }
        let mint = [0.28, 1., 0.82, 0.92];
        if self.field.kit.detail() {
            if let Some(h) = self.pick_unblocked() {
                self.outline_box(h.cell, h.cell + IVec3::ONE, mint);
            }
            return;
        }
        let Some(site) = self.kit_site() else {
            self.field.kit.reason = Some("Aim at a surface");
            return;
        };
        self.field.kit.reason = site.reason;
        self.field.kit.replacing = site.replacing;
        self.field.kit.resolved = Some(site.turns);
        self.ui.blueprint = papinvox_render::Blueprint::project(
            &self.camera,
            self.ui.size,
            site.reason.is_some(),
            site.blocks.into_iter().chain(site.opening).map(|b| (b.lo, b.hi, b.mat)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_orientations_fit_the_preview_and_save_limits() {
        for r in [1, 2, 4, 8] {
            for (part, name) in PARTS {
                if part == Detail {
                    continue;
                }
                for turn in 0..4 {
                    for mirrored in [true, false] {
                        let boxes = plan(part, IVec3::ZERO, turn, mirrored, ids::PLANKS, r);
                        assert!(!boxes.is_empty() && boxes.len() <= papinvox_render::Blueprint::MAX_BOXES);
                        let mut min = IVec3::MAX;
                        let mut max = IVec3::MIN;
                        for (i, b) in boxes.iter().enumerate() {
                            assert!(b.hi.cmpgt(b.lo).all(), "{name} {turn}");
                            assert!(boxes[..i].iter().all(|a| !a.crosses(b.lo, b.hi)), "{name} {turn}");
                            min = min.min(b.lo);
                            max = max.max(b.hi);
                        }
                        assert!((max - min).as_i64vec3().element_product() <= papinvox_core::prefab::MAX_CELLS as i64, "{name} {turn} at {r}");
                    }
                }
            }
        }
    }
}
