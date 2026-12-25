//! Two-click shape tools (line, box, room, ball), the fill tool, and undo
//! and redo. Every gesture is made of ordinary edits and stamps, so saves
//! and replays know nothing about it, and is undone in one step.

use super::menu::Tool;
use super::*;

/// Largest shape a tool makes, in cells of its box.
const MAX_SHAPE_CELLS: i64 = 24_000_000;
/// Largest fill, in cells.
const MAX_FILL_CELLS: usize = 1_500_000;
/// Half the width of the area a fill looks at, metres.
const FILL_REACH_M: f32 = 6.0;

/// What the last undos can bring back, and which edits belong together.
#[derive(Default)]
pub(super) struct Edits {
    /// Op ids of the undos made last, one entry for each gesture.
    redo: Vec<Vec<u64>>,
    /// History length after the last undo or redo: an edit made since
    /// (also one a game pushed itself) ends what can be redone.
    redo_len: usize,
    /// Gestures of several ops, by the id of their last one (the one in
    /// [`Engine::history`]), oldest op first.
    groups: std::collections::HashMap<u64, Vec<u64>>,
}

impl Edits {
    /// Drop `op` from every gesture: it can no longer be undone.
    pub(super) fn forget(&mut self, op: u64) {
        self.groups.remove(&op);
        for ops in self.groups.values_mut() {
            ops.retain(|&o| o != op);
        }
    }

    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }
}

/// One end of a shape.
#[derive(Clone, Copy)]
pub(super) struct End {
    /// Centre of the brush-sized cube at this end.
    at: IVec3,
    /// How far it is from the eye, cells: where the second point floats
    /// when the crosshair is on the sky.
    distance: f32,
    /// It stands on the ground (not on a wall or in the air).
    ground: bool,
}

/// The first click of a shape tool.
#[derive(Clone, Copy)]
pub(super) struct Anchor {
    end: End,
    dig: bool,
}

fn cube(center: IVec3, r: i32) -> (IVec3, IVec3) {
    (center - IVec3::splat(r), center + IVec3::splat(r + 1))
}

fn volume((lo, hi): (IVec3, IVec3)) -> i64 {
    let d = (hi - lo).as_i64vec3();
    d.x * d.y * d.z
}

/// A line of brush cubes from `a` to `b` as boxes: one for each step across
/// its longest axis, so a level or upright line is a single box.
fn line_boxes(a: IVec3, b: IVec3, r: i32) -> Vec<(IVec3, IVec3)> {
    let d = b - a;
    let n = d.abs().max_element();
    let at = |i: i32| if n == 0 { a } else { a + (d.as_vec3() * (i as f32 / n as f32)).round().as_ivec3() };
    let long = if d.x.abs() == n {
        IVec3::X
    } else if d.y.abs() == n {
        IVec3::Y
    } else {
        IVec3::Z
    };
    let across = |p: IVec3| p * (IVec3::ONE - long);
    let mut out = vec![];
    let mut from = a;
    let mut last = a;
    for i in 1..=n {
        let p = at(i);
        if across(p) != across(last) {
            out.push((from, last));
            from = p;
        }
        last = p;
    }
    out.push((from, last));
    out.into_iter().map(|(p, q)| (p.min(q) - IVec3::splat(r), p.max(q) + IVec3::splat(r + 1))).collect()
}

/// Floor, four walls and roof of the box, `t` cells thick; the whole box
/// when nothing would be left inside.
fn room_boxes((lo, hi): (IVec3, IVec3), t: i32) -> Vec<(IVec3, IVec3)> {
    if (hi - lo).min_element() <= 2 * t {
        return vec![(lo, hi)];
    }
    let b = |x0, y0, z0, x1, y1, z1| (IVec3::new(x0, y0, z0), IVec3::new(x1, y1, z1));
    vec![
        b(lo.x, lo.y, lo.z, hi.x, lo.y + t, hi.z),
        b(lo.x, lo.y + t, lo.z, lo.x + t, hi.y - t, hi.z),
        b(hi.x - t, lo.y + t, lo.z, hi.x, hi.y - t, hi.z),
        b(lo.x + t, lo.y + t, lo.z, hi.x - t, hi.y - t, lo.z + t),
        b(lo.x + t, lo.y + t, hi.z - t, hi.x - t, hi.y - t, hi.z),
        b(lo.x, hi.y - t, lo.z, hi.x, hi.y, hi.z),
    ]
}

impl Tool {
    /// Does the tool take two clicks?
    pub(super) fn is_shape(self) -> bool {
        matches!(self, Self::Line | Self::Box | Self::Room | Self::Ball)
    }
}

impl Engine {
    /// Make the ops pushed to [`Engine::history`] since it was `mark` long
    /// one step for undo. Steps that were already groups are taken in
    /// whole.
    pub fn group_since(&mut self, mark: usize) {
        if self.history.len() > mark + 1 {
            let steps = self.history.split_off(mark);
            let last = steps[steps.len() - 1];
            let ops = steps.into_iter().flat_map(|op| self.edits.groups.remove(&op).unwrap_or_else(|| vec![op])).collect();
            self.history.push(last);
            self.edits.groups.insert(last, ops);
        }
    }

    /// Extend an ongoing gesture without including intervening edits
    /// or an operation that the user has already undone.
    pub fn join_edits(&mut self, previous: u64, next: u64) {
        if !self.history.ends_with(&[previous, next]) {
            return;
        }
        let mut group = self.edits.groups.remove(&previous).unwrap_or_else(|| vec![previous]);
        group.extend(self.edits.groups.remove(&next).unwrap_or_else(|| vec![next]));
        self.edits.groups.insert(next, group);
        self.history.pop();
        *self.history.last_mut().unwrap() = next;
    }

    /// Take back the last edit in [`Engine::history`] (every part of it,
    /// for a shape made of several); false when there is none.
    /// [`Engine::redo_last`] brings it back.
    pub fn undo_last(&mut self) -> bool {
        self.build_event(BuildEvent::Settle);
        if self.history.len() != self.edits.redo_len {
            self.edits.redo.clear();
        }
        let Some(last) = self.history.pop() else {
            self.status = "Nothing to undo".into();
            return false;
        };
        let ops = self.edits.groups.remove(&last).unwrap_or_else(|| vec![last]);
        if ops.iter().any(|&op| self.sim.forgot(op)) {
            // (half of it would be a ruin, and all before it is gone as well)
            self.history.clear();
            self.edits.groups.clear();
            self.edits.redo_len = 0;
            self.status = "That is too long ago to undo".into();
            return false;
        }
        let undone = self.undo_all(ops);
        self.edits.redo.push(undone);
        self.edits.redo_len = self.history.len();
        self.status = "Edit undone".into();
        true
    }

    /// Undo these operations, the last first, over as many ticks as so much
    /// takes. Returns the ids of the undos in their order.
    fn undo_all(&mut self, ops: Vec<u64>) -> Vec<u64> {
        let undos: Vec<_> = ops.into_iter().rev().map(|target| Command::Undo { op_id: self.next_op(), target }).collect();
        let ids = undos.iter().filter_map(Command::op_id).collect();
        self.sim.submit_work(undos);
        ids
    }

    /// Bring back what [`Engine::undo_last`] took back last, unless
    /// something was edited since; false when there is nothing.
    pub fn redo_last(&mut self) -> bool {
        self.build_event(BuildEvent::Settle);
        if self.history.len() != self.edits.redo_len {
            self.edits.redo.clear();
        }
        let kept = |ops: &Vec<u64>| !ops.iter().any(|&op| self.sim.forgot(op));
        let Some(undone) = self.edits.redo.pop().filter(kept) else {
            self.edits.redo.clear();
            self.status = "Nothing to redo".into();
            return false;
        };
        // an undo is recorded like an edit: undoing it is the redo
        let mark = self.history.len();
        let again = self.undo_all(undone);
        self.history.extend(again);
        self.group_since(mark);
        self.edits.redo_len = self.history.len();
        self.status = "Edit redone".into();
        true
    }

    /// Where a click of a shape tool lands: the centre of the brush cube on
    /// the surface (in it when digging), or in the air, once the first point
    /// is set, as far away as that one.
    fn shape_point(&self, dig: bool) -> Option<End> {
        let r = self.controls.brush.max(0);
        if let Some(h) = self.pick_unblocked() {
            let at = if dig { h.cell } else { h.cell + h.normal * (r + 1) };
            return Some(End { at, distance: h.t, ground: !dig && h.normal == IVec3::Y });
        }
        let distance = self.anchor?.end.distance;
        Some(End { at: (self.camera.pos + self.camera.forward() * distance).floor().as_ivec3(), distance, ground: false })
    }

    /// The box holding both ends of the shape. A room marked out on the
    /// ground gets headroom over the higher end; a second point on a wall
    /// or in the air sets the height itself.
    fn shape_bounds(&self, a: End, b: End) -> (IVec3, IVec3) {
        let r = self.controls.brush.max(0);
        if self.menu.tool == Tool::Ball {
            return EditShape::Sphere { center: a.at, radius: self.ball_radius(a.at, b.at) }.bounds();
        }
        let ((a0, a1), (b0, b1)) = (cube(a.at, r), cube(b.at, r));
        let (lo, mut hi) = (a0.min(b0), a1.max(b1));
        if self.menu.tool == Tool::Room && a.ground && b.ground {
            hi.y += 2 * r + 1 + (2.4 * Self::cells_per_metre()).round() as i32;
        }
        (lo, hi)
    }

    fn ball_radius(&self, a: IVec3, b: IVec3) -> f32 {
        (b - a).as_vec3().length().max(self.controls.brush.max(0) as f32) + 0.5
    }

    /// The boxes or ball between two points with the equipped tool.
    fn shape_parts(&self, a: End, b: End, dig: bool) -> Vec<EditShape> {
        let r = self.controls.brush.max(0);
        let boxes = match self.menu.tool {
            Tool::Ball => return vec![EditShape::Sphere { center: a.at, radius: self.ball_radius(a.at, b.at) }],
            Tool::Line => line_boxes(a.at, b.at, r),
            Tool::Room if !dig => room_boxes(self.shape_bounds(a, b), 2 * r + 1),
            _ => vec![self.shape_bounds(a, b)],
        };
        boxes.into_iter().map(|(min, max)| EditShape::Box { min, max }).collect()
    }

    /// A click of a shape tool: the first sets one end, the second makes the
    /// shape (left digs, right builds). The other button gives up.
    pub(super) fn shape_click(&mut self, dig: bool) {
        let Some(first) = self.anchor else {
            if let Some(end) = self.shape_point(dig) {
                self.anchor = Some(Anchor { end, dig });
                self.status.clear();
            }
            return;
        };
        if first.dig != dig {
            self.anchor = None;
            self.status = "Shape cancelled".into();
            return;
        }
        let Some(b) = self.shape_point(dig) else { return };
        let Some(material) = self.shape_material(dig) else { return };
        if volume(self.shape_bounds(first.end, b)) > MAX_SHAPE_CELLS && self.menu.tool != Tool::Line {
            self.status = "That shape is too large".into();
            return;
        }
        let parts = self.shape_parts(first.end, b, dig);
        if !dig && parts.iter().any(|s| s.contains(self.camera.pos.floor().as_ivec3()) || self.player.as_ref().is_some_and(|p| p.overlaps_shape(s))) {
            self.status = "Step clear of the shape".into();
            return;
        }
        let (mark, heard) = (self.history.len(), self.sounds.len());
        for s in parts {
            self.edit(s, material);
            // one sound for the shape, however many parts it has
            self.sounds.truncate(heard + 1);
        }
        self.group_since(mark);
        self.anchor = None;
        self.status = format!("{} {}", self.menu.tool.label(), if dig { "dug" } else { "built" });
    }

    fn shape_material(&mut self, dig: bool) -> Option<MaterialId> {
        if dig {
            return Some(AIR);
        }
        let m = self.controls.materials.get(self.controls.selected).copied().unwrap_or(ids::STONE);
        if m == ids::WATER {
            self.status = "Choose a solid material first".into();
            return None;
        }
        Some(m)
    }

    /// Fill the hollow under the crosshair with the material, level with the
    /// cell clicked (a pit, a trench, the gap between walls). Refused when
    /// it has an open side.
    pub(super) fn fill_click(&mut self) {
        let Some(material) = self.shape_material(false) else { return };
        let Some(h) = self.pick_unblocked().filter(|h| h.normal != IVec3::ZERO) else { return };
        let cells = match self.hollow(h.cell + h.normal) {
            Ok(cells) => cells,
            Err(e) => {
                self.status = e.into();
                return;
            }
        };
        let eye = self.camera.pos.floor().as_ivec3();
        if cells.iter().any(|&c| c == eye || self.player.as_ref().is_some_and(|p| p.overlaps_shape(&EditShape::Cell(c)))) {
            self.status = "Step out of the hollow first".into();
            return;
        }
        // in slabs that fit a prefab each
        let (lo, hi) = cells.iter().fold((IVec3::MAX, IVec3::MIN), |(a, b), &c| (a.min(c), b.max(c + IVec3::ONE)));
        let d = hi - lo;
        let thick = (papinvox_core::prefab::MAX_CELLS as i32 / (d.x * d.y)).max(1);
        let count = cells.len();
        let mut slabs: Vec<Prefab> = (0..(d.z + thick - 1) / thick).map(|i| Prefab::new(IVec3::new(d.x, d.y, thick.min(d.z - i * thick)))).collect();
        for c in cells {
            let p = c - lo;
            slabs[(p.z / thick) as usize].set(IVec3::new(p.x, p.y, p.z % thick), material);
        }
        let mark = self.history.len();
        for (i, p) in slabs.into_iter().enumerate() {
            self.stamp(Arc::new(p), lo + IVec3::Z * (i as i32 * thick));
        }
        self.group_since(mark);
        self.status = format!("Filled {count} cells");
    }

    /// The air cells joined to `start` no higher than it.
    fn hollow(&self, start: IVec3) -> Result<Vec<IVec3>, &'static str> {
        const OPEN: &str = "Not closed: aim lower, or wall the open side";
        let reach = (FILL_REACH_M * Self::cells_per_metre()) as i32;
        let side = 2 * reach + 1;
        let (lo, dims) = (start - IVec3::splat(reach), IVec3::new(side, reach + 1, side));
        // past the loaded land, the land drawn round the eye stands in
        let mut seen_chunk: Option<(IVec3, Option<&papinvox_core::world::Chunk>)> = None;
        let mut solid = |p: IVec3| -> Option<bool> {
            let c = p.div_euclid(IVec3::splat(CHUNK));
            let chunk = match seen_chunk {
                Some((at, ch)) if at == c => ch,
                _ => {
                    let ch = self.sim.world.chunk(c).or_else(|| self.near().and_then(|l| l.world.chunk(c)));
                    seen_chunk = Some((c, ch));
                    ch
                }
            };
            chunk.map(|ch| !is_empty(ch.get(p.rem_euclid(IVec3::splat(CHUNK)))))
        };
        let index = |p: IVec3| {
            let q = p - lo;
            ((q.z * dims.y + q.y) * dims.x + q.x) as usize
        };
        let mut seen = vec![0u64; (dims.x as usize * dims.y as usize * dims.z as usize).div_ceil(64)];
        let mut cells = vec![start];
        seen[index(start) / 64] |= 1 << (index(start) % 64);
        let mut next = 0;
        while let Some(&p) = cells.get(next) {
            next += 1;
            for step in [IVec3::NEG_Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z, IVec3::Y] {
                let q = p + step;
                if q.y > start.y {
                    continue;
                }
                if q.cmplt(lo).any() || q.cmpge(lo + dims).any() {
                    return Err(OPEN);
                }
                let i = index(q);
                if seen[i / 64] & (1 << (i % 64)) != 0 {
                    continue;
                }
                seen[i / 64] |= 1 << (i % 64);
                if !solid(q).ok_or(OPEN)? {
                    if cells.len() >= MAX_FILL_CELLS {
                        return Err(OPEN);
                    }
                    cells.push(q);
                }
            }
        }
        Ok(cells)
    }

    /// Name and hint of a shape or fill tool for the line over the bar: what
    /// to click, or the size so far in metres.
    pub(super) fn shape_hint(&self) -> String {
        if self.menu.tool == Tool::Fill {
            return "Left: dig   Right: fill the hollow".into();
        }
        let Some(a) = self.anchor else {
            return "Left: dig   Right: build   (2 clicks)".into();
        };
        let Some(b) = self.shape_point(a.dig) else { return String::new() };
        let m = papinvox_core::VOXEL_M;
        let size = match self.menu.tool {
            Tool::Ball => format!("{:.1} m across", 2.0 * self.ball_radius(a.end.at, b.at) * m),
            Tool::Line => format!("{:.1} m", ((b.at - a.end.at).as_vec3().length() + 1.0) * m),
            _ => {
                let (lo, hi) = self.shape_bounds(a.end, b);
                let d = (hi - lo).as_vec3() * m;
                format!("{:.1} x {:.1} x {:.1} m", d.x, d.y, d.z)
            }
        };
        let (go, stop) = if a.dig { ("Left: dig", "Right") } else { ("Right: build", "Left") };
        format!("{size}   {go}   {stop}: cancel")
    }

    /// Outline of the shape the second click would make, or of the brush
    /// cube the first click would start from.
    pub(super) fn shape_preview(&mut self) {
        let r = self.controls.brush.max(0);
        let color = if self.anchor.is_some_and(|a| a.dig) { [1.0, 0.62, 0.28, 1.0] } else { [0.74, 0.90, 0.52, 1.0] };
        let Some(b) = self.shape_point(self.anchor.is_some_and(|a| a.dig)) else { return };
        let Some(first) = self.anchor else {
            let (lo, hi) = cube(b.at, r);
            self.outline_box(lo, hi, color);
            return;
        };
        let (ends, a, b) = ((first.end, b), first.end.at, b.at);
        match self.menu.tool {
            Tool::Line => {
                for end in [a, b] {
                    let (lo, hi) = cube(end, r);
                    self.outline_box(lo, hi, color);
                }
                // the long edges
                for i in 0..8 {
                    let corner = (IVec3::new(i & 1, (i >> 1) & 1, i >> 2) * (2 * r + 1) - IVec3::splat(r)).as_vec3();
                    self.dotted(a.as_vec3() + corner, b.as_vec3() + corner, color);
                }
            }
            Tool::Ball => {
                let (c, radius) = (a.as_vec3() + 0.5, self.ball_radius(a, b));
                for (u, v) in [(Vec3::X, Vec3::Y), (Vec3::X, Vec3::Z), (Vec3::Y, Vec3::Z)] {
                    let at = |i: i32| {
                        let (s, k) = (i as f32 * std::f32::consts::TAU / 32.0).sin_cos();
                        c + (u * k + v * s) * radius
                    };
                    for i in 0..32 {
                        self.dotted(at(i), at(i + 1), color);
                    }
                }
            }
            _ => {
                let (lo, hi) = self.shape_bounds(ends.0, ends.1);
                self.outline_box(lo, hi, color);
            }
        }
    }

    pub fn outline_box(&mut self, lo: IVec3, hi: IVec3, color: [f32; 4]) {
        let corner = |i: i32| (lo + IVec3::new(i & 1, (i >> 1) & 1, i >> 2) * (hi - lo)).as_vec3();
        for i in 0..8 {
            for axis in [1, 2, 4] {
                if i & axis == 0 {
                    self.dotted(corner(i), corner(i | axis), color);
                }
            }
        }
    }

    pub(super) fn outline_ball(&mut self, centre: Vec3, radius: f32, color: [f32; 4]) {
        let (_, right, up) = self.camera.basis();
        let point = |i: i32| {
            let (s, c) = (i as f32 * std::f32::consts::TAU / 24.0).sin_cos();
            centre + (right * c + up * s) * radius
        };
        for i in 0..24 {
            self.dotted(point(i), point(i + 1), color);
        }
    }

    /// A bounded number of dots along a line in the world, projected after
    /// temporal AA; the part behind the eye is cut off.
    pub fn dotted(&mut self, a: Vec3, b: Vec3, color: [f32; 4]) {
        let (f, r, u) = self.camera.basis();
        let (w, h) = self.ui.size;
        let mid = Vec2::new(w as f32, h as f32) * 0.5;
        let focus = mid.y / (self.camera.fov_y * 0.5).tan();
        let dot = (h as f32 / 360.0).max(1.0);
        let (mut a, mut b) = (a - self.camera.pos, b - self.camera.pos);
        let (da, db) = (f.dot(a), f.dot(b));
        const NEAR: f32 = 0.1;
        if da < NEAR && db < NEAR {
            return;
        }
        if da < NEAR {
            a = a.lerp(b, (NEAR - da) / (db - da));
        } else if db < NEAR {
            b = b.lerp(a, (NEAR - db) / (da - db));
        }
        let project = |d: Vec3| mid + Vec2::new(r.dot(d), -u.dot(d)) * (focus / f.dot(d).max(NEAR * 0.5));
        let (a, b) = (project(a), project(b));
        // the dots go to the part of the line on the screen
        let (mut t0, mut t1) = (0.0f32, 1.0f32);
        for (from, to, max) in [(a.x, b.x, w as f32), (a.y, b.y, h as f32)] {
            let d = to - from;
            if d.abs() < 1e-6 {
                if from < 0.0 || from > max {
                    return;
                }
                continue;
            }
            let (p, q) = (-from / d, (max - from) / d);
            t0 = t0.max(p.min(q));
            t1 = t1.min(p.max(q));
        }
        if t1 < t0 {
            return;
        }
        let (a, b) = (a.lerp(b, t0), a.lerp(b, t1));
        let steps = (a.distance(b) / (dot * 3.0)).ceil().clamp(1.0, 256.0) as i32;
        for j in 0..=steps {
            let q = a.lerp(b, j as f32 / steps as f32);
            if q.cmpge(Vec2::ZERO).all() && q.cmplt(mid * 2.0).all() {
                self.ui.rect(q.x - 1.0, q.y - 1.0, dot + 2.0, dot + 2.0, [0.10, 0.16, 0.15, 1.0]);
                self.ui.rect(q.x, q.y, dot, dot, color);
            }
        }
    }
}
