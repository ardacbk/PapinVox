//! The marked box and what can be done with it (copy, cut, delete, fill,
//! repaint), the paint brush and the material picker. Every change goes
//! through [`Engine::edit`] or [`Engine::stamp`], so each is one undo step
//! and replays like any other command.
use super::menu::Tool;
use super::*;
use papinvox_core::material::is_foliage;
use papinvox_core::prefab::MAX_CELLS;

/// Materials on the bar at the bottom of the screen (keys 1-9); the rest
/// of [`Controls::materials`] is in the inventory.
pub(super) const BAR_SLOTS: usize = 9;

/// What can be done with the marked box.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BoxOp {
    Copy,
    /// Copy, then delete.
    Cut,
    Delete,
    /// Every cell becomes the material.
    Fill(MaterialId),
    /// Only what is already solid there changes material.
    Repaint(MaterialId),
}

/// The cells of `shape` that `material` would recolour, as a prefab at the
/// shape's minimum corner. Air and water stay, and leaves and flowers only
/// swap among themselves: what holds other things up keeps doing so.
/// `surface` takes only cells open to air or water.
fn recoloured(world: &World, shape: &EditShape, material: MaterialId, surface: bool) -> Option<(Prefab, IVec3)> {
    let (lo, hi) = shape.bounds();
    let mut out = Prefab::new(hi - lo);
    let open = |p: IVec3| matches!(world.material(p), AIR | ids::WATER);
    let mut any = false;
    shape.for_each_cell(|p| {
        let m = world.material(p);
        if m == AIR || m == ids::WATER || m == material || is_foliage(m) != is_foliage(material) {
            return;
        }
        if surface && ![IVec3::X, IVec3::Y, IVec3::Z].into_iter().any(|d| open(p + d) || open(p - d)) {
            return;
        }
        out.set(p - lo, material);
        any = true;
    });
    if !any {
        return None;
    }
    // only the box that changes, so the stamp touches no more than it must
    let (trimmed, off) = out.trimmed();
    Some((trimmed, lo + off))
}

impl Engine {
    /// Give the cells in `shape` another material on the next tick without
    /// changing their shape; `surface` leaves what is under the surface as
    /// it is. Returns the op id, or `None` when nothing there would change.
    pub fn paint(&mut self, shape: EditShape, material: MaterialId, surface: bool) -> Option<u64> {
        if material == AIR || material == ids::WATER {
            return None;
        }
        let (prefab, at) = recoloured(&self.sim.world, &shape, material, surface)?;
        Some(self.stamp(Arc::new(prefab), at))
    }

    /// The material in hand (the selected slot).
    pub fn material_in_hand(&self) -> MaterialId {
        self.controls.materials.get(self.controls.selected).copied().unwrap_or(ids::STONE)
    }

    /// The paint tool: the brush centred on the cell under the crosshair.
    pub(super) fn paint_target(&mut self) {
        let material = self.material_in_hand();
        if material == ids::WATER {
            self.status = "Water cannot be painted on".into();
            return;
        }
        let Some(h) = self.pick_unblocked() else { return };
        let r = self.controls.brush.max(0);
        let shape = if self.controls.cube_brush {
            EditShape::Box { min: h.cell - IVec3::splat(r), max: h.cell + IVec3::splat(r + 1) }
        } else {
            EditShape::Sphere { center: h.cell, radius: r as f32 + 0.5 }
        };
        self.paint(shape, material, true);
    }

    /// Take the material under the crosshair (terrain or a loose piece) in
    /// hand. One that is not on the bar takes the selected slot; what was
    /// there stays in the inventory.
    pub fn pick_material(&mut self) -> Option<MaterialId> {
        let reach = self.controls.reach_m;
        let (o, d) = (self.camera.pos, self.camera.forward());
        let body = self
            .sim
            .bodies
            .iter()
            .filter_map(|b| b.raycast(o, d, reach * Self::cells_per_metre()).map(|h| (h.t, b.get(h.local_cell))))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let m = match (self.pick(reach), body) {
            (Some(h), Some((t, m))) => {
                if t < h.t {
                    m
                } else {
                    h.material
                }
            }
            (Some(h), None) => h.material,
            (None, Some((_, m))) => m,
            (None, None) => return None,
        };
        if m == AIR || m == ids::WATER {
            return None;
        }
        if !self.controls.materials.contains(&m) {
            if !self.controls.pick_any {
                self.status = "That material is not in the inventory".into();
                return None;
            }
            self.controls.materials.push(m);
        }
        let i = self.controls.materials.iter().position(|&x| x == m)?;
        self.take_material(i);
        self.status = format!("Picked {}", papinvox_core::material::get(m).map_or("material", |m| m.name));
        Some(m)
    }

    /// Select the material at `i` in the inventory; one that is not on the
    /// bar trades places with the selected slot.
    pub(super) fn take_material(&mut self, i: usize) {
        let mut slot = i;
        if i >= BAR_SLOTS {
            slot = self.controls.selected.min(BAR_SLOTS - 1);
            self.controls.materials.swap(slot, i);
        }
        self.select_material(slot);
    }

    /// The marked box as `[min, max)`, once both corners are set.
    pub fn selected_box(&self) -> Option<(IVec3, IVec3)> {
        let [Some(a), Some(b)] = self.selection else { return None };
        Some((a.min(b), a.max(b) + IVec3::ONE))
    }

    /// Move the marked box's top by `cells` (it stays at least one high).
    pub(super) fn raise_box(&mut self, cells: i32) {
        let Some((lo, hi)) = self.selected_box() else { return };
        self.selection = [Some(lo), Some(IVec3::new(hi.x - 1, (hi.y - 1 + cells).max(lo.y), hi.z - 1))];
    }

    /// Carry out `op` on the marked box. False (with the reason in
    /// [`Engine::status`]) when it cannot be done.
    pub fn box_op(&mut self, op: BoxOp) -> bool {
        let Some((lo, hi)) = self.selected_box() else {
            self.status = "Mark both corners with Box select first".into();
            return false;
        };
        let size = hi - lo;
        if size.x as i64 * size.y as i64 * size.z as i64 > MAX_CELLS as i64 {
            let side = (MAX_CELLS as f32).cbrt() * papinvox_core::voxel_size_m();
            self.status = format!("The box is too large (at most {side:.0} x {side:.0} x {side:.0} m)");
            return false;
        }
        let shape = EditShape::Box { min: lo, max: hi };
        match op {
            BoxOp::Copy | BoxOp::Cut => {
                let Some(p) = self.copy(lo, hi - IVec3::ONE) else {
                    self.status = "The box is empty".into();
                    return false;
                };
                self.status = format!("{} {} x {} x {} cells", if op == BoxOp::Cut { "Cut" } else { "Copied" }, p.size.x, p.size.y, p.size.z);
                self.clipboard = Some(p);
                if op == BoxOp::Cut {
                    self.edit(shape, AIR);
                    self.selection = [None; 2];
                }
                // ready to place it
                if self.menu.tool == Tool::Select {
                    self.menu.tool = Tool::Stamp;
                }
            }
            BoxOp::Delete => {
                self.edit(shape, AIR);
                self.status = "Box deleted".into();
            }
            BoxOp::Fill(m) => {
                if m == ids::WATER {
                    self.status = "Water is poured with the water jet".into();
                    return false;
                }
                if shape.contains(self.camera.pos.floor().as_ivec3()) || self.player.as_ref().is_some_and(|p| p.overlaps_shape(&shape)) {
                    self.status = "Step out of the box first".into();
                    return false;
                }
                self.edit(shape, m);
                self.status = "Box filled".into();
            }
            BoxOp::Repaint(m) => {
                if self.paint(shape, m, false).is_none() {
                    self.status = "Nothing in the box to repaint".into();
                    return false;
                }
                self.status = "Box repainted".into();
            }
        }
        true
    }

    /// The marked box, or the one that a second corner at the crosshair
    /// would give, while Box select is equipped.
    pub(super) fn box_preview(&self) -> Option<(IVec3, IVec3)> {
        if let Some(b) = self.selected_box() {
            return Some(b);
        }
        let a = self.selection[0].or(self.selection[1])?;
        let b = self.settings.selected?.0;
        Some((a.min(b), a.max(b) + IVec3::ONE))
    }

    /// Draw the edges of `[lo, hi)` as dotted lines over the frame; what is
    /// behind the eye is cut off, so a box around the player shows too.
    pub(super) fn draw_box(&mut self, lo: IVec3, hi: IVec3, color: [f32; 4]) {
        const NEAR: f32 = 0.1;
        let (f, r, u) = self.camera.basis();
        let (w, h) = (self.ui.size.0 as f32, self.ui.size.1 as f32);
        let mid = Vec2::new(w, h) * 0.5;
        let focus = mid.y / (self.camera.fov_y * 0.5).tan();
        let dot = (h / 360.0).max(1.0);
        // right, up, depth from the eye
        let corner = |i: i32| {
            let pick = IVec3::new(i & 1, (i >> 1) & 1, i >> 2);
            let d = (lo + pick * (hi - lo)).as_vec3() - self.camera.pos;
            Vec3::new(r.dot(d), u.dot(d), f.dot(d))
        };
        let mut dots = vec![];
        for i in 0..8 {
            for axis in [1, 2, 4] {
                if i & axis != 0 {
                    continue;
                }
                let (mut a, mut b) = (corner(i), corner(i | axis));
                if a.z < NEAR && b.z < NEAR {
                    continue;
                }
                if a.z < NEAR {
                    a = a.lerp(b, (NEAR - a.z) / (b.z - a.z));
                } else if b.z < NEAR {
                    b = b.lerp(a, (NEAR - b.z) / (a.z - b.z));
                }
                let screen = |p: Vec3| mid + Vec2::new(p.x, -p.y) * (focus / p.z);
                let (a, b) = (screen(a), screen(b));
                // the part of the line on the screen
                let (mut t0, mut t1) = (0.0f32, 1.0f32);
                for (from, to, max) in [(a.x, b.x, w), (a.y, b.y, h)] {
                    let d = to - from;
                    if d.abs() < 1e-6 {
                        if from < 0.0 || from > max {
                            t1 = -1.0;
                        }
                        continue;
                    }
                    let (p, q) = (-from / d, (max - from) / d);
                    t0 = t0.max(p.min(q));
                    t1 = t1.min(p.max(q));
                }
                if t1 < t0 {
                    continue;
                }
                let (a, b) = (a.lerp(b, t0), a.lerp(b, t1));
                let steps = (a.distance(b) / (dot * 3.0)).ceil().clamp(1.0, 256.0) as i32;
                dots.extend((0..=steps).map(|j| a.lerp(b, j as f32 / steps as f32)));
            }
        }
        for q in dots {
            self.ui.rect(q.x - 1.0, q.y - 1.0, dot + 2.0, dot + 2.0, [0.10, 0.16, 0.15, 1.0]);
            self.ui.rect(q.x, q.y, dot, dot, color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> Engine {
        let mut world = World::with_chunks(IVec3::splat(1));
        world.fill_box(IVec3::ZERO, IVec3::new(32, 5, 32), ids::PLANKS);
        let mut e = Engine::new(world).unwrap();
        e.camera = Camera::look_at(Vec3::new(16.5, 16.0, 14.0), Vec3::new(16.5, 5.0, 16.5), 60.0);
        e.input.captured = true;
        e
    }

    fn step(e: &mut Engine) {
        e.step(&mut ());
        e.frame(&mut (), 0.0);
    }

    fn count(e: &Engine, m: MaterialId) -> usize {
        let mut n = 0;
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    n += (e.sim.world.material(IVec3::new(x, y, z)) == m) as usize;
                }
            }
        }
        n
    }

    #[test]
    fn paint_recolours_the_surface_and_undoes_in_one_step() {
        let mut e = scene();
        e.controls.brush = 2;
        e.controls.selected = e.controls.materials.iter().position(|&m| m == ids::BRICK).unwrap();
        e.menu.tool = Tool::Paint;
        let cell = e.pick(16.0).unwrap().cell;
        e.mouse(&mut (), MouseButton::Left, true);
        e.mouse(&mut (), MouseButton::Left, false);
        step(&mut e);
        assert_eq!(e.sim.world.material(cell), ids::BRICK);
        assert_eq!(e.sim.world.material(cell - IVec3::Y), ids::PLANKS, "under the surface stays");
        assert_eq!(e.sim.world.material(cell + IVec3::Y), AIR, "the shape stays");
        assert_eq!(count(&e, ids::BRICK) + count(&e, ids::PLANKS), 32 * 32 * 5);
        // the same stroke again changes nothing and leaves no undo step
        e.paint_target();
        assert_eq!(e.history.len(), 1);
        let op = e.history.pop().unwrap();
        e.undo(op);
        step(&mut e);
        assert_eq!(count(&e, ids::BRICK), 0);
    }

    #[test]
    fn foliage_is_not_turned_into_something_solid() {
        let mut e = scene();
        e.edit(EditShape::Cell(IVec3::new(4, 5, 4)), ids::LEAVES);
        step(&mut e);
        let shape = EditShape::Cell(IVec3::new(4, 5, 4));
        assert_eq!(e.paint(shape, ids::STONE, true), None);
        assert!(e.paint(shape, ids::LEAVES_AUTUMN, true).is_some());
        assert_eq!(e.paint(shape, ids::WATER, true), None);
    }

    #[test]
    fn the_middle_button_picks_a_material_into_the_selected_slot() {
        let mut e = scene();
        e.mouse(&mut (), MouseButton::Middle, true);
        e.mouse(&mut (), MouseButton::Middle, false);
        assert_eq!(e.material_in_hand(), ids::PLANKS);
        assert!(e.history.is_empty(), "picking changes nothing in the world");
        // one that is not on the bar trades places with the slot in hand
        e.controls.materials = (1..=12).filter(|&m| m != ids::PLANKS).collect();
        e.controls.materials.push(ids::PLANKS);
        e.controls.selected = 2;
        let (n, old) = (e.controls.materials.len(), e.material_in_hand());
        assert_eq!(e.pick_material(), Some(ids::PLANKS));
        assert_eq!((e.controls.selected, e.material_in_hand(), e.controls.materials.len()), (2, ids::PLANKS, n));
        assert!(e.controls.materials.contains(&old));
        // a game can keep the player to what it handed out
        e.controls.materials = vec![ids::STONE];
        e.controls.selected = 0;
        e.controls.pick_any = false;
        assert_eq!(e.pick_material(), None);
        assert_eq!(e.material_in_hand(), ids::STONE);
    }

    #[test]
    fn a_box_is_cut_pasted_filled_and_repainted() {
        let mut e = scene();
        assert!(!e.box_op(BoxOp::Delete), "no box yet");
        e.menu.tool = Tool::Select;
        e.selection = [Some(IVec3::new(6, 4, 7)), Some(IVec3::new(4, 3, 4))];
        assert!(e.box_op(BoxOp::Cut));
        assert!(e.menu.tool == Tool::Stamp, "ready to place");
        step(&mut e);
        assert_eq!(count(&e, ids::PLANKS), 32 * 32 * 5 - 24);
        assert_eq!(e.clipboard.as_ref().unwrap().size, IVec3::new(3, 2, 4));
        let p = e.clipboard.clone().unwrap();
        e.stamp(p, IVec3::new(4, 3, 4));
        step(&mut e);
        assert_eq!(count(&e, ids::PLANKS), 32 * 32 * 5);

        e.selection = [Some(IVec3::new(4, 5, 4)), Some(IVec3::new(6, 5, 6))];
        e.raise_box(2);
        assert_eq!(e.selected_box(), Some((IVec3::new(4, 5, 4), IVec3::new(7, 8, 7))));
        e.raise_box(-9);
        assert_eq!(e.selected_box(), Some((IVec3::new(4, 5, 4), IVec3::new(7, 6, 7))));
        assert!(e.box_op(BoxOp::Fill(ids::STONE)));
        step(&mut e);
        assert_eq!(count(&e, ids::STONE), 9);
        assert!(e.box_op(BoxOp::Repaint(ids::BRICK)));
        step(&mut e);
        assert_eq!((count(&e, ids::STONE), count(&e, ids::BRICK)), (0, 9));
        assert!(e.box_op(BoxOp::Delete));
        step(&mut e);
        assert_eq!(count(&e, ids::BRICK), 0);
        assert_eq!(count(&e, ids::PLANKS), 32 * 32 * 5);

        let c = e.camera.pos.floor().as_ivec3();
        e.selection = [Some(c), Some(c + IVec3::ONE)];
        assert!(!e.box_op(BoxOp::Fill(ids::STONE)), "never round the eye");
        e.selection = [Some(IVec3::ZERO), Some(IVec3::splat(400))];
        assert!(!e.box_op(BoxOp::Copy), "too large");
    }
}
