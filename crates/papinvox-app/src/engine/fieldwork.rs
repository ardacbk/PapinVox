//! Implements carried in the field. Input and visual feedback live here.
//! Edits and forces enter the same fixed-tick command stream as the brush.
use super::*;
use papinvox_core::effects::{Emitter, Kind};
use papinvox_core::field::{terrain, timber, Stroke};
use papinvox_core::res;

mod axe;
mod construction;
mod line;
mod nursery;
mod props;
mod sculpt;
mod session;
mod travel;
mod watercraft;

struct Pending {
    id: u64,
    at: IVec3,
    mode: Stroke,
    radius: i32,
    material: MaterialId,
}

pub(super) struct FieldKit {
    pub(super) previous: Tool,
    pub(super) pins: [Option<Tool>; regions::BAR_SLOTS],
    pending: Vec<Pending>,
    pub(super) radius_dm: i32,
    pub(super) planted: usize,
    pub(super) flower: usize,
    pub(super) turns: i32,
    pub(super) bridge: Option<IVec3>,
    pub(super) rails: bool,
    pub(super) rope: Option<(u64, f32)>,
    /// Local cell of the towed body that the line is tied to.
    tie: IVec3,
    pub(super) hook: Option<IVec3>,
    /// Tick at which the thrown grapple takes hold.
    lands: u64,
    /// Where a released grapple flies back from, and since when.
    reel: Option<(Vec3, u64)>,
    pub(super) waypoint: Option<Camera>,
    pub(super) swing: Option<u64>,
    /// First tick the axe can strike again.
    rested: u64,
    /// The sculpting gesture of the held button.
    pen: Option<sculpt::Pen>,
    /// The last blow broke a trunk. Wait for a new press.
    felled: bool,
    /// Tick of that blow.
    fell: u64,
    /// How the axe's blade is held.
    pub(in crate::engine) blade: axe::Blade,
    launched: Option<u64>,
    seat: Option<watercraft::Seat>,
    pub(super) props: Vec<VoxelBody>,
    markers: usize,
    marker_revision: u64,
    displayed: Option<(Tool, bool)>,
    /// The tools a game offers ([`Engine::offer_tools`]); None offers all.
    pub(in crate::engine) offered: Option<Vec<Tool>>,
    /// Of those, the ones its build catalogue hands out.
    under_build: Vec<Tool>,
}

impl FieldKit {
    /// The row and the catalogue tools [`Engine::offer_tools`] was given.
    pub(super) fn toolset(&self) -> Option<(Vec<Tool>, Vec<Tool>)> {
        self.offered.as_ref()?;
        Some((self.pins.iter().map_while(|p| *p).collect(), self.under_build.clone()))
    }
}

impl Default for FieldKit {
    fn default() -> Self {
        Self {
            previous: Tool::Earth,
            pins: [None; regions::BAR_SLOTS],
            pending: vec![],
            radius_dm: 7,
            planted: 0,
            flower: 0,
            turns: 0,
            bridge: None,
            rails: true,
            rope: None,
            tie: IVec3::ZERO,
            hook: None,
            lands: 0,
            reel: None,
            waypoint: None,
            swing: None,
            rested: 0,
            pen: None,
            felled: false,
            fell: 0,
            blade: axe::Blade::default(),
            launched: None,
            seat: None,
            props: vec![],
            markers: 0,
            marker_revision: 0,
            displayed: None,
            offered: None,
            under_build: vec![],
        }
    }
}

impl Engine {
    /// Whether the player can take up `tool` (see [`Engine::offer_tools`]).
    pub fn offers(&self, tool: Tool) -> bool {
        self.field.offered.as_ref().is_none_or(|o| o.contains(&tool))
    }

    /// Offer the player only these tools: `belt` on the tool belt, in its
    /// order (nine at most), and `building`, which the build tool's
    /// catalogue hands out (they count as the Build slot on the belt). The
    /// pack, the tools drawer and the next-tool key show no others; a game
    /// can still equip any tool itself.
    pub fn offer_tools(&mut self, belt: &[Tool], building: &[Tool]) {
        self.field.pins = std::array::from_fn(|i| belt.get(i).copied());
        let mut all: Vec<Tool> = belt.iter().chain(building).copied().collect();
        if self.builder.is_some() {
            all.push(Tool::Modules);
        }
        self.field.offered = Some(all);
        self.field.under_build = building.to_vec();
        if !self.offers(self.menu.tool) {
            if let Some(&t) = belt.first() {
                self.equip_tool(t);
            }
        }
        self.field.previous = belt.get(1).or(belt.first()).copied().unwrap_or(Tool::Modules);
    }

    /// Whether `tool` belongs to the build catalogue (see [`Engine::offer_tools`]).
    pub fn under_build(&self, tool: Tool) -> bool {
        self.field.under_build.contains(&tool)
    }

    /// Active implement. Independent of material selection.
    pub fn tool(&self) -> Tool {
        self.menu.tool
    }

    /// Equip an implement, leaving any unfinished gesture behind.
    /// The stamp needs a plan in the clipboard.
    pub fn equip_tool(&mut self, t: Tool) -> bool {
        let t = t.for_pack(self.controls.sculpting);
        if (t == Tool::Stamp && self.clipboard.is_none()) || (t == Tool::Blast && self.controls.blast_m <= 0.0) {
            return false;
        }
        if self.menu.tool != t {
            if self.menu.tool == Tool::Modules {
                self.build_event(BuildEvent::Deselect);
            }
            self.field.previous = self.menu.tool;
            self.field.bridge = None;
            self.field.rope = None;
            self.field.hook = None;
            self.field.reel = None;
            self.field.swing = None;
            self.field.pen = None;
            self.anchor = None;
            self.menu.tool = t;
            if t != Tool::Skiff {
                self.end_ride();
            }
        }
        true
    }

    pub(super) fn swap_tool(&mut self) {
        if !self.equip_tool(self.field.previous) {
            self.equip_tool(Tool::Build);
        }
    }

    pub(super) fn field_wheel(&mut self, wheel: f32) -> bool {
        if self.held.is_some() || !self.controls.editing {
            return false;
        }
        if self.aboard() {
            self.zoom_ride(wheel);
            return true;
        }
        let step = wheel.signum() as i32;
        let f = &mut self.field;
        match self.menu.tool {
            Tool::Modules => self.build_event(BuildEvent::Scroll(step)),
            Tool::Sculpt => self.controls.brush = (self.controls.brush + step * res()).clamp(res(), 8 * res()),
            Tool::Earth | Tool::Level | Tool::Trail => f.radius_dm = (f.radius_dm + step).clamp(2, 10),
            Tool::Grove => f.planted = (f.planted as i32 + step).rem_euclid(construction::TREES.len() as i32) as usize,
            Tool::Garden => f.flower = (f.flower as i32 + step).rem_euclid(construction::FLOWERS.len() as i32) as usize,
            Tool::Bridge => f.rails = !f.rails,
            Tool::Skiff => f.turns = (f.turns + step).rem_euclid(4),
            Tool::Rope => {
                if let Some((_, length)) = &mut f.rope {
                    *length = (*length - wheel * 0.45).clamp(0.9, 18.0);
                }
            }
            Tool::Axe => self.turn_blade(step > 0),
            Tool::Beacon | Tool::Hook | Tool::Lantern => {}
            _ => return false,
        }
        true
    }

    pub(super) fn field_use(&mut self, tool: Tool, left: bool) {
        if self.aboard() {
            if !left {
                self.end_ride();
            }
            return;
        }
        match tool {
            Tool::Modules => self.build_event(BuildEvent::Apply(left)),
            Tool::Axe => self.swing_axe(!left),
            Tool::Earth | Tool::Level | Tool::Trail => self.aim_stroke(left),
            Tool::Skiff => self.skiff(left),
            Tool::Rope => self.tether(left),
            Tool::Hook => self.grapple(left),
            Tool::Beacon => self.waystone(left),
            Tool::Sculpt => self.sculpt(left),
            Tool::Glow | Tool::Garden | Tool::Grove | Tool::Bridge | Tool::Lantern => self.construct(tool, left),
            _ => unreachable!("workshop tools have their own input handlers"),
        }
    }

    pub(super) fn stroke_spec(&self, left: bool) -> (Stroke, i32) {
        let radius = self.field.radius_dm * res();
        match self.menu.tool {
            Tool::Trail => (if left { Stroke::Trail } else { Stroke::Turf }, radius),
            Tool::Level => (Stroke::Level, if left { radius } else { radius / 2 }),
            _ => (if left { Stroke::Hollow } else { Stroke::Raise }, radius),
        }
    }

    // The render hit may be a petal just above the soil. Resolve the same
    // column for preview and click without reaching through a wall.
    pub(in crate::engine) fn patch_below(&self, hit: IVec3) -> Option<IVec3> {
        let m = self.site_material(hit);
        if terrain(m) {
            return Some(hit);
        }
        if !papinvox_core::field::wildflower(m) {
            return None;
        }
        for i in 1..=7 * res() {
            let p = hit - IVec3::Y * i;
            let m = self.site_material(p);
            if terrain(m) {
                return Some(p);
            }
            if m != AIR && !papinvox_core::field::wildflower(m) {
                break;
            }
        }
        None
    }

    fn aim_stroke(&mut self, left: bool) {
        let (mode, radius) = self.stroke_spec(left);
        let Some(mut h) = self.pick_unblocked() else {
            self.status = "Aim at exposed ground".into();
            return;
        };
        let Some(at) = self.patch_below(h.cell) else {
            self.status = "Aim at exposed ground".into();
            return;
        };
        h.cell = at;
        h.material = self.site_material(at);
        if mode.moves_soil() && self.in_earth_bank(h.cell, radius, mode) {
            self.status = "Step away from the moving ground".into();
            return;
        }
        self.field.swing = Some(self.sim.tick);
        let id = self.next_op();
        self.sim.submit(Command::Stroke { op_id: id, at: h.cell, radius, mode });
        self.field.pending.push(Pending { id, at: h.cell, radius, material: h.material, mode });
    }

    // Keep the part of the bank that rises out of the player's capsule.
    pub(super) fn in_earth_bank(&self, at: IVec3, radius: i32, mode: Stroke) -> bool {
        let (min, max) = self.player.as_ref().map_or_else(
            || {
                let eye = self.camera.pos.floor().as_ivec3();
                (eye, eye + IVec3::ONE)
            },
            Player::occupied_bounds,
        );
        if min.y > at.y + 2 * radius || max.y <= at.y - radius {
            return false;
        }
        let extent = if mode == Stroke::Hollow { radius + 2 * radius / 3 } else { radius };
        let nearest = at.clamp(min, max - IVec3::ONE);
        let d = (at - nearest).with_y(0);
        if d.length_squared() > extent * extent {
            return false;
        }
        let far = (at - min).abs().max((at - max + IVec3::ONE).abs()).with_y(0);
        mode != Stroke::Hollow || far.length_squared() > radius * radius
    }

    pub(super) fn field_tick(&mut self) {
        self.steer();
        self.tension();
        self.catch_hook();
    }

    pub(super) fn field_feedback(&mut self, changes: &[papinvox_core::world::ChangeSet]) {
        for p in std::mem::take(&mut self.field.pending) {
            if let Some(&(_, index)) = self.sim.strokes.iter().find(|&&(id, _)| id == p.id) {
                if p.mode.moves_soil() {
                    self.effects.earth(&changes[index], p.at, p.radius);
                }
                if self.sim.breaks.contains(&p.id) {
                    self.field.felled = true;
                    self.field.fell = self.sim.tick;
                }
                self.history.push(p.id);
                self.stroke_fx(p.at.as_vec3() + Vec3::splat(0.5), p.radius, p.mode, p.material);
            } else if p.mode.moves_soil() {
                self.status = if p.mode == Stroke::Level { "No uneven ground in reach" } else { "Need free space for the bank" }.into();
            }
        }
        self.follow_skiff();
    }

    fn stroke_fx(&mut self, at: Vec3, radius: i32, mode: Stroke, material: MaterialId) {
        if let Stroke::Sculpt { cut, .. } | Stroke::Sweep { cut, .. } = mode {
            self.effects.quiet_sculpt(self.sim.tick, at, radius);
            self.builtin_sound(Sound::Clay { cut }, Some(at), 0.85);
            return;
        }
        if let Stroke::Hew { .. } = mode {
            self.chips(at, material, radius > Self::bite(false));
            return;
        }
        let cpm = Self::cells_per_metre();
        let sound = if mode.moves_soil() { Sound::Earth } else { Sound::Step { hardness: 0.3 } };
        self.builtin_sound(sound, Some(at), 0.77);
        self.brush_pulse = Some((self.sim.tick, mode == Stroke::Hollow));
        if mode.moves_soil() {
            return;
        }
        for i in 0..12 {
            let (s, c) = (i as f32 * std::f32::consts::TAU / 12.).sin_cos();
            let dir = Vec3::new(c, 0.0, s) * radius as f32;
            self.effects.emit(Emitter {
                pos: at + dir * 0.7 + Vec3::Y * (0.06 * cpm),
                spread: Vec3::splat(0.06 * cpm),
                vel: dir * 0.15 + Vec3::Y * 0.6 * cpm,
                jitter: 0.54 * cpm,
                ring: 0.0,
                up: 0.52 * cpm,
                count: 1,
                kind: Kind::Debris,
                size: (res() / 2).max(1) as u32,
                material,
                life: (0.23, 0.57),
            });
        }
    }
}

#[cfg(test)]
mod tests;
