//! Implements carried in the field. Input and visual feedback live here.
//! Edits and forces enter the same fixed-tick command stream as the brush.
use super::*;
use papinvox_core::effects::{Emitter, Kind};
use papinvox_core::field::{terrain, timber, Stroke};
use papinvox_core::RES;

mod axe;
mod construction;
mod line;
mod nursery;
pub use nursery::{young_tree, Planting};
pub use props::Model;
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

/// Whether the player can pay for what a tool is about to put into the
/// world, in cells by material (see [`Engine::set_supply`]): `Err` holds the
/// message to show instead.
/// How long a change of a counter shows, in ticks.
pub(in crate::engine) const TALLY_TICKS: u32 = 2 * papinvox_core::sim::TICK_HZ;

pub type Supply = Box<dyn Fn(&[(MaterialId, u64)]) -> Result<(), String> + Send>;

/// A counter the game shows beside the tool row (see [`Engine::set_tally`]):
/// a cube of `icon` and `value`, in coral when `short`. When the value
/// changes, the change rises over it for a moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tally {
    pub icon: MaterialId,
    pub value: i64,
    pub short: bool,
}

/// A need the game shows over its counters (see [`Engine::set_gauge`]): a
/// cube of `icon` and a bar filled to `fill` (0 to 1) in `color`, its
/// edge in coral when `short`. `trend` puts a chevron at the bar's end:
/// up in mint while it fills (above 0), down in coral while it empties
/// (below 0), none when it holds (0), so a player sees at once whether
/// what they did (a fire, a roof) works.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gauge {
    pub icon: MaterialId,
    pub fill: f32,
    pub color: [f32; 4],
    pub short: bool,
    pub trend: i8,
}

/// What the player's body did since the game last asked
/// ([`Engine::take_effort`]): what a game charges its player's stamina or
/// hunger for.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Effort {
    /// Strokes of the working tools ([`Tool::works`]) that reached what
    /// they work: a blow of the axe into wood, a cut or scoop of the land.
    pub strokes: u32,
    /// Jumps off the ground.
    pub jumps: u32,
    /// Seconds spent running on the ground.
    pub run_s: f32,
}

pub(super) struct FieldKit {
    pub(super) previous: Tool,
    pub(super) tally: Vec<Tally>,
    pub(super) gauges: Vec<Gauge>,
    pub(super) veil: [f32; 4],
    /// The latest change of each counter and when it happened.
    pub(super) moved: Vec<(i64, u64)>,
    /// What the player's commands took and gave since the game last asked.
    harvest: Vec<(MaterialId, i64)>,
    supply: Option<Supply>,
    pub(super) pins: [Option<Tool>; regions::BAR_SLOTS],
    pending: Vec<Pending>,
    pub(super) radius_dm: i32,
    pub(super) planted: usize,
    /// The size saplings are planted at (cells per decimetre of the young
    /// tree's plan; `None`: the world's own) and the plantings not yet
    /// taken by the game.
    pub(super) sapling: Option<i32>,
    pub(super) plantings: Vec<Planting>,
    /// Trees growing up, a few rows a tick.
    pub(super) growing: Vec<nursery::Growing>,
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
    /// The sculpting gesture of the held button.
    pen: Option<sculpt::Pen>,
    /// The blows that cut the wood they met through, while it is not known
    /// yet whether they brought a tree down. The axe keeps its beat.
    cuts: Vec<u64>,
    /// One did: the axe rests until it is pressed anew.
    felled: bool,
    launched: Option<u64>,
    seat: Option<watercraft::Seat>,
    pub(super) props: props::Props,
    /// The tools a game offers ([`Engine::offer_tools`]); None offers all.
    pub(in crate::engine) offered: Option<Vec<Tool>>,
    /// The one of those without a place on the belt that was taken up last:
    /// it has the slot after the belt's.
    spare: Option<Tool>,
}

impl FieldKit {
    /// The belt and everything [`Engine::offer_tools`] was given.
    pub(super) fn toolset(&self) -> Option<(Vec<Tool>, Vec<Tool>)> {
        Some((self.pins.iter().map_while(|p| *p).collect(), self.offered.clone()?))
    }

    /// The slots of the tool row: the belt, and the tool that was taken up
    /// beside it.
    pub(super) fn slots(&self) -> Vec<Option<Tool>> {
        let count = self.pins.iter().rposition(Option::is_some).map_or(0, |i| i + 1);
        let spare = self.spare.filter(|_| count < self.pins.len()).filter(|t| !self.pins.contains(&Some(*t)));
        self.pins[..count].iter().copied().chain(spare.map(Some)).collect()
    }
}

impl Default for FieldKit {
    fn default() -> Self {
        Self {
            previous: Tool::Earth,
            tally: vec![],
            gauges: vec![],
            veil: [0.0; 4],
            moved: vec![],
            harvest: vec![],
            supply: None,
            pins: [None; regions::BAR_SLOTS],
            pending: vec![],
            radius_dm: 7,
            planted: 0,
            sapling: None,
            plantings: vec![],
            growing: vec![],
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
            pen: None,
            cuts: vec![],
            felled: false,
            launched: None,
            seat: None,
            props: Default::default(),
            offered: None,
            spare: None,
        }
    }
}

impl Engine {
    /// What the player took out of the world (positive) and put into it
    /// (negative) since the last call, in cells by material, sorted by
    /// material: digging, building, taking down, undo and redo, and the wood
    /// of the trees they felled ([`papinvox_core::sim::Sim::taken`]). A game
    /// that keeps a stock of materials adds this to it every tick.
    pub fn take_harvest(&mut self) -> Vec<(MaterialId, i64)> {
        std::mem::take(&mut self.field.harvest)
    }

    /// Make the built-in tools ask before they put material into the world:
    /// raising ground with the chisel, a bridge, a lantern, a crystal, a
    /// planted tree's footing, a skiff. `None`, the default, asks nothing.
    /// The game's own build tool asks its own way. Kept until replaced; a
    /// game usually sets it again whenever its stock changes.
    pub fn set_supply(&mut self, supply: Option<Supply>) {
        self.field.supply = supply;
    }

    /// Show these counters beside the tool row, in this order; an empty list
    /// shows none. Call it whenever they change: a change of a value rises
    /// over its counter as `+3` or `-3` for a moment.
    pub fn set_tally(&mut self, tally: &[Tally]) {
        let tick = self.clock();
        let f = &mut self.field;
        if f.tally.len() != tally.len() || f.tally.iter().zip(tally).any(|(a, b)| a.icon != b.icon) {
            f.moved = vec![(0, 0); tally.len()];
        } else {
            for ((old, new), moved) in f.tally.iter().zip(tally).zip(&mut f.moved) {
                if new.value != old.value {
                    // changes close together add up
                    let recent = tick.saturating_sub(moved.1) < u64::from(TALLY_TICKS) / 2;
                    *moved = (new.value - old.value + if recent { moved.0 } else { 0 }, tick);
                }
            }
        }
        f.tally = tally.to_vec();
    }

    /// The counters shown beside the tool row.
    pub fn tally(&self) -> &[Tally] {
        &self.field.tally
    }

    /// Show a need over the counters at the bottom right, such as warmth
    /// or hunger; `None` shows none. The same as [`Engine::set_gauges`]
    /// with one gauge or none.
    pub fn set_gauge(&mut self, gauge: Option<Gauge>) {
        self.set_gauges(gauge.as_slice());
    }

    /// The first gauge shown.
    pub fn gauge(&self) -> Option<Gauge> {
        self.field.gauges.first().copied()
    }

    /// Show these needs over the counters at the bottom right, one bar a
    /// row from the top down (warmth, stamina, what was eaten and how much
    /// of it is left); an empty list shows none.
    pub fn set_gauges(&mut self, gauges: &[Gauge]) {
        self.field.gauges.clear();
        self.field.gauges.extend_from_slice(gauges);
    }

    /// The gauges shown.
    pub fn gauges(&self) -> &[Gauge] {
        &self.field.gauges
    }

    /// What the player's body did since the last call: the strokes of the
    /// working tools, jumps and seconds of running (see [`Effort`]).
    pub fn take_effort(&mut self) -> Effort {
        std::mem::take(&mut self.effort)
    }

    /// Wash `color` in from the edges of the view, under the HUD: frost, a
    /// wound, the heat of a fire. Its alpha is how far it reaches, 0 (none)
    /// to 1; it is drawn rounded and grainy, deepest in the corners
    /// ([`papinvox_render::FrameSettings::edge`]).
    pub fn set_edge_tint(&mut self, color: [f32; 4]) {
        self.settings.edge = color;
    }

    /// Cover the whole view in `color` (its alpha the cover), over the HUD:
    /// a fade to black and back. Not drawn under the pause menu.
    pub fn set_veil(&mut self, color: [f32; 4]) {
        self.field.veil = color;
    }

    /// Whether the supply set with [`Engine::set_supply`] covers `need`, in
    /// cells by material; with no supply, always. A build tool asks before
    /// it places.
    pub fn can_supply(&self, need: &[(MaterialId, u64)]) -> Result<(), String> {
        self.field.supply.as_ref().map_or(Ok(()), |f| f(need))
    }

    /// Whether the supply covers `need`; says why not when it does not.
    pub(super) fn supplied(&mut self, need: &[(MaterialId, u64)]) -> bool {
        let Err(why) = self.can_supply(need) else {
            return true;
        };
        self.status = why;
        false
    }

    /// The solid cells of `parts` by material.
    pub(super) fn need_of(parts: &[(IVec3, Arc<Prefab>)]) -> Vec<(MaterialId, u64)> {
        let mut need: Vec<(MaterialId, u64)> = vec![];
        for (_, p) in parts {
            for (n, m) in p.runs() {
                if !papinvox_core::material::blocks_ray(m) {
                    continue;
                }
                match need.binary_search_by_key(&m, |t| t.0) {
                    Ok(i) => need[i].1 += u64::from(n),
                    Err(i) => need.insert(i, (m, u64::from(n))),
                }
            }
        }
        need
    }

    /// Whether the player can take up `tool` (see [`Engine::offer_tools`]).
    pub fn offers(&self, tool: Tool) -> bool {
        self.field.offered.as_ref().is_none_or(|o| o.contains(&tool))
    }

    /// Offer the player only these tools: `belt` on the tool belt, in its
    /// order (nine at most), and `more`, which the menus hand out; the one
    /// of them taken up last has a slot after the belt's. The pack, the
    /// tools drawer and the next-tool key show no others; a game can still
    /// equip any tool itself.
    pub fn offer_tools(&mut self, belt: &[Tool], more: &[Tool]) {
        self.field.pins = std::array::from_fn(|i| belt.get(i).copied());
        let mut all: Vec<Tool> = belt.to_vec();
        all.extend(more.iter().filter(|t| !belt.contains(t)));
        if self.builder.is_some() {
            all.push(Tool::Modules);
        }
        self.field.offered = Some(all);
        self.field.spare = None;
        if !self.offers(self.menu.tool) {
            if let Some(&t) = belt.first() {
                self.equip_tool(t);
            }
        }
        self.field.previous = belt.get(1).or(belt.first()).copied().unwrap_or(Tool::Modules);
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
            if self.field.offered.as_ref().is_some_and(|o| o.contains(&t)) && !self.field.pins.contains(&Some(t)) {
                self.field.spare = Some(t);
            }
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
            Tool::Sculpt => self.controls.brush = (self.controls.brush + step * RES).clamp(RES, 8 * RES),
            Tool::Earth | Tool::Level | Tool::Shovel | Tool::Trail => f.radius_dm = (f.radius_dm + step).clamp(2, 10),
            Tool::Grove => f.planted = (f.planted as i32 + step).rem_euclid(construction::TREES.len() as i32) as usize,
            Tool::Garden => f.flower = (f.flower as i32 + step).rem_euclid(construction::FLOWERS.len() as i32) as usize,
            Tool::Bridge => f.rails = !f.rails,
            Tool::Skiff => f.turns = (f.turns + step).rem_euclid(4),
            Tool::Rope => {
                if let Some((_, length)) = &mut f.rope {
                    *length = (*length - wheel * 0.45).clamp(0.9, 18.0);
                }
            }
            Tool::Axe | Tool::Beacon | Tool::Hook | Tool::Lantern => {}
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
            Tool::Earth | Tool::Level | Tool::Shovel | Tool::Trail => self.aim_stroke(left),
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
        let radius = self.field.radius_dm * RES;
        match self.menu.tool {
            Tool::Trail => (if left { Stroke::Trail } else { Stroke::Turf }, radius),
            Tool::Level => (Stroke::Level, if left { radius } else { radius / 2 }),
            Tool::Shovel => (if left { Stroke::Scoop } else { Stroke::Heap }, radius),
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
        for i in 1..=7 * RES {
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
        if mode == Stroke::Scoop && !papinvox_core::field::loose(h.material) {
            self.status = "Too hard for the shovel: dig rock with Sculpt".into();
            return;
        }
        if mode == Stroke::Heap {
            // a mound about a third as high as it is wide
            let cells = (std::f32::consts::PI / 3.0 * (radius as f32).powi(3)) as u64;
            if !self.supplied(&[(papinvox_core::material::ids::DIRT, cells)]) {
                return;
            }
        }
        if mode.moves_soil() && self.in_earth_bank(h.cell, radius, mode) {
            self.status = "Step away from the moving ground".into();
            return;
        }
        self.field.swing = Some(self.clock());
        self.effort.strokes += 1;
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
    }

    pub(super) fn field_feedback(&mut self, changes: &[papinvox_core::world::ChangeSet]) {
        for &(m, n) in &self.sim.taken {
            match self.field.harvest.binary_search_by_key(&m, |t| t.0) {
                Ok(i) => self.field.harvest[i].1 += n,
                Err(i) => self.field.harvest.insert(i, (m, n)),
            }
        }
        // (a stroke that was made since the tick began has yet to come)
        let (coming, made) = std::mem::take(&mut self.field.pending).into_iter().partition(|p| self.sim.awaits(p.id));
        self.field.pending = coming;
        let made: Vec<Pending> = made;
        for p in made {
            if let Some(&(_, index)) = self.sim.strokes.iter().find(|&&(id, _)| id == p.id) {
                if p.mode.moves_soil() {
                    self.effects.earth(&changes[index], p.at, p.radius);
                }
                if self.sim.breaks.contains(&p.id) {
                    self.field.cuts.push(p.id);
                }
                self.history.push(p.id);
                self.stroke_fx(p.at.as_vec3() + Vec3::splat(0.5), p.radius, p.mode, p.material);
            } else if p.mode.moves_soil() {
                self.status = match p.mode {
                    Stroke::Level => "No uneven ground in reach",
                    Stroke::Scoop => "Too hard for the shovel: dig rock with Sculpt",
                    Stroke::Heap => "No room for a heap",
                    _ => "Need free space for the bank",
                }
                .into();
            }
        }
        for &(op, down) in &self.sim.parted {
            if let Some(i) = self.field.cuts.iter().position(|&c| c == op) {
                self.field.cuts.remove(i);
                self.field.felled |= down;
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
            return;
        }
        let cpm = Self::cells_per_metre();
        let sound = if mode.moves_soil() { Sound::Earth } else { Sound::Step { hardness: 0.3 } };
        self.builtin_sound(sound, Some(at), 0.77);
        self.brush_pulse = Some((self.clock(), mode == Stroke::Hollow));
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
                size: (RES / 2) as u32,
                material,
                life: (0.23, 0.57),
            });
        }
    }
}

#[cfg(test)]
mod tests;
