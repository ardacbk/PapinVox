//! Two-point building. The first tile fixes height and orientation, then
//! the pointer changes only the extent. Validate the whole span before
//! submitting any commands, so a blocked middle never leaves half a wall.
use super::*;
use papinvox_render::Blueprint;

#[derive(Clone, Copy)]
pub(super) struct Start {
    corner: IVec3,
    turns: i32,
}

struct Layout {
    tile: Site,
    offsets: Vec<IVec3>,
    size: (i32, i32),
}

impl Kit {
    pub(in crate::engine) fn spanning(&self) -> bool {
        self.line.is_some()
    }
}

impl Engine {
    pub(in crate::engine) fn kit_key(&mut self, key: KeyCode) {
        let k = &mut self.field.kit;
        k.stroke = None;
        match key {
            KeyCode::KeyV => {
                k.select(if k.index < PAGE { PAGE + k.index.min(8) } else { k.index - PAGE });
                k.edge_lock = false;
            }
            KeyCode::KeyX => k.line = None,
            KeyCode::KeyZ if k.line.take().is_none() => {
                if !PARTS[k.index].0.spans() || self.unsnapped() {
                    self.status = self.ui_text("Select a snapped floor, panel or beam").into();
                    return;
                }
                let Some(site) = self.kit_site().filter(|s| !s.replacing) else {
                    self.status = self.ui_text("Aim at a surface").into();
                    return;
                };
                if let Some(why) = site.reason {
                    self.status = self.ui_text(why).into();
                    return;
                }
                let side = IVec3::splat(20 * res());
                let corner = (bounds(&site.blocks).0.div_euclid(side) * side).with_y(site.base);
                self.field.kit.line = Some(Start { corner, turns: site.turns });
            }
            _ => {}
        }
    }

    fn layout(&self, start: Start) -> Result<Layout, &'static str> {
        let k = &self.field.kit;
        let part = PARTS[k.index].0;
        let r = res();
        let side = 20 * r;
        let Start { corner, turns } = start;
        let aim = if let Some(hit) = self.pick_unblocked() {
            hit.cell
        } else {
            let dir = self.camera.forward();
            let t = (corner.y as f32 - self.camera.pos.y) / dir.y;
            if !(0.0..self.controls.reach_m * Self::cells_per_metre()).contains(&t) {
                return Err("Aim at a surface");
            }
            (self.camera.pos + t * dir).floor().as_ivec3()
        };
        let mut span = (aim - corner).div_euclid(IVec3::splat(side)).with_y(0);
        if part != Floor {
            if turns % 2 == 0 {
                span.z = 0;
            } else {
                span.x = 0;
            }
        }
        let size = (span.x.abs() + 1, span.z.abs() + 1);
        let count = size.0 * size.1;
        let blocks = plan(part, corner, turns, false, k.stock(), r);
        if count > 9 || count as usize * blocks.len() > Blueprint::MAX_BOXES {
            return Err("Shorten the span");
        }
        let mut offsets = Vec::with_capacity(count as usize);
        let mut reason = None;
        for z in 0..size.1 {
            for x in 0..size.0 {
                let offset = IVec3::new(x * span.x.signum(), 0, z * span.z.signum()) * side;
                offsets.push(offset);
                if reason.is_some() {
                    continue;
                }
                let mut space = false;
                for b in &blocks {
                    let moved = Block { lo: b.lo + offset, hi: b.hi + offset, mat: b.mat };
                    match self.check_block(moved, part.panel()) {
                        Ok(any) => space |= any,
                        Err(why) => {
                            reason = Some(why);
                            break;
                        }
                    }
                }
                if !space && reason.is_none() {
                    reason = Some("Space occupied");
                }
            }
        }
        Ok(Layout { tile: Site { blocks, reason, base: corner.y, turns, replacing: false, opening: None }, offsets, size })
    }

    pub(super) fn preview_span(&mut self, start: Start) {
        let layout = match self.layout(start) {
            Ok(l) => l,
            Err(why) => {
                self.field.kit.reason = Some(why);
                return;
            }
        };
        let kit = &mut self.field.kit;
        kit.reason = layout.tile.reason;
        kit.dimensions = Some(layout.size);
        let boxes = layout.offsets.iter().flat_map(|&d| layout.tile.blocks.iter().map(move |b| (b.lo + d, b.hi + d, b.mat)));
        self.ui.blueprint = Blueprint::project(&self.camera, self.ui.size, kit.reason.is_some(), boxes);
    }

    pub(super) fn place_span(&mut self, start: Start) {
        if self.field.kit.stamped_at == Some(self.sim.tick) {
            return;
        }
        let layout = match self.layout(start) {
            Ok(l) => l,
            Err(why) => {
                self.status = self.ui_text(why).into();
                return;
            }
        };
        if let Some(why) = layout.tile.reason {
            self.status = self.ui_text(why).into();
            return;
        }
        let lo = bounds(&layout.tile.blocks).0;
        let prefab = self.field.kit.prefab(&layout.tile);
        let mark = self.history.len();
        for d in layout.offsets {
            let op_id = self.next_op();
            self.sim.submit(Command::Stamp { op_id, at: lo + d, prefab: prefab.clone() });
            self.history.push(op_id);
        }
        self.group_since(mark);
        let k = &mut self.field.kit;
        k.line = None;
        k.stamped_at = Some(self.sim.tick);
        if PARTS[k.index].0 == Floor {
            k.level = Some(start.corner.y);
            k.lift = 0;
        }
        self.builtin_sound(Sound::Place, Some(lo.as_vec3()), 0.8);
        self.brush_pulse = Some((self.sim.tick, false));
    }
}
