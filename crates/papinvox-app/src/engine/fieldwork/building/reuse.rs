//! Reuse immutable module stamps. Their shape is recoverable from the
//! ordinary command log after a reload, without changing the save format.
use super::*;
use std::collections::HashMap;

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
struct Pattern {
    index: usize,
    turns: i32,
    mirrored: bool,
    finish: usize,
}

#[derive(Default)]
pub(super) struct Library {
    templates: HashMap<Pattern, Arc<Prefab>>,
    // A log index identifies one immutable command until the world is
    // replaced, which also clears the kit.
    recognized: HashMap<usize, Option<Pattern>>,
}

fn stamp(blocks: &[Block]) -> Prefab {
    let (lo, hi) = bounds(blocks);
    let mut p = Prefab::new(hi - lo);
    for b in blocks {
        p.fill_box(b.lo - lo, b.hi - lo, b.mat);
    }
    p
}

impl Pattern {
    fn blocks(self, at: IVec3) -> Vec<Block> {
        let mut blocks = plan(PARTS[self.index].0, IVec3::ZERO, self.turns, self.mirrored, FINISHES[self.finish].0, res());
        let shift = at - bounds(&blocks).0;
        for b in &mut blocks {
            b.lo += shift;
            b.hi += shift;
        }
        blocks
    }

    // Narrow by extents and samples first, then require an exact match.
    // A user-defined prefab of the same size must not be dismantled.
    fn recognize(p: &Prefab) -> Option<Self> {
        for (index, &(part, _)) in PARTS.iter().enumerate() {
            if part == Detail {
                continue;
            }
            for turns in 0..4 {
                for mirrored in [false, true].into_iter().take(if part == Gable { 2 } else { 1 }) {
                    for finish in 0..FINISHES.len() {
                        let pattern = Self { index, turns, mirrored, finish };
                        let boxes = pattern.blocks(IVec3::ZERO);
                        if bounds(&boxes).1 != p.size {
                            break;
                        }
                        if boxes.iter().all(|b| p.get(b.lo) == b.mat && p.get(b.hi - IVec3::ONE) == b.mat) && stamp(&boxes) == *p {
                            return Some(pattern);
                        }
                    }
                }
            }
        }
        None
    }
}

impl Kit {
    pub(super) fn prefab(&mut self, site: &Site) -> Arc<Prefab> {
        let part = PARTS[self.index].0;
        let key = Pattern {
            index: self.index,
            turns: site.turns,
            mirrored: part == Gable && self.mirrored,
            finish: if matches!(part, Post | Beam) { 0 } else { self.finish },
        };
        self.library.templates.entry(key).or_insert_with(|| Arc::new(stamp(&site.blocks))).clone()
    }
}

struct Target {
    pattern: Pattern,
    blocks: Vec<Block>,
}

impl Engine {
    pub(in crate::engine) fn kit_targeting(&self) -> bool {
        self.input.down(KeyCode::KeyX) && !self.ctrl_held() && self.bindings.action_for(Binding::Key(KeyCode::KeyX)).is_none()
    }

    // A corner belongs to both panels. Keep the portion used by the
    // perpendicular lintel or railing, even when removing the older wall.
    fn keep_corner(&self, b: &mut Block, turns: i32) {
        let r = res();
        if b.mat != POST || b.hi.x - b.lo.x != 2 * r || b.hi.z - b.lo.z != 2 * r {
            return;
        }
        let (across, beam) = if turns % 2 == 0 { (IVec3::Z, BEAM_Z) } else { (IVec3::X, BEAM_X) };
        let middle = b.lo + IVec3::new(r, 0, r);
        for height in [24, 12, 10] {
            let p = middle + IVec3::Y * (height * r - 1);
            if [p - across * (r + 1), p + across * r].iter().any(|&q| self.site_material(q) == beam) {
                b.lo.y = (b.lo.y + height * r).min(b.hi.y);
                break;
            }
        }
    }

    fn targeted_piece(&mut self) -> Option<Target> {
        let h = self.pick_unblocked()?;
        for (i, cmd) in self.sim.log.iter().enumerate().rev() {
            let Command::Stamp { at, prefab, op_id } = &cmd.cmd else { continue };
            if prefab.get(h.cell - *at) != h.material || !self.sim.world.is_applied(*op_id) {
                continue;
            }
            let lib = &mut self.field.kit.library;
            let Some(pattern) = *lib
                .recognized
                .entry(i)
                .or_insert_with(|| lib.templates.iter().find_map(|(&key, p)| Arc::ptr_eq(p, prefab).then_some(key)).or_else(|| Pattern::recognize(prefab)))
            else {
                continue;
            };
            let part = PARTS[pattern.index].0;
            let mut blocks = pattern.blocks(*at);
            // Undo may have restored an earlier version of this panel.
            // Check every cell, including empty windows and doorways.
            let intact = blocks
                .iter()
                .copied()
                .chain(opening(part, *at, pattern.turns, res()))
                .all(|b| self.scan_block(b, |m, _| if m == b.mat { Ok(()) } else { Err("Part was edited") }).is_ok());
            if !intact {
                continue;
            }
            if part.panel() {
                for b in &mut blocks {
                    self.keep_corner(b, pattern.turns);
                }
                blocks.retain(|b| b.lo.y < b.hi.y);
            }
            return Some(Target { pattern, blocks });
        }
        None
    }

    pub(super) fn match_piece(&mut self) {
        let Some(target) = self.targeted_piece() else { return };
        let pat = target.pattern;
        let kit = &mut self.field.kit;
        kit.reset_level();
        kit.select(pat.index);
        kit.turns = pat.turns;
        kit.mirrored = pat.mirrored;
        if !matches!(PARTS[pat.index].0, Post | Beam) {
            kit.finish = pat.finish;
        }
    }

    pub(super) fn preview_removal(&mut self) {
        self.field.kit.stroke = None;
        let Some(target) = self.targeted_piece() else {
            self.field.kit.reason = Some("Aim at an intact part");
            return;
        };
        self.field.kit.target = Some((target.pattern.index, target.pattern.finish));
        let reason = target.blocks.iter().find_map(|&b| self.clear_of_actors(b).err());
        self.field.kit.reason = reason;
        self.ui.blueprint =
            papinvox_render::Blueprint::project(&self.camera, self.ui.size, reason.is_some(), target.blocks.iter().map(|b| (b.lo, b.hi, b.mat)))
                .map(papinvox_render::Blueprint::removal);
    }

    pub(super) fn remove_piece(&mut self) {
        let Some(target) = self.targeted_piece() else {
            self.status = self.ui_text("Aim at an intact part").into();
            return;
        };
        let mark = self.history.len();
        if let Some(why) = target.blocks.iter().find_map(|&b| self.clear_of_actors(b).err()) {
            self.status = self.ui_text(why).into();
            return;
        }
        let sound = target.blocks[0].lo.as_vec3();
        for b in target.blocks {
            let op_id = self.next_op();
            self.sim.submit(Command::Edit { op_id, shape: EditShape::Box { min: b.lo, max: b.hi }, material: AIR });
            self.history.push(op_id);
        }
        self.group_since(mark);
        self.field.kit.stamped_at = Some(self.sim.tick);
        self.field.kit.reset_level();
        self.builtin_sound(Sound::Dig, Some(sound), 0.7);
    }
}
