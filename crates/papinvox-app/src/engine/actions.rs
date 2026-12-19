//! Keys, mouse buttons and pad buttons become actions through the binding
//! table ([`crate::bindings`]); the built-in controls act on actions, never
//! on particular keys.

use super::regions::BoxOp;
use super::*;

impl Engine {
    /// Is any input bound to the action held down now (a key, a mouse
    /// button or a pad button)?
    pub fn action_held(&self, id: &str) -> bool {
        let Some(a) = self.bindings.get(id) else { return false };
        a.keys.iter().flatten().any(|b| match *b {
            Binding::Key(k) => self.input.down(k),
            Binding::Mouse(m) => self.input.button(m),
        }) || a.pad.is_some_and(|p| self.input.pad_held.contains(&p))
    }

    /// The controls the built-in groups give, as (input, action) lines,
    /// with the keys as they are bound now.
    pub fn builtin_help(&self) -> Vec<(String, String)> {
        let c = &self.controls;
        let n = |a: &str| self.bindings.describe(a);
        let mut out = vec![];
        let mut add = |k: String, v: &str| out.push((k, v.to_string()));
        if c.pause_menu {
            add("Esc".into(), "Menu, settings and resume");
            if c.editing {
                add(n(action::PACK), "Field and construction tools");
                add(n(action::SWAP_TOOL), "Switch between the last two tools");
                if self.controls.sculpting {
                    add(n(action::INVENTORY), "Choose an object");
                    add(n(action::PICK_MATERIAL), "Sculpt");
                    add(n(action::PACK), "Hold to tunnel into a slope or grow it towards you.");
                } else {
                    add(format!("{} / {}", n(action::INVENTORY), self.ui_text("Materials")), "Choose a material, brush shape and size");
                    add("Tools / Line, Box, Room, Ball".into(), "Right click both ends to build, left to dig");
                    add("Tools / Fill".into(), "Right click fills the pit or gap up to there");
                }
                add("Tools / Fire".into(), "Equip, then click wood or leaves to ignite");
                add("Tools / Water jet".into(), "Left jet, right fill, Shift+right drain");
                if !self.controls.sculpting {
                    add("Tools / Paint".into(), "Recolour the surface, the shape stays (right click picks)");
                }
                add("Tools / Box select".into(), "Left and right click set the corners, wheel the height");
                if !self.controls.sculpting {
                    add("Tools / Box".into(), "Copy, cut, fill, repaint, turn or mirror, then stamp");
                }
            }
        }
        if c.movement {
            add(
                format!("{} {} {} {}", n(action::FORWARD), n(action::LEFT), n(action::BACK), n(action::RIGHT)),
                &format!("{}    {}   {}", self.ui_text("Walk"), self.ui_text(&n(action::RUN)), self.ui_text("Run")),
            );
            add(format!("{} / {}", n(action::JUMP), n(action::CROUCH)), "jump / crouch (flying: up / down)");
            add(n(action::FLY), "fly / walk");
            add("Mouse".into(), "look");
        }
        if c.editing {
            if self.controls.sculpting {
                add(format!("{} / {}", n(action::DIG), n(action::BUILD)), "Dig / grow terrain");
                add("1-9".into(), "Tool belt");
            } else {
                add(format!("{} / {}", n(action::DIG), n(action::BUILD)), "dig / build (water sprays in the aim direction)");
                add(format!("{}-{}, {}", n(action::MATERIALS[0]), n(action::MATERIALS[8]), self.ui_text("Wheel")), "material");
            }
            if c.pause_menu {
                add(n(action::NEXT_TOOL), "next tool (with Shift: the one before)");
            }
            add(format!("{} {}", n(action::BRUSH_SMALLER), n(action::BRUSH_LARGER)), "brush size (axe: angle of the cut)");
            add(n(action::BREAK_OBJECT), "break a whole object (a flower, a log)");
            add(n(action::IGNITE), "set on fire what is under the crosshair");
            if c.blast_m > 0.0 {
                add(n(action::BLAST), "blast");
            }
            if !self.controls.sculpting {
                add(n(action::PICK_MATERIAL), "take the material under the crosshair in hand");
            }
            add("Ctrl+Z / Ctrl+Y".into(), "undo / redo");
            add("Ctrl+F".into(), "set on fire what is under the crosshair");
            add(n(action::DELETE_BOX), "delete the marked box");
        }
        if c.carrying {
            add(n(action::PICK_UP), "pick up a loose piece or a whole object / drop (dig throws)");
        }
        if c.quick_save.is_some() {
            add(format!("{} / {}", n(action::QUICK_SAVE), n(action::QUICK_LOAD)), "quick save / load");
        }
        if self.input.pad {
            add("Pad: sticks".into(), "walk / look");
            add("Pad: buttons".into(), "as set in Controls (Start: pause / play)");
        }
        if c.pause_menu {
            add(n(action::HIDE_KEYS), "show or hide the keys on screen");
        }
        add(n(action::FULLSCREEN), "toggle fullscreen");
        out
    }

    /// A key went down or up: the action it is bound to (built-in, then
    /// [`Game::action`]), then [`Game::key`].
    pub fn key<G: Game>(&mut self, game: &mut G, key: KeyCode, pressed: bool) {
        self.input.set_key(key, pressed);
        if pressed && key == KeyCode::Escape {
            self.input.captured = false;
        }
        // The build tool in hand hears the keys it claims before their
        // bindings (R turns a piece rather than swapping tools).
        if self.controls.editing && self.tool() == Tool::Modules && !self.ctrl_held() && self.builder.as_ref().is_some_and(|b| b.captures(key)) {
            if pressed && self.input.captured {
                self.build_event(BuildEvent::Key(key));
            }
            return;
        }
        // Ctrl+key belongs to the editing keys, not to the key's action
        let combo = pressed && self.ctrl_held() && self.controls.editing && self.ctrl_key(key);
        if !combo {
            if let Some(id) = self.bindings.action_for(Binding::Key(key)).map(str::to_owned) {
                self.action(game, &id, pressed);
            }
        }
        game.key(self, key, pressed);
    }

    /// Ctrl+Z / Y / F: undo, redo, fire. Ctrl alone crouches, so it adds
    /// nothing else: a crouching player still digs, chops and places.
    fn ctrl_key(&mut self, key: KeyCode) -> bool {
        match key {
            KeyCode::KeyZ => {
                self.undo_last();
                true
            }
            KeyCode::KeyY => {
                self.redo_last();
                true
            }
            KeyCode::KeyF => {
                self.ignite_target();
                true
            }
            _ => false,
        }
    }

    /// A mouse button went down or up: the action it is bound to, then
    /// [`Game::mouse`].
    pub fn mouse<G: Game>(&mut self, game: &mut G, button: MouseButton, pressed: bool) {
        if pressed {
            self.input.buttons.insert(button);
        } else {
            self.input.buttons.remove(&button);
        }
        if let Some(id) = self.bindings.action_for(Binding::Mouse(button)).map(str::to_owned) {
            self.action(game, &id, pressed);
        }
        game.mouse(self, button, pressed);
    }

    /// An action went down or up (from whatever input is bound to it, or a
    /// script): the built-in controls, then [`Game::action`].
    pub fn action<G: Game>(&mut self, game: &mut G, id: &str, pressed: bool) {
        self.builtin_action(game, id, pressed);
        game.action(self, id, pressed);
    }

    fn builtin_action<G: Game>(&mut self, game: &mut G, id: &str, pressed: bool) {
        let c = self.controls.clone_flags();
        if !pressed {
            if matches!(id, action::DIG | action::BUILD) && self.tool() == Tool::Modules {
                self.build_event(BuildEvent::EndStroke);
            }
            if id == action::DIG {
                self.throw_click = false;
            }
            return;
        }
        if self.aboard() {
            match id {
                action::BUILD | action::PICK_UP => {
                    self.end_ride();
                    return;
                }
                action::DIG | action::BLAST | action::BREAK_OBJECT | action::FLY | action::PICK_MATERIAL | action::IGNITE | action::DELETE_BOX => return,
                _ => {}
            }
        }
        match id {
            action::DIG | action::BUILD | action::BLAST => {
                if !self.input.captured {
                    return;
                }
                if self.held.is_some() && c.carrying {
                    if id == action::DIG {
                        self.throw();
                        // the same press must not go on to dig the piece in flight
                        self.throw_click = true;
                    }
                } else if c.editing {
                    if self.tool() == Tool::Modules {
                        self.build_event(BuildEvent::EndStroke);
                    }
                    // a tired player's strokes come no faster for clicking
                    if self.menu.tool.works()
                        && self.controls.work_pace > 1.0
                        && self.last_edit_tick > 0
                        && self.sim.tick < self.last_edit_tick + self.stroke_delay()
                    {
                        return;
                    }
                    self.press_tool();
                    match id {
                        action::DIG => self.apply_equipped(true),
                        action::BUILD => self.apply_equipped(false),
                        _ if self.controls.blast_m > 0.0 => {
                            self.blast_target();
                        }
                        _ => {}
                    }
                }
            }
            action::FLY if c.movement && !self.ctrl_held() => self.toggle_flight(),
            action::PICK_UP if c.carrying => {
                if self.held.is_none() {
                    let cell = self.pick(GRAB_REACH_M).filter(|h| self.pick_body(GRAB_REACH_M).is_none_or(|(_, t, _)| h.t < t));
                    if let Some(h) = cell {
                        if game.reach(self, h.cell, h.material) {
                            return;
                        }
                    }
                }
                self.grab();
            }
            action::BREAK_OBJECT if c.editing => self.break_object(),
            action::HIDE_KEYS if c.pause_menu => {
                self.hud_keys = !self.hud_keys;
                self.prefs.dirty = true;
            }
            action::SWAP_TOOL if c.editing && c.pause_menu => self.swap_tool(),
            action::NEXT_TOOL if c.editing && c.pause_menu => self.next_tool(),
            action::IGNITE if c.editing => self.ignite_target(),
            action::PICK_MATERIAL if c.editing && self.input.captured => {
                if self.tool() == Tool::Modules {
                    self.build_event(BuildEvent::Pick);
                } else if self.controls.sculpting {
                    self.equip_tool(Tool::Sculpt);
                } else {
                    self.pick_material();
                }
            }
            action::DELETE_BOX if c.editing => {
                self.box_op(BoxOp::Delete);
            }
            action::BRUSH_SMALLER | action::BRUSH_LARGER if c.editing && self.tool() == Tool::Modules => {
                self.build_event(BuildEvent::Resize(id == action::BRUSH_LARGER));
            }
            action::BRUSH_SMALLER | action::BRUSH_LARGER if c.editing && self.tool() == Tool::Stamp && self.clipboard.is_some() => {
                // [ mirrors the copy, ] turns it a quarter (the wheel turns it too)
                let p = self.clipboard.as_ref().unwrap();
                let (turned, status) = if id == action::BRUSH_LARGER { (p.rotated_y(1), "Copy turned") } else { (p.mirrored_x(), "Copy mirrored") };
                self.clipboard = Some(std::sync::Arc::new(turned));
                self.status = self.ui_text(status).into();
            }
            action::BRUSH_SMALLER if c.editing => {
                self.controls.brush = (self.controls.brush - 1).max(if self.controls.sculpting { papinvox_core::res() } else { 0 })
            }
            action::BRUSH_LARGER if c.editing => {
                self.controls.brush = (self.controls.brush + 1).min(if self.controls.sculpting { 8 * papinvox_core::res() } else { self.controls.max_brush })
            }
            // as the wheel: up is the previous material
            action::MATERIAL_PREV => self.input.wheel += 1.0,
            action::MATERIAL_NEXT => self.input.wheel -= 1.0,
            action::QUICK_SAVE | action::QUICK_LOAD => self.quick_save(game, id == action::QUICK_SAVE),
            action::FULLSCREEN => self.toggle_fullscreen(),
            _ if c.editing => {
                if let Some(i) = action::MATERIALS.iter().position(|&m| m == id).filter(|&i| i < self.controls.materials.len()) {
                    if self.tool() == Tool::Modules && self.field.offered.is_none() {
                        self.build_event(BuildEvent::Slot(i));
                    } else if let Some(tool) = self.field.pins[i] {
                        self.equip_tool(tool);
                    } else {
                        self.select_material(i);
                    }
                }
            }
            _ => {}
        }
    }

    /// Walk from where the eye is (it falls to the ground below), or fly.
    pub(super) fn toggle_flight(&mut self) {
        self.end_ride();
        self.cancel_hook();
        if self.player.take().is_some() {
            self.status = "flying".into();
            return;
        }
        let mut pl = Player::new(self.camera.pos - Vec3::Y * eye_height());
        if let Some(y) = self.exterior_ground(pl.pos.x, pl.pos.z) {
            pl.pos.y = pl.pos.y.max(y);
        }
        let mut n = 0;
        while n < 400 && pl.collides_at(self.walking_world.around(&self.sim.world, &self.origin, pl.pos), pl.pos) {
            pl.pos.y += 1.0;
            n += 1;
        }
        self.player = Some(pl);
        self.status = "walking".into();
    }

    /// Save to or load from [`Controls::quick_save`]; a damaged quick save
    /// falls back to the one before it.
    pub(super) fn quick_save<G: Game>(&mut self, game: &mut G, save: bool) {
        let Some(path) = self.controls.quick_save.clone() else { return };
        self.status = if save {
            match crate::saves::write_with_backup(&path, &self.save(game)) {
                Ok(()) => {
                    let n = std::fs::metadata(&path).map_or(0, |m| m.len());
                    format!("{}    {:.1} MiB", self.ui_text("Quick saved"), n as f64 / (1 << 20) as f64)
                }
                Err(e) => format!("save failed: {e}"),
            }
        } else {
            match crate::saves::read_with_fallback(&path).and_then(|(bytes, backup, problem)| self.load(game, &bytes).map(|_| (backup, problem))) {
                Ok((false, _)) => self.ui_text("Quick loaded").to_string(),
                Ok((true, problem)) => format!("the quick save was damaged ({}); loaded the one before (tick {})", problem.unwrap_or_default(), self.sim.tick),
                Err(e) => format!("load failed: {e}"),
            }
        };
    }
}

/// The switches of [`Controls`] the actions look at.
#[derive(Clone, Copy)]
struct Flags {
    movement: bool,
    editing: bool,
    carrying: bool,
    pause_menu: bool,
}

impl Controls {
    fn clone_flags(&self) -> Flags {
        Flags { movement: self.movement, editing: self.editing, carrying: self.carrying, pause_menu: self.pause_menu }
    }
}
