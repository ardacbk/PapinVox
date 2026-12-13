use super::*;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum SettingsTab {
    #[default]
    Display,
    World,
    Sound,
}

impl Menu {
    pub(super) fn options(&mut self, c: &mut Canvas, e: &Engine, help: &[(String, String)]) {
        use SettingsTab::*;
        let controls = self.page == Page::Controls;
        for (i, (name, t)) in [("Display", Display), ("World", World), ("Sound", Sound)].into_iter().enumerate() {
            self.tab(c, 189 + i as i32 * 82, 82, Action::Options(t), name, !controls && self.settings == t);
        }
        self.tab(c, 435, 90, Action::Page(Page::Controls), "Controls", controls);
        if controls {
            self.bindings_page(c, e, help);
            return;
        }
        let g = &e.gpu_info;
        let s = &e.settings;
        match self.settings {
            Display => {
                c.bold(22, 63, 1, "Resolution", PAPER);
                let auto = e.view.auto_scale.unwrap_or(g.auto_scale);
                let scale = e.view.render_scale.unwrap_or(g.render_scale);
                let percent = (scale * 100.).round() as u8;
                for (i, (q, label)) in [(0, "Auto"), (100, "Native"), (75, "75%"), (50, "50%")].into_iter().enumerate() {
                    let active = if auto { q == 0 } else { q == percent };
                    self.button(c, [112 + i as i32 * 61, 55, 56, 23], Action::Quality(q), label, active);
                }
                c.right(518, 63, &format!("{} x {}   /   {} x {}", g.output_size.0, g.output_size.1, g.internal_size.0, g.internal_size.1), MUTED);
                c.rect([22, 86, 500, 1], LINE);
                let rows = [
                    (Action::Fullscreen, "Full screen", e.view.fullscreen.unwrap_or(g.fullscreen)),
                    (Action::Shadows, "Shadows", s.shadows),
                    (Action::Vsync, "Vertical sync", e.view.vsync.unwrap_or(g.vsync)),
                    (Action::Ao, "Ambient occlusion", s.ao),
                    (Action::Taa, "Anti-aliasing", s.taa),
                    (Action::Shafts, "Sun rays", s.shafts),
                    (Action::Far, "Distant detail", s.far_filter),
                    (Action::Bloom, "Bloom", s.bloom),
                    (Action::Looks, "Material patterns", e.view.looks_enabled.unwrap_or(g.looks_enabled)),
                    (Action::Glow, "Local lights", s.glow_lights),
                    (Action::Diagnostics, "Performance overlay", e.diagnostics),
                    (Action::Grass, "Grass", s.grass),
                ];
                c.rect([269, 100, 1, 146], LINE);
                for (i, (a, name, on)) in rows.into_iter().enumerate() {
                    self.switch(c, [20 + (i % 2) as i32 * 266, 93 + (i / 2) as i32 * 27, 234, 25], a, name, on);
                }
            }
            World => {
                c.bold(24, 62, 1, "Sky & weather", GOLD);
                c.bold(294, 62, 1, "Player & world", GOLD);
                c.rect([269, 63, 1, 176], LINE);
                for (i, d) in [Dial::Hour, Dial::Rain, Dial::Clouds].into_iter().enumerate() {
                    self.dial(c, [22, 84 + i as i32 * 34, 226, 28], d, e);
                }
                self.switch(c, [22, 188, 226, 25], Action::Clock, "Day cycle", e.day.is_some_and(|day| day.day_length_s > 0.));
                self.switch(c, [22, 222, 226, 25], Action::Flight, "Free flight", e.player.is_none() && !e.aboard());
                for (i, d) in [Dial::Look, Dial::Fov, Dial::FlySpeed, Dial::Autosave].into_iter().enumerate() {
                    self.dial(c, [290, 84 + i as i32 * 34, 230, 28], d, e);
                }
                self.switch(c, [290, 222, 230, 25], Action::Support, "Loose builds fall", e.sim.support_on_place);
            }
            Sound => {
                c.bold(24, 62, 1, "Mixer", GOLD);
                for (i, d) in [Dial::Volume, Dial::Ambience, Dial::Music].into_iter().enumerate() {
                    self.dial(c, [24, 95 + i as i32 * 44, 280, 30], d, e);
                }
                c.fox(369, 100, 4, self.seconds);
                for j in 0..3 {
                    let y = 104 - j * 12 - ((self.seconds * 1.25 + j as f32).sin() * 2.) as i32;
                    c.text(473 + j * 5, y, 1, "z", MUTED);
                }
                c.centre(426, 182, "Forest ambience", MINT);
                c.centre(426, 202, "Wind, water and rain", MUTED);
            }
        }
    }

    fn switch(&mut self, c: &mut Canvas, b: [i32; 4], a: Action, name: &str, on: bool) {
        let hot = self.register(c, b, a);
        let [x, y, w, h] = b;
        if hot {
            c.rect(b, TILE);
        }
        c.text(x + 5, y + (h - 7) / 2, 1, name, if hot { GOLD } else { LIGHT });
        c.right(x + w - 41, y + (h - 7) / 2, if on { "On" } else { "Off" }, if on { MINT } else { MUTED });
        let y = y + (h - 10) / 2;
        c.rect([x + w - 29, y, 23, 10], if on { rgb(0x528a64) } else { LINE });
        c.rect(
            [x + w - 28 + i32::from(on) * 12, y + 1, 9, 8],
            if hot {
                GOLD
            } else if on {
                LIGHT
            } else {
                MUTED
            },
        );
    }

    fn dial(&mut self, c: &mut Canvas, [x, y, w, h]: [i32; 4], d: Dial, e: &Engine) {
        let (label, v) = e.dial(d);
        self.button(c, [x, y, 24, h - 3], Action::Dial(d, false), "-", false);
        self.button(c, [x + w - 24, y, 24, h - 3], Action::Dial(d, true), "+", false);
        c.text(x + 34, y + 2, 1, &label, LIGHT);
        let filled = (v.clamp(0., 1.) * (w - 68) as f32).round() as i32;
        c.rect([x + 34, y + 16, w - 68, 3], LINE);
        c.rect([x + 34, y + 16, filled, 3], MINT);
        c.rect([x + 32 + filled, y + 14, 5, 7], GOLD);
    }

    fn bindings_page(&mut self, c: &mut Canvas, e: &Engine, help: &[(String, String)]) {
        let list = self.controls_list;
        self.button(c, [20, 50, 88, 19], Action::ControlsList(false), "Rebind", !list);
        self.button(c, [112, 50, 88, 19], Action::ControlsList(true), "All shortcuts", list);
        let table = e.bindings.actions();
        let n = if list { help.len() } else { table.len() };
        let pages = n.div_ceil(BIND_ROWS).max(1);
        self.spread = self.spread.min(pages - 1);
        let start = self.spread * BIND_ROWS;
        if !list {
            self.button(c, [421, 50, 102, 19], Action::ResetBindings, "Restore defaults", false);
            for (i, label) in ["Primary key", "Alternate key", "Gamepad"].into_iter().enumerate() {
                c.centre(253 + i as i32 * 109, 75, label, MUTED);
            }
        }
        for (r, i) in (start..n).take(BIND_ROWS).enumerate() {
            let y = if list { 75 + r as i32 * 20 } else { 88 + r as i32 * 19 };
            if list {
                let (k, v) = &help[i];
                if r % 2 == 0 {
                    c.rect([20, y, 502, 19], DARK);
                }
                c.text(24, y + 6, 1, &fit(c.lang.text(k), 176, false), GOLD);
                c.text(211, y + 6, 1, &fit(c.lang.text(v), 305, false), PAPER);
            } else {
                let a = &table[i];
                let slot_name;
                let label = if e.controls.sculpting {
                    match a.id.as_str() {
                        action::INVENTORY => "Objects",
                        action::PICK_MATERIAL => "Sculpt",
                        action::MATERIAL_PREV => "Wheel up",
                        action::MATERIAL_NEXT => "Wheel down",
                        action::BUILD => "Grow / secondary",
                        id => {
                            if let Some(slot) = action::MATERIALS.iter().position(|&m| m == id) {
                                slot_name = format!("{} {}", c.lang.text("Belt"), slot + 1);
                                &slot_name
                            } else {
                                &a.label
                            }
                        }
                    }
                } else {
                    &a.label
                };
                c.text(24, y + 6, 1, &fit(c.lang.text(label), 175, false), PAPER);
                for slot in 0..3u8 {
                    let waiting = self.rebind == Some((i, slot_of(slot)));
                    let label = if waiting {
                        "Press input".into()
                    } else if slot < 2 {
                        a.keys[slot as usize].map_or("-".to_string(), |b| b.label())
                    } else {
                        a.pad.map_or("-", crate::bindings::pad_label).to_string()
                    };
                    self.button(c, [201 + i32::from(slot) * 109, y, 104, 18], Action::Rebind(i, slot), &label, waiting);
                }
            }
        }
        self.pager(c, pages, 424, 241);
        let note = if self.rebind.is_some() {
            "Press a key or button. Backspace clears. Esc cancels."
        } else if list {
            "Keyboard & mouse"
        } else {
            ""
        };
        c.text(24, 246, 1, note, MUTED);
    }

    pub(super) fn saves_page(&mut self, c: &mut Canvas, e: &Engine) {
        let pages = self.slots.len().div_ceil(SLOT_ROWS).max(1);
        self.spread = self.spread.min(pages - 1);
        let pick = self.slot.and_then(|s| self.slots.get(s)).cloned();
        self.button(c, [416, 10, 108, 23], Action::NewSlot, if self.naming.is_some() { "Cancel" } else { "+  New save" }, true);
        if self.naming.is_some() {
            let name = self.naming.as_deref().unwrap_or_default();
            c.bold(68, 99, 1, "Name your save", PAPER);
            c.rect([68, 122, 408, 36], TILE);
            c.raw(80, 136, 1, &format!("{name}_"), GOLD, false);
            c.text(69, 179, 1, "Del clears the name    Esc cancels", MUTED);
            if crate::saves::slot_name(name).is_ok() {
                self.button(c, [351, 171, 125, 24], Action::ConfirmName, "Save now", true);
            }
            return;
        }
        if self.slots.is_empty() {
            c.fox(228, 82, 3, self.seconds);
            c.bold(272 - Ui::label_width(c.lang.text("No saves yet"), true), 154, 2, "No saves yet", PAPER);
            c.centre(272, 188, "Start with a new save or press F5 to quick save.", MUTED);
        } else {
            c.bold(24, 57, 1, "Saved worlds", MINT);
            c.right(339, 57, "Play time", MUTED);
            for row in 0..SLOT_ROWS {
                let i = self.spread * SLOT_ROWS + row;
                let Some(s) = self.slots.get(i).cloned() else { break };
                let y = 73 + row as i32 * 26;
                let b = [20, y, 328, 25];
                let picked = Some(i) == self.slot;
                let hot = self.register(c, b, Action::Slot(i));
                c.rect(b, if picked || hot { TILE } else { DARK });
                if picked {
                    c.rect([20, y, 3, 25], GOLD);
                }
                c.raw(29, y + 8, 1, &fit(&s.name, 156, false), if hot || picked { GOLD } else { LIGHT }, false);
                let t = s.play_time_s() as u64;
                let when = if s.damaged.is_some() {
                    "Damaged".into()
                } else {
                    let age = crate::saves::age(s.modified);
                    match age.split_once(' ') {
                        Some((n, unit)) if n.parse::<u64>().is_ok() => format!("{n} {}", c.lang.text(unit)),
                        _ => age,
                    }
                };
                c.right(272, y + 8, &fit(&when, 75, false), if s.damaged.is_some() { CORAL } else { MUTED });
                c.right(338, y + 8, &format!("{}:{:02}", t / 60, t % 60), PAPER);
            }
            self.pager(c, pages, 248, 237);
            if let Some(s) = pick {
                c.raw(370, 59, 1, &fit(&s.name, 149, true), PAPER, true);
                c.text(370, 79, 1, &format!("{:.1} MiB", s.bytes as f64 / (1 << 20) as f64), MUTED);
                self.button(c, [368, 105, 154, 26], Action::LoadSlot, "Load", true);
                self.button(c, [368, 138, 154, 26], Action::SaveSlot, "Save here", false);
                self.button(c, [368, 190, 154, 23], Action::DeleteSlot, if self.confirm_delete { "Confirm deletion" } else { "Delete" }, false);
            } else {
                c.text(374, 114, 1, "Choose a save", MINT);
                c.text(374, 134, 1, "to load or update it.", MUTED);
            }
        }
        if let Some(s) = e.saves.autosave_in() {
            c.text(22, 243, 1, &format!("{} {}:{:02}", c.lang.text("Autosave in"), s as u32 / 60, s as u32 % 60), MUTED);
        }
    }
}
