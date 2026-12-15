//! The field belt and the current tool share the same bindings. All world
//! markers use the same voxel coordinates as the commands behind them.
use super::super::fieldwork::building::{Kit, Part, PARTS};
use super::*;
use papinvox_core::{field, res};

fn key(e: &Engine, id: &str) -> String {
    let label = if e.input.pad { e.bindings.get(id).and_then(|a| a.pad).map(crate::bindings::pad_label).map(String::from) } else { None };
    match label.unwrap_or_else(|| e.bindings.describe(id)).as_str() {
        "Mouse Left" => "LMB".into(),
        "Mouse Right" => "RMB".into(),
        "Mouse Middle" => "MMB".into(),
        other => fit(other, 66, true),
    }
}

impl Engine {
    pub(in crate::engine) fn draw_equipment(&mut self) {
        let tool = self.menu.tool;
        if self.controls.editing && !self.aboard() {
            self.world_guides();
            if self.held.is_none() {
                self.field_preview();
            }
        }

        let (w, h) = (self.ui.size.0 as f32, self.ui.size.1 as f32);
        let unit = self.hud_unit();
        let (sw, sh) = ((w / unit).floor() as i32, (h / unit).floor() as i32);
        let mut ui = std::mem::take(&mut self.ui);
        let mut c = Canvas { ui: &mut ui, lang: self.language(), x: 0., y: 0., unit };
        if !self.aboard() && (self.controls.editing || self.controls.carrying) {
            let (cx, cy) = (sw / 2, sh / 2);
            let (gap, col) = self
                .brush_pulse
                .and_then(|(tick, dig)| {
                    let elapsed = self.sim.tick.saturating_sub(tick);
                    (elapsed < 7).then(|| (3 - elapsed as i32 / 2, if dig { GOLD } else { MINT }))
                })
                .unwrap_or((0, LIGHT));
            for (dx, dy, sx, sy) in [(-4 - gap, 0, 2, 1), (3 + gap, 0, 2, 1), (0, -4 - gap, 1, 2), (0, 3 + gap, 1, 2)] {
                c.rect([cx + dx - 1, cy + dy - 1, sx + 2, sy + 2], fade(INK, 0.62));
                c.rect([cx + dx, cy + dy, sx, sy], col);
            }
        }
        if self.hud_keys {
            self.help_overlay(&mut c, sw);
        }
        if self.controls.editing {
            let id = self.material_in_hand();
            let brush = (id, self.controls.brush, self.controls.cube_brush);
            let changed = self.menu.last_brush.replace(brush).is_none_or(|old| old != brush);
            if self.menu.last_tool.replace(tool) != Some(tool) || changed {
                self.menu.hint_until = self.sim.tick + 200;
            }
            if self.aboard() {
                self.helm(&mut c, sw, sh);
            } else if self.held.is_some() {
                let keys = [(key(self, action::DIG), "Throw"), (key(self, action::PICK_UP), "Drop"), ("Wheel".into(), "Distance")];
                c.ribbon(sw / 2, sh - 30, &keys);
            } else {
                if self.controls.sculpting && tool != Tool::Modules {
                    self.strap(&mut c, sw, sh);
                } else if tool.uses_material() {
                    self.belt(&mut c, sw, sh);
                }
                if tool == Tool::Modules {
                    self.kit_hud(&mut c, sw, sh);
                } else {
                    self.implement(&mut c, sw, sh);
                }
            }
        }
        self.ui = ui;
    }

    fn strap(&self, c: &mut Canvas, sw: i32, sh: i32) {
        let stride = ((sh - 48) / 9).clamp(17, 23);
        let x = sw - 36;
        let y = (sh - stride * 9) / 2;
        c.rect([x, y - 4, 36, stride * 9 + 8], fade(INK, 0.76));
        c.rect([x + 2, y - 6, 34, 2], fade(INK, 0.76));
        for (i, slot) in self.field.pins.iter().enumerate() {
            let py = y + i as i32 * stride;
            let active = *slot == Some(self.menu.tool);
            if active {
                c.rect([x - 5, py, 41, stride], DARK);
                c.rect([x - 7, py + 2, 3, stride - 4], GOLD);
            }
            let left = x - if active { 4 } else { 0 };
            if let Some(tool) = slot {
                c.item(left + 13, py + (stride - 16) / 2, 1, *tool);
            }
            c.centre(left + 6, py + (stride - 8) / 2, &fit(&key(self, action::MATERIALS[i]), 12, false), if active { GOLD } else { MUTED });
        }
        if self.controls.pause_menu && self.bindings.action_for(Binding::Key(KeyCode::KeyB)).is_none() {
            let bottom = y + stride * 9 + 4;
            c.rect([x, bottom, 36, 15], GOLD);
            c.bold(x + 5, bottom + 4, 1, "B", INK);
            for j in 0..3 {
                c.rect([x + 18, bottom + 4 + j * 3, 11, 1], INK);
            }
        }
    }

    fn belt(&self, c: &mut Canvas, sw: i32, sh: i32) {
        let count = self.controls.materials.len().min(BAR_SLOTS);
        let x = sw / 2 - count as i32 * 13;
        let y = sh - 38;
        for (i, &id) in self.controls.materials.iter().take(count).enumerate() {
            let px = x + i as i32 * 26;
            let active = self.controls.selected == i;
            let py = y - if active { 3 } else { 0 };
            c.rect([px, py, 25, 27], fade(INK, if active { 0.96 } else { 0.82 }));
            if active {
                c.rect([px, py + 25, 25, 3], GOLD);
                c.rect([px, py, 25, 1], GOLD);
            }
            if let Some(tool) = self.field.pins[i] {
                c.item(px + 5, py + 6, 1, tool);
                if active {
                    c.cube(px + 16, py + 16, 4, id);
                }
            } else {
                c.cube(px + 5, py + 6, 8, id);
            }
            let [kx, ky, _, _] = c.bounds([px + 2, py + 2, 0, 0]);
            c.ui.label(kx, ky, (c.unit * 0.65).round().max(1.), if active { GOLD } else { LIGHT }, &key(self, action::MATERIALS[i]), false);
        }
    }

    fn kit_hud(&self, c: &mut Canvas, sw: i32, sh: i32) {
        let kit = &self.field.kit;
        let targeting = self.kit_targeting();
        let index = kit.target.map_or(kit.index, |t| t.0);
        let (part, name) = PARTS[index];
        let (angle, cm, locked) = kit.adjustment();
        let cx = sw / 2;
        let page = Kit::page(index);
        let stride = ((sw - 16) / page.len() as i32).clamp(18, 26);
        let width = stride * page.len() as i32;
        let x = cx - width / 2;
        let y = sh - 54;
        let fault = kit.reason.filter(|_| targeting || !kit.detail());
        let accent = if fault.is_some() { CORAL } else { GOLD };
        let (stock, finish) = kit.target_stock().unwrap_or_else(|| (kit.stock(), kit.finish()));
        let material = if kit.detail() && kit.target.is_none() { material_name(stock) } else { finish.into() };
        let mode = if kit.replacing {
            "Refit"
        } else if self.unsnapped() {
            "Free aim"
        } else if locked {
            "Level lock"
        } else if kit.locked_edge() {
            "Axis lock"
        } else {
            "Grid"
        };
        let detail = if targeting {
            c.lang.text("Dismantle").into()
        } else if let Some((nx, nz)) = kit.dimensions {
            format!("{} x {} m", 2 * nx, 2 * nz)
        } else if kit.detail() {
            format!("{:.2} cm", 100. * papinvox_core::voxel_size_m())
        } else {
            let lift = if cm == 0 { String::new() } else { format!("  {cm:+} cm") };
            if part == Part::Post {
                format!("{}{lift}", c.lang.text(mode))
            } else {
                format!("{}  {angle}°{lift}", c.lang.text(mode))
            }
        };

        // Keep the selected part, stock and snap mode on one line.
        c.rect([x - 2, y - 23, width + 4, 52], fade(INK, 0.94));
        c.rect([x, y - 21, width, 18], fade(DARK, 0.92));
        c.rect([x, y - 21, 2, 18], accent);
        c.bold(x + 7, y - 16, 1, name, LIGHT);
        let start = x + 15 + Ui::label_width(c.lang.text(name), true);
        let end = x + width - 14 - Ui::label_width(&detail, false);
        let stock_w = 19 + Ui::label_width(c.lang.text(&material), false);
        if end - start >= 16 {
            let icon = (cx - stock_w / 2).clamp(start, (end - stock_w).max(start));
            c.cube(icon, y - 19, 7, stock);
            if end - icon >= 44 {
                c.text(icon + 19, y - 16, 1, &fit(c.lang.text(&material), end - icon - 19, false), PAPER);
            }
        }
        c.right(x + width - 6, y - 16, &detail, if locked { MINT } else { MUTED });
        let unbound = |k| self.bindings.action_for(Binding::Key(k)).is_none();
        if !targeting && sw >= width + 84 && unbound(KeyCode::KeyV) {
            let bx = x + width + 2;
            c.rect([bx, y - 21, 37, 18], fade(INK, 0.94));
            c.bold(bx + 4, y - 16, 1, "V", GOLD);
            c.text(bx + 15, y - 16, 1, if page.start == 0 { "1/2" } else { "2/2" }, LIGHT);
        }
        for (i, &(piece, _)) in PARTS[page.clone()].iter().enumerate() {
            let selected = i + page.start == index;
            let left = x + i as i32 * stride;
            let px = left + stride / 2;
            let top = y - i32::from(selected) * 2;
            c.rect([left, top, stride - 1, 27], if selected { accent } else { DARK });
            c.rect([left + 1, top + 1, stride - 3, 24], if selected { rgb(0x57422c) } else { rgb(0x15383c) });
            c.part_icon(px - 8, top + 1, piece);
            let binding = match i {
                0..=8 => action::MATERIALS[i],
                9 => action::BRUSH_SMALLER,
                _ => action::BRUSH_LARGER,
            };
            let label = fit(&key(self, binding), stride - 2, false);
            c.centre(px - 1, top + 17, &label, if selected { LIGHT } else { MUTED });
        }
        if targeting {
            c.note(cx, y - 43, fault.unwrap_or("Release X to cancel"), if fault.is_some() { CORAL } else { PAPER });
            c.ribbon(cx, sh - 22, &[(key(self, action::DIG), "Dismantle"), (key(self, action::PICK_MATERIAL), "Match part")]);
            return;
        }
        if kit.spanning() {
            let caption = kit.dimensions.map(|(nx, nz)| format!("{}  x{}", c.lang.text("Span"), nx * nz));
            c.note(cx, y - 43, fault.or(caption.as_deref()).unwrap_or("Aim at a surface"), if fault.is_some() { CORAL } else { MINT });
            c.ribbon(
                cx,
                sh - 22,
                &[(key(self, action::DIG), "Place all"), (key(self, action::BUILD), "Cancel"), (key(self, action::PICK_MATERIAL), "Material")],
            );
            return;
        }
        let hint = match part {
            Part::Detail => "Hold to carve   MMB: sample",
            Part::Gable => "Shift+RMB: mirror",
            _ if kit.replacing => "Refit wall   Release Shift to cancel",
            Part::Wall | Part::Door | Part::Window if !self.unsnapped() && cm == 0 && !kit.locked_edge() => "Shift: refit wall   Alt: free",
            Part::Floor if locked => "Hold to lay   Shift+RMB: reset level",
            _ if kit.locked_edge() => "Shift+RMB: follow nearest edge",
            _ => "Shift+wheel: lift   Alt: free",
        };
        if let Some(why) = fault {
            c.note(cx, y - 43, why, CORAL);
        } else if self.sim.tick < self.menu.hint_until || kit.detail() || kit.gable() || kit.replacing || locked || cm != 0 {
            c.note(cx, y - 43, hint, PAPER);
        }
        let (left, right, middle) = if kit.detail() {
            ("Dig", "Place", "Sample")
        } else if kit.replacing {
            ("Refit", "Reset", "Material")
        } else {
            ("Place", "Rotate", "Material")
        };
        let mut inputs = vec![(key(self, action::DIG), left)];
        if part != Part::Post && !kit.replacing {
            inputs.push((key(self, action::BUILD), right));
        }
        if !matches!(part, Part::Post | Part::Beam) && sw >= 314 {
            inputs.push((key(self, action::PICK_MATERIAL), middle));
        }
        if sw >= 420 && part.spans() && unbound(KeyCode::KeyZ) {
            inputs.push(("Z".into(), "Span"));
        } else if sw >= 420 {
            inputs.push(("Wheel".into(), "Piece"));
        }
        if sw >= 530 && unbound(KeyCode::KeyV) {
            inputs.push(("V".into(), "Parts"));
        }
        if sw >= 480 && self.bindings.action_for(Binding::Key(KeyCode::KeyX)).is_none() {
            inputs.push(("X".into(), "Dismantle"));
        }
        c.ribbon(cx, sh - 22, &inputs);
    }

    fn implement(&self, c: &mut Canvas, sw: i32, sh: i32) {
        let tool = self.menu.tool;
        let active = tool.uses_material();
        let more = self.hud_keys || self.sim.tick < self.menu.hint_until;
        let spec = match tool {
            Tool::Sculpt => format!("{:.0} cm", self.sculpt_radius() as f32 * papinvox_core::voxel_size_m() * 100.),
            Tool::Earth | Tool::Trail | Tool::Level => format!("{} cm", self.field.radius_dm * 10),
            Tool::Grove | Tool::Garden => self.planting_label().into(),
            Tool::Rope => self.field.rope.map_or_else(String::new, |(_, length)| format!("{length:.1} m")),
            Tool::Hook if self.field.hook.is_some() => "Attached".into(),
            Tool::Bridge => if self.field.rails { "Rails" } else { "Open" }.into(),
            Tool::Beacon => {
                self.field.waypoint.as_ref().map_or_else(String::new, |p| format!("{:.0} m", p.pos.distance(self.camera.pos) / Self::cells_per_metre()))
            }
            Tool::Build | Tool::Paint => format!(
                "{}   {:.1} cm",
                c.lang.text(&material_name(self.material_in_hand())),
                (2 * self.controls.brush + 1) as f32 * papinvox_core::voxel_size_m() * 100.
            ),
            _ if tool.uses_material() => material_name(self.material_in_hand()),
            _ => String::new(),
        };
        let name = c.lang.text(tool.label());
        let label = if spec.is_empty() { name.to_owned() } else { format!("{}   {}", name, c.lang.text(&spec)) };
        let title = fit(&label, 165, true);
        if !active {
            let w = Ui::label_width(&title, true) + 35;
            let x = sw / 2 - w / 2;
            let y = sh - 56;
            c.rect([x, y, w, 22], fade(INK, 0.9));
            c.icon(x + 3, y + 3, tool);
            c.bold(x + 24, y + 7, 1, &title, PAPER);
        }
        if !active || more || tool != Tool::Build {
            let [_, left, right, wheel] = tool.guide();
            let (left, right) = match tool {
                Tool::Water if self.draining() => ("Spray", "Drain"),
                Tool::Bridge if self.field.bridge.is_some() => ("Finish", "Cancel"),
                Tool::Bridge => ("First bank", "Cancel"),
                Tool::Build if self.material_in_hand() == ids::WATER => ("Empty", "Pour"),
                _ => (left, right),
            };
            let mut inputs = vec![(key(self, action::DIG), left)];
            if !right.is_empty() {
                inputs.push((key(self, action::BUILD), right));
            }
            if !wheel.is_empty() {
                inputs.push(("Wheel".into(), wheel));
            }
            if tool == Tool::Sculpt && sw >= 520 {
                inputs.push((format!("Shift+{}", key(self, action::BUILD)), "Extend down"));
            }
            if !active {
                c.ribbon(sw / 2, sh - 31, &inputs);
            } else if tool.is_shape() || tool == Tool::Fill {
                let text = self.shape_hint();
                c.note(sw / 2, sh - 65, &fit(&text, sw - 24, false), PAPER);
            } else if more {
                c.ribbon(sw / 2, sh - 65, &inputs);
            }
        }
        if self.controls.pause_menu && !self.hud_keys && sw >= 450 {
            let x = 11;
            for (i, (action, label)) in [(action::PACK, "Tools"), (action::INVENTORY, self.inventory_label())].into_iter().enumerate() {
                let k = key(self, action);
                let y = sh - 41 + i as i32 * 16;
                c.rect([x, y, 82, 15], fade(INK, 0.79));
                c.bold(x + 5, y + 4, 1, &fit(&k, 24, true), GOLD);
                c.text(x + 33, y + 4, 1, label, PAPER);
            }
        }
    }

    fn helm(&self, c: &mut Canvas, sw: i32, sh: i32) {
        let Some(b) = self.vessel() else {
            return;
        };
        let speed = b.linvel.with_y(0.).length();
        let x = sw / 2 - 62;
        c.rect([x, sh - 60, 124, 25], fade(INK, 0.9));
        c.item(x + 5, sh - 56, 1, Tool::Skiff);
        c.bold(x + 28, sh - 53, 1, "Skiff", PAPER);
        c.right(x + 115, sh - 53, &format!("{speed:.1} m/s"), MINT);
        c.rect([x + 28, sh - 42, 87, 2], LINE);
        c.rect([x + 28, sh - 42, (speed / 5. * 87.).clamp(0., 87.) as i32, 2], GOLD);
        let pair = |a, b| format!("{} {}", key(self, a), key(self, b));
        let (row, turn) = if self.input.pad { ("LS".into(), "LS".into()) } else { (pair(action::FORWARD, action::BACK), pair(action::LEFT, action::RIGHT)) };
        c.ribbon(sw / 2, sh - 31, &[(row, "Row"), (turn, "Steer"), (key(self, action::JUMP), "Brake"), (key(self, action::PICK_UP), "Leave")]);
    }

    fn help_overlay(&self, c: &mut Canvas, sw: i32) {
        let p = self.camera.pos / Self::cells_per_metre();
        let f = self.camera.forward();
        let deg = f.x.atan2(-f.z).to_degrees().rem_euclid(360.);
        let dir = self.compass(deg);
        let mode = if self.aboard() {
            "Rowing"
        } else if !self.controls.movement {
            "Camera"
        } else if self.player.as_ref().is_some_and(|p| p.swimming) {
            "Swimming"
        } else if self.player.is_some() {
            "Walking"
        } else {
            "Flying"
        };
        let clock = self.day.map_or_else(String::new, |d| format!("{:02}:{:02}", d.hour as u32 % 24, (d.hour.fract() * 60.) as u32));
        let coords = format!("{dir}   {:.0} {}    {:.0}  {:.0}  {:.0} m", deg, c.lang.text("deg"), p.x, p.y, p.z);
        let w = Ui::label_width(&coords, false).max(104) + 18;
        c.rect([6, 6, w, STATUS_CARD_BOTTOM - 6], fade(INK, 0.88));
        c.bold(13, 11, 1, mode, PAPER);
        c.right(1 + w, 11, &clock, GOLD);
        c.text(13, 25, 1, &coords, MINT);
        if !self.controls.pause_menu {
            return;
        }
        let mut keys = vec![("Esc".to_owned(), "Menu"), (key(self, action::HIDE_KEYS), "Hide help")];
        if self.controls.movement {
            keys.push((key(self, action::FLY), "Fly / walk"));
        }
        if self.controls.editing {
            keys.extend([
                (key(self, action::PACK), "Tools"),
                (key(self, action::INVENTORY), self.inventory_label()),
                (key(self, action::SWAP_TOOL), "Last tool"),
                (key(self, action::NEXT_TOOL), "Next tool"),
                (key(self, action::PICK_MATERIAL), if self.controls.sculpting { "Sculpt" } else { "Sample" }),
                (format!("{} {}", key(self, action::BRUSH_SMALLER), key(self, action::BRUSH_LARGER)), "Brush size"),
                (key(self, action::BREAK_OBJECT), "Break object"),
                ("Ctrl Z".into(), "Undo"),
            ]);
        }
        if self.controls.carrying {
            keys.push((key(self, action::PICK_UP), "Pick up / drop"));
        }
        c.rect([sw - 154, 6, 147, keys.len() as i32 * 13 + 9], fade(INK, 0.88));
        for (i, (k, action)) in keys.iter().enumerate() {
            let y = 13 + i as i32 * 13;
            c.bold(sw - 147, y, 1, k, GOLD);
            c.right(sw - 16, y, action, PAPER);
        }
    }
}

impl Canvas<'_> {
    fn ribbon(&mut self, cx: i32, y: i32, items: &[(String, &str)]) {
        let mut w = 6;
        for (k, label) in items {
            w += Ui::label_width(self.lang.text(k), true) + Ui::label_width(self.lang.text(label), false) + 20;
        }
        let mut x = cx - w / 2;
        self.rect([x, y, w, 19], fade(INK, 0.88));
        x += 10;
        for (k, label) in items {
            self.bold(x, y + 6, 1, k, GOLD);
            x += Ui::label_width(self.lang.text(k), true) + 5;
            self.text(x, y + 6, 1, label, PAPER);
            x += Ui::label_width(self.lang.text(label), false) + 15;
        }
    }

    fn note(&mut self, cx: i32, y: i32, s: &str, color: Color) {
        let w = Ui::label_width(self.lang.text(s), false);
        self.rect([cx - w / 2 - 6, y, w + 12, 16], fade(INK, 0.86));
        self.text(cx - w / 2, y + 4, 1, s, color);
    }
}

impl Engine {
    fn field_preview(&mut self) {
        let hit = self.settings.selected.map(|h| h.0);
        let tool = self.menu.tool;
        match tool {
            Tool::Sculpt => {
                if let Some((tip, heading)) = self.pen_tip() {
                    // A ring round the free end, and where it is heading.
                    let s = self.sculpt_radius() as f32;
                    let u = heading.any_orthonormal_vector();
                    let v = heading.cross(u);
                    let ring = |i: i32| {
                        let (b, a) = (i as f32 * std::f32::consts::TAU / 16.).sin_cos();
                        tip + (u * a + v * b) * s * 1.05
                    };
                    for i in (0..16).step_by(2) {
                        self.dotted(ring(i), ring(i + 1), fade(PAPER, 0.68));
                    }
                    self.dotted(tip + heading * s * 1.1, tip + heading * s * 1.7, fade(GOLD, 0.8));
                } else if let Some((p, n)) = self.sculpt_target(!self.action_held(action::BUILD)) {
                    let s = self.sculpt_radius() as f32;
                    let u = if n.x == 0 { Vec3::X } else { Vec3::Z };
                    let v = n.as_vec3().cross(u);
                    let center = p.as_vec3() + Vec3::splat(0.5) + n.as_vec3() * 0.54;
                    // Four short ticks leave the working surface visible.
                    for (dir, tangent) in [(u, v), (-u, v), (v, u), (-v, u)] {
                        let q = center + dir * s;
                        self.dotted(q - tangent * s * 0.085, q + tangent * s * 0.085, fade(PAPER, 0.68));
                    }
                }
            }
            Tool::Earth | Tool::Trail | Tool::Level => {
                let Some(cell) = hit.and_then(|p| self.patch_below(p)) else { return };
                let (mode, r) = self.stroke_spec(!self.action_held(action::BUILD));
                let blocked = mode.moves_soil() && self.in_earth_bank(cell, r, mode);
                let col = if blocked { CORAL } else { GOLD };
                self.footprint(cell, r, col);
                if tool == Tool::Earth {
                    self.footprint(cell, r + r * 2 / 3, fade(if blocked { CORAL } else { MINT }, 0.89));
                }
            }
            Tool::Axe => {
                // Two short marks around the spot the blade will meet.
                if let Some(at) = self.timber_ahead().map(|t| t.at) {
                    let (f, r, _) = self.camera.basis();
                    let at = at - f * (0.06 * res() as f32);
                    for side in [-1., 1.] {
                        let q = at + r * (side * 0.7 * res() as f32);
                        self.dotted(q, q + r * (side * 1.1 * res() as f32), GOLD);
                    }
                }
            }
            Tool::Skiff => {
                if let Some((at, size, turns)) = self.water_site() {
                    let origin = at.as_vec3() + size.as_vec3() * Vec3::new(0.5, 0., 0.5);
                    let f = [Vec3::X, Vec3::NEG_Z, Vec3::NEG_X, Vec3::Z][turns as usize] * res() as f32;
                    let s = f.cross(Vec3::Y);
                    let outline = [(-13., -7.), (-13., 7.), (5., 7.), (13., 3.), (13., -3.), (5., -7.), (-13., -7.)];
                    for pts in outline.windows(2) {
                        let point = |(x, z): (f32, f32)| origin + f * x + s * z;
                        self.dotted(point(pts[0]), point(pts[1]), PAPER);
                    }
                    self.dotted(origin - 4. * f, origin + 6. * f, GOLD);
                    for sign in [-1., 1.] {
                        self.dotted(origin + 6. * f, origin + 2. * f + sign * 3. * s, GOLD);
                    }
                }
            }
            Tool::Glow | Tool::Garden | Tool::Lantern | Tool::Grove => {
                if let Some(cell) = self.landing() {
                    let r = if tool == Tool::Grove { 7 } else { 3 } * res();
                    self.footprint(cell, r, MINT);
                }
            }
            Tool::Modules => self.kit_preview(),
            Tool::Bridge => {
                if let Some(from) = self.field.bridge {
                    let s = IVec3::splat(res());
                    self.outline_box(from - s, from + s, GOLD);
                    if let Some(to) = self.landing() {
                        if let Ok(span) = self.bridge_span(from, to) {
                            let mut prev = span.edges(0);
                            for j in 1..=12 {
                                let ends = span.edges(j * span.length / 12);
                                for i in 0..2 {
                                    self.dotted(prev[i], ends[i], MINT);
                                }
                                if j % 3 == 0 {
                                    self.dotted(ends[0], ends[1], GOLD);
                                }
                                prev = ends;
                            }
                        } else {
                            self.dotted(from.as_vec3(), to.as_vec3(), CORAL);
                        }
                    }
                } else if let Some(to) = self.landing() {
                    self.footprint(to, 2 * res(), GOLD);
                }
            }
            Tool::Hook if self.field.hook.is_none() => {
                // Four ticks close on a ledge that the grapple can reach.
                let Some(h) = self.hook_target() else { return };
                let (_, r, u) = self.camera.basis();
                let at = h.cell.as_vec3() + Vec3::splat(0.5);
                let s = h.t * 0.018;
                for dir in [r + u, r - u, -r + u, -r - u] {
                    self.dotted(at + dir * s, at + dir * s * 0.55, MINT);
                }
            }
            _ => {}
        }
    }

    // A ring follows the actual surface of the hill rather than a flat
    // plane at the centre height. Leave gaps where a tree or water blocks it.
    fn footprint(&mut self, cell: IVec3, r: i32, col: Color) {
        let mut point = None;
        let reach = 10 * res();
        for i in 0..=48 {
            let angle = i as f32 * std::f32::consts::TAU / 48.;
            let (s, c) = angle.sin_cos();
            let offset = Vec3::new(c, 0., s) * r as f32;
            let mut p = cell + offset.round().as_ivec3();
            if self.site_material(p) == AIR {
                while p.y > cell.y - reach && self.site_material(p) == AIR {
                    p.y -= 1;
                }
            } else {
                while p.y < cell.y + reach && field::terrain(self.site_material(p + IVec3::Y)) {
                    p.y += 1;
                }
            }
            if !field::terrain(self.site_material(p)) || self.site_material(p + IVec3::Y) != AIR {
                point = None;
                continue;
            }
            let pos = cell.as_vec3().with_y(p.y as f32) + offset + Vec3::new(0.5, 1.28, 0.5);
            if let Some(from) = point {
                self.dotted(from, pos, col);
            }
            point = Some(pos);
        }
    }
}

impl Menu {
    pub(super) fn quick_drawer(&mut self, ui: &mut Ui, e: &Engine) {
        let (w, h) = (ui.size.0 as f32, ui.size.1 as f32);
        let scale = (h / 320.).min(w / 276.);
        let unit = if scale >= 1. { scale.floor().min(4.) } else { scale.max(0.1) };
        let mut c = Canvas { ui, lang: e.language(), x: w - 264. * unit, y: ((h - 300. * unit) * 0.5).round(), unit };
        c.rect([-3, 5, 3, 294], fade(INK, 0.4));
        c.rect([0, 0, 264, 300], fade(NIGHT, 0.965));
        c.rect([0, 10, 3, 16], GOLD);
        c.bold(12, 10, 2, "Tools", PAPER);
        let close = self.register(&c, [209, 4, 50, 26], Action::Resume);
        c.right(250, 14, "B  /  Esc", if close { LIGHT } else { GOLD });
        c.rect([12, 34, 240, 1], LINE);
        c.rect([131, 43, 1, 224], LINE);
        for (i, t) in FIELD.iter().copied().chain([Tool::Glow, Tool::Lantern, Tool::Modules]).chain(WORKSHOP.iter().copied()).enumerate() {
            let x = 5 + 127 * (i / 10) as i32;
            let y = 40 + 23 * (i % 10) as i32;
            let hot = self.register(&c, [x, y, 124, 23], Action::Equip(t));
            let active = self.tool == t;
            if hot || active {
                c.rect([x, y, 124, 23], if hot { TILE } else { DARK });
                c.rect([x, y + 3, 2, 17], if hot { GOLD } else { MINT });
            }
            c.item(x + 5, y + 3, 1, t);
            c.text(
                x + 25,
                y + 8,
                1,
                &fit(c.lang.text(t.label()), 82, false),
                if hot {
                    GOLD
                } else if active {
                    MINT
                } else {
                    PAPER
                },
            );
            if let Some(slot) = e.field.pins.iter().position(|&pin| pin == Some(t)) {
                c.right(x + 119, y + 8, &fit(&key(e, action::MATERIALS[slot]), 12, false), GOLD);
            }
        }
        c.rect([12, 274, 240, 1], LINE);
        c.text(12, 284, 1, "Click to equip", PAPER);
        c.right(251, 284, "1-9 to pin", GOLD);
    }
}
