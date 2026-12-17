//! The field belt and the current tool share the same bindings. All world
//! markers use the same voxel coordinates as the commands behind them.
use super::*;
use crate::engine::fieldwork::TALLY_TICKS;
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
    pub fn key_label(&self, id: &str) -> String {
        key(self, id)
    }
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
                // the hand tools along the bottom; what is over them is the
                // tool's own
                let mut floor = sh;
                if self.controls.sculpting {
                    floor = self.hotbar(&mut c, sw, sh);
                } else if tool.uses_material() {
                    self.belt(&mut c, sw, sh);
                }
                if tool == Tool::Modules {
                    if let Some(b) = &self.builder {
                        b.hud(self, &mut c, sw, floor, self.sim.tick < self.menu.hint_until);
                    }
                } else {
                    self.implement(&mut c, sw, floor);
                }
            }
        }
        self.draw_tally(&mut c, sw, sh);
        let veil = self.field.veil;
        if veil[3] > 0.0 {
            ui.rect(0.0, 0.0, w, h, veil);
        }
        self.ui = ui;
    }

    /// The tools at hand in a row at the bottom middle, their keys in the
    /// corner; returns the top of the row. The build key opens the pack
    /// (or the build catalogue) at the end of the row.
    fn hotbar(&self, c: &mut Canvas, sw: i32, sh: i32) -> i32 {
        let count = self.field.pins.iter().rposition(Option::is_some).map_or(0, |i| i + 1) as i32;
        if count == 0 {
            return sh;
        }
        let (size, gap) = (24, 2);
        let menu = self.controls.pause_menu && self.bindings.action_for(Binding::Key(KeyCode::KeyB)).is_none();
        let extra = if menu { size / 2 + gap * 2 } else { 0 };
        let width = count * (size + gap) - gap + extra;
        let x = sw / 2 - width / 2;
        let y = sh - size - 7;
        c.rect([x - 3, y - 3, width + 6, size + 6], fade(INK, 0.55));
        // a tool the build catalogue handed out is held in the Build slot
        let held = if self.under_build(self.menu.tool) { Tool::Modules } else { self.menu.tool };
        for (i, slot) in self.field.pins.iter().take(count as usize).enumerate() {
            let px = x + i as i32 * (size + gap);
            let active = *slot == Some(held);
            c.rect([px, y, size, size], fade(INK, if active { 0.95 } else { 0.78 }));
            if active {
                c.rect([px, y - 1, size, 1], GOLD);
                c.rect([px, y + size, size, 2], GOLD);
                c.rect([px - 1, y, 1, size], GOLD);
                c.rect([px + size, y, 1, size], GOLD);
            }
            if let Some(t) = slot {
                // the slot shows what is in hand of its family
                let shown = if active { self.menu.tool } else { *t };
                c.item(px + (size - 16) / 2, y + (size - 16) / 2 + 1, 1, shown);
            }
            let [kx, ky, _, _] = c.bounds([px + 2, y + 2, 0, 0]);
            c.ui.label(kx, ky, (c.unit * 0.65).round().max(1.), if active { GOLD } else { LIGHT }, &fit(&key(self, action::MATERIALS[i]), 12, false), false);
        }
        if menu {
            let px = x + width - size / 2;
            c.rect([px, y + 4, size / 2, size - 8], fade(GOLD, 0.92));
            c.bold(px + 3, y + 9, 1, "B", INK);
        }
        y - 6
    }

    /// The game's counters in a column at the bottom right, clear of the
    /// tool row and what is over it; a change slides out to their left.
    fn draw_tally(&self, c: &mut Canvas, sw: i32, sh: i32) {
        let tally = &self.field.tally;
        let gauge = self.field.gauge;
        if tally.is_empty() && gauge.is_none() {
            return;
        }
        let (size, gap) = (20, 2);
        let texts: Vec<String> = tally.iter().map(|t| t.value.to_string()).collect();
        let width = 22 + texts.iter().map(|s| Ui::label_width(s, true)).max().unwrap_or(0).max(26);
        let x = sw - width - 8;
        let rows = tally.len() as i32 + i32::from(gauge.is_some());
        let top = sh - 7 - rows * (size + gap) + gap;
        c.rect([x - 3, top - 3, width + 6, rows * (size + gap) - gap + 6], fade(INK, 0.55));
        let top = if let Some(g) = gauge {
            c.rect([x, top, width, size], fade(INK, 0.78));
            if g.short {
                c.rect([x - 1, top, 1, size], CORAL);
            }
            c.cube(x + 4, top + 4, 6, g.icon);
            // the bar, and room at its end for the chevron of the trend
            let (bx, bw) = (x + 19, width - 32);
            c.rect([bx, top + 8, bw, 4], fade(INK, 0.9));
            let fill = (bw as f32 * g.fill.clamp(0.0, 1.0)).round() as i32;
            if fill > 0 {
                c.rect([bx, top + 8, fill, 4], g.color);
            }
            if g.trend != 0 {
                let (cx, up) = (bx + bw + 3, g.trend > 0);
                for row in 0..3 {
                    // a 5 x 3 chevron: its point up when filling
                    let (dx, y) = (2 - row, if up { top + 7 + row } else { top + 11 - row });
                    c.rect([cx + dx, y, 1 + 2 * row, 1], if up { MINT } else { CORAL });
                }
            }
            top + size + gap
        } else {
            top
        };
        for (i, (t, text)) in tally.iter().zip(&texts).enumerate() {
            let y = top + i as i32 * (size + gap);
            c.rect([x, y, width, size], fade(INK, 0.78));
            if t.short {
                c.rect([x - 1, y, 1, size], CORAL);
            }
            c.cube(x + 4, y + 4, 6, t.icon);
            c.bold(x + width - 5 - Ui::label_width(text, true), y + 7, 1, text, if t.short { CORAL } else { LIGHT });
            let Some(&(change, at)) = self.field.moved.get(i) else { continue };
            let age = self.sim.tick.saturating_sub(at) as f32 / TALLY_TICKS as f32;
            if change == 0 || at == 0 || age >= 1. {
                continue;
            }
            let label = format!("{change:+}");
            let alpha = ((1. - age) * 2.5).min(1.);
            let lw = Ui::label_width(&label, true);
            let lx = x - 10 - lw - (age * 8.) as i32;
            c.rect([lx - 3, y + 4, lw + 6, size - 8], fade(INK, 0.75 * alpha));
            c.bold(lx, y + 7, 1, &label, fade(if change > 0 { MINT } else { CORAL }, alpha));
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
        let curated = self.field.offered.is_some();
        if !active && (more || !curated) {
            let w = Ui::label_width(&title, true) + 35;
            let x = sw / 2 - w / 2;
            let y = sh - 26;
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
            if !active && (more || !curated) {
                c.ribbon(sw / 2, sh - 48, &inputs);
            } else if tool.is_shape() || tool == Tool::Fill {
                let text = self.shape_hint();
                c.note(sw / 2, sh - 65, &fit(&text, sw - 24, false), PAPER);
            } else if more {
                c.ribbon(sw / 2, sh - 65, &inputs);
            }
        }
        if self.controls.pause_menu && !self.hud_keys && !curated && sw >= 450 {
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
                (
                    format!("{} {}", key(self, action::BRUSH_SMALLER), key(self, action::BRUSH_LARGER)),
                    if self.tool() == Tool::Axe { "Axe angle" } else { "Brush size" },
                ),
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
    pub fn ribbon(&mut self, cx: i32, y: i32, items: &[(String, &str)]) {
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

    pub fn note(&mut self, cx: i32, y: i32, s: &str, color: Color) {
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
                // The line the cut will follow, through the spot the blade
                // meets, with a gap where it bites.
                if let Some(at) = self.timber_ahead().map(|t| t.at) {
                    let (f, ..) = self.camera.basis();
                    let r = self.blade_edge();
                    let at = at - f * (0.06 * res() as f32);
                    for side in [-1., 1.] {
                        let q = at + r * (side * 0.7 * res() as f32);
                        self.dotted(q, q + r * (side * 2.6 * res() as f32), GOLD);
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
            Tool::Modules => self.build_event(BuildEvent::Preview),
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
        let tools = FIELD.iter().copied().chain([Tool::Glow, Tool::Lantern, Tool::Modules]).chain(WORKSHOP.iter().copied());
        for (i, t) in tools.filter(|&t| e.offers(t)).enumerate() {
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
