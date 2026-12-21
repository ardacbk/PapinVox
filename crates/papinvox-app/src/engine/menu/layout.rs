use super::*;

impl Menu {
    pub(super) fn button(&mut self, c: &mut Canvas, b: [i32; 4], a: Action, label: &str, selected: bool) {
        let hover = self.register(c, b, a);
        let [x, y, w, h] = b;
        let danger = matches!(a, Action::Quit | Action::DeleteSlot);
        let accent = if danger { CORAL } else { GOLD };
        let face = if hover {
            accent
        } else if selected {
            MINT
        } else {
            TILE
        };
        let ink = if hover || selected {
            INK
        } else if danger {
            CORAL
        } else {
            LIGHT
        };
        c.rect([x, y + 1, w, h - 2], face);
        c.rect([x + 1, y, w - 2, h], face);
        if hover || selected {
            c.rect([x + 2, y + h - 2, w - 4, 2], tint(face, 0.81));
        }
        let label = fit(c.lang.text(label), w - 6, false);
        c.centre(x + w / 2, y + (h - 7) / 2, &label, ink);
    }

    pub(super) fn draw(&mut self, ui: &mut Ui, e: &Engine, help: &[(String, String)], game: &impl Game) {
        self.hits.clear();
        if self.page == Page::Quick {
            self.quick_drawer(ui, e);
            return;
        }
        if self.page == Page::World {
            self.home(ui, e, game);
            return;
        }
        let (w, h) = (ui.size.0 as f32, ui.size.1 as f32);
        ui.rect(0., 0., w, h, fade(INK, 0.7));
        let mut c = Canvas::fit_frame(ui, e.language());
        if self.page == Page::Exit {
            self.exit(&mut c, e);
            return;
        }
        // A single quiet surface. The active page owns the entire interior.
        c.rect([2, 4, 544, 300], fade(rgb(0x031112), 0.62));
        c.rect([0, 2, 544, 296], fade(NIGHT, 0.989));
        c.rect([2, 0, 540, 2], NIGHT);
        c.rect([2, 298, 540, 2], NIGHT);
        c.rect([2, 0, 540, 1], LINE);
        c.rect([18, 42, 508, 1], LINE);
        c.rect([18, 266, 508, 1], LINE);
        let section = match self.page {
            Page::Inventory | Page::Tools | Page::Workshop | Page::Box => "Pack",
            Page::Settings | Page::Controls => "Options",
            Page::Saves => "Saves",
            Page::Game => game.menu_title().unwrap_or("Game"),
            Page::Build => e.builder.as_ref().and_then(|b| b.menu_title()).unwrap_or("Build"),
            _ => "",
        };
        let back = self.register(&c, [8, 8, 30, 28], Action::Page(Page::World));
        c.chevron(20, 18, true, if back { LIGHT } else { GOLD });
        c.bold(36, 14, 2, section, PAPER);
        match self.page {
            Page::Inventory | Page::Tools | Page::Workshop | Page::Box => self.pack(&mut c, e),
            Page::Settings | Page::Controls => self.options(&mut c, e, help),
            Page::Saves => self.saves_page(&mut c, e),
            Page::Game => game.menu_page(e, &mut MenuPanel { canvas: &mut c, menu: self, build: false }),
            Page::Build => {
                if let Some(b) = &e.builder {
                    b.menu_page(e, &mut MenuPanel { canvas: &mut c, menu: self, build: true });
                }
            }
            _ => {}
        }
        let enter = if self.entered || e.sim.tick > 0 { "Resume" } else { "Play" };
        let hot = self.register(&c, [436, 270, 94, 25], Action::Resume);
        c.right(515, 279, enter, if hot { LIGHT } else { GOLD });
        c.chevron(521, 279, false, if hot { LIGHT } else { GOLD });
        if self.naming.is_none() && self.rebind.is_none() {
            let hint = if self.page == Page::Saves && !e.status.is_empty() {
                fit(&e.status, 405, false)
            } else if !e.input.pad && matches!(self.page, Page::Tools | Page::Workshop) {
                "Point at a tool and press 1-9 to pin or unpin it".into()
            } else if e.input.pad {
                "D-pad   Move       A   Select       Start   Play".into()
            } else {
                "Arrows   Move       Enter   Select       Esc   Play".into()
            };
            c.text(19, 279, 1, &hint, MUTED);
        }
    }

    fn home(&mut self, ui: &mut Ui, e: &Engine, game: &impl Game) {
        let (w, h) = (ui.size.0 as f32, ui.size.1 as f32);
        let fit = (h / 344.).min(w / 464.);
        let u = if fit >= 1. && fit.fract() < 0.52 { fit.floor() } else { fit.max(0.1) };
        let height = (h / u).round() as i32;
        let width = (w / u).round() as i32;
        let mut c = Canvas { ui, lang: e.language(), unit: u, x: 0., y: 0. };
        let x = (width / 14).clamp(26, 80);
        let top = (height - 328) / 2;
        let edge = x + 215;
        for i in 0..=edge + 122 {
            let k = ((i as f32 - (edge - 106) as f32) / 214.).clamp(0., 1.);
            let alpha = (1. - k.powi(3) * (4. - 3. * k)) * (1. - 0.055 * i as f32 / edge as f32);
            c.rect([i, 0, 1, height + 1], fade(rgb(0x051a20), alpha * 0.992));
        }
        for i in 0..58 {
            c.rect([0, height - 58 + i, width + 1, 1], fade(INK, 0.984 * (i as f32 / 58.).powf(0.75)));
        }
        // Pine silhouettes overlap the edge of the living landscape.
        for layer in 0..2 {
            let col = [rgb(0x0e2d32), rgb(0x081e25)][layer];
            for i in 0..28 {
                let tx = (i * 31 + layer as i32 * 7) % 262 - 7;
                let height_px = ((i * 29 + layer as i32 * 19) % 59 + 23) * (269 - tx) / 240;
                let y = height + 15 - layer as i32 * 6;
                c.tree(tx, y, height_px, col);
            }
        }
        for i in 0..28 {
            let dx = (37 * i + 19) % 286;
            let x = dx + (4. * (self.seconds * 0.6 + i as f32).sin()) as i32;
            let y = height - ((i * 53 + 17) as f32 + self.seconds * (1.9 + (i % 3) as f32)).rem_euclid(height as f32) as i32;
            if !(20..=182).contains(&x) || !(top + 60..=top + 275).contains(&y) {
                c.rect([x, y, 1 + i % 2, 1], fade(GOLD, 0.45 + 0.4 * (self.seconds * 1.6 + i as f32).sin()));
            }
        }
        c.brand(x, top + 39, self.seconds, e.brand);
        let started = self.entered || e.sim.tick > 0;
        let entry = if started { "Resume" } else { "Play" };
        let game_page = game.menu_title();
        let keys = |id| e.bindings.describe(id);
        let items = [
            (Action::Resume, entry, "".into(), true),
            (Action::Page(Page::Tools), "Tools", keys(action::PACK), e.controls.editing),
            (Action::Page(Page::Inventory), e.inventory_label(), keys(action::INVENTORY), e.controls.editing),
            (Action::Page(Page::Game), game_page.unwrap_or("Game"), "F7".into(), game_page.is_some()),
            (Action::Page(Page::Saves), "Save & load", "".into(), true),
            (Action::Page(Page::Settings), "Settings", "".into(), true),
        ];
        let mut y = top + 91;
        for (a, label, key, visible) in items {
            if !visible {
                continue;
            }
            let play = a == Action::Resume;
            let b = [x - 3, y, 190, if play { 30 } else { 27 }];
            let hover = self.register(&c, b, a);
            let accent = if hover { GOLD } else { LIGHT };
            if play {
                let col = if hover { rgb(0xffdd79) } else { GOLD };
                c.rect([x - 3, y + 4, 190, 27], rgb(0x914831));
                c.rect([x - 3, y + 2, 190, 25], col);
                c.rect([x - 1, y, 186, 29], col);
                c.rect([x + 1, y, 182, 2], rgb(0xffdf8a));
                c.rect([x + 1, y + 27, 182, 2], rgb(0xe78a36));
                for ix in 0..7 {
                    c.rect([x + 12, y + 8 + ix, 2 + ix, 13 - 2 * ix], INK);
                }
                c.bold(x + 33, y + 7, 2, label, INK);
                c.right(x + 174, y + 11, if started { "Esc" } else { "Enter" }, rgb(0x69412a));
            } else {
                if hover {
                    for i in 0..48 {
                        c.rect([x - 3 + i * 4, y, 4, 27], fade(INK, 0.82 * (1. - i as f32 / 48.)));
                    }
                    c.chevron(x - 13, y + 10, false, GOLD);
                }
                c.symbol(x + 5, y + 6, a, if hover { GOLD } else { MINT });
                c.text(x + 33, y + 6, 2, label, accent);
                if !key.is_empty() {
                    c.right(x + 174, y + 10, &art::fit(&key, 38, false), if hover { GOLD } else { MINT });
                }
            }
            y += if play { 40 } else { 28 };
        }
        c.rect([x, y + 3, 174, 1], fade(MUTED, 0.25));
        let small = [(Page::Controls, "Controls", x, 82), (Page::Exit, "Quit game", x + 94, 84)];
        for (page, label, tx, bw) in small {
            let hot = self.register(&c, [tx - 3, y + 9, bw, 24], Action::Page(page));
            let color = if hot {
                if page == Page::Exit {
                    CORAL
                } else {
                    GOLD
                }
            } else {
                PAPER
            };
            c.symbol(tx, y + 13, Action::Page(page), color);
            c.bold(tx + 20, y + 17, 1, label, color);
        }
        let bx = width - 89;
        let by = 16;
        c.rect([bx, by, 72, 20], fade(INK, 0.84));
        for (i, (lang, label)) in [(Language::Turkish, "TR"), (Language::English, "EN")].into_iter().enumerate() {
            let sx = bx + 36 * i as i32;
            let hovered = self.register(&c, [sx, by, 36, 20], Action::Language(lang));
            let active = c.lang.is_turkish() == lang.is_turkish();
            if active {
                c.rect([sx + 1, by + 1, 34, 18], if hovered { GOLD } else { MINT });
            }
            c.bold(
                sx + 11,
                by + 6,
                1,
                label,
                if active {
                    INK
                } else if hovered {
                    GOLD
                } else {
                    PAPER
                },
            );
        }
        let region = match e.origin.scene {
            Scene::Landscape => "River valley",
            Scene::Wildwood => "Wildwood",
            Scene::Vale => "Silver Vale",
            Scene::Alpine => "High Alps",
            Scene::Gorge => "Ember gorge",
            Scene::Highlands => "Highlands",
            _ => "",
        };
        if !region.is_empty() && width > 486 {
            let y = height - 24;
            let line = format!("{}    /    {}", c.lang.text(region), e.origin.seed);
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                c.right(width - 25 + dx, y + dy, &line, INK);
            }
            c.right(width - 25, y, &line, PAPER);
            c.sprite(
                width - 41 - Ui::label_width(&line, false),
                y - 2,
                1,
                &["....WW....", "...WLLW...", "..WlGGlW..", "...lGGl...", "..lLGGgg..", ".lGlGGGgg.", "lGlGGGgggg", "....CC....", "....CC...."],
            );
        }
    }

    fn exit(&mut self, c: &mut Canvas, e: &Engine) {
        c.rect([106, 74, 332, 152], NIGHT);
        c.fox(366, 83, 2, self.seconds);
        c.bold(126, 99, 2, "Quit game?", PAPER);
        c.text(126, 131, 1, "Changes since your last save will be lost.", MUTED);
        self.button(c, [126, 163, 91, 28], Action::Page(Page::World), "Stay", true);
        self.button(c, [224, 163, 91, 28], Action::Page(Page::Saves), "Save first", false);
        self.button(c, [322, 163, 96, 28], Action::Quit, "Quit", false);
        if e.controls.quick_save.is_some() {
            self.button(c, [126, 198, 292, 17], Action::QuickSave, "Quick save", false);
        }
    }

    pub(super) fn pager(&mut self, c: &mut Canvas, pages: usize, x: i32, y: i32) {
        if pages <= 1 {
            return;
        }
        self.spread = self.spread.min(pages - 1);
        if self.spread > 0 {
            self.button(c, [x, y, 24, 18], Action::Prev, "<", false);
        }
        c.centre(x + 50, y + 5, &format!("{} / {pages}", self.spread + 1), PAPER);
        if self.spread + 1 < pages {
            self.button(c, [x + 76, y, 24, 18], Action::Next, ">", false);
        }
    }

    pub(super) fn tab(&mut self, c: &mut Canvas, x: i32, w: i32, a: Action, label: &str, active: bool) {
        let hover = self.register(c, [x, 6, w, 36], a);
        let col = if active {
            GOLD
        } else if hover {
            LIGHT
        } else {
            MUTED
        };
        c.bold(x + (w - Ui::label_width(c.lang.text(label), true)) / 2, 19, 1, label, col);
        if active || hover {
            c.rect([x + 8, 41, w - 16, 2], col);
        }
    }
}

impl Canvas<'_> {
    fn symbol(&mut self, x: i32, y: i32, a: Action, color: Color) {
        let rows = match a {
            Action::Page(Page::Tools) => [0x03c0, 0x0420, 0x1ff8, 0x2004, 0x2ff4, 0x2004, 0x2004, 0x6ff6, 0x6816, 0x6bd6, 0x6816, 0x6816, 0x3ffc, 0x0000],
            Action::Page(Page::Inventory) => [0x0180, 0x07e0, 0x1818, 0x6006, 0x781e, 0x67e6, 0x6186, 0x6186, 0x6186, 0x6186, 0x1988, 0x07e0, 0x0180, 0x0000],
            Action::Page(Page::Game) => [0x0c06, 0x330e, 0x631a, 0x639a, 0x62da, 0x627a, 0x621a, 0x621a, 0x621a, 0x621a, 0x627a, 0x3d8c, 0x0c00, 0x0000],
            Action::Page(Page::Settings) => [0x0000, 0x0300, 0x7ffe, 0x0300, 0x0000, 0x0018, 0x7ffe, 0x0018, 0x0000, 0x0c00, 0x7ffe, 0x0c00, 0x0000, 0x0000],
            Action::Page(Page::Saves) => [0x1ff8, 0x2004, 0x7ffe, 0x4002, 0x4002, 0x7ffe, 0x2184, 0x2184, 0x2004, 0x2004, 0x2004, 0x3ffc, 0x0000, 0x0000],
            Action::Page(Page::Controls) => [0, 0, 0x7ffe, 0x4002, 0x5556, 0x4002, 0x5556, 0x4002, 0x4ff2, 0x4002, 0x7ffe, 0, 0, 0],
            _ => [0, 0x1f80, 0x1080, 0x1008, 0x1004, 0x10fe, 0x1004, 0x1008, 0x1080, 0x1080, 0x1f80, 0, 0, 0],
        };
        for (j, bits) in rows.iter().enumerate() {
            for i in 0..16 {
                if bits & (1 << (15 - i)) != 0 {
                    self.rect([x + i, y + j as i32, 1, 1], color);
                }
            }
        }
    }
}

impl Menu {
    pub(super) fn default_focus(&self) -> Option<usize> {
        let first = |f: fn(Action) -> bool| self.hits.iter().position(|h| f(h.0));
        match self.page {
            Page::World => first(|a| a == Action::Resume),
            Page::Quick | Page::Tools | Page::Workshop => {
                self.hits.iter().position(|h| h.0 == Action::Equip(self.tool)).or_else(|| first(|a| matches!(a, Action::Equip(_))))
            }
            Page::Inventory => first(|a| matches!(a, Action::Material(_))),
            Page::Exit => first(|a| a == Action::Page(Page::World)),
            _ => None,
        }
    }

    /// Pick a neighbour by its displayed position, so a four-column grid,
    /// sliders and the two-column keyboard table work the same on a pad.
    pub(super) fn navigate(&mut self, key: KeyCode) {
        let Some(i) = self
            .focus
            .filter(|&i| i < self.hits.len())
            .or_else(|| self.pointer.and_then(|p| self.hits.iter().position(|h| contains(h.1, p))))
            .or_else(|| self.default_focus())
        else {
            self.focus = (!self.hits.is_empty()).then_some(0);
            self.pointer = None;
            return;
        };
        let axis = match key {
            KeyCode::ArrowUp => Vec2::NEG_Y,
            KeyCode::ArrowDown => Vec2::Y,
            KeyCode::ArrowLeft => Vec2::NEG_X,
            _ => Vec2::X,
        };
        let centre = |[x, y, w, h]: [f32; 4]| Vec2::new(x + w * 0.5, y + h * 0.5);
        let from = centre(self.hits[i].1);
        let choices = self.hits.iter().enumerate().filter(|(j, _)| *j != i).map(|(j, h)| {
            let delta = centre(h.1) - from;
            (j, delta.dot(axis), delta.perp_dot(axis).abs())
        });
        let best = choices.clone().filter(|&(_, f, _)| f > 1.).min_by(|a, b| (a.1 + 2.5 * a.2).total_cmp(&(b.1 + 2.5 * b.2)));
        let wrap = || choices.filter(|&(_, f, _)| f < -1.).min_by(|a, b| (a.1 + 5. * a.2).total_cmp(&(b.1 + 5. * b.2)));
        self.focus = Some(best.or_else(wrap).map_or(i, |c| c.0));
        self.pointer = None;
    }
}
