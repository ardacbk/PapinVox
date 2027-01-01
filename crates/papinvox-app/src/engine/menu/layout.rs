use super::*;

impl Menu {
    pub(super) fn button(&mut self, c: &mut Canvas, b: [i32; 4], a: Action, label: &str, selected: bool) {
        let hover = self.register(c, b, a);
        let [x, y, w, h] = b;
        let danger = matches!(a, Action::Quit | Action::DeleteSlot);
        let accent = if danger { CORAL } else { self.accent };
        let face = match (hover, selected) {
            (true, _) => mix(accent, LIGHT, 0.30),
            (_, true) => accent,
            _ => mix(TILE, self.accent, 0.07),
        };
        let ink = match (hover || selected, danger) {
            (true, _) => INK,
            (_, true) => CORAL,
            _ => LIGHT,
        };
        c.raised(b, face);
        let label = fit(c.lang.text(label), w - 6, false);
        c.centre(x + w / 2, y + (h - 8) / 2, &label, ink);
    }

    pub(super) fn draw(&mut self, ui: &mut Ui, e: &Engine, help: &[(String, String)], game: &impl Game) {
        self.hits.clear();
        if self.page == Page::World {
            self.home(ui, e, game);
            return;
        }
        let own = |title, action, icon, dock| MenuInfo { title, action, icon, dock, accent: LEAF, handle: false };
        let system = |title| MenuInfo { title, action: "", icon: Tool::Build, dock: Dock::Centre, accent: GOLD, handle: false };
        let info = match self.page {
            Page::Settings | Page::Controls => system("Settings"),
            Page::Saves => system("Saves"),
            Page::Exit => system("Quit game?"),
            Page::Game(menu) => match game.menus().into_iter().find(|m| m.action == menu) {
                Some(info) => info,
                // (the game has it no more: another world)
                None => return self.home(ui, e, game),
            },
            Page::Build => match e.builder.as_ref().and_then(|b| b.menu()) {
                Some(info) => info,
                None => return self.home(ui, e, game),
            },
            Page::Quick => own("Tools", action::CATALOGUE, Tool::Axe, Dock::Right),
            Page::Inventory => own("Pack", action::INVENTORY, Tool::Skiff, Dock::Centre),
            _ => own("Pack", action::PACK, Tool::Skiff, Dock::Centre),
        };
        Self::veil(ui, info.dock);
        let mut c = Canvas::docked(ui, e.language(), info.dock);
        let c = &mut c;
        if self.page == Page::Exit {
            self.accent = info.accent;
            return self.exit(c, e);
        }
        let of_system = matches!(self.page, Page::Settings | Page::Controls | Page::Saves);
        self.frame(c, &info, of_system.then_some(Page::World));
        let at = info.dock.at();
        match self.page {
            Page::Inventory | Page::Tools | Page::Workshop | Page::Box => self.pack(c, e),
            Page::Settings | Page::Controls => self.options(c, e, help),
            Page::Saves => self.saves_page(c, e),
            Page::Quick => self.quick_drawer(c, e),
            Page::Game(menu) => game.menu_page(menu, e, &mut MenuPanel { canvas: c, menu: self, at, build: false }),
            Page::Build => {
                if let Some(b) = &e.builder {
                    b.menu_page(e, &mut MenuPanel { canvas: c, menu: self, at, build: true });
                }
            }
            _ => {}
        }
        self.usual_keys(c, e, &info);
        self.foot(c, e, &info, of_system);
    }

    /// The world behind a menu, darker where the menu is and in full view
    /// where it is not.
    fn veil(ui: &mut Ui, dock: Dock) {
        let (w, h) = (ui.size.0 as f32, ui.size.1 as f32);
        if dock == Dock::Centre {
            return ui.rect(0., 0., w, h, fade(INK, 0.62));
        }
        for i in 0..24 {
            let (a, b) = (i as f32 / 24., (i + 1) as f32 / 24.);
            let shade = fade(INK, 0.04 + 0.62 * a * a);
            match dock {
                Dock::Right => ui.rect((w * a).round(), 0., (w * b).round() - (w * a).round(), h, shade),
                _ => ui.rect(0., (h * a).round(), w, (h * b).round() - (h * a).round(), shade),
            }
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
        let items = [
            (Action::Resume, entry),
            (Action::Page(Page::Saves), "Save & load"),
            (Action::Page(Page::Settings), "Settings"),
            (Action::Page(Page::Controls), "Controls"),
            (Action::Page(Page::Exit), "Quit game"),
        ];
        let mut y = top + 91;
        for (a, label) in items {
            let play = a == Action::Resume;
            let b = [x - 3, y, 190, if play { 31 } else { 27 }];
            let hover = self.register(&c, b, a);
            if play {
                c.raised(b, if hover { mix(GOLD, LIGHT, 0.3) } else { GOLD });
                for ix in 0..7 {
                    c.rect([x + 12, y + 8 + ix, 2 + ix, 13 - 2 * ix], INK);
                }
                c.bold(x + 33, y + 7, 2, label, INK);
                let key = if started { "Esc" } else { "Enter" };
                c.cap(x + 178 - c.cap_width(key), y + 8, key);
            } else {
                let accent = if a == Action::Page(Page::Exit) { CORAL } else { GOLD };
                c.raised(b, if hover { mix(TILE, accent, 0.22) } else { fade(rgb(0x133840), 0.72) });
                if hover {
                    c.rect([x - 1, y + 3, 3, 20], accent);
                }
                c.symbol(x + 9, y + 6, a, if hover { accent } else { MINT });
                c.text(x + 33, y + 6, 2, label, if hover { accent } else { LIGHT });
            }
            y += if play { 37 } else { 30 };
        }
        // the other menus are not in here: each is on a key of its own
        let mut others: Vec<(String, &str)> = vec![];
        let menus = game.menus();
        let mut menu = |id: &str, label: &'static str| others.push((e.bindings.first(id), label));
        if let Some(m) = e.builder.as_ref().and_then(|b| b.menu()).filter(|_| e.controls.editing) {
            menu(m.action, m.title);
        }
        menus.iter().for_each(|m| menu(m.action, m.title));
        if e.controls.editing && !menus.iter().any(|m| matches!(m.action, action::PACK | action::INVENTORY)) {
            menu(action::PACK, "Tools");
            menu(action::INVENTORY, e.inventory_label());
        }
        if !others.is_empty() && !e.input.pad {
            c.bold(x, y + 7, 1, "While playing", MUTED);
            let (mut lx, mut ly) = (x, y + 20);
            for item in others {
                let item = [item];
                let wide = c.caps_width(&item) + 12;
                if lx > x && lx + wide > x + 196 {
                    (lx, ly) = (x, ly + 16);
                }
                c.caps(lx, ly, &item, PAPER);
                lx += wide;
            }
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
        c.panel([106, 70, 332, 158], CORAL);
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
        let hover = self.register(c, [x, 6, w, 30], a);
        if active {
            c.raised([x + 2, 10, w - 4, 23], self.accent);
        } else if hover {
            c.raised([x + 2, 10, w - 4, 23], mix(TILE, self.accent, 0.16));
        }
        let ink = match (active, hover) {
            (true, _) => INK,
            (_, true) => self.accent,
            _ => PAPER,
        };
        c.bold(x + (w - Ui::label_width(c.lang.text(label), true)) / 2, 17, 1, label, ink);
    }
}

impl Canvas<'_> {
    pub(super) fn symbol(&mut self, x: i32, y: i32, a: Action, color: Color) {
        let rows = match a {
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
