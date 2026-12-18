use super::*;

impl Tool {
    /// Description, primary use, secondary use and wheel function.
    pub(in crate::engine) fn guide(self) -> [&'static str; 4] {
        match self {
            Self::Modules => ["Shift+B toggles the construction tool.", "Dig", "Place", "Material"],
            Self::Sculpt => ["Hold to dig or grow. The free end follows your look and joins the ground.", "Dig", "Grow", "Radius"],
            Self::Glow => ["Set a glowing crystal cluster on bare ground.", "Place", "", ""],
            Self::Earth => ["Move the earth between a hollow and its rim.", "Push out", "Pull in", "Radius"],
            Self::Level => ["Spread high spots into low ground without losing soil.", "Level patch", "Fine pass", "Radius"],
            Self::Shovel => ["Dig earth, sand or gravel into your stock, or heap earth back. Rock needs Sculpt.", "Dig", "Heap", "Radius"],
            Self::Trail => ["Lay a trail over the contours of a hillside.", "Lay path", "Grow turf", "Width"],
            Self::Garden => ["Plant wildflowers alone or in little clusters.", "Plant patch", "One bloom", "Species"],
            Self::Axe => ["Chop a tree, a log or a hull until it splinters and breaks.", "Chop", "Heavy blow", ""],
            Self::Grove => ["Plant a small tree. Leave room for its canopy.", "Plant tree", "Plant spruce", "Species"],
            Self::Lantern => ["Mark a trail or light a room after sunset.", "Tall post", "Small lamp", ""],
            Self::Bridge => ["Link two banks up to 18 m apart with a timber span.", "Pick both ends", "Cancel", "Rails"],
            Self::Skiff => ["Launch on open water. Board a boat or a floating build.", "Launch or board", "Board or leave", "Rotate"],
            Self::Rope => ["Pull a log, a loose build or a beached boat.", "Tie line", "Release", "Reel"],
            Self::Hook => ["Climb to a ledge. Release early to jump clear.", "Grapple", "Release", ""],
            Self::Beacon => ["Remember a spot and return to it from anywhere.", "Set point", "Return", ""],
            Self::Build => ["Sculpt with the material and brush in your pack.", "Dig", "Place", "Material"],
            Self::Paint => ["Recolour a surface without changing its shape.", "Paint", "Sample", "Material"],
            Self::Line => ["Join two points with a solid beam.", "Cut line", "Draw line", "Material"],
            Self::Box => ["Mark opposite corners of a solid block.", "Cut box", "Build box", "Material"],
            Self::Room => ["Mark opposite corners of a hollow shell.", "Cut shell", "Build room", "Material"],
            Self::Ball => ["Pick a centre, then a point on its surface.", "Cut sphere", "Build sphere", "Material"],
            Self::Fill => ["Fill an enclosed pit up to the aimed height.", "Dig", "Fill pit", "Material"],
            Self::Ignite => ["Set fire to wood and leaves. Water puts it out.", "Ignite", "Ignite", ""],
            Self::Water => ["Spray a stream or fill a pool. Hold Shift to drain.", "Spray", "Pump", ""],
            Self::Blast => ["Blast terrain or split a loose build in two.", "Blast", "Split", ""],
            Self::Select => ["Mark a region to copy, cut, fill or paint.", "First corner", "Last corner", "Height"],
            Self::Stamp => ["Use a plan or a copy of a marked region.", "Build", "Drop loose", "Rotate"],
        }
    }
}

impl Menu {
    pub(super) fn pack(&mut self, c: &mut Canvas, e: &Engine) {
        for (i, (page, label)) in
            [(Page::Tools, "Field"), (Page::Workshop, "Workshop"), (Page::Inventory, e.inventory_label()), (Page::Box, "Selection")].into_iter().enumerate()
        {
            self.tab(c, 158 + i as i32 * 92, 92, Action::Page(page), label, self.page == page);
        }
        match self.page {
            Page::Inventory if !e.controls.sculpting => self.materials(c, e),
            Page::Box => self.box_page(c, e),
            _ => self.gear(c, e),
        }
    }

    fn gear(&mut self, c: &mut Canvas, e: &Engine) {
        let set = if e.controls.sculpting {
            match self.page {
                Page::Tools => FIELD,
                Page::Inventory => OBJECTS,
                _ => WORKSHOP,
            }
        } else if self.page == Page::Tools {
            &TOOLS[..12]
        } else {
            &TOOLS[12..]
        };
        let set: Vec<Tool> = set.iter().copied().filter(|&t| e.offers(t)).collect();
        let Some(&first) = set.first() else {
            c.text(19, 60, 1, "Nothing here", MUTED);
            return;
        };
        let mut tool = if set.contains(&self.tool) { self.tool } else { first };
        for (i, &t) in set.iter().enumerate() {
            let x = 19 + (i % 4) as i32 * 83;
            let y = 54 + (i / 4) as i32 * 68;
            let hot = self.register(c, [x, y, 80, 64], Action::Equip(t));
            let active = self.tool == t;
            let empty = t == Tool::Stamp && e.clipboard.is_none();
            if hot {
                tool = t;
            }
            if hot || active {
                c.rect([x, y, 80, 64], if hot { TILE } else { DARK });
                c.rect([x + 14, y + 63, 52, 1], if hot { GOLD } else { MINT });
            }
            if active {
                c.glint(x + 8, y + 9, 2, MINT);
            }
            if let Some(slot) = e.field.pins.iter().position(|&pin| pin == Some(t)) {
                let key = fit(&binding_name(e, action::MATERIALS[slot]), 19, false);
                c.right(x + 74, y + 6, &key, GOLD);
            }
            c.item(x + 24, y + 8, 2, t);
            c.centre(
                x + 40,
                y + 47,
                t.label(),
                if hot {
                    GOLD
                } else if empty {
                    MUTED
                } else {
                    PAPER
                },
            );
            if empty {
                c.rect([x, y, 80, 64], fade(NIGHT, 0.46));
            }
        }
        c.rect([355, 56, 1, 192], LINE);
        let cx = 442;
        for i in -44..=44 {
            let h = ((44 * 44 - i * i) as f32).sqrt().round() as i32;
            c.rect([cx + i, 96 - h, 1, h * 2], mix(DARK, TILE, 0.9 - i.abs() as f32 / 49.));
        }
        c.item(cx - 32, 64, 4, tool);
        for (dx, dy) in [(-39, 12), (-23, -32), (34, -22), (26, 32)] {
            c.glint(cx + dx, 96 + dy, 1, MINT);
        }
        c.bold(cx - Ui::label_width(c.lang.text(tool.label()), true), 145, 2, tool.label(), GOLD);
        let [mut description, primary, secondary, wheel] =
            if tool == Tool::Modules { e.builder.as_ref().map_or_else(|| tool.guide(), |b| b.guide(e)) } else { tool.guide() };
        if tool == Tool::Stamp && e.clipboard.is_none() {
            description = "Copy a selection or load a saved plan first.";
        }
        let mut line = String::new();
        let mut y = 168;
        for word in c.lang.text(description).split_whitespace() {
            let next = if line.is_empty() { word.into() } else { format!("{line} {word}") };
            if Ui::label_width(&next, false) > 151 {
                c.centre(cx, y, &line, MUTED);
                line = word.into();
                y += 12;
            } else {
                line = next;
            }
        }
        c.centre(cx, y, &line, MUTED);
        for (i, (key, action)) in
            [(binding_name(e, action::DIG), primary), (binding_name(e, action::BUILD), secondary), ("Wheel".into(), wheel)].into_iter().enumerate()
        {
            if action.is_empty() {
                continue;
            }
            let y = 205 + i as i32 * 17;
            c.bold(372, y, 1, &fit(c.lang.text(&key), 69, true), MINT);
            c.right(514, y, action, PAPER);
        }
    }

    fn materials(&mut self, c: &mut Canvas, e: &Engine) {
        let materials = &e.controls.materials;
        let rest = materials.len().saturating_sub(BAR_SLOTS);
        let pages = rest.div_ceil(3 * BAR_SLOTS).max(1);
        self.spread = self.spread.min(pages - 1);
        let below = BAR_SLOTS + self.spread * 3 * BAR_SLOTS;
        let mut named = e.controls.selected;
        c.bold(22, 55, 1, "Belt", MUTED);
        c.right(354, 55, "Press 1-9 for a slot, then pick a block", MUTED);
        for slot in (0..materials.len().min(BAR_SLOTS)).chain(below..materials.len().min(below + 3 * BAR_SLOTS)) {
            let i = if slot < BAR_SLOTS { slot } else { slot - below + BAR_SLOTS };
            let x = 20 + (i % BAR_SLOTS) as i32 * 38;
            let y = 70 + (i / BAR_SLOTS) as i32 * 36 + if slot < BAR_SLOTS { 0 } else { 12 };
            let b = [x, y, 35, 34];
            let hot = self.register(c, b, Action::Material(slot));
            let picked = e.controls.selected == slot;
            if hot {
                named = slot;
            }
            c.rect(
                b,
                if hot {
                    LINE
                } else if picked {
                    TILE
                } else {
                    DARK
                },
            );
            if picked || hot {
                c.rect([x, y + 32, 35, 2], if hot { MINT } else { GOLD });
            }
            if slot < BAR_SLOTS {
                c.text(x + 3, y + 3, 1, &fit(&binding_name(e, action::MATERIALS[slot]), 18, false), if picked { GOLD } else { MUTED });
                if e.field.pins[slot].is_some() {
                    c.glint(x + 30, y + 5, 2, GOLD);
                }
            }
            c.cube(x + 8, y + 7, 10, materials[slot]);
        }
        self.pager(c, pages, 258, 237);
        self.button(c, [20, 237, 72, 18], Action::Undo, "Undo", false);
        self.button(c, [96, 237, 72, 18], Action::Redo, "Redo", false);
        c.rect([375, 56, 1, 194], LINE);
        if let Some(&id) = materials.get(named) {
            let name = material_name(id);
            c.cube(420, 63, 28, id);
            c.centre(448, 132, &name, PAPER);
        }
        c.bold(391, 162, 1, "Brush", MUTED);
        self.button(c, [391, 178, 122, 21], Action::Shape, if e.controls.cube_brush { "Cube" } else { "Sphere" }, true);
        self.button(c, [391, 208, 25, 20], Action::Smaller, "-", false);
        self.button(c, [488, 208, 25, 20], Action::Larger, "+", false);
        let cm = (2 * e.controls.brush + 1) as f32 * papinvox_core::voxel_size_m() * 100.;
        c.centre(452, 215, &format!("{cm:.1} cm"), PAPER);
        c.centre(452, 241, "Brush diameter", MUTED);
    }
}
