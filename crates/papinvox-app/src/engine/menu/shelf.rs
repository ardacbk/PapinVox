//! Reusable models for the Selection page. A preview is an orthographic
//! view of the actual material cells, including holes and overhangs. Only
//! compressed rows of pixels stay resident while the shelf is open.
use super::*;
use papinvox_core::save::write_atomic;
use std::path::{Path, PathBuf};
use std::sync::Weak;

const SLOTS: usize = 8;
const WIDTH: usize = 96;
const HEIGHT: usize = 40;

#[derive(Default)]
pub(super) struct Preview {
    source: Weak<Prefab>,
    pixels: Vec<([i32; 3], Color)>,
}

impl Preview {
    fn new(p: &Arc<Prefab>) -> Self {
        let mut preview = Self { source: Arc::downgrade(p), pixels: vec![] };
        if p.size.min_element() <= 0 || p.cells.is_empty() {
            return preview;
        }
        let size = p.size.as_vec3();
        let view = Vec3::new(1., 0.83, 1.21).normalize();
        let right = Vec3::Y.cross(view).normalize();
        let up = view.cross(right);
        let pitch = (size.dot(right.abs()) / (WIDTH - 2) as f32).max(size.dot(up.abs()) / (HEIGHT - 2) as f32);
        let inv = view.recip();
        // Enter the local box from the top right. All three coordinates
        // decrease, so a ray can never visit a cell twice.
        let least = |v: Vec3| {
            if v.x <= v.y.min(v.z) {
                0
            } else if v.y <= v.z {
                1
            } else {
                2
            }
        };
        let cast = |x: usize, y: usize| -> Option<(MaterialId, usize)> {
            let point = size * 0.5 + (right * (x as f32 - 47.5) + up * (19.5 - y as f32)) * pitch;
            let t = (size - point) * inv;
            let enter = t.min_element();
            if enter <= (-point * inv).max_element() {
                return None;
            }
            let origin = (point + enter * view).clamp(Vec3::ZERO, size);
            let mut cell = origin.floor().as_ivec3().min(p.size - IVec3::ONE);
            let mut face = least(t);
            let mut next = (origin - cell.as_vec3()) * inv;
            loop {
                let m = p.get(cell);
                if m != AIR {
                    return Some((m, face));
                }
                face = least(next);
                cell[face] -= 1;
                if cell[face] < 0 {
                    return None;
                }
                next[face] += inv[face];
            }
        };
        for y in 0..HEIGHT {
            let mut run = None;
            let mut left = 0;
            for x in 0..=WIDTH {
                let hit = (x < WIDTH).then(|| cast(x, y)).flatten();
                if hit != run {
                    if let Some((m, face)) = run {
                        let mut color = blocks::pigment(m);
                        if m == ids::GRASS && face != 1 {
                            color = blocks::pigment(ids::DIRT);
                        }
                        preview.pixels.push(([left as i32, y as i32, (x - left) as i32], tint(color, [0.66, 1.12, 0.89][face])));
                    }
                    left = x;
                    run = hit;
                }
            }
        }
        preview
    }

    fn draw(&self, c: &mut Canvas, x: i32, y: i32, scale: i32) {
        for &([u, v, w], color) in &self.pixels {
            c.rect([x + u * scale, y + v * scale, w * scale, scale], color);
        }
    }
}

pub(super) struct Shelf {
    selected: usize,
    replacing: bool,
    cards: [Card; SLOTS],
}

enum Card {
    Empty,
    Unreadable,
    Stored(Preview, IVec3),
}

fn path(e: &Engine, index: usize) -> PathBuf {
    e.saves.plans_dir.clone().unwrap_or_else(|| e.saves.folder().join("plans")).join(format!("res{}-{}.vxp", papinvox_core::res(), index + 1))
}

fn read(path: &Path) -> Result<Arc<Prefab>, String> {
    let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if len > (papinvox_core::prefab::MAX_CELLS * 8 + (1 << 20)) as u64 {
        return Err("Plan exceeds the model size limit".into());
    }
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let model = Prefab::from_bytes(&data)?;
    if model.size.min_element() <= 0 || model.solid() == 0 {
        return Err("Empty model".into());
    }
    Ok(Arc::new(model))
}

fn metres(size: IVec3) -> String {
    let d = size.as_vec3() * papinvox_core::voxel_size_m();
    format!("{:.1} x {:.1} x {:.1} m", d.x, d.y, d.z)
}

impl Shelf {
    fn open(e: &Engine) -> Self {
        let cards = std::array::from_fn(|i| {
            let file = path(e, i);
            if !file.exists() {
                return Card::Empty;
            }
            match read(&file) {
                Ok(p) => Card::Stored(Preview::new(&p), p.size),
                Err(_) => Card::Unreadable,
            }
        });
        let selected =
            cards.iter().position(|card| if e.clipboard.is_some() { matches!(card, Card::Empty) } else { matches!(card, Card::Stored(..)) }).unwrap_or(0);
        Self { selected, replacing: false, cards }
    }

    fn store(e: &Engine, index: usize) -> std::io::Result<()> {
        let file = path(e, index);
        std::fs::create_dir_all(file.parent().unwrap())?;
        let p = e.clipboard.as_ref().unwrap();
        if file.exists() && read(&file).is_ok() {
            write_atomic(&crate::saves::backup_path(&file), &std::fs::read(&file)?)?;
        }
        write_atomic(&file, &p.to_bytes())
    }
}

impl Engine {
    pub(super) fn plans_action(&mut self, a: Action) {
        if a == Action::Shelf {
            self.menu.shelf = Some(Shelf::open(self));
            self.menu.focus = None;
            self.menu.hits.clear();
            self.status.clear();
            return;
        }
        let Some(shelf) = self.menu.shelf.as_mut() else { return };
        let selected = shelf.selected;
        match a {
            Action::Plan(i) => {
                shelf.selected = i;
                shelf.replacing = false;
                self.status.clear();
            }
            Action::UsePlan => match read(&path(self, selected)) {
                Ok(p) => {
                    self.clipboard = Some(p);
                    self.menu.page(Page::Box);
                    self.status.clear();
                }
                Err(reason) => self.status = format!("{}  {reason}", self.ui_text("Could not load the plan")),
            },
            Action::KeepPlan if self.clipboard.is_some() => {
                if !shelf.replacing && !matches!(shelf.cards[selected], Card::Empty) {
                    shelf.replacing = true;
                    return;
                }
                match Shelf::store(self, selected) {
                    Ok(()) => {
                        self.menu.page(Page::Box);
                        self.status = "Plan saved on the shelf".into();
                    }
                    Err(err) => self.status = format!("{}  {err}", self.ui_text("Could not save the plan")),
                }
            }
            _ => {}
        }
        self.menu.hits.clear();
        self.menu.focus = None;
    }
}

impl Menu {
    fn plans(&mut self, c: &mut Canvas, e: &Engine) {
        let shelf = self.shelf.take().unwrap();
        c.bold(22, 54, 1, "My plans", GOLD);
        let message = if e.clipboard.is_some() { "Pick a slot to keep the copy in your clipboard." } else { "Choose a plan to put it on the clipboard." };
        c.right(520, 54, message, MUTED);
        for (i, card) in shelf.cards.iter().enumerate() {
            let x = 21 + (i % 4) as i32 * 126;
            let y = 71 + (i / 4) as i32 * 69;
            let b = [x, y, 120, 64];
            let hot = self.register(c, b, Action::Plan(i));
            let selected = i == shelf.selected;
            c.rect(b, if hot { TILE } else { DARK });
            if hot || selected {
                c.rect([x, y + 62, 120, 2], if selected { GOLD } else { MINT });
            }
            c.text(x + 4, y + 4, 1, &(i + 1).to_string(), if selected { GOLD } else { MUTED });
            match card {
                Card::Empty => c.centre(x + 60, y + 27, if e.clipboard.is_some() { "+" } else { "Free" }, MUTED),
                Card::Unreadable => c.centre(x + 60, y + 27, "Damaged", CORAL),
                Card::Stored(art, size) => {
                    art.draw(c, x + 12, y + 6, 1);
                    c.centre(x + 60, y + 50, &metres(*size), PAPER);
                }
            }
        }
        self.button(c, [21, 215, 109, 24], Action::Page(Page::Box), "Back", false);
        if matches!(shelf.cards[shelf.selected], Card::Stored(..)) {
            self.button(c, [249, 215, 119, 24], Action::UsePlan, "Take plan", true);
        }
        if e.clipboard.is_some() {
            let label = if shelf.replacing {
                "Confirm replacement"
            } else if matches!(shelf.cards[shelf.selected], Card::Empty) {
                "Keep copy"
            } else {
                "Replace plan"
            };
            self.button(c, [374, 215, 144, 24], Action::KeepPlan, label, matches!(shelf.cards[shelf.selected], Card::Empty));
        }
        self.shelf = Some(shelf);
    }

    pub(super) fn box_page(&mut self, c: &mut Canvas, e: &Engine) {
        if self.shelf.is_some() {
            self.plans(c, e);
        } else {
            c.rect([271, 59, 1, 178], LINE);
            c.bold(23, 61, 1, "Marked region", GOLD);
            c.bold(291, 61, 1, "Clipboard", MINT);
            if let Some((lo, hi)) = e.selected_box() {
                c.text(23, 80, 1, &metres(hi - lo), PAPER);
                let m = e.material_in_hand();
                let name = material_name(m);
                let rows = [
                    (Action::BoxOp(BoxOp::Copy), "Copy".to_string()),
                    (Action::BoxOp(BoxOp::Cut), "Cut".into()),
                    (Action::BoxOp(BoxOp::Fill(m)), format!("{} {}", c.lang.text("Fill with"), c.lang.text(&name))),
                    (Action::BoxOp(BoxOp::Repaint(m)), format!("{} {}", c.lang.text("Paint"), c.lang.text(&name))),
                    (Action::BoxOp(BoxOp::Delete), "Delete".into()),
                    (Action::Undo, "Undo".into()),
                    (Action::Equip(Tool::Select), "Mark a box".into()),
                    (Action::ClearBox, "Unmark".into()),
                ];
                for (i, (a, label)) in
                    rows.into_iter().filter(|(a, _)| !e.controls.sculpting || !matches!(a, Action::BoxOp(BoxOp::Fill(_) | BoxOp::Repaint(_)))).enumerate()
                {
                    self.button(c, [22 + (i % 2) as i32 * 118, 104 + (i / 2) as i32 * 34, 114, 27], a, &label, i == 0);
                }
            } else {
                c.item(106, 83, 4, Tool::Select);
                c.centre(139, 162, "Mark two opposite corners.", PAPER);
                c.centre(139, 178, "The wheel changes the height.", MUTED);
                self.button(c, [48, 205, 180, 27], Action::Equip(Tool::Select), "Mark a box", true);
            }
            if let Some(p) = e.clipboard.as_ref() {
                c.right(520, 61, &metres(p.size), PAPER);
                if !self.preview.source.ptr_eq(&Arc::downgrade(p)) {
                    self.preview = Preview::new(p);
                }
                self.preview.draw(c, 309, 77, 2);
                self.button(c, [292, 163, 110, 23], Action::Rotate, "Rotate", false);
                self.button(c, [408, 163, 110, 23], Action::Mirror, "Mirror", false);
                self.button(c, [292, 205, 110, 27], Action::Shelf, "My plans", false);
                self.button(c, [408, 205, 110, 27], Action::Equip(Tool::Stamp), "Place copy", true);
            } else {
                c.item(373, 83, 4, Tool::Stamp);
                c.centre(405, 162, "No plan copied", PAPER);
                c.centre(405, 178, "Keep a copy here to build it again.", MUTED);
                self.button(c, [315, 205, 180, 27], Action::Shelf, "My plans", false);
            }
        }
        c.text(23, 246, 1, &fit(c.lang.text(&e.status), 494, false), MUTED);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_thumbnail_reads_visible_materials_and_changes_with_the_orientation() {
        let mut p = Prefab::new(IVec3::new(15, 9, 8));
        p.fill_box(IVec3::ZERO, IVec3::new(15, 2, 8), ids::STONE);
        p.fill_box(IVec3::new(0, 2, 0), IVec3::new(4, 9, 8), ids::PLANKS);
        let turned = Preview::new(&Arc::new(p.rotated_y(1)));
        let p = Arc::new(p);
        let first = Preview::new(&p);
        assert!(first.source.ptr_eq(&Arc::downgrade(&p)));
        assert_ne!(first.pixels, turned.pixels);
        for m in [ids::STONE, ids::PLANKS] {
            assert!(first.pixels.iter().any(|&(_, c)| c == tint(blocks::pigment(m), 1.12)));
        }
        for &([x, y, w], _) in &first.pixels {
            assert!(x >= 0 && w > 0 && x + w <= WIDTH as i32 && (0..HEIGHT as i32).contains(&y));
        }
    }

    #[test]
    fn the_shelf_persists_copies_and_waits_for_a_second_click_before_replacing() {
        let mut e = Engine::new(World::with_chunks(IVec3::ONE)).unwrap();
        let root = std::env::temp_dir().join(format!(
            "papinvox-shelf-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        e.saves.dir = Some(root.clone());
        e.gpu_info.output_size = (1280, 720);
        let launch = Arc::new(Engine::skiff_plan(1));
        e.clipboard = Some(launch.clone());
        e.open_menu(Page::Box);
        let click = |e: &mut Engine, a| {
            e.frame(&mut (), 0.);
            assert!(e.menu.hits.iter().any(|h| h.0 == a));
            e.menu_action(&mut (), a);
        };
        click(&mut e, Action::Shelf);
        click(&mut e, Action::Plan(2));
        click(&mut e, Action::KeepPlan);
        let file = path(&e, 2);
        assert_eq!(read(&file).unwrap().cells, launch.cells);
        e.clipboard = None;
        click(&mut e, Action::Shelf);
        click(&mut e, Action::UsePlan);
        assert_eq!(e.clipboard.as_ref().unwrap().cells, launch.cells);
        click(&mut e, Action::Rotate);
        click(&mut e, Action::Shelf);
        click(&mut e, Action::Plan(2));
        click(&mut e, Action::KeepPlan);
        assert_eq!(read(&file).unwrap().size, launch.size);
        click(&mut e, Action::KeepPlan);
        assert_eq!(read(&file).unwrap().cells, launch.rotated_y(1).cells);
        assert_eq!(read(&crate::saves::backup_path(&file)).unwrap().cells, launch.cells);
        assert!(e.sim.log.is_empty() && e.history.is_empty());
        std::fs::remove_file(crate::saves::backup_path(&file)).unwrap();
        std::fs::remove_file(&file).unwrap();
        std::fs::remove_dir(root.join("plans")).unwrap();
        std::fs::remove_dir(root).unwrap();
    }
}
