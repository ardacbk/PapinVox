//! Per-world construction tools. Games own the designs and input policy.
use super::*;
use std::any::Any;

/// Input and lifecycle events for the Build slot. True selects the primary
/// button in Apply and the larger brush in Resize. Slots start at zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildEvent {
    Apply(bool),
    EndStroke,
    Pick,
    Scroll(i32),
    Resize(bool),
    Slot(usize),
    Key(KeyCode),
    Preview,
    Deselect,
    /// The world was replaced. Drop cached references to the old command log.
    Reset,
}

/// A game-defined construction tool. Use Engine::stamp or Engine::edit for
/// persistent changes. Preview should only update transient state and UI.
pub trait BuildTool: Any + Send {
    fn event(&mut self, engine: &mut Engine, event: BuildEvent);
    fn guide(&self, _engine: &Engine) -> [&'static str; 4] {
        Tool::Modules.guide()
    }
    fn captures(&self, _key: KeyCode) -> bool {
        false
    }
    fn repeat(&self, _engine: &Engine, _primary: bool) -> bool {
        false
    }
    fn hud(&self, _engine: &Engine, _canvas: &mut BuildCanvas, _width: i32, _height: i32, _hint: bool) {}
    /// Title of the tool's own pause page, its catalogue, or None for none.
    /// With a page, the build key opens it (the tools drawer otherwise).
    fn menu_title(&self) -> Option<&str> {
        None
    }
    /// Draw the catalogue page; its buttons come back to [`BuildTool::menu_button`].
    fn menu_page(&self, _engine: &Engine, _panel: &mut MenuPanel<'_, '_>) {}
    /// A button of the catalogue page was activated.
    fn menu_button(&mut self, _engine: &mut Engine, _id: u32) {}
}

/// The default tool uses the same brush and collision checks as the editor.
pub(super) struct Brush;
impl BuildTool for Brush {
    fn event(&mut self, e: &mut Engine, event: BuildEvent) {
        let n = e.controls.materials.len();
        match event {
            BuildEvent::Apply(primary) => e.use_tool(primary),
            BuildEvent::Slot(i) if i < n => e.controls.selected = i,
            BuildEvent::Scroll(step) if n > 0 => e.controls.selected = (e.controls.selected as i32 - step).rem_euclid(n as i32) as usize,
            BuildEvent::Resize(larger) => e.controls.brush = (e.controls.brush + if larger { 1 } else { -1 }).clamp(0, e.controls.max_brush.max(0)),
            BuildEvent::Pick => {
                e.pick_material();
            }
            BuildEvent::Preview => {
                if let Some(h) = e.pick_unblocked() {
                    let r = IVec3::splat(e.controls.brush.max(0));
                    let p = h.cell + h.normal * (r.x + 1);
                    e.outline_box(p - r, p + r + IVec3::ONE, [0.28, 1., 0.82, 0.92]);
                }
            }
            _ => {}
        }
    }
    fn repeat(&self, _: &Engine, _: bool) -> bool {
        true
    }
    fn hud(&self, e: &Engine, c: &mut BuildCanvas, w: i32, h: i32, _: bool) {
        if let Some(&id) = e.controls.materials.get(e.controls.selected) {
            c.note(w / 2, h - 46, &menu::material_name(id), [1.; 4]);
        }
        c.ribbon(w / 2, h - 22, &[(e.key_label(action::DIG), "Dig"), (e.key_label(action::BUILD), "Place")]);
    }
}

impl Engine {
    /// Install a tool for this engine only. Loading a checkpoint sends Reset.
    pub fn set_build_tool(&mut self, tool: impl BuildTool) {
        self.builder = Some(Box::new(tool));
    }
    /// The registered tool, outside its event callback.
    pub fn build_tool<T: BuildTool>(&self) -> Option<&T> {
        (self.builder.as_deref()? as &dyn Any).downcast_ref()
    }
    /// Access a registered tool outside its event callback.
    pub fn build_tool_mut<T: BuildTool>(&mut self) -> Option<&mut T> {
        (self.builder.as_deref_mut()? as &mut dyn Any).downcast_mut()
    }
    /// Dispatch once. Nested events are ignored during a callback.
    pub fn build_event(&mut self, event: BuildEvent) {
        if let Some(mut tool) = self.builder.take() {
            tool.event(self, event);
            self.builder.get_or_insert(tool);
        }
    }
    /// Open the build tool's catalogue page (see [`BuildTool::menu_title`]).
    /// Returns false when the tool has none.
    pub fn open_build_menu(&mut self) -> bool {
        if self.builder.as_ref().and_then(|b| b.menu_title()).is_none() {
            return false;
        }
        self.open_menu(menu::Page::Build);
        true
    }
    pub fn pulse_brush(&mut self, dig: bool) {
        self.brush_pulse = Some((self.sim.tick, dig));
    }
    /// A fine brick at brick coordinates. Unknown terrain is distinct from air.
    pub fn site_brick(&self, k: IVec3) -> Option<&papinvox_core::world::Brick> {
        self.sim.world.brick(k).or_else(|| self.near()?.world.brick(k)).or_else(|| {
            let chunk = k.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
            self.sim.stream.as_ref()?.above_loaded(chunk).then_some(&papinvox_core::world::Brick::Empty)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Probe(Vec<BuildEvent>);
    impl BuildTool for Probe {
        fn event(&mut self, e: &mut Engine, event: BuildEvent) {
            self.0.push(event);
            if event == BuildEvent::Apply(true) {
                e.edit(EditShape::Cell(IVec3::ONE), ids::STONE);
            }
        }
        fn captures(&self, key: KeyCode) -> bool {
            key == KeyCode::KeyV
        }
    }

    #[test]
    fn tools_are_per_world_and_survive_checkpoint_replacement() {
        let mut e = Engine::new(World::with_chunks(IVec3::splat(2))).unwrap();
        e.set_build_tool(Probe::default());
        e.input.captured = true;
        assert!(e.equip_tool(Tool::Modules));
        e.key(&mut (), KeyCode::KeyV, true);
        e.mouse(&mut (), MouseButton::Left, true);
        e.mouse(&mut (), MouseButton::Left, false);
        e.step(&mut ());
        assert_eq!(e.sim.world.material(IVec3::ONE), ids::STONE);
        let data = e.save(&());
        e.load(&mut (), &data).unwrap();
        let events = &e.build_tool_mut::<Probe>().unwrap().0;
        assert!(events.contains(&BuildEvent::Key(KeyCode::KeyV)));
        assert_eq!(events.last(), Some(&BuildEvent::Reset));
        let mut other = Engine::new(World::with_chunks(IVec3::splat(2))).unwrap();
        assert!(other.build_tool_mut::<Probe>().is_none());
        assert!(other.equip_tool(Tool::Modules));
        other.build_event(BuildEvent::Slot(1));
        assert_eq!(other.controls.selected, 1);
    }
}
