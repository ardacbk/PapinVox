# PapinVox

An open-source voxel game engine written in Rust. Voxels are drawn directly on the GPU: a compute shader casts a ray per pixel through a sparse brick grid, with no mesh generation step. The whole world can be edited, and every edit feeds into structural support, rigid-body physics and volumetric water. The simulation is deterministic, and games are built on it through a small `Game` trait.

![Overview](docs/screenshots/overview.png)

## Features

- **Direct voxel ray tracing.** A wgpu compute shader walks the grid with DDA, through a two-level brick index (groups of 4³ bricks, then 8³ bricks) that lets rays skip empty space in large steps. It draws per-face lighting, ambient occlusion and sun shadows. Water is clear and gets bluer with depth. Its surface is drawn as voxels too: every top cell has its own small tilt, the calm waves move across it as one-cell steps with lit sides, and sun glints flash on single cells. Reflections show the actual scene (banks, trees, the bridge), found in screen space in a pass after the trace, with the sky where the screen ends. Caustics on everything under the water are cell-sized, and a light line marks where it meets the shore. Rays are jittered every frame and blended over time (temporal anti-aliasing), so thin voxel edges and distant voxels do not crawl or form moiré bands. Only where a voxel covers less than a pixel does shading switch to a pre-filtered surface: a smooth normal and density from the surrounding bricks replace the per-voxel detail, so the far edge of the world does not sparkle, while trees and hills at ordinary distances keep their crisp cells; shadow rays there step a whole brick at a time. The lighting of the cell faces is filtered sooner than their colour where a slope is seen at a slant: there a pixel's footprint stretches along the slope, so the faces are averaged as soon as a step covers less than a pixel along it. Grassy banks seen at a glancing angle then no longer show bands of lit tops and shaded sides that crawl while walking; it costs about 0.3 ms. The trace can run below the window resolution: the temporal pass then resolves to full size from the jittered samples of several frames (temporal upscaling), which halves the frame time at 0.67 scale. The air is lit too: sunlight scatters in a light haze, so beams of light fall between the trunks and every trunk and tree top casts a dark shaft through the air, warm and golden when the sun is low. A depth map seen from the sun is traced around the camera; it is anchored to the world, so as the camera moves only the strips that come into view are traced again, plus a band of rows each frame that picks up edits. Every view ray then takes a dozen jittered steps through the air, which temporal anti-aliasing smooths over frames. Looking away from the sun, where no shaft would show, the steps are skipped. The haze only adds light: it does not wash out what lies behind it, so the distance stays clear and blue, and aerial fog only starts 40 m out. Light comes from a warm sun, golden when it is low, and a weaker blue sky, so sunlit faces stand out against their shadows. Bright parts of the frame (sunlit leaves, glints, the sky round the sun, glowstone) glow into what is around them: they are blurred over a chain of six ever smaller copies and added back (bloom, about 0.3 ms). Tone mapping follows the ACES curve on brightness mostly, so saturated colours keep their hue instead of bleaching, and a light vibrance lifts the greyish ones. Moving bodies are found through a bounding volume hierarchy rebuilt every frame, so hundreds of them cost about as much as a few. After an edit, only the changed bricks are uploaded, and when bodies appear or change, only those bodies are encoded again.
- **Compact storage.** Mixed bricks use a packed format: occupancy mask, palette and variable-width indices. The CPU and the GPU share the same encoding, and empty or single-material bricks take no voxel storage at all. On the GPU, bricks with identical contents share one record (reference counted, so editing one copy never touches the others); this saves about a third of the voxel memory. A moving body is stored either in the same brick format or as a flat array of cells, whichever is smaller. The 64 × 32 × 64 m default world takes about 60 MiB at 2.5 cm voxels and 7 MiB at 10 cm.
- **Materials and appearance recipes.** A material's id says what it is (density, whether it blocks rays, whether grass grows through it); how it looks is a separate recipe in [`looks.txt`](crates/voxel-render/assets/looks.txt), written in a small language ([guide](docs/APPEARANCE_RECIPES.md)). A recipe is a few lines of expressions over the cell's world position, normal, catalog colour and time: 3D noise, checkers, per-cell hashes, colour ramps (gradients) and HSV. The demo compiles the recipes to a shader function and swaps it in while running, as soon as the file is saved; a mistake is reported with its line and column, and the last good version stays on screen. Every recipe is evaluated once at the centre of each visible cell, so a cell always has one colour, while the patterns run on across cells and chunks. Sizes in recipes are physical (`40cm`, `5mm`), so a pattern looks the same at every voxel size. Noise is read from a small mipmapped volume at the level the pixel's footprint asks for, so far surfaces show the average instead of flicker. Patterns are anchored to the material: a piece that breaks off, falls and turns keeps its pattern, and saves keep it too. Recipes can also animate (colours flowing across petals) and glow. With recipes the GPU time of a frame grows by about 1 %.
- **Generated landscape.** The default scene is a hilly valley with a creek and a wooden bridge, grown from a seed. Woods and open meadows alternate across it. The creek's course, its width and the slope of each bank come from the seed, so every seed has its own valley; the banks are often steeper on one side, and the hills are bent by a slow noise so they do not line up in rows. Seven kinds of tree are built from tapered limbs and leaf masses that are not balls: each is a core with four to six lobes bulging out of it and bays between them, and the outline is ragged down to single cells. The kinds are spreading oaks with roots, tall pines in drooping tiers, white birches with one to three stems, blossoming cherries, autumn maples, old plane trees and weeping willows. The plane trees stand alone in the open: a bole well over a metre thick on buttress roots, mottled bark, massive limbs and a crown twice as tall as the other trees; half of them are hollow at the foot, with a doorway on one side and room inside to stand. Willows grow on the low banks and lean over the water, with curtains of leafy strands hanging from their arching limbs nearly to the ground. Maples grow by where they stand: upright with a straight leader and limbs in a spiral inside the woods, forked into two leaders out in the open, and leaning with their limbs towards the light at the edge of the woods; their side shoots end in leaf clumps, so a bare maple still shows its branching. Oaks at the edge also reach further towards the open side. Every plant has its own seed, so adding or removing one does not reshape the others. Inside the woods the trees grow taller trunks and carry their crowns above head height, so there is room to walk beneath them; out in the open they stay low and wide. Between them grow bushes (some with berries), mossy boulders, fallen logs with toadstools, drifts of flowers of one kind (daisies, buttercups, poppies, cornflowers, lavender) and reeds and cattails along the water. Every plant is in one piece: each leaf clump, stem and twig joins the rest through shared faces. All of it is placed in 10 cm units, so the layout is the same at every voxel size. Each chunk draws only the shapes that reach it, in a fixed order, so the result does not depend on threads or on which chunks are made first; a save only has to store what changed. The land has no edge: past the generated area it goes on from the same seed, drawn far into the distance in ever coarser voxels, and loaded into the simulation around the player as they walk, so digging, building, water, fire, falling pieces and saves work there exactly as at the start. Land that is still as generated is let go again behind the player; land that was changed stays.
- **Editing.** Dig and place with sphere or cube brushes of any radius, using nine materials. Bricks a brush covers completely are written in one step. Every change is recorded as runs of cells along a row rather than cell by cell, so large edits stay cheap for the systems that react to them (support, physics, water) and for undo, which is supported. Blasts (`Engine::explode`, the middle button) blow material out by its hardness: soft earth and wood out to the whole radius, stone to about half, so a small blast scars a rock face and brings down a post. What a blast leaves unsupported falls, and loose pieces nearby are thrown away from it. A box of the world can be copied into a prefab, turned, mirrored and stamped back in anywhere (`Engine::copy`, `Engine::stamp`, Ctrl+C / Ctrl+V); prefabs save to `.vxp` files that store material keys, so they open in another game. Blasts and stamps are commands like edits: undoable, recorded in replays and saves. Wood, leaves, flowers and moss burn (`Engine::ignite`, 0 or Ctrl+F): a burning 10 cm block turns to flickering embers that light what is around them, sets fire to its neighbours (upwards most readily) and burns away after its material's burn time, so a burning post brings down what it holds; water puts embers out and leaves char. The fire is part of the deterministic simulation and of saves.
- **Structural support.** After each edit, any part that is no longer connected to the ground breaks off. The search for unsupported parts gets a fixed amount of work per tick: small ones are found in the same tick, a large one stays in place for a few ticks until its search is done and then falls whole, so cutting a big structure does not stall the game. A very large part (a tree crown of half a million cells) is built as a body in one tick and taken out of the world in the next, so that work is split too. Leaves, flowers and reeds hold nothing up: a tree whose crown touches its neighbour's crown or a slope still falls when its trunk is cut. It takes the leaves that are nearer to it than to anything else, so overlapping crowns are shared between the trees, and no leaves are left hanging in the air. Pieces smaller than about 6 cm across do not become bodies: they crumble into chips.
- **Rigid bodies.** Parts that break off become voxel bodies simulated with [Rapier](https://rapier.rs). Each material has its own density, which sets the body's mass and inertia. Bodies tumble, collide with the terrain and come to rest, and you can dig into a body or split it again.
- **Volumetric water.** Water flows on a 20 cm grid and keeps its volume exactly: it fills pits, runs through channels and makes way for placed blocks. Flow keeps its momentum from step to step, and deep water pushes through its whole depth, so pools drain and level out quickly. A block is refused if the water has nowhere to go. Bodies that land in water get buoyancy and drag from it: a plank floats with about 60 % of its volume under water and drifts with the current. You can also look at the scene from under the water. A body that comes down through the surface fast throws water out of it: the cells around where it enters lose what flies up, so the surface dips, and the water is put back where its arc comes down. The amount depends on the speed and on the area that crosses the surface, and the water in the air is counted with the rest, so the total still adds up to the last unit. Splashes and falling drops send rings across the surface.
- **GPU particles and grass.** Effects live entirely on the GPU. Each frame the CPU only describes where something happens (a waterfall landing, a block hitting the water, a dig): a few emitters, not particles. Compute shaders spawn the particles into a ring of 131,072, move them, collide them with the voxel grid and keep a compacted list of the living ones, which is drawn with an indirect call. Falling and fast water throws off spray and foam that drifts on the surface; the spray of a body hitting the water is the water the simulation threw out, drawn as drops along the same arcs; bodies and blocks that sink into water leave trails of bubbles that rise and burst at the surface; digging throws chips in the colours of the removed materials. Grass blades grow on grass-topped ground around the camera: a compute pass finds them on the GPU grid, works out once per blade whether the sun reaches it, and refreshes only when the camera moves far or the terrain changes. Grass is made of voxels too: each blade is a column of whole cells on its grass cell, cut into three runs that lean smoothly as it bends, so gusts of wind travelling across the field sway it gently, with a small flutter of its own on top; further away a blade is a single box. Grass also grows in the shade under tree tops, under an overhang and under a block placed above it (anything up to 2 m thick). Leaves sway in the same wind: each leaf cell is drawn moved by a fraction of a cell, more in the rain, so crowns ripple softly without the simulation seeing any of it (`FrameSettings::sway` sets how much, 0 turns grass and leaves still). The walking player pushes the grass aside and leaves a trail that rises again over two seconds; bodies lying in the grass flatten it to a single cell. Particles and grass are only drawn, never fed back into the simulation, so they never change a digest.
- **Light, sky and weather.** Glowing materials are light sources: every brick that holds glowing cells becomes one light, kept up to date as the world is edited, and each pixel traces a shadow ray to one of the lights near it, picked by how much it would give there, so lanterns and glowing ore light their surroundings with soft shadows. A day runs from sunrise through dusk to a night with stars and moonlight. Clouds are voxels too, 20 m cubes drifting with the wind, lit face by face with their tops bright and their undersides dark, and they cast square shadows on the ground. Rain falls as GPU particles that stop on whatever they hit, rings the water, greys the sky and wets the ground that is open to it.
- **Deterministic simulation.** The simulation runs at a fixed 60 Hz, and every edit is a timed command. A headless runner replays a session and checks that the state digests match bit for bit.
- **Save and load.** A save is a checkpoint of one finished tick: the terrain chunks that changed since generation, the water volumes and the moving bodies, in one file that is replaced atomically. The base terrain is regenerated from the seed, so a save stays small (under 1 MiB for the demo scene at 2.5 cm). Loading into the running scene takes over its untouched chunks, generates only the missing ones and uploads only those to the GPU, which takes well under 0.1 s at 2.5 cm. Support searches still running (also one whose part is built and about to fall) and splashed water still in the air are saved too, so a load continues exactly; so are the pattern anchors of moving bodies. Saves from earlier file versions still open; a save made with an earlier terrain generator is refused, because its base terrain would no longer match. The command log goes into the checkpoint too, so the session up to the save can be replayed. A world built in code has no generator to fall back on, so its saves hold every chunk. Saves go into named slots, listed newest first with their tick, play time and size; every slot keeps the save before it as a backup, and a file that is cut short or damaged opens from its backup instead. The game also saves on its own every few minutes of play (five by default, never while paused), taking turns between two autosave files.
- **Imported scenes.** MagicaVoxel `.vox` models load as scenes, each model cell mapped to a material through a palette table. Whole MagicaVoxel scenes load too (`VoxScene`): every model, placed, turned and grouped as the scene graph of the file says (hidden objects and layers left out), with its materials: emission becomes a glowing material that lights its surroundings, metal is heavy and hard with a sheen, glass light and brittle and paler, and roughness sets the friction. `VoxScene::import` registers these materials and their looks and gives back a prefab to stamp; `VoxScene::write` writes a scene back to a `.vox` file. The forest scene is a 12.8 × 6.4 m model of 5 cm cells (terraces, pink, copper and green tree tops, flowers and a path); it opens at every voxel size, a model cell becoming 2³ cells at 2.5 cm and 4³ at 1.25 cm.
- **Sound that hears the place.** Under water every sound is muffled and a little lower, fading in and out as the head crosses the surface. In a cave or under a roof sounds ring: rays from the listener measure how enclosed the space is and how large, and the echo lasts longer in a larger room. A sound behind a hill or a wall reaches the listener dull. Games play their own `.ogg` and `.wav` files, placed in the world like the built-in sounds, and a music track that fades in and out.
- **Controls and settings that stay.** Every key, mouse button and gamepad button is bound to a named action and can be changed on the Controls page of the menu (press the new key; one already used by another action swaps over). The bindings, the volume, the display scale and the other menu settings are kept in a settings file and come back at the next start.
- **Walk mode.** The demo starts on foot (F switches to a free camera). A first-person player, 1.65 m tall, with gravity, jumping and crouching (to 1.1 m, to get under low branches or into a hollow tree; it stands up again only where there is room). It walks up steps of up to 30 cm on its own and up slopes of up to 50°; anything steeper or higher needs a jump, so it cannot walk up a cliff of small steps. The eye follows steps and crouching smoothly. It can pick up loose pieces (E): a held piece is pulled to a point in front of the eye with a limited force, so pieces up to 60 kg are lifted and carried, heavier ones are only dragged, and a click throws it. What E or Q would take is outlined while the crosshair is on it: the whole object in the world (a flower, a stump, a log), or the loose piece. A cut tree tips over from its foot as it comes loose, so it is down in about two and a half seconds instead of balancing on its stump. The player collides with falling pieces and pushes the ones it walks into, as hard as a person leaning in (about 1000 N): a crate slides away, a felled trunk hardly moves. Pieces lower than 20 cm are stepped onto instead, and the player can stand and ride on any of them. Pushes, holds and throws are commands like edits, so they are recorded in the replay and saves. It swims in deep water (jump to swim up). Leaves, flowers and reeds do not stop it (they still stop rays, cast shadows and can be dug), and the leaves right around the eye are not drawn while it pushes through a bush.

## Screenshots

| | |
| --- | --- |
| ![Creek and bridge](docs/screenshots/creek-and-bridge.png) | ![Digging and building](docs/screenshots/editing.png) |
| Creek and bridge | Digging and building |
| ![Rigid bodies](docs/screenshots/rigid-bodies.png) | ![Ray step heatmap](docs/screenshots/step-heatmap.png) |
| Falling voxel bodies | Debug view: ray steps per pixel |
| ![Under water](docs/screenshots/underwater.png) | ![Still water](docs/screenshots/still-water.png) |
| A cut bridge deck floating, seen from under the water | Shallow still water: cell-sized caustics, trunks reflected |
| ![Reflections](docs/screenshots/reflections.png) | |
| Low across the creek: wave steps and the bridge mirrored | |
| ![Spray](docs/screenshots/spray.png) | ![Splash](docs/screenshots/splash.png) |
| Water pouring from a channel into a basin, with spray and foam | The cut bridge deck hitting the creek |
| ![Grass](docs/screenshots/grass.png) | ![Block splash](docs/screenshots/block-splash.png) |
| Voxel grass in the wind | A block dropped into the creek: the surface dips where the water flies out |
| ![Woods](docs/screenshots/woods.png) | ![Flower meadow](docs/screenshots/meadow.png) |
| In the woods: oaks, cherries and pines | A meadow with drifts of flowers |
| ![Toadstools](docs/screenshots/toadstools.png) | ![Light shafts](docs/screenshots/light-shafts.png) |
| Toadstools at the foot of a tree | A low morning sun through the woods: beams and trunk shadows in the haze |
| ![Forest](docs/screenshots/forest.png) | ![Forest close-up](docs/screenshots/forest-closeup.png) |
| The forest scene, coloured by recipes | Tree tops: noise and per-cell variation over a colour ramp, one colour per cell |
| ![Maples](docs/screenshots/maples.png) | ![Seeds](docs/screenshots/seeds.png) |
| Maples, upright, forked and one-sided, with and without leaves | Four seeds from above: each has its own creek |
| ![Plane tree](docs/screenshots/plane-tree.png) | ![Inside a hollow tree](docs/screenshots/hollow.png) |
| An old plane tree, its doorway at the foot | Crouched inside its hollow, looking out |
| ![Willows](docs/screenshots/willows.png) | |
| Willows leaning over the creek | |

## Requirements

- Rust 1.92. `rust-toolchain.toml` pins this version, and rustup installs it on the first build.
- A GPU that supports Vulkan, DirectX 12 or Metal.
- On Linux, the ALSA and udev headers for sound and gamepads (`libasound2-dev libudev-dev` on Debian and Ubuntu, `alsa-lib-devel systemd-devel` on Fedora). Without them, build `voxel-app` with `--no-default-features` (no sound, no gamepads).

## Getting started

```sh
git clone https://github.com/ardacbk/PapinVox.git
cd PapinVox
cargo run --release -p voxel-demo
```

Choose **Resume** to play. While playing, the bar at the bottom shows the materials (1–9) and the equipped tool, the top left where you are and which way you face, and the top right the keys. Press **Esc** to pause and open the world menu. **Inventory** (also **Tab**) shows each material by name and block icon and lets you change brush shape and diameter. **Tools** equips fire, the water jet and editing tools. **Settings** controls the display, weather, audio and movement.

The default voxel is 2.5 cm. Pass `--res 1` (10 cm) or `--res 2` (5 cm) for coarser voxels, or `--res 8` for 1.25 cm (startup about 16 seconds); the demo tools below accept it too. `--scale 0.67` traces at two thirds of the window size and upscales over time. The default at every voxel size is fixed native resolution. The game starts in borderless fullscreen (F11 or `--windowed` for a window). The headless runner defaults to 10 cm. Physics colliders and water always work on a 10 cm grid. At 2.5 cm, generating the world takes about 4 seconds.

## Import a Blender object

Open a saved Blender scene as editable voxels, or select one mesh by name.

```sh
cargo run --release -p voxel-demo -- --import "bench.blend"
cargo run --release -p voxel-demo -- --import "bench.blend" --object "Seat"
cargo run --release -p voxel-demo -- --import "bench.obj" --at 30 14 32
```

The native-file importer runs Blender in the background, applies mesh
modifiers and world transforms, and converts scene units to metres. Set the
`BLENDER` environment variable to the executable if it is installed outside
the standard location and unavailable on PATH. A triangulated, Y-up OBJ in
metres can also be opened directly with `--import "bench.obj"`. Keep its
MTL file alongside it.

`--at X Y Z` places the model's minimum corner at those world coordinates
in metres in the playable valley. Without it the demo frames the model on
a small inspection floor.

Name Blender materials after catalog keys such as `planks`, `stone`,
`leaves` or `glow` to preserve their behaviour. Other diffuse colours map
to the nearest ordinary solid material. The importer reads static geometry
and material colours. Enclosed meshes get solid interiors, and the scene
opens in free camera with the usual editing controls. F5 and F9 use
`saves/import.vxs` for the imported scene. Add
`--shot output/bench` to render a preview, or `--res 2` for 5 cm cells.
Games can load the same geometry with `voxel_core::mesh::import_obj`.

## Making a game

The `voxel-app` crate gives a game a window, the fixed-step loop and built-in walking, flying, digging and building controls (each group can be switched off). A game implements the `Game` trait and gets the world, the camera and the player through `Engine`:

```rust
use voxel_app::prelude::*;

struct Rain;

impl Game for Rain {
    // 60 times a second, before the simulation steps
    fn tick(&mut self, engine: &mut Engine) {
        if engine.sim.tick.is_multiple_of(60) {
            // a 30 cm block of sand, 4 m above the player: it falls and tumbles
            let m = Engine::cells_per_metre();
            let at = (engine.camera.pos + Vec3::Y * 4.0 * m).as_ivec3();
            let n = (0.3 * m) as i32;
            let cells: Vec<_> = (0..n * n * n).map(|i| (at + IVec3::new(i % n, i / n % n, i / (n * n)), ids::SAND)).collect();
            engine.spawn_body(&cells);
        }
    }
}

fn main() -> Result<(), String> {
    // generator parameters (or any `World` built in code)
    run(Config::default(), || GenParams::at_res(voxel_core::res()), Rain)
}
```

The window layer also gives every game:

- **On-screen text and panels.** `engine.ui` is cleared each frame; `Game::frame` draws text, rectangles and panels into it, in pixels from the top left. `engine.status = "..."` shows a message for a few seconds.
- **A pause screen.** Escape frees the mouse and pauses the simulation. The world menu offers save and load, material inventory, tools and settings. The Controls page includes bindings from `Game::help`.
- **Saves.** `Engine::save` / `load` (or `save_to` / `load_from` a file) write and read the whole state at one tick, together with the game's own data (`Game::save_data` / `load_data`). F5 and F9 do this for the player (`Controls::quick_save`). Named slots live in `Config::saves_dir`: `Engine::save_slot`, `load_slot`, `list_slots` (newest first, with tick, play time and size) and `delete_slot`, and the Saves page of the menu offers the same. A slot keeps its previous save as `<name>.vxs.bak` and loads from it when the file is damaged (`Loaded::from_backup`). `Engine::saves.autosave_minutes` (5 by default, 0 for never) saves every few minutes of unpaused play into `autosave-1` and `autosave-2` in turn. A world generated from `GenParams` stores only what changed; a world built in code is stored whole.
- **Time of day and weather.** `engine.day = Some(DayNight::at(17.5).lasting(1440.0))` moves the sun on its own (a day in 24 minutes here); `engine.settings` sets the clouds, the wind, the rain and the light of glowing blocks. A material registered with `MaterialDef::new(..).glowing([r, g, b])` gives off light.
- **Key bindings and settings.** Built-in controls are actions (`voxel_app::bindings::action`) bound to up to two keys or mouse buttons and one gamepad button; `engine.bindings.add("jetpack", "Jetpack", Some(Binding::Key(KeyCode::KeyG)), Some(PadButton::RightStick))` adds a game's own, and `Game::action(engine, "jetpack", pressed)` hears it from whatever the player bound it to. The player rebinds on the Controls page. `Config::settings` (`saves/settings.txt` by default) keeps the bindings and the menu's settings between runs; `Engine::setting` / `set_setting` store a game's own values there.
- **Sound.** Digging, building, footsteps (soft on grass, hard on stone), jumps, landings, pieces hitting the ground, splashes, swimming strokes and throws make sounds, synthesised while the game runs and placed by distance and direction. Still water laps, flowing water babbles and rain patters for as long as they are nearby (`Engine::ambience`); water is bright and bubbly rather than a low rumble. `Engine::play(Sound::.., at, volume)` plays them, or a tone, from game code; `Controls::sounds` turns the built-in ones off. `Engine::load_sound(path)` reads an `.ogg` (Vorbis) or `.wav` file once and `Engine::play_clip(id, at, volume, speed)` plays it, placed like the built-in sounds; `Engine::play_music(path, fade_s, looped)` streams a track with a fade-in and `stop_music(fade_s)` fades it out. Under water, in enclosed spaces and behind terrain every placed sound is muffled, echoes or dulls on its own (`Engine::sound.acoustics`).
- **Display resolution.** The default traces at the full output size in windowed and fullscreen play. Display settings offer fixed native, 75% and 50% scales. Auto adjusts the trace scale to target 60 FPS and ignores CPU-bound frames. Games can opt in with `Config::auto_scale`. The menu, reticle and equipment HUD always draw at output resolution.
- **Gamepads.** The left stick walks, the right stick looks, the triggers dig and build, A jumps and Start pauses. Pad buttons fire the actions bound to them and arrive as the keys and mouse buttons those actions are bound to, so game code needs nothing extra (the bindings are in `voxel_app::bindings`; the Controls page rebinds them).

Any `World` can take the place of the generated valley: `World::with_chunks` and `World::fill_box` build one in code, and MagicaVoxel models can be imported. A game can also bring its own terrain: a `Generator` makes each chunk from the seed and the chunk's coordinates (`chunk_from_fn` builds one from a function of the cell, with a shortcut for whole bricks of air or rock), `register_generator` gives it a scene, and the engine generates the chunks on all cores; its saves store only what changed, and a save made with another version of the generator is refused. A game can add its own materials at start-up with `register(MaterialDef { .. })` (density, friction, foliage, hardness against blasts, burn time) and give them a look in `Config::extra_looks`; saves record the registered keys. `Offscreen` runs the same frame loop into a texture, for screenshots and benchmarks. The demo itself is a game on `voxel-app`. `Engine` holds no window or GPU objects, so game logic can be stepped and tested headless. The examples show the rest:

```sh
cargo run --release -p voxel-app --example hello_valley   # the valley with the built-in controls
cargo run --release -p voxel-app --example sandbox        # a world built in code; B drops a crate, T grows a column
cargo run --release -p voxel-app --example headless       # game logic without a window
cargo run --release -p voxel-app --example glow_hunt      # a small complete game: find the crystals before time runs out
cargo run --release -p voxel-app --example caves          # a game's own generator: hills over winding caves with glowing ore
```

[ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the engine works inside; [ROADMAP.md](docs/ROADMAP.md) lists what it does not do yet.

## Controls

| Input | Action |
| --- | --- |
| Esc | Open the world menu, or resume play. Every key below can be changed on the menu's Controls page (Bindings); they are the defaults. |
| Tab | Open the material inventory. Click a named block to equip it. |
| ` (left of 1) | Next tool: brush, fire, water jet, blast, box select, stamp (the bar at the bottom shows it beside the materials) |
| Tools → Fire / Water jet | Click to ignite or hold to spray in the direction of aim |
| Tools → Box select | Left and right click mark opposite corners. Use Copy box, then Stamp to place the copy. |
| Settings → Display | Toggle fullscreen or choose a fixed trace size or Auto |
| WASD | Walk (hold Shift to run) |
| Space | Jump (swim up in deep water) |
| C / Ctrl | Crouch |
| E | Pick up the loose piece under the crosshair, or lift a whole object out of the world (a flower, a mushroom, a stump, a bush) / drop it (while held: left click throws, wheel moves it nearer / further) |
| Q | Break the whole object under the crosshair (a flower, a log, a bush) and nothing around it |
| F | Free camera (WASD, Space / C up / down) or back on foot |
| Left / right mouse | Dig / place against a face (hold to repeat). With water selected, right click sprays a jet from the player. |
| Middle mouse | Blast at the crosshair (1 m) |
| Ctrl + left / right mouse | Mark the two corners of a box to copy |
| Ctrl+C / Ctrl+V | Copy the box / paste it on the surface under the crosshair (Ctrl+R turns it, Ctrl+M mirrors it) |
| 0 or Ctrl+F | Set fire to what is under the crosshair |
| 1–9, mouse wheel | Material: stone, dirt, grass, sand, planks, log, brick, glowstone, water |
| `[` `]` | Brush radius (0 = single cell) |
| B | Switch between cube (default in the demo) and sphere brushes |
| Ctrl+Z | Undo the last edit |
| K | Support check on placement (blocks placed in mid-air fall) |
| T / Y | Time of day: half an hour back / on |
| U | Let the day run (ten minutes a day) / stop the clock |
| I | Clouds: none, few, many, overcast |
| X | Rain: none, drizzle, rain, downpour |
| Z | Light from glowing blocks on / off |
| F1–F4, F6 | Shaded · ray-step heatmap · normals · depth · surface colour (albedo); F1 also shows or hides the key list at the top right |
| M | Appearance recipes on / off (catalog colours) |
| G / O / H / L / J / N / R / V | Shadows / ambient occlusion / temporal anti-aliasing / distant-voxel filtering / light shafts / bloom / fixed render scale (1, 0.75, 0.5) / vsync |
| F5 / F9 | Quick save / load (`saves/quick.vxs`); named saves and autosaves are on the menu's Saves page |
| F10 | Show frame times, output and trace sizes, position, upload bytes and body counts |
| F11 | Toggle borderless fullscreen on the current monitor |
| Gamepad | Sticks walk and look, RT / LT dig and build, A jump, B crouch, Y fly, X pick up, D-pad left break whole, bumpers material, Start pause |
| P | Print counters to the console |

## Tools

```sh
cargo run --release -p voxel-demo -- --bench                       # fixed camera path at 1920×1080, frame-time stats and CSV
cargo run --release -p voxel-demo -- --play                        # scripted play session through the real frame loop: walk from a meadow
                                                                   # into the woods, turn, dig, cut a tree, walk away and back; frame times,
                                                                   # GPU passes, slowest tick and input-to-screen latency per phase
                                                                   # (--record DIR also writes every third frame; VOX_SHAFTS=0 / VOX_BLOOM=0 run it without light shafts / bloom)
                                                                   # (VOX_BENCH_ROWS="near water,full" runs only matching rows)
cargo run --release -p voxel-demo -- --shot shots                  # render the screenshot set offscreen
                                                                   # (VOX_SHOTS=flora renders only the overview and the plant close-ups)
cargo run --release -p voxel-demo -- --scene forest                # the forest scene (--shot DIR --scene forest: its stills and timings)
cargo run --release -p voxel-demo -- --shot shots --scene shafts   # the woods against a low and a high sun, light shafts on and off, with timings
cargo run --release -p voxel-demo -- --shot shots --scene look     # the same views of woods and meadow for comparing light and colour, with timings
cargo run --release -p voxel-demo -- --shot shots --scene trees    # a row of tree specimens, with and without leaves (--scene trees: walk among them)
cargo run --release -p voxel-demo -- --shot shots --scene terrain  # four seeds from above and from the bridge, without and with plants
cargo run --release -p voxel-demo -- --looks my_looks.txt          # use another recipe file (default crates/voxel-render/assets/looks.txt), reloaded on save
cargo run --release -p voxel-core --bin headless                   # GPU-free simulation, three runs, digests compared
cargo run --release -p voxel-core --bin headless -- --scenario river   # water load scenario
cargo run --release -p voxel-core --bin headless -- --checkpoint-at 300 # save mid-run, load, compare with the uninterrupted run
cargo run --release -p voxel-demo -- --scene acceptance             # small test scene: a dam opens, a walkway's post is cut, the plank drifts (--free: no script)
cargo test --release --workspace                                   # GPU tests are skipped when no adapter is available
```

## Performance

These numbers come from a laptop RTX 3050 Ti at 1920 × 1080. Frame times on the benchmark path:

| Voxel size | Full quality | No shadows | 0.67 render scale | 0.5 render scale |
| --- | --- | --- | --- | --- |
| 10 cm | 8.8 ms | 6.4 ms | 5.0 ms | 3.3 ms |
| 5 cm | 11.8 ms | 8.9 ms | 6.3 ms | 3.9 ms |
| 2.5 cm (default) | 15.4 ms | 12.7 ms | 8.5 ms | 5.4 ms |
| 1.25 cm | 22.5 ms | 17.9 ms | 11.8 ms | 7.6 ms |

Full quality includes shadows, ambient occlusion and temporal anti-aliasing (under 0.3 ms). The scaled columns trace fewer pixels and upscale to 1920 × 1080 over time. Looking down into the creek from close by costs about 14 ms at 2.5 cm, reflections included (rays cross all-water bricks in one step); grass within 12 m of the camera takes about 0.9 ms, 64,000 particles about 0.6 ms, and 256 falling bodies in view about 3 ms. The forest scene takes 5.7 ms to trace at 2.5 cm and 6.9 ms at 1.25 cm; its recipes cost under 0.1 ms. The haze and light shafts add about 1 ms at 1920 × 1080 (0.8–1.4 ms in the woods, depending on the view); a frame that has to trace the whole sun map (after the sun turns or the camera jumps) takes 3–6 ms more, once. Bloom and the tone mapping cost about 0.1 ms together. Over the six views of `--scene look`, the current lighting (crisp cells out to where they shrink below a pixel, bloom) takes the same GPU time on average as the softer look before it (13.4 → 13.3 ms, all passes, alternating runs); only the view from above the woods costs more, 1.5 ms, because distant trees keep their cells. The benchmark prints the GPU time of each pass. The table was measured before the landscape's plants were added; with them the trace at 2.5 cm takes about 9 % longer (alternating runs against the previous version). A simulation tick usually takes 1–3 ms; 300 pieces tumbling at once take about 14 ms a tick, falling to under 1 ms once they come to rest (after about two seconds). Ticks that would take more than 25 ms in one frame are dropped, so a heavy moment slows the game down instead of freezing it. Digging into a fallen tree of 100,000 cells takes 13–28 ms in that tick. Walking in the valley at 2.5 cm, a frame at full resolution takes about 18.5 ms on the GPU, just over what 60 FPS allows, so choosing Auto can reduce the trace size. A felled tree of 350,000 cells costs 3–7 ms of CPU a frame while it is falling, and about 17 ms in the tick it comes loose. The largest scripted edits at 2.5 cm (digging a channel of more than a million cells in one command) take about 60 ms in one tick.

## Project layout

```
crates/
  voxel-core/      the engine without a GPU: world storage and generation, the fixed-step
                   simulation (support, rigid bodies, water), effect emitters, light sources,
                   checkpoints, a CPU reference ray caster and the headless runner
    assets/        material_forest.vox, the forest scene (embedded at build time)
  voxel-render/    the wgpu renderer
    src/           renderer.rs runs the passes of a frame; one module per part
                   (taa, reflect, ripples, lights, bodies, palette, sky, ...)
    src/shaders/   the WGSL: trace (the ray tracer, sky and clouds), effects and
                   particles (GPU particles and grass), taa, ripple, bloom, blit
    assets/        looks.txt, the appearance recipes (gradients and looks by material)
  voxel-app/       window, input, sound and the frame loop for games: the Game trait,
                   Engine, built-in controls, saves, Offscreen
    examples/      hello_valley, sandbox, headless, glow_hunt, caves
  voxel-demo/      the showcase, a game on voxel-app (main.rs, play.rs), and its offline
                   tools: screenshots (shots.rs, scene_shots.rs), benchmark (bench.rs)
docs/              architecture, roadmap, the recipe language guide, screenshots
```

One cell is 2.5 cm by default. The world is 64 × 32 × 64 m at every voxel size: 20 × 10 × 20 chunks at 10 cm, 80 × 40 × 80 chunks at 2.5 cm.

## Contributing

**Pull requests are not accepted yet.** The project is very new and its API still changes often. Bug reports, questions and feedback in [issues](https://github.com/ardacbk/PapinVox/issues) are welcome. Once the API settles, code contributions will open up; [CONTRIBUTING.md](CONTRIBUTING.md) already covers the setup, the checks a pull request has to pass and the rules that keep the simulation deterministic and saves compatible. Please follow the [code of conduct](CODE_OF_CONDUCT.md).

## License

PapinVox is licensed under either of

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT License](LICENSE-MIT)

at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
