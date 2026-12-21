# The demo

The demo opens on foot in the High Alps, a wooded valley among snow-capped
mountains. Follow the stream through the meadows, find a clearing for a
house or climb a ridge. Silver Vale, with its snow belt, is `--scene vale`.
Wildwood and its rock towers are available with `--scene wildwood`. Chop through a trunk
above its roots to fell a tree. Its branches take the impact
while the leaves give way.

## Requirements

- Rust 1.92. `rust-toolchain.toml` pins this version, and rustup installs it on the first build.
- A GPU that supports Vulkan, DirectX 12 or Metal.
- On Linux, the ALSA and udev headers for sound and gamepads (`libasound2-dev libudev-dev` on Debian and Ubuntu, `alsa-lib-devel systemd-devel` on Fedora). Without them, build `papinvox-app` with `--no-default-features` (no sound, no gamepads).

## Running it

```sh
cargo run --release -p papinvox-demo
```

Choose **Play**. Use EN/TR on the home screen to change the language.
**Esc** pauses or resumes. **G** opens the pack. The Field and Workshop
tabs show each tool's actions. Point at a tool or focus it with the arrow
keys and press **1–9** to pin it. Repeat to unpin it. The clipboard stamp
is temporary. **Tab** opens Objects. Each object has its own form and
placement rules. Click once on clear ground to set down a glowstone.
**R** switches between your last two tools. **F1** shows coordinates and hints.

### Sculpting

Start with **Sculpt** or press the middle mouse button. Hold left to
cut a tunnel, which turns with your view. Hold right to pull on the
connected surface of the ground or a cliff. Once a ledge stands clear of
the wall, its free end follows the crosshair in a rounded curve: rest on
it and it comes towards you, look to the side and it bends, look at the
ground below and it arches down and joins it. A ring marks the free end.
Press again on the end to go on from there. The new surface takes its
material from the ground.
Shift + right steers straight down, or grows the underside of a lip.
Scroll for a wider or narrower stroke.
The soft clay sound follows each stroke. The surface moves without
a burst of dust or loose chips.
For volume-preserving work, switch to Earthshift.

Press **B** to open the side drawer. Click a tool to equip it, or
hover and press 1–9 to pin it to the strip on the right. Press the
same number again to unpin it. B or Escape closes the drawer.

The starting belt holds Sculpt, Earthshift, Wood axe, Glowstone, Water
jet, Sapling, Footbridge, Skiff and Lantern in that order.

### Construction brush

Press **Shift+B** to toggle the brush. Left click digs, right click places material, and the wheel changes material. Use the number keys for direct selection.

### Snow

In the snow belt, flakes fall for the first 55 seconds of each 150-second cycle.
Snow stays on exposed surfaces after the shower, starts melting at 68
seconds and clears by 120. The cycle pauses with the game. Cover is visual.
It leaves the solid grid, water volume and footing unchanged.

Press **F12** in any scene to try a shorter local shower. It stops after
23 seconds and melts away by 45 seconds. Press again for a ten-second
thaw or once more to restore regional weather immediately. The test
also ends on its own. On slow frames the game emits fewer flakes while
the ground continues to accumulate and melt at the same rate.

### Field tools

| Tool | Use |
| --- | --- |
| Earthshift | Left moves soil out to the rim. Right pulls it in. Roll the wheel for a 20–100 cm radius. Obstructed plants and water limit the move. |
| Grader | Left redistributes high spots into low ones. Right makes a finer pass. |
| Path | Left lays a trail. Right restores turf. Roll the wheel to set the width. |
| Wildflowers / Sapling | Roll to choose a species. Left plants a cluster or tree. Right plants a single bloom or spruce. |
| Wood axe | Click or hold to chop. Each blow widens the notch a little and bares the pale wood inside, and the trunk splinters once too little wood is left. Right swings harder but slower. Logs, boats and other loose timber break the same way. |
| Lantern | Left builds a post. Right sets a small light. |
| Footbridge | Left click two banks up to 18 m apart. Roll to switch rails. Right cancels. Undo removes the entire span. |
| Tow rope | Left attaches to a loose body. Roll to reel in or pay out. The line sags, drapes over the ground and pulls taut. Right releases it. |
| Grapple | On foot, aim at a ledge and left click. Release with right click or jump. |
| Waystone | Left remembers your position. Right returns there if clear. |

Under **Selection**, copy a marked box and preview its rotation and mirror
before placing it. **My plans** holds eight copies in `saves/plans` shared
by worlds at the same resolution. Replacing a model needs a second click.
World saves keep the player pose, belt, field settings, return point and
boat seat. A temporary clipboard is separate from the save.

The default voxel is 1.25 cm. Saves are separate per resolution. Use `--res 4` to reopen 2.5 cm worlds. Other options include `--res 1` (10 cm) and `--res 2` (5 cm); the demo tools below accept it too. `--scale 0.67` traces at two thirds of the window size and upscales over time. New installations start at native resolution. Use `--native` to override a saved scale on startup. Auto in Display targets 60 FPS and keeps at least 75% of each dimension. A lower fixed scale remains available. The game starts in borderless fullscreen (F11 or `--windowed` for a window). The determinism example defaults to 10 cm. Physics uses 10 cm colliders. Water groups 10 cm subcells into 20 cm flow cells. Use the startup example to time generation locally.

## Exploring and building

### Fill a well and release the water

Choose **G → Workshop → Water jet**. Aim at the floor inside
a hole. Hold right mouse to pour, or Shift + right mouse over water to
drain. The marker follows the surface and turns gold when draining. Each
pulse transfers up to 1,024 litres. The counter reports the actual amount.
Left mouse fires the narrow jet. Pumping is recorded and is not undoable.

### Launch a skiff or a custom build

Choose **G → Skiff**. Aim at clear water at
least 40 cm deep. The wheel turns the launch guide. Left click launches
and boards a boat. W/S row, A/D steer, Space brakes and the wheel zooms.
E or right click leaves the boat. Aim at an existing floating build and
click with Skiff to board it. To launch a copy, use Stamp and right click.
Its materials determine its mass. Undo applies only to fixed stamps.

With **Workshop → Blast**, aim at a loose build. The gold rectangle follows
its local cross section. Right click cuts through that section, removing
one voxel layer. Each surviving piece moves and floats independently.
Left click blasts the nearest build or terrain. A cut on a moving build
cannot be undone.

## Creating a world

Choose a landscape and seed from the terminal.

```sh
cargo run --release -p papinvox-demo -- --scene alpine --seed 42
cargo run --release -p papinvox-demo -- --scene vale
cargo run --release -p papinvox-demo -- --scene wildwood
cargo run --release -p papinvox-demo -- --scene highlands --seed 42
cargo run --release -p papinvox-demo -- --scene gorge
cargo run --release -p papinvox-demo -- --scene valley
cargo run --release -p papinvox-demo -- --seed 42
```

The original valley with seed 1337 uses the existing saves folder.
Other worlds use separate folders under `saves/<scene>-<seed>-r<res>`
(0 for valley, 6 for highlands, 7 for gorge, 8 for Wildwood, 9 for Silver Vale). To revisit one, start with the same
landscape, seed and resolution, then open Saves or press F9 to load the quick save.

## Controls

| Input | Action |
| --- | --- |
| Esc | Open the world menu, or resume play. Built-in actions can be changed on the Controls page (Bindings); they are the defaults. |
| Tab | Choose a finished object, including the glowing crystal, lantern, skiff or footbridge |
| G / R | Open field tools / return to the previous tool |
| ` (left of 1) | Cycle through available tools. Shift reverses the order. |
| Workshop → Fire / Water jet | Fire ignites. Water sprays with left, fills with right and drains with Shift + right |
| Workshop → Box select | Left and right click mark opposite corners, the wheel raises or lowers the top. Copying or cutting equips Stamp: left click fixes the copy, right click drops it as a body, the wheel turns it. |
| Selection | Copy, cut or delete the marked box (at most 2 m cubed at 1.25 cm), turn or mirror the copy |
| Settings → Display | Toggle fullscreen, choose a fixed trace size or Auto, set the field of view and look speed |
| WASD | Walk (hold Shift to run) |
| Space | Jump (swim up in deep water) |
| C / Ctrl | Crouch |
| E | Pick up the loose piece under the crosshair, or lift a whole object out of the world (a flower, a mushroom, a stump, a bush) / drop it (while held: left click throws, wheel moves it nearer / further) |
| Q | Break the whole object under the crosshair (a flower, a log, a bush) and nothing around it |
| F | Free camera (WASD, Space / C up / down) or back on foot |
| Left / right mouse | With Sculpt, hold to dig into a surface or extend it towards you |
| Shift + right mouse | Grow down from a ledge |
| B | Open or close the tool drawer |
| Shift+B | Equip the construction brush or return to the previous tool |
| Middle mouse | Sample a material with the construction brush or return to Sculpt with other tools |
| Backspace | Blast at the crosshair (1 m) |
| Ctrl + left / right mouse | Mark the two corners of a box to copy |
| Copy / Cut (Mark a box panel) | Copy or cut the marked box; the Stamp tool then places it on the surface under the crosshair (wheel or `]` turns it, `[` mirrors it) |
| Delete | Delete the marked box |
| 0 or Ctrl+F | Set fire to what is under the crosshair |
| 1–9 | Choose a building part with Build or equip a pinned tool or object otherwise |
| Wheel or `[` `]` | Change sculpt radius from 10 to 80 cm |
| Ctrl+Z / Ctrl+Y | Undo the last edit / bring it back (a shape is one step) |
| K | Support check on placement (blocks placed in mid-air fall) |
| T / Y | Time of day: half an hour back / on |
| U | Let the day run (ten minutes a day) / stop the clock |
| I | Clouds: none, few, many, overcast |
| X | Rain: none, drizzle, rain, downpour |
| Z | Light from glowing blocks on / off |
| F1–F4, F6 | Shaded · ray-step heatmap · normals · depth · surface colour (albedo); F1 toggles the key list and persistent brush details. With these hidden, changing the brush briefly displays its details |
| M | Appearance recipes on / off (catalog colours) |
| O / H / L / J / N / V | Ambient occlusion / temporal anti-aliasing / distant filtering / light shafts / bloom / vsync. Shadows and resolution are in Settings → Display. |
| F5 / F9 | Quick save / load (`saves/quick.vxs`); named saves and autosaves are on the menu's Saves page |
| F10 | Show frame times, output and trace sizes, position, upload bytes and body counts |
| F11 | Toggle borderless fullscreen on the current monitor |
| F12 | Local snow shower, early thaw, regional weather |
| Gamepad | Sticks walk and look, RT / LT dig and build, A jump, B crouch, Y fly, X pick up, D-pad left break whole, bumpers adjust the tool, Start pause |
| P | Print counters to the console |

## Importing a Blender object

Open a saved Blender scene as editable voxels, or select one mesh by name.

```sh
cargo run --release -p papinvox-demo -- --import "bench.blend"
cargo run --release -p papinvox-demo -- --import "bench.blend" --object "Seat"
cargo run --release -p papinvox-demo -- --import "bench.obj" --at 30 14 32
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
Games can load the same geometry with `papinvox_core::mesh::import_obj`.

## Tools and benchmarks

```sh
cargo run --release -p papinvox-demo -- --weather-shot output/snow     # snow belt and weather timings. Add --native for 1080p
cargo run --release -p papinvox-demo -- --bench                       # fixed camera path at 1920×1080, frame-time stats and CSV
cargo run --release -p papinvox-demo -- --play --live                 # selected landscape, window tick budget, dynamic resolution and dropped time
cargo run --release -p papinvox-demo -- --play --live --native        # same route, fixed 1920 x 1080
cargo run --release -p papinvox-demo -- --play                        # fixed-scale stress test on the original landscape. Walk from a meadow
                                                                      # into the woods, turn, dig, cut a tree, walk away and back; frame times,
                                                                      # GPU passes, slowest tick and input-to-screen latency per phase
                                                                      # (--record DIR also writes every third frame; VOX_SHAFTS=0 / VOX_BLOOM=0 run it without light shafts / bloom)
                                                                      # (VOX_BENCH_ROWS="near water,full" runs only matching rows)
cargo run --release -p papinvox-demo -- --shot shots                  # render the screenshot set offscreen
cargo run --release -p papinvox-demo -- --vista vista                # stills of the near and far country (--views "name:east,south,up,yaw,pitch ...", metres from the start)
cargo run --release -p papinvox-demo -- --surface-shot shots          # close views of stone, dirt, sandstone and bricks with their GPU time (--looks FILE as below)
cargo run --release -p papinvox-demo -- --material-shot shots         # every solid material as a rough block, four to a picture (--looks FILE tries other recipes)
                                                                      # (VOX_SHOTS=flora renders only the overview and the plant close-ups)
cargo run --release -p papinvox-demo -- --scene forest                # the forest scene (--shot DIR --scene forest: its stills and timings)
cargo run --release -p papinvox-demo -- --shot shots --scene shafts   # the woods against a low and a high sun, light shafts on and off, with timings
cargo run --release -p papinvox-demo -- --shot shots --scene look     # the same views of woods and meadow for comparing light and colour, with timings
cargo run --release -p papinvox-demo -- --shot shots --scene trees    # a row of tree specimens, with and without leaves (--scene trees: walk among them)
cargo run --release -p papinvox-demo -- --tool-shot shots --only axe # the axe, boat, line or sculpt scene
cargo run --release -p papinvox-demo -- --shot shots --scene terrain  # four seeds from above and from the bridge, without and with plants
cargo run --release -p papinvox-demo -- --looks my_looks.txt          # use another recipe file (default crates/papinvox-render/assets/looks.txt), reloaded on save
cargo run --release -p papinvox-core --example determinism            # GPU-free simulation, three runs, digests compared
cargo run --release -p papinvox-core --example determinism -- --scenario river     # water load scenario
cargo run --release -p papinvox-core --example determinism -- --checkpoint-at 300  # save mid-run, load, compare with the uninterrupted run
cargo run --release -p papinvox-demo -- --scene acceptance            # small test scene: a dam opens, a walkway's post is cut, the plank drifts (--free: no script)
cargo test --release --workspace                                      # GPU tests are skipped when no adapter is available
```
