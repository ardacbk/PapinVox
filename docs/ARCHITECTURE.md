# Architecture

PapinVox is a voxel engine where the world is the only geometry: there are no
meshes. The CPU owns the world and simulates it at a fixed 60 Hz. The GPU
keeps a mirror of it and draws it by tracing rays straight through the voxel
grid.

## Crates

```
papinvox-core     world, generator, simulation, physics, water, support, saves    (no GPU)
   ↑
papinvox-render   wgpu compute renderer: trace, TAA, particles, grass, bloom      (GPU)
   ↑
papinvox-app      window, input, frame loop, built-in controls, the Game trait
   ↑
your game         a crate that implements papinvox_app::Game

papinvox-demo     the full showcase, a game on papinvox-app (also the benchmark,
                  screenshot and scripted play tool)
```

`papinvox-core` never depends on the GPU, so the simulation can run headless (on a
server, in tests, in the `determinism` replay example).

Each crate keeps what it embeds: `papinvox-core/assets/` holds the forest model,
`papinvox-render/assets/` the default appearance recipes, and the shaders are in
`papinvox-render/src/shaders/`.

## The world

- A **cell** is the smallest unit. Its size is set once per process with
  `papinvox_core::set_res(r)`: `r` cells per 10 cm (1 = 10 cm, 2 = 5 cm,
  4 = 2.5 cm, 8 = 1.25 cm).
- Cells are stored in **bricks** of 8³ and bricks in **chunks** of 32³
  (`world.rs`). A brick is empty, uniform (one material) or mixed. Mixed bricks
  use a packed format: an occupancy mask, a palette and variable-width indices
  (`packed.rs`).
- `World::snapshot` shares the chunk directory with support workers. A write
  copies the directory if shared, then only the affected tables and chunks.
  A table holds groups of 4 × 4 × 4 adjacent chunks. The 1,024 tables are
  selected by a spatial hash, including for negative coordinates.
- Worlds share chunks too (`World::shared_chunk`, `World::insert_shared_chunk`):
  the land loaded into the simulation, the window drawn round the eye and the
  windows made after it hold the same allocation until one of them is written.
  Chunks of a single material are one allocation each time
  (`Chunk::shared`), so the rock inside a mountain takes a table entry per
  chunk and no more.
- A cell holds a `MaterialId`. The material catalog (`material.rs`) says what
  each id is: density, friction, whether it stops rays, whether it is foliage.
  Ids are stable keys and the built-in catalog (ids below 64) only grows.
  Games register their own materials at start-up (`material::register`,
  ids from 64 up); checkpoints store the registered keys and refuse to load
  when a key is missing or has another id.
- The landscape has no edge. Its generated box is loaded whole; past it,
  `stream.rs` loads columns of chunks (from the seeded far terrain) into the
  same `World` round the focus (`Command::Focus`, sent by the app as the
  player moves) and round every body, and lets go of columns that are again
  exactly as generated (no changed chunk, water as seeded). Columns ahead
  are generated on background threads; which columns are loaded depends only
  on the commands, so the run stays deterministic. The simulation shares
  immutable generated chunks with the column cache. A first edit takes a
  private copy. A change of focus reuses the distance order of the last
  search. The next batch can warm before its publication tick, with
  `Sim::step_ready` reporting when to advance. Edits, water, fire,
  bodies and saves therefore work the same everywhere. Distant rendering
  builds nested voxel windows around the camera in the background as it
  travels. Both use the same exterior
  tree positions, species stands, and terraced rock outcrops. Checkpoints
  store the simulated area. Background builds use half the available CPU
  threads (rounded up) and retire the previous CPU window off the frame
  thread. Blocking offline builds can use every available thread.

## The simulation

`Sim` (`sim.rs`) advances in ticks of 1/60 s. Everything that changes the
world arrives as a `Command` (edit, undo, push, hold, throw) tagged with the
tick it applies in. One tick runs, in order:

1. **Edits.** Commands are applied. Each edit records what it changed, so undo
   can revert it.
2. **Structural support** (`support.rs`). After an edit, a search from the
   changed cells finds parts that no longer reach the ground. The search gets
   a fixed amount of work per tick, so a large cut never stalls a frame. Parts
   that come loose become bodies. A fragment up to the volume of a 10 cm
   cube crumbles into particles. Foliage and embers can crumble up to the
   volume of a 20 cm cube. A single wood or stone cell in a larger clump
   keeps it in the rigid body solver.
   On fine grids the structural walk follows connected runs within brick
   rows. A detached frame takes the foliage closest to it within a 2 m
   reach. The two leaf-distance searches advance six-neighbour fronts in
   4³-cell bit masks. Ties go to the falling frame.
   `Command::Object` takes a whole object out at once (`object.rs`: the
   touching cells of one family, such as a flower or a log), as a body or
   removed.
3. **Water** (`water.rs`, `water/cascade.rs`). A 20 cm volume cell has
   eight 10 cm subcells. Solid planes on the fine grid also seal faces.
   Each unit is 1/64 of a litre. Gravity advances water from the bottom
   up at 30 Hz, reusing the space that the downstream parcel just freed.
   Free streams carry vertical momentum. Each column of occupied world
   voxels in the stream tests the first moving face it reaches and
   transfers a share of the parcel's impulse there. From revision 12,
   the same mask of open voxels allocates the visible water and the
   incident mass at a partial opening. Submerged cells exchange
   buoyancy and drag with the surrounding current.
   `Command::Pump` adds or removes water at a port. `Command::Transfer`
   moves only the volume available at both ports in one operation.
   The outlet layer limits the delivery head. Airborne water remains in
   the volume balance until it lands in a reachable cell.
   From revision 13 a four-litre spray samples a 10 cm disk on the
   solid grid. The axial parcel and opposite pairs carry the full
   volume. Each follows its own arc, cools the face it reaches and
   delivers only its share of momentum. If the expected surface moves,
   the jet keeps flying. A splash returns to the volume grid at launch
   height, keeping the mass it borrowed inside the simulated region.
   Older replays retain one ray.
   From revision 16, water with nothing under it leaves the grid as
   parcels of at most eight per cell. Each has its own velocity: the
   head over the outlet and the speed the water ran at. On a body a
   parcel takes the velocity of the face it meets, runs off or comes
   back, and the body gets the momentum the parcel lost. A parcel
   settles on a floor that holds water, spreads once on hard ground
   and throws a quarter of itself up out of deep water. The level in
   a vessel follows in two sideways passes a step. Water pushed into
   a full cell under an open column lifts the top of that column, no
   higher than the level it is pushed from, and a cell gives up to
   half of itself through a face. Open water is written with the
   height of each fine column read off the levels at the corners of
   its cell, so a surface slopes instead of stepping, and water lying
   on a floor spreads no thinner than one row. `spin::slices` cuts the passes of a
   tick to what 2048 awake bodies need in all.
4. **Rigid bodies** (`physics.rs`, `body.rs`). Loose parts are voxel bodies
   simulated with Rapier (enhanced determinism). Colliders use a 10 cm
   grid at every resolution. From revision 12 a sheet thinner than a
   grid cell uses a majority of its own thickness for contact coverage.
   A grip solves for the effective mass at the
   picked point, including its angular response about the centre of mass.
   Ball joints connected to a support dissipate swing. A free assembly
   retains its linear momentum.

`Command::Join` attaches two points. A slider's length is the travel
on each side of its neutral position in world cells. A spring's length
is the distance between its ends at rest. `Command::Drive` can centre a
slider or tune a spring with `Drive::Elastic` (N/m and N s/m). A
`Drive::Motor` on a hinge takes rad/s and a torque limit in N m, on a
slider m/s and a force limit in N. Speed is that of the second end
relative to the first. Zero target speed applies the brake.

From simulation revision 11, a shaft with a fixed pivot turns freely
against an axial support. The pivot already supplies that reaction.
Contacts with side stops and moving bodies still act. Rails, springs
and shafts use a tighter sleep threshold than loose debris, and a
drive commanded to move stays awake. `Joint::load` reports the mean
reaction force in N even for unbreakable joints.

From revision 14, ropes and ball joints keep their slow motion at
a reversal. When the suspension changes, the solver follows the
attachment arms and cord lengths out from each support. A load
must stay within one contact tolerance for at least half the
estimated pendulum period to sleep. A taut cord also resists turning
at the ends. The reaction at each pin is an opposite impulse at the
same point on the other body. This dissipates energy while preserving
the linear and angular momentum of a free pair. A slack cord exerts
no such resistance.

From revision 15 the solver integrates the change in angular
velocity in principal axes. The midpoint step matches the rotation
used by the impulse solver. On a fixed shaft the bearing carries
the perpendicular gyroscopic moment. Removing the joint restores
free precession. The terrain mirror includes the swept bounds of
each turning body. The rotational speed of the fastest corner and
the angular speed divide the tick into up to 32 collision passes.
The targets per pass are one collision cell of arc and 30 degrees.
Spring and joint loads
use the impulse accumulated over the full tick.

For each pair the strongest closing contact in the tick supplies
the impact energy. The solver records both witnesses in local
cell coordinates, so each surface can move and turn before the
fracture pass. The normal inverse mass includes the turning arm
on both bodies. If terrain yields, an impulse at the contact
restores the residual normal speed after accounting for work
spent on fracture and motion left by the collision solver.
The recorded contacts survive removal of the original colliders.

A contact spanning an opening can have its centroid in air.
In that case the greatest normal impulse supplies a witness on
the rim. A broad face bearing on brittle ground can shear off
a flake. Project the opposing solid voxels onto the exposed
surface and include one crack along the edge of the loaded area.
The cost accounts for the new faces cut through solid material,
including the back of a supported flake. The flake comes loose
only if the work left after crushing can pay for those faces.

The narrow phase keeps stationary contact patches. When it needs
fresh contacts, it computes the witnesses from both current poses
and orders them by position and normal. Separate voxel faces keep
their own contacts. The order of the terrain chunks in the spatial
index can change on load without reordering the forces on a body.

`Damage::natural` resolves a directed impact on the material grid.
Indentation work depends on hardness. The spread of the contact patch
distributes the load on fibres. A concentrated blow splits wood along
its grain. The glass solver finds the local sheet normal and follows
connected glass columns for radial cracks and rings. Stone parts into
chunks and masonry along courses.

From simulation revision 12, impact fronts start on opposite sides of
the contact. They follow face-connected material from that surface.
An air gap arrests a crack even if the next piece is within reach.
Stone's crack front consumes work per area, modelled with a 1 cm
process zone independent of voxel size. A transverse load bends the
wood between adjacent splits. Where both cuts reach through the board
the bundle can tear free as a solid splinter. Older recordings use
their original reach, impact normals and fibre response.
A `Command::Crosscut` removes a local slice through the longest dimension
of a moving build. It targets a body id and local hit cell, so the cut
stays aligned with the build. When two pieces separate, they receive
opposite impulses proportional to the reduced mass.

A small cut into a large body keeps the surviving piece in its local frame.
The body subtracts the removed material from its mass moments and reports
the changed local box with its previous shape revision. Physics updates the
10 cm collider cells in that box and the renderer repacks the affected
bricks. A consumer that missed a revision rebuilds from the full shape.

The walking player (`player.rs`) is moved by the app between ticks. It
collides with cells and bodies, climbs steps up to 30 cm and slopes up to 50°,
and passes through foliage.

**Determinism.** Given the same seed and the same commands, a run ends in the
same state, bit for bit, on every machine. `Sim::digest` hashes the state;
the `determinism` example replays a session three times and compares digests, and
CI runs it on every push. This is what makes replays, saves made from a
command log, and future lockstep multiplayer possible. The rules that keep it
true are in [CONTRIBUTING.md](../CONTRIBUTING.md).

## Generation

`gen.rs` builds the world from `GenParams` (seed, size, voxel size, scene).
The landscape is a pure function of the seed and the chunk coordinates:
chunk columns are generated in parallel and inserted in a fixed order.
Plants (`flora.rs`) are made of shapes (tapered limbs, ragged blobs, boxes)
placed in 10 cm units, so the same landscape comes out at every voxel size.
Each chunk draws only the shapes that reach it.

Generator v13 adds `Scene::Alpine`, the demo's default landscape. It starts
on the meadow terraces of the Vale, and `FarLand` raises mountains round
them (`alpine.rs`). Massifs and long rounded crests give the large forms.
Gullies are stripes that follow the slope, six sets from 340 m down, each
bent along the ones before it, so side gullies join the main ones. They
need no simulation, and every column stays a function of seed and place.
The valley floor is measured from the river's course without its small
bends, which would otherwise repeat as furrows all the way up the walls.
Slope and height choose turf, earth, rock or snow. The woods are conifers
and green broadleaf trees that thin out towards 120 m.

Generator v11 adds `Scene::Vale`. It uses
broader folds, gentler river banks and more open ground around the landing.
All terrain queries, including the map and far land, interpolate the same
seeded 10 cm height lattice. A column samples each node once and evaluates
the height and slope at full voxel resolution. The snow belt belongs to
the demo and renderer. It makes no changes to the generated material ids.

Generator v10 adds `Scene::Wildwood`. The
stream alternates between pools and shallow runs. Warped rock outcrops
divide the woodland into passages. Broadleaf crowns grow narrower in
dense stands to avoid welding adjacent trees together. The same woodland
continues across all four edges. Sand stays under water, with grass on
open uplands and stone on steep faces. Generators v7
through v9 keep their original terrain and vegetation.

Support rule 5 uses the woody skeleton for contacts on mixed bodies.
Leaves still contribute to rendering, edits, mass and buoyancy. Isolated
foliage retains its own collider. Earlier checkpoints keep the previous
contact rules. The window loop polls `Sim::step_ready` before each
tick so the camera can keep drawing during a long background build.
The headless runner still blocks at the same publication tick.

Generator v9 adds `Scene::Gorge`. A winding
beach leads up to a second, steeper rise on each bank. Both use the same
world coordinates in the initial box and streamed land.
The v7 and v8 scenes keep their generation rules and checkpoints.

Generator v8 adds `Scene::Highlands`. Its shelves and lake basins use
warped world coordinates in decimetres. The initial terrain, streamed
columns and distant levels share the height function.
Generation workers claim the next available column, then sort by input
index before insertion. A clipped leaf only needs spans between the
requested box and its centre, since every step moves one cell towards it.

Any `World` can be used instead: `World::with_chunks` and `World::fill_box`
build one in code, and `vox.rs` loads MagicaVoxel models.

A game's own terrain is a `Generator` (key, version, chunk from
`GenParams` and chunk coordinates). `register_generator` gives it a
`Scene::Custom` slot; `generate_world` and `generate_chunks` then make its
chunks in parallel like the built-in scenes. Saves store the generator's key
and version rather than the slot, and refuse a version that differs.
`chunk_from_fn` asks once per brick whether it is uniform (air above the
ground, plain rock) and hands what it worked out to the per-cell function.

For structures crossing chunk boundaries, implement `Generator::decorations`.
Return a list of `(EditShape, MaterialId)` pairs in global cells from the
seed and parameters. The engine groups these by chunk and draws them in
list order over the base terrain. A later shape replaces an earlier one,
including when its material is air. Regenerating a single chunk on load
applies the same list. Bump the custom generator's version when changing it.

`prefab.rs` copies boxes of cells out of the world (`Prefab::extract`), turns
and mirrors them and writes `.vxp` files with material keys.
`Command::Stamp` writes one back; `Command::Explode` blows cells out by their
material's `hardness` and throws nearby bodies (`Physics::blast`). Both are
undoable commands in the replay log.

`Command::Launch` releases the solid cells of a prefab as one moving
body. It records the prefab runs and drop position in the replay.
`Sim::can_launch` checks the target cells and excludes intersecting body
bounds. Water is allowed. Each immersed sample contributes buoyancy and
drag relative to the local current. The drag rate grows with relative
speed up to a cap, so a fast entry slows down more than a gentle drift.
Search revision 4 stores these physics rules in new checkpoints and
replays. Earlier revisions retain linear drag and the original 10 cm
fragment threshold for every material.

`fire.rs` tracks the expiry tick of each burning 10 cm block.
`Command::Ignite` lights fuel and every sixth tick a deterministic
spread step chars or consumes cells. Removal triggers the same support
search as digging. A detached block keeps its remaining burn time in
the moving body's pattern frame. Water on an exposed face or a jet
hitting the fuel quenches it and emits steam. Format 17 checkpoints
include moving fuel, falling water speeds and joint drives and loads.
These behaviours first appeared in simulation revision 10.
The land made from parameters can be kept on disk between starts
(`cache.rs`: chunks as in saves, LZ4-compressed, checksummed). The app's
`land_cache` keeps the world and the first view's coarse levels in the
system cache folder (`PAPINVOX_CACHE` names another, `0` turns it off),
at most 400 MiB, the least recently used cache files going first. Oversized
entries are skipped. The key includes registered material keys, the custom
generator's key and version when present,
the parameters, the generator, catalog and save format versions and the
build of the program (its length and time). A mismatch or a damaged
revision, chunk table or level window causes regeneration. Cache formats
are independent of checkpoint formats.

## Saves

A save (`save.rs`) is a checkpoint of one finished tick: the generator
parameters, the chunks that differ from what the generator makes (also past
the generated box), the loaded land past the box (format 12), the water,
the bodies and any support searches still in progress. Loading regenerates the
untouched chunks from the seed. A world built in code (scene kind `Stored`)
has no generator, so all its chunks are written. Saves carry the format,
generator and catalog versions and refuse, with a message, what they cannot
read.

Format 18 keeps the solver translation in metres alongside the
position in world cells. Converting to cells and back can lose
one unit in the last place. On a tipping body even that small
change in the initial pose can move a later fracture. Public
edits of the cell position take precedence. Older saves rebuild
the translation from cells. The file does not preserve internal
solver history, so continuing after a load can still give small
differences in motion.

## Rendering

`papinvox-render` keeps a GPU copy of the grid (`raycast::GpuGrid`): a two-level
index (groups of 4³ bricks, then bricks) and a pool of packed bricks. After
each tick only the bricks that changed are uploaded. Bricks with the same
packed words use one record. The table that finds a record by its content
takes 17 bytes each, as the words themselves are compared in the pool.

During initial grid construction, workers pack and hash records in buffers
per Z slab. Merging slabs in order keeps the pool layout reproducible.
Run `cargo run --release -p papinvox-core --example startup` to time world
generation and three grid builds at 2.5 cm and compare their hashes.

A frame:

`Renderer` (`renderer.rs`) owns the buffers and runs the passes; each pass
or resource with some logic of its own has a module beside it (`taa.rs`,
`reflect.rs` for reflections and the sun map, `ripples.rs`, `lights.rs`,
`bodies.rs`, `palette.rs`, `sky.rs`).

1. **Trace** (`shaders/trace.wgsl`). One compute thread per pixel walks the grid with
   a DDA, skipping empty groups and bricks in large steps, and inside a
   brick the empty quarters its occupancy mask shows. Before it, one
   beam per tile (`main_beam`, 8 × 8 at 600–1399 lines, 16 × 16 above that,
   disabled below 600 lines)
   walks the fine grid and each coarse level, crossing a group or brick
   only when the box around its way through it, widened by the tile's
   spread at that distance, overlaps nothing; the tile's rays start
   where it stopped, with the same hits. This walk
   (`main_hit`) stores the hit and its face's ambient occlusion per pixel;
   a second dispatch (`main`) shades it, so the walk does not carry the
   registers of the shading's own rays. It shades with
   per-face lighting, ambient occlusion and a sun shadow ray, looks up the
   material's appearance recipe, and handles water (absorption,
   screen-space refraction and reflections, caustics), bodies (through a BVH rebuilt every
   frame) and the sunlit haze with light shafts. Where a cell is smaller than
   a pixel, shading switches to a pre-filtered surface so the distance does
   not shimmer. Nearby solid faces keep their geometric normals. The
   shipped recipes sample voxel centres and use discrete colour bands
   for rock, wood and foliage. Stepped rock banks share incident light
   across neighbouring treads. Submerged terrain blends toward the
   filtered normal with depth along the view ray.
2. **TAA** (`shaders/taa.wgsl`). Each jittered trace sample contributes to a
   fixed output pixel. Reprojection uses the output pixel centre. The alpha
   channel carries log ray distance so the resolve can drop stale colour
   where camera motion uncovers a surface. History survives a change in
   internal render scale. Resizing the output or cutting the camera resets it.
3. **Effects** (`shaders/effects.wgsl`, `shaders/particles.wgsl`). Particles
   (spray, foam, bubbles, chips, raindrops) and grass blades live entirely on
   the GPU except for airborne water with simulated mass. Its cubes
   sample the swept arcs afresh each frame. A moving obstacle can stop
   a parcel early, and only a deposit into water creates a landing ring.
   The ripple field steps at 60 Hz. Impacts wait in world
   coordinates between steps so a fast display cannot drop them. A
   moving, partly submerged body emits a crest and trough on each wet
   side. A fast entry adds spray jets, foam and rising bubbles. The
   surface shader uses the wave slope for refraction and broken foam.
   These effects do not change the water volume or the body's motion.
   The grass scan visits exposed roots down each column, including
   ground beneath overhangs. It appends only new or invalidated roots to
   a lighting list after the live particle indices. A second compute
   dispatch traces their sun and sky rays together, then writes the draw
   records and single-root cache before the indirect draws. Both lists
   share the blade capacity. Stacked roots bypass cache reuse.
4. **Bloom and tone mapping** (`shaders/bloom.wgsl`, `shaders/blit.wgsl`).

**Material coordinates.** Recipes can sample `surface` at the precise hit
point and use `face` for its local normal. They share the fixed material
frame of `cell`, so wood grain follows a spinning or split plank.

The built-in timber, posts and beams use discrete cell coordinates.
`flecks` supplies small, filtered colour accents. At the transition to a
coarser grid, joinery keeps its fine material coordinates on the visible
face. The screen footprint controls how much grain remains visible.

**Construction preview.** Games can register a per-world BuildTool. The tool projects disjoint boxes with Blueprint for the depth-aware preview pass. The renderer evaluates material recipes inside the projected rectangle. Persistent edits use ordinary commands. A stamp writes non-empty row spans and multiple placements can share an immutable prefab and an undo group.

**Snow.** `FrameSettings::snow` supplies coverage, local intensity and
the belt offset. Exposed surfaces gather a mottled coat. The vertical
column above each receiving voxel determines shelter. Grass caches the
same test at its root independently of sun visibility. GPU flakes use
a fixed volume around the camera and share the effects pool. The demo
scales emission with frame time and drives the cycle from the tick count.
A local trial expires automatically and is cleared on load.

**Wind sway and highlight.** Near grass blades use up to three boxes.
`vs_grass` shifts each box sideways as a unit, keeping faces square. The primary trace bends exposed foliage faces inward in the wind,
in the box and on the near land past it alike, and holds them still where a
cell is a pixel or less (a sway of part of a pixel only flickers).
Faces adjoining solid cells stay connected across voxel and brick boundaries.
Shading and shadow rays use the original face position. The object under the crosshair is outlined from a
bitmask over its bounding box (binding 27, `FrameSettings::highlight`),
uploaded only when the object changes; a loose piece is tinted by its body
index instead.

**Diffuse skylight.** With shadows enabled, a compute pass samples the visible
surface on 90 rows of probes from 720p up (every eight internal pixels at
720p, twelve at 1080p; every four below 720p). An integer voxel-column
walk checks the sky overhead, skipping empty and transmissive groups and
bricks. A separate vertical ray checks loose objects. Beneath a roof, four
inclined rays look for openings. Each 8 × 8 probe tile locates its
receivers once, borrows the camera hit buffer for scratch space before
the primary trace and evaluates the four
directions in parallel. Where a probe meets about the same
surface as in the last frame, only one of the four is traced again, in
turn, and the others are kept.
Diffuse sky rays pass through foliage, which still casts direct sun shadows.
A small neutral ambient term keeps enclosed surfaces readable.
Probe positions stay fixed through the temporal jitter cycle. The trace
interpolates the results by screen position and surface depth. Where a thin
surface falls between probes, it checks overhead cover at the hit itself.
Edits and moving bodies affect the next frame. Glowing materials supply
local light even in a sealed room with bloom disabled.

**Ground shadows and sun shafts.** Depths in the scrolling sun map share
a world-space basis. Horizontal terrain faces filter four depth comparisons
against the receiver plane. Grass near the receiver shares its sun visibility.
Moving bodies still occlude the terrain through a separate ray test.
A camera ray first tests the body hierarchy and uses its closest hit to
bound the terrain walk. Terrain wins ties. Water in front of a moving
object still contributes to the view. Moving faces sample static sun
depths in world space before testing shadows from other moving geometry.
Camera movement traces newly visible strips. A moving sun uses exact ground
shadow rays, while shafts retain their projection until the map refreshes.
Terrain edits refresh the sun rays crossing the edited bricks before the
same frame is shaded. Large regions use exact ground rays during a banded
refresh. The map's rays cross the land past the editable grid too, so a hill
out there shades the ground, the leaves and the haze; when that land is
replaced round the eye, the old texels serve until the bands have passed.
Blockers over 40 m off blur the edge of their shadow over the width of twelve
samples. Light through leaves averages the crown's thickness over eight
of those samples. A second channel keeps the first blocker that is no leaf, at half the
resolution: distant crowns read from it whether wood or ground shades them. Loose-body edits leave the static sun map intact.
Shadow sampling uses a fixed noise pattern when temporal accumulation is disabled.

**Falling leaves.** The runtime samples upward near the eye for exposed
foliage, then hands the source colour and wind velocity to the particle
system. Leaves flutter, shrink near the end of their lifetime and disappear
on contact with terrain or water. They use the visual effects budget.

**Light from glowing cells.** A material with `light` set is a light source.
`GpuGrid` keeps one `BrickLight` per brick that holds glowing cells (centre,
extent, mean radiance, cell count; `papinvox-core/src/lights.rs`), updated with
the brick uploads; bodies get theirs per 8³ block. `lights.rs` in the renderer
gives each light a reach and lists the lights that reach each cell of a 2 m
grid, keeping the strongest 24 there. A shaded point reads its grid cell,
picks one light in proportion to what it would receive from each, and traces
one shadow ray to a random point on it, weighted so the temporal blend
averages to the right amount. Faint picks skip the shadow ray. The grid
covers the box and the near land past it (`Renderer::set_near_lights` adds
the near window's lights; its corner is `Params::lights_o`); past the box the
shadow ray is traced through the drawn land.

**Flames.** `GpuGrid::light_sources` expands each burning brick into
solid fuel boxes. The brick scan packs horizontal runs of the same
material across rows and layers, excluding cells in contact with water.
A gap between coals stays empty even when both coals belong to one
brick. An edit that moves fuel within the same bounds invalidates the
cached sources. Body uploads use the same packing in local coordinates.
Steady light from a lamp beside the fuel stays separate.
The light, ambient sound and smoke budgets can group adjacent sources.
The grouping pass indexes each cluster by a point it always contains,
the centre of its first fuel box. A height sweep and a search of nearby
horizontal bins find all possible neighbours, even in a large fire.

Up to 32 boxes of the same kind in one brick travel together. Their
inclusive corners need three bits per axis. A common pose and visual
bounds suffice for visibility and lighting. One page reference packs
the group index and a nine-bit atlas slot. The shader transforms each
box separately before depositing its fuel. This keeps a sparse canopy
within the same upload budget as solid logs.

The dry boxes feed a shared sparse field (`flames.rs`,
`shaders/gas.wgsl`). Up to 512 pages of 16³ gas cells
carry heat, fuel, lift and spent gas between frames. The mixing length
of each jet sets its initial burn fraction. The fraction travels with
the heat. Fresh fuel can brighten the base of a second fire above a
cooling column. A one-cell halo carries gas across page boundaries.
Neighbouring pages interpolate the same velocity vectors at shared
world positions. Using unwrapped lattice coordinates for this motion
keeps regularly spaced fires from surging together. Each world voxel
contains 2×2×2 separately shaded fire cubes, 1.25 cm on a side at the
default resolution. The transport grid aims for eight samples over the
flame height and snaps to a whole number of fire cubes. For a 42 cm
source this gives a 5 cm pitch at all four world resolutions. The grid
coarsens if the active region would overflow the page budget.
`shaders/fire_grid.wgsl` walks to the first hot cube, samples its heat
once at its centre and shades its visible face. Eight temperature
bands run from deep red exhaust to a gold core. The amount of burning
gas in a cube modulates emission across its entire opaque face. A hot
pixel rejects temporal history. Smoke, sparks and steam also have cubic geometry.
The visual field never feeds back into the deterministic simulation.

**Glass and polish.** The trace walks through glass and marks pixels for
a second pass (`finish.rs`, `shaders/finish.wgsl`). This pass tints and
offsets the view through a pane, highlights exposed cut edges, blurs
behind frost and traces a reflected ray. The sun map stores a second
layer for glass transmission. Reflected rays in glass, polished surfaces
and water step across occupied gas pages and visit exactly the same
fire cubes as the primary view.
**Sky.** `sky.rs` turns a sun direction into the key light (the sun, or the
moon once the sun is down). The trace draws the sky, the stars and the moon,
and the clouds: a layer of 20 m voxels from 240 to 400 m, found by a grid walk
along the view ray and lit per face, with a short walk towards the light for
their own shadows. Ground points look up the same voxels along the light to
get the clouds' shadows. Rain greys the sky and dims the key light; up-facing
surfaces with open sky above (one ray straight up) are darkened and pick up
a sheen of the sky.

**Appearance recipes** (`crates/papinvox-render/assets/looks.txt`, compiled by `looks.rs`) describe
how a material looks: gradients and noise in world space, written in a small
language that is compiled into the trace shader. Editing the file while the
demo runs reloads it.

### Native rendering on a tighter GPU budget

`FrameSettings::fast_lighting` keeps the requested output and trace dimensions.
Both profiles use the same geometry thresholds. At the default bias the
fine grid covers at least 12 metres where resident, even at reduced render
scales. Fast lighting spaces skylight probes twice as far apart, reduces
face occlusion beyond six metres and samples fewer directions
for contact lighting and haze. The sun map supplies static shadows with an
approximation outside its coverage. Moving bodies still cast shadows.
The default path retains the full secondary ray budget.

For a fixed 1080p orbit, set `VOX_BENCH_ROWS=full quality,fast lighting`
and run `cargo run --release -p papinvox-demo -- --bench --res 8`.
The four detailed GPU columns in the CSV subdivide trace time, so do
not add them to the trace total. They are empty when the corresponding
timestamps are unavailable. Particle time includes grass scans and draws.

Compare `--play --live --res 8 --native` with the same command plus
`--fast-lighting` in the release demo. Both paths wait for each GPU frame.
The log includes peak terrain mirroring, physics synchronization and solver
times. The CSV records each frame's scale and upload size.

Large detachments update the fine grid immediately. When the coarse levels
are idle, a worker reduces a snapshot while the GPU displays the previous
coarse buffers. The engine reapplies edits made during the job before
submitting incremental uploads. `Engine::wait_lod` waits for this work too.

When the eye travels, the next coarse levels are built from the cells of the
last (`Lod::take_cells`), level by level. What a level cannot use is freed
before it is built. The GPU form of the last levels stays until the new ones
are sent. `tests/memory.rs` counts this with its own allocator.

On Windows the demo asks for the segment heap in its manifest
(`crates/papinvox-demo/app.manifest`, put in by `build.rs`). Bricks are
millions of small blocks that come and go with the land. After a jump to the
mountains the default heap held 3.9 GB for 2.4 GB in use, the segment heap
2.6 GB. A game does well to copy both files, since only a program can choose
its heap.
At 1.25 cm the terrain collider reads a whole brick per physics cell and
checks the same majority threshold as the smaller cell groups at other scales.

## The app layer

`papinvox-app` owns the window and the loop. Each frame it advances a fixed clock,
runs as many ticks as are due (`Engine::step`: built-in edits, `Game::tick`,
player movement, `Sim::step`, GPU mirror update), then `Engine::frame` (mouse
look, `Game::frame`), and draws. `Engine` holds no window or GPU objects, so a
game's logic can be stepped and tested headless. A game asks for renderer
changes (render scale, vsync, recipes on or off) through `Engine::view`;
`Gfx` holds the device and renderer and is shared by the window and by
`Offscreen`, which draws into a texture. `Offscreen::live_frame` and the
window share the tick budget, player catch-up and dynamic resolution.
`Offscreen::frame` runs all due ticks at a fixed render scale for stress
tests. With GPU timestamps, `autoscale.rs` estimates how much of the
cost will scale with the traced pixel count. Otherwise it uses frame
time and skips CPU-bound samples. After an unsuccessful step up, the
next attempt waits twice as long.

On-screen text is immediate mode: `Engine::ui` (`papinvox_render::ui::Ui`) is a
list of quads, rectangles and glyphs from an 8×8 font atlas, filled each frame
and drawn in the final blit pass. The runtime submits ripple updates, the
scene and the overlay together. The first ripple step moves the window
and applies impacts. Catch-up steps use a second uniform block so pending
writes cannot overwrite the initial parameters.

Offscreen devices with in-pass timestamp support report primary traversal
and shading separately. Both intervals are already included in trace time.
Live timing uses the latest completed sample, which can span multiple host
frames. Grid upload statistics count changes to the main grid and voxel
bodies during the frame, excluding staged land and ordinary uniforms.

While the cursor is
free the loop runs no ticks and the engine draws the pause screen. Sounds are
events (`Engine::play`, and the built-in ones from edits, the player's
movement and the water splashes `Effects` reports); after each frame the
window layer places them around the camera and sends them to the audio thread
(`audio.rs`, on `cpal`), which synthesises and mixes them. Besides these
one-off sounds the audio thread plays beds for still water, flowing water,
rain and fire; four times a second the engine measures how much of each is
around the camera (`Engine::ambience`) and the beds fade to those levels. Gamepads (`gamepad.rs`, on
`gilrs`) are read once a frame and turned by `pad.rs` into the key and mouse
events they stand for, plus the analog sticks in `Input`. Sound and gamepads
are the `audio` and `gamepad` features, both on by default.

## Where to start reading

- `crates/papinvox-app/examples/sandbox.rs`: a small game on the engine.
- `crates/papinvox-core/src/sim.rs`: the tick.
- `crates/papinvox-core/src/world.rs`: storage and edits.
- `crates/papinvox-render/src/shaders/trace.wgsl`: the renderer.
- `crates/papinvox-render/src/renderer.rs`: the passes of a frame.
