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
                  screenshot tool)
```

`papinvox-core` never depends on the GPU, so the simulation can run headless (on a
server, in tests, in the `determinism` replay example).

Each crate keeps what it embeds: `papinvox-core/assets/` holds the forest model,
`papinvox-render/assets/` the default appearance recipes, and the shaders are in
`papinvox-render/src/shaders/`.

## The world

- A **cell** is the smallest unit, 1.25 cm on a side: `RES` = 8 of them to
  a decimetre.
- Cells are stored in **bricks** of 8³ and bricks in **chunks** of 32³
  (`world.rs`). A brick is empty, uniform (one material) or mixed. Mixed bricks
  use a packed format: an occupancy mask, a palette and variable-width indices
  (`packed.rs`).
- The chunks are kept 4 × 4 × 4 side by side in blocks, and those in 256
  tables picked by a spatial hash. `World::snapshot` shares all of it, so a
  copy for another thread costs nothing to speak of. What is written after it
  is copied first, and only that: the directory, a table, a block, a chunk.
- Who changes cells by the brick says so (`Patch`: a brick, a mask of its
  cells, their material). `World::write_bricks` keeps a record of every cell,
  for undo. `World::write_patches` (water, snow, earth that is heaped up)
  tells which cells changed only where something solid came or went. That is
  found where the cells are written and not left to who writes them: the
  solver's land, the search for support and the loads all go by it. The new
  chunks can be painted ahead on another thread, from a snapshot. At the
  tick they are due they take the places of the old ones, and only those
  that somebody wrote to in between are painted again.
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
  exactly as generated (no changed chunk, water as seeded). Edits, water,
  fire, bodies and saves therefore work the same everywhere. Which columns
  come in at which tick depends only on the commands, so the run stays
  deterministic: a tick picks what the focus needs next, has it made in the
  background and brings it in 20 ticks later (`LEAD_TICKS`). A tick shares no
  lock with the threads that generate, which may be kept from the cores while
  they hold it. What is on its way is in the save.
- The simulation shares immutable generated chunks with the column cache and
  with the land drawn round the eye. A first edit takes a private copy.

## Threads

`crew.rs` makes the threads of the engine once, and they stay. Nothing in a
frame or a tick waits for a thread to begin or to end, takes a lock that a
less urgent thread may hold, or does its work on threads that something else
keeps busy.

- **Ticks** have a crew of their own, one thread less than there are cores.
  What shares its work out inside a tick does so among them.
- **What a tick will wait for** is done by crews of its own, so that a tick in
  the middle of one simulation never takes up another's: one for support
  searches and the bodies of what comes loose, one for the water's turn, one
  for the solver of the bodies. Loads are worked out in three rows
  (`crew::queue`), each with threads of its own that take one structure after
  the other. In one common pool a thread that waits for its share of a small
  structure picks up a piece of a large one, and the small one is done no
  sooner than the large one.
- **Background work** has threads for each kind (`Background`): the land the
  simulation loads next, the land drawn in fine cells round the eye, and the
  coarse levels. Together they take half of the cores, the more urgent kind
  first, and the coarse levels always keep one.

A `Task` is a piece of such work. It is asked for once, and what goes wrong
in it goes wrong there.

## The simulation

`Sim` (`sim.rs`) advances in ticks of 1/60 s. Everything that changes the
world arrives as a `Command` (edit, undo, push, hold, throw) tagged with the
tick it applies in. The water that the last tick left to other threads
arrives first. Then a tick runs, in order:

1. **Edits.** Commands are applied. Each edit records what it changed, so undo
   can revert it. The records have 512 MiB (`UNDO_ROOM`), and the oldest make
   room for new ones.
2. **Structural support** (`support.rs`). After an edit, a search from the
   changed cells finds parts that no longer reach the ground. The search gets
   a fixed amount of work per tick, so a large cut never stalls a frame. Parts
   that come loose become bodies. A fragment up to the volume of a 10 cm
   cube crumbles into particles. Foliage and embers can crumble up to the
   volume of a 20 cm cube. A single wood or stone cell in a larger clump
   keeps it in the rigid body solver.
   The search goes by the brick (`support/bricks.rs`): which of its 512 cells
   stand on a solid column, what they are joined to in it and what that
   touches in the next one are a few operations on words. It tries "down"
   first, so what is held is known after a few bricks. Leaves
   carry nothing and hold nothing up. Wood that comes loose takes the leaves
   closest to it within 2 m; a cube of 5 cm that two crowns share goes with
   the one that falls. Where the crown of a felled trunk has grown into
   its neighbour's, the bond is weighed as a minimum cut (`support/bond.rs`):
   if it is weaker than four fifths of the trunk that was cut, the tree tears
   free there.
   The land goes on changing while a search runs (`support/search.rs`).
   What is taken out holds nothing up, so a search that looked at it goes on
   with the land as it was, and a search of its own asks what the new cut
   left loose. What is put in makes it start over only if it could matter: if
   it carries, touches the part that is loose so far and reaches from there to
   something that stands. What merely lies on that part does not hold it up;
   it is asked after once the part has left. Rubble and leaves come down beside
   a house in an earthquake at every tick, and what was cut off its foot would
   hang in the air for as long as they do.
   One whose cut lies in a part that is on its way out already is answered:
   it waits for that part and is through with it.
   `Sim::breaks` names the axe strokes that cut through what they met, and
   `Sim::parted` tells, once the search is through, whether a tree came down
   or only a limb. The larger a part is, the
   more ticks ahead of its fall its bodies and colliders are built and the
   clearing of its cells is painted.
   `Command::Object` takes a whole object out at once (`object.rs`: the
   touching cells of one family, such as a flower or a log), as a body or
   removed.
3. **Water** (`water.rs`, `water/`). The openings of the land make a net:
   a node for each upright span of a 10 cm column, an edge for each
   opening between two (`ground.rs`, `net.rs`). A wall one cell thick
   holds water wherever it stands. The shallow-water equations run on
   the net at 60 Hz (`flow.rs`), over its records on all cores where there is
   something to step (`slab.rs`): every edge has a speed, pushed by the
   difference in level, carried along by the momentum that comes in and
   held back by the bed. Down a hole goes what its size and the head over
   it allow (`Ground::hole`). Where the water beside one stands deeper than
   that takes, it closes over it (`drain.rs`): the columns of the hole are
   cut in two at its rim, water stands on the upper part as it does on the
   ground round it and runs out of it from below, never more than there is
   room for under it. When it has run off, or that room is full, they are one
   again.
   Nothing may cross more than a column in a step:
   where deep water runs fast that takes two steps a tick, there and right
   beside it and nowhere else. Openings with nothing but plain water at both
   ends, as most of a flood's are, are worked out in lots of 64
   (`sheet.rs`): the same sums as `Edge::run` with no question among them, so
   the processor does several at once. What only a river, a fall or a body
   adds is kept apart (`net::More`), and the step reads it only where there
   is some. Whole units move, 1/131 072 of a litre each
   (`LITRE`), so the volume adds up to the last one. Water that pours
   over a lip is a sheet on one ballistic path with a queue of what is
   on each tick of it (`fall.rs`): a tick costs one step of the queue
   however tall the fall is. Out of a hole under water it is pressed at
   (2 g h)^0.5. What stands in the path meets the water
   there, and a sheet cut off from its lip falls on its own old way.
   What plunges into deep water spreads a fifth of its way down to each
   side before it counts there, as a jet does.
   Drops are what leaves by itself: jets, splashes, what runs off a body.
   A body is felt in 10 cm blocks made from its brick masks
   (`couple.rs`). It is lifted by what of it is under the surface and
   takes up room there. Across the current a block holds the water back
   by how much of the opening it covers, and the body gets exactly the
   momentum the water loses, so a wheel loads the stream that turns it.
   What several blocks take from the same water is shared out by their
   grip, so the water is no rod between them.
   Buckets and tubs carry water in 5 cm pockets of the body's own frame,
   by weight, and let it go over their rims (`hold.rs`).
   Natural water that nothing touches is not in the net and costs
   nothing. `River` (`river.rs`) gives it a current from a stream
   function, so what runs into a column runs out of it to the unit, and
   natural falls go on while asleep. Where something touches it the net
   takes it over in its present state, with the untouched river as the
   edge, and lets go once it runs as it was made to.
   Water is written into the world as cells: `ids::WATER` standing,
   `ids::WATERFALL` the clear body of a fall and `ids::WHITEWATER` the
   beaten water round it (`show.rs`), as masks of whole bricks
   (`World::write_patches`). `chart.rs` gives the renderer the
   speed and froth of the surface round the eye.
   The water is the last part of a tick and nobody has to stand by for it
   (`water/turn.rs`): it gets a snapshot of the land and the bodies and has
   its turn on other threads while the frame is drawn. The next tick starts
   with what came of it, so water poured in a tick is seen from the next one.
   Whoever asks for the water in between waits until it is back; what a frame
   shows and sounds of it is laid out ready in `Sight`, for which nothing
   waits (`Sim::watch` tells where the eye is).
   `Command::Pump` adds or removes water at a port, `Command::Transfer`
   moves only the volume available at both ports, the outlet's layer
   limiting the head, and `Command::SprayWater` throws a jet.
4. **Rigid bodies** (`physics.rs`, `body.rs`). Loose parts are voxel bodies
   simulated with Rapier (enhanced determinism). A piece whose
   cells fill a few boxes collides as those boxes, as thin as they are.
   Any other shape collides as a 10 cm grid. A sheet thinner than a grid
   cell uses a majority of its own thickness for contact coverage.
   The land is one collider that never changes to the solver
   (`physics/land.rs`): it looks its contacts up in cells kept beside it, so
   a stroke of the spade wakes the bodies there and no one else.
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

A shaft with a fixed pivot turns freely
against an axial support. The pivot already supplies that reaction.
Contacts with side stops and moving bodies still act. Rails, springs
and shafts use a tighter sleep threshold than loose debris, and a
drive commanded to move stays awake. `Joint::load` reports the mean
reaction force in N even for unbreakable joints.

Ropes and ball joints keep their slow motion at
a reversal. When the suspension changes, the solver follows the
attachment arms and cord lengths out from each support. A load
must stay within one contact tolerance for at least half the
estimated pendulum period to sleep. A taut cord also resists turning
at the ends. The reaction at each pin is an opposite impulse at the
same point on the other body. This dissipates energy while preserving
the linear and angular momentum of a free pair. A slack cord exerts
no such resistance.

The solver integrates the change in angular
velocity in principal axes. The midpoint step matches the rotation
used by the impulse solver. On a fixed shaft the bearing carries
the perpendicular gyroscopic moment. Removing the joint restores
free precession. The terrain mirror includes the swept bounds of
each turning body. The rotational speed of the fastest corner and
the angular speed divide the tick into up to 32 collision passes,
which share the steps the solver takes in a tick.
The targets per pass are one collision cell of arc and 30 degrees.
Each pass looks at every body that is awake again. With many of them,
and most of all where they lie on each other, there is time for fewer
passes (`spin::cost`, `spin::touching`).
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

Impact fronts start on opposite sides of
the contact. They follow face-connected material from that surface.
An air gap arrests a crack even if the next piece is within reach.
Stone's crack front consumes work per area, modelled with a 1 cm
process zone. A transverse load bends the
wood between adjacent splits. Where both cuts reach through the board
the bundle can tear free as a solid splinter. A piece knocked out of a
wall is driven ahead of what struck it with the energy the break left.
A `Command::Crosscut` removes a local slice through the longest dimension
of a moving build. It targets a body id and local hit cell, so the cut
stays aligned with the build. When two pieces separate, they receive
opposite impulses proportional to the reduced mass.

A small cut into a large body keeps the surviving piece in its local frame.
The body subtracts the removed material from its mass moments and keeps the
bricks that changed with each of its last eight revisions
(`VoxelBody::cut_since`). Physics updates the 10 cm collider cells there and
the renderer repacks those bricks. A consumer that missed more than that
rebuilds from the full shape.

**Heaps.** What a house comes down as is hundreds of pieces that all touch,
and one chip that rocks on top would keep every one of them awake. A piece
that has not got away from its place for half a second, that lies on the ground or
on others that do, and that nothing which may still go could lift, is bedded
(`physics/bed.rs`): to the solver it is ground. What comes at it faster than
half a metre a second makes it loose again the step before it arrives. So does
whatever is on its way and pushes it harder than it holds, or lifts it or tips
it over the edge of what is under it (`Bed::foot`), a cut or a hole
beside it, water, a hand, and ground that shakes harder than it holds, which
follows from where it is held up and how high its middle is. Something large may
break before it slides: while the ground shakes it by more than it is known to
bear (`Strain::frail`), it is no ground either. Ground weighs on
nothing, so a bedded piece would not notice that what it lies on goes away: it
knows which pieces it was bedded on, and as soon as one of them is loose, moved,
cut or gone, so is it, with all that lies on it in turn. Pieces
that only lean on one another do not count: all of them lie. With more than a
hundred bodies awake the solver goes over the contacts less often than for one
crate that lands on its edge, and those that rest begin a step with the forces
they had in the last one (`manifolds::carry_on`), so that the weight of a heap
need not be found again every time. No more than what would give the lighter of
the two a quarter of a metre a second is taken over: a stone that was ground
under a house bore all of it, and nothing says what bore the stone. Begun with
that, it would be shot out from there when it is loose again.

A stroke (`field/sweep.rs`) is worked out by the brick too: bricks a brush
covers whole or misses are settled at once, and only those on its rim ask
cell by cell.

**Loads.** Support asks whether a thing is held at all. `strain.rs` asks
whether what holds it is strong enough; it is off until `Command::Strain`. A
survey on another thread cuts what is built into the lumps of cells of every
40 cm (`strain/lumps.rs`) and makes a section of every face between two of
them (`strain/section.rs`): its area, its moments, and in fibres of 5 cm what
each part of it stands, so that iron in a brick wall takes the pull that the
brick cannot. A lump is a stiff block with six ways to move, a face a spring.
The equations of a structure are ordered by nested dissection and factored
once (`strain/solve.rs`), then solved for its weight, for the ground
accelerating along x, y and z, for the wind on its skin from each side
(`strain/skin.rs`), for water standing and running against it, and for the
snow and bodies on it. A tick only adds those answers up, each times how much
of it there is just then. A bound over whole structures and then a short list
of the faces nearest their limit keep that to a fraction of the faces. What a
structure answers to a quake is that of a swing of its own period. Snow and
leaves that come down are no part of what stands there: what they fell on is
surveyed for them every two and a half seconds and not at once.

A frame put up at once shows strains in every corner that no wall has which
went up course by course, because mortar creeps and hands on what is too much
for it. So where the weight alone asks more than half of what a face stands,
that face is made softer and the frame settles again (conjugate gradients with
the factored matrix, a few steps), the worst first and the others after them,
until nothing is asked much or it gets no better. Pressure, bending and sliding
are eased each by itself: a joint holds against sliding by what presses it, and
one that lost both alike would slide as before. A crack that is pulled opens at
once and carries nothing. A face that is still asked
the same after it got softer has nothing beside it that could take over; the
others do not wait for it. The best balance found is the one that counts:
masonry that can stand does. Wind and quakes find the frame as stiff as it was
built. Trees do not
creep. They grew where they were strained, so that no limb under 12 cm gives
way before a storm does, while thicker wood is as strong as its section, which
an axe can make smaller. In strong wind they furl: its force on them grows with
the speed to the power 1.3. A structure is a tree by its bark, or if it is all
logs with leaves.

A face that is asked for more than it stands cracks: cells leave the world in
the joints of the masonry or along the grain, the survey runs again for the
chunks it touched, and what is cut off is found by the search for support.
Masonry that its weight holds shut only shows a line one cell deep. The two
sides of such a crack stand on one another without holding on to each other:
they are crushed, slide or tip, and they do so with the whole bed they are
part of, as far as the wall is thick. What pushes them past what holds them
gives them speed, the next swing of the ground takes it away again, and they
come apart when they have moved a third of the wall's thickness on one
another. So a cracked tower stands on when the ground is quiet, and a wall
that is thrown out of its bed falls.

Surveys and solutions arrive a number of ticks later that follows from their
size, never from when a thread is done; three structures are worked on at
once. Until then a structure acts as what it was before it cracked, except that
beside a fresh crack only what is worse off still breaks: a building does not
hold its breath while somebody works out how it stands.

As a whole a structure slides on the ground against its friction and rocks on
its edge like a block (`Frame::moves`). The ground cannot shake it harder than
it holds it. Past half the way to where it tips over, or when it has slid by a
third of its breadth, it goes as a body with the speed and spin it has. Before
that it is still drawn where it was built.

However something comes off the land, its cracks go with it. Each of them knows
which columns of cells it parts (`Opened`), also when no structure has it any
more. The first thing that happens to a new body is that it falls into the parts
that they make of it (`Strain::came_off`). Nothing is lost between those and
there is no gap that they could drop through: the cells along a crack stay with
one side or the other (`support/pieces.rs`, `along_a_crack`). A crack that does
not go all through stays shut. It bears what presses on it and rubs, and opens
only when it is pulled or pushed along harder than that (`Frame::shut`). Iron
goes on through it and holds it shut until it yields (`Section::tie`).

What has come loose is not one hard lump either (`strain/loose.rs`). A body of
more than a metre and 150 kg has a frame of the same lumps and faces, kept as
long as it moves. How it sped up in a tick is known from the solver, so every
lump of it pushes with its own inertia, and it is held where it touches
something, whether or not the solver has that push just now: of six columns
under a floor it may well use four, and which of them bear is found from how
the floor gives (`forces`). Where a face is asked for more than it stands the
body cracks there, on through what is left until nothing more is asked too much. A
brick house that is set down gently stays whole. One that falls on its side
from half a metre goes into some three hundred pieces. A joint holds a body
too, at the cells it is tied to: a cord along its line, any other in every
direction. What hangs from the body by joints and touches nothing else is a
load instead (`contacts.rs`, `ties`): what it weighs and what it takes to speed
it up pull and turn at the joints it hangs by. The solver's own impulses are
not asked, because it mixes the directions of a joint while it solves them.
There are more of them in a quake than can be asked in a tick. They come in the
order of what they weigh times how long they have waited, so that a house goes
before its bricks and no brick waits for good. One that has borne a blow is not
asked about a milder one. How hard a blow was is how much it stopped the body;
what presses on a piece that lies still in a heap is none.

**What nature does.** `nature.rs` knows how strong the wind blows and how the
ground shakes at a place and a tick, from the events it was given
(`Command::Nature`); `sim/disaster.rs` does it to the world. The gusts are
three sizes of eddies carried along by the mean wind, a whirlwind is a Vatistas
vortex with inflow and updraft, a quake is a sum of swings with the peak and
spectrum that its magnitude and distance give. The ground does not move:
bodies feel its acceleration, structures through their frame, and water at its
openings, where it stays behind (`Water::shake`): whole pools are woken for it
as far as there is time to step them, and what lies beside those is harder to
wake meanwhile, so that waves die out there but a dam that breaks does not. The
wind pushes
bodies by their silhouette and is stopped by what stands before them. A slide
cuts a slab out of a slope into clods, with a scarp above and a chute below
that leads out of the hill. While they flow each is a grain, one ball with a
fraction of its friction and a turning that its earth soaks up, on ground whose
slope is that of the land and not of its steps (`physics::Flow`). A clod that
has come to rest beds in, holds on again, and is laid down column by column,
the lowest first: it is ground once more, as many cells as it was
(`sim/heap.rs`). Only its ball is kept out of a wall, not all of its cells, so
the ground for it is looked for from its middle outward: what of it is in the
wall lies down before that, neither on top of it nor behind. Then it runs apart
until it stands no steeper than 45 degrees, but for lumps of a cell or two. It
never goes where another body lies, which would then be inside the ground. Who
stands where the land rises comes up with it. Snow comes down on a few columns
of chunks a tick, thinner where the wind takes it and deeper behind walls.

The walking player (`player.rs`) is moved by the app on its own clock, ahead
of a world that is late. It
collides with cells and bodies, climbs steps up to 30 cm and slopes up to 50°,
and passes through foliage.

**Determinism.** Given the same seed and the same commands, a run ends in the
same state, bit for bit, whatever the number of cores. Between operating
systems it does not yet: generation calls the system's `sin` and `exp`, and
their last bit differs. `Sim::digest` hashes the state;
the `determinism` example replays a session and compares digests, and
CI runs it on every push. This is what makes replays, saves made from a
command log, and future lockstep multiplayer possible. The rules that keep it
true are in [CONTRIBUTING.md](../CONTRIBUTING.md).

## Generation

`gen.rs` builds the world from `GenParams` (seed, size, scene).
The landscape is a pure function of the seed and the chunk coordinates:
chunk columns are generated in parallel and inserted in a fixed order.
Plants (`flora.rs`) are made of shapes placed in decimetres: tapered limbs,
lobed clusters of leaves, ragged blobs and sprays, which are needles or small
leaves round a twig. Each chunk draws only the shapes that reach it. A pine
winds its boughs up round the trunk, each with sprays on either side, a birch
lets tresses of them hang from thin arching boughs, and the crown of a broad
tree is a heap of masses, one for every limb and one for every strong branch,
each a shell of clusters. Every cell of a cluster or a spray has a neighbour
nearer its twig, so nothing hangs on nothing when a tree is cut.

Caves (`caves.rs`) wind where two smooth noise fields are both near zero.
The fields are sampled on a lattice fixed in the world. A block of it whose
samples all keep a field's sign holds no cave, so most of the rock is passed
over at the cost of a few samples.

`Scene::Alpine` is the demo's default landscape. It starts
on the meadow terraces of the Vale, and `FarLand` raises mountains round
them (`alpine.rs`). Massifs and long rounded crests give the large forms.
Gullies are stripes that follow the slope, six sets from 340 m down, each
bent along the ones before it, so side gullies join the main ones. They
need no simulation, and every column stays a function of seed and place.
The valley floor is measured from the river's course without its small
bends, which would otherwise repeat as furrows all the way up the walls.
Slope and height choose turf, earth, rock or snow. The woods are conifers
and green broadleaf trees that thin out towards 120 m.

`Scene::Vale` uses
broader folds, gentler river banks and more open ground around the landing.
All terrain queries, including the map and far land, interpolate the same
seeded 10 cm height lattice. A column samples each node once and evaluates
the height and slope for itself. The snow belt belongs to
the demo and renderer. It makes no changes to the generated material ids.

In `Scene::Wildwood` the
stream alternates between pools and shallow runs. Warped rock outcrops
divide the woodland into passages. Broadleaf crowns grow narrower in
dense stands to avoid welding adjacent trees together. The same woodland
continues across all four edges. Sand stays under water, with grass on
open uplands and stone on steep faces.

The woody skeleton of a mixed body makes its contacts.
Leaves still contribute to rendering, edits, mass and buoyancy. Isolated
foliage has its own collider. Whichever way a body lies, what it collides as has
to reach as far down as its centre of mass, or that sinks into the ground before
anything of the body stands on it (`physics.rs`, `Feet`). So thinner wood counts
where the trunk alone does not do, and a sprig that is mostly leaves lies on
them: it collides as a few balls, like a clod of earth, for leaves give way
before they catch, and keeps those while it sheds. What was taken out of a body is kept for its last few revisions
(`body.rs`, `Past`): a tree that loses limbs and leaves in the same tick has the
bricks that changed patched in its collider, its picture and the water's hull.
The window loop polls `Sim::waits_for` before each
half of a tick, so the camera goes on while it would have to wait for other threads.
The headless runner still blocks at the same publication tick.

In `Scene::Gorge` a winding
beach leads up to a second, steeper rise on each bank. Both use the same
world coordinates in the initial box and streamed land.

The shelves and lake basins of `Scene::Highlands` use
warped world coordinates in decimetres. The initial terrain, streamed
columns and distant levels share the height function.
A clipped leaf only needs spans between the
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

`fire.rs` tracks the expiry tick of each burning 10 cm block.
`Command::Ignite` lights fuel. In every sixth tick, each chunk in
another one, a deterministic step chars or consumes its cells and lets
the fire spread. An index of the bricks that burn
(`fire/contact.rs`) says where water can put something out, without a search
of the land. Removal triggers the same support
search as digging. A detached block keeps its remaining burn time in
the moving body's pattern frame. Water on an exposed face or a jet
hitting the fuel quenches it and emits steam.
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
the generated box), the loaded land past the box and what of it is on its
way, the water,
the bodies and any support searches still in progress. Loading regenerates the
untouched chunks from the seed. A world built in code (scene kind `Stored`)
has no generator, so all its chunks are written. Saves carry the format,
generator and catalog versions. A save of the format before this one still
opens; an older one, or one of another generator or catalog, is refused with
a message.

A save keeps the solver translation in metres alongside the
position in world cells. Converting to cells and back can lose
one unit in the last place. On a tipping body even that small
change in the initial pose can move a later fracture. Public
edits of the cell position take precedence. The file does not preserve internal
solver history, so continuing after a load can still give small
differences in motion.

## Rendering

`papinvox-render` keeps a GPU copy of the grid (`raycast::GpuGrid`): a two-level
index (groups of 4³ bricks, then bricks) and a pool of packed bricks. After
each tick only the bricks that changed are packed anew. They are written page
by page and the pages sent in as few pieces as their places allow. Bricks with
the same packed words use one record. The table that finds a record by its content
takes 17 bytes each, as the words themselves are compared in the pool.
A record on the GPU is laid out for the rays (`packed/rays.rs`): the masks
lie by blocks of 4³ cells, two words side by side each, and the brick's entry
in the index tells which of them a ray needs, so it does not wait for the
header first.

During initial grid construction, workers pack and hash records in buffers
per Z slab. Merging slabs in order keeps the pool layout reproducible.
The `determinism` example prints the time of world generation and of a
grid build.

A frame:

`Renderer` (`renderer.rs`) owns the buffers and runs the passes; each pass
or resource with some logic of its own has a module beside it (`sun.rs` for
the maps of the sun's light, `reflect.rs` for reflections and haze,
`grass.rs`, `clouds.rs`, `finish.rs` for glass and polish, `dive.rs` for the
view under water, `taa.rs`, `ripples.rs`, `lights.rs`, `bodies.rs`,
`palette.rs`, `sky.rs`).

1. **Trace** (`shaders/trace.wgsl`). One compute thread per pixel walks the grid with
   a DDA, skipping empty groups and bricks in large steps, and inside a
   brick the empty quarters its occupancy mask shows. Before it, one
   beam per tile (`main_beam`, 8 × 8 at 600–1399 lines, 16 × 16 above that,
   disabled below 600 lines)
   walks the fine grid and each coarse level and notes the stretches
   of its way, widened by the tile's spread, that hold nothing or nothing
   but water, up to ten of them (`BEAM_RUNS`). The tile's rays pass over
   these, behind the first trunk or edge as well as before it, with the same
   hits. This walk (`main_hit`) stores the hit of each pixel. Leaves in the
   wind and falling water are left to a dispatch of their own for the pixels
   that meet one (`main_moving`), as their code would slow down all others.
   A last dispatch (`main`) shades, so the walk does not carry the
   registers of the shading's own rays. It shades with
   per-face lighting, ambient occlusion and a sun shadow ray, looks up the
   material's appearance recipe, and handles water (absorption,
   screen-space refraction and reflections, caustics), bodies (through a BVH rebuilt every
   frame) and the sunlit haze with light shafts. Where a cell is smaller than
   a pixel, shading switches to a pre-filtered surface so the distance does
   not shimmer. Nearby solid faces keep their geometric normals. The
   shipped recipes sample voxel centres and use discrete colour bands
   for rock, wood and foliage. Stepped rock banks share incident light
   across neighbouring treads. Which way the ground faces as a whole is
   worked out from its height in the columns of bricks around
   (`bank_surface`), not from how full single bricks are, which wavers along
   an even slope. Submerged terrain blends toward the filtered normal with
   depth along the view ray.
2. **TAA** (`shaders/taa.wgsl`). Each jittered trace sample contributes to a
   fixed output pixel. Reprojection uses the output pixel centre. The alpha
   channel carries log ray distance so the resolve can drop stale colour
   where camera motion uncovers a surface. History survives a change in
   internal render scale. Resizing the output or cutting the camera resets it.
3. **Effects** (`shaders/effects.wgsl`, `shaders/particles.wgsl`). Particles
   (spray, foam, bubbles, chips, raindrops) and grass blades live entirely on
   the GPU except for airborne water with simulated mass: a drop is a
   cluster of cubes, placed afresh each frame where the simulation has it,
   and only a deposit into water creates a landing ring.
   The ripple field steps at 60 Hz. Impacts wait in world
   coordinates between steps so a fast display cannot drop them. A
   moving, partly submerged body emits a crest and trough on each wet
   side. A fast entry adds spray jets, foam and rising bubbles. The
   surface shader uses the wave slope for refraction and broken foam.
   These effects do not change the water volume or the body's motion.
4. **Under water** (`shaders/dive.wgsl`). While the eye is in water, one pass
   over the finished picture lays the water and its surface over all that was
   drawn, whatever drew it.
5. **Bloom and tone mapping** (`shaders/bloom.wgsl`, `shaders/blit.wgsl`). One
   curve sets the look of the picture. It works on the light of each primary
   after mixing them a little, so that bright colours pale instead of turning
   into another hue.

**Material coordinates.** Recipes can sample `surface` at the precise hit
point and use `face` for its local normal. They share the fixed material
frame of `cell`, so wood grain follows a spinning or split plank.

The built-in timber, posts and beams use discrete cell coordinates.
`flecks` supplies small, filtered colour accents. At the transition to a
coarser grid, joinery keeps its fine material coordinates on the visible
face. The screen footprint controls how much grain remains visible.

**Construction preview.** Games can register a per-world BuildTool. The tool gives Blueprint boxes (`block`) or whole prefabs (`model`) with a tint for the depth-aware preview pass, which traces them inside the rectangle they cover, evaluates their material recipes and outlines them where they end. Persistent edits use ordinary commands. A stamp writes non-empty row spans and multiple placements can share an immutable prefab and an undo group.

**Snow.** `FrameSettings::snow` supplies coverage, local intensity and
the belt offset. Exposed surfaces gather a mottled coat. The vertical
column above each receiving voxel determines shelter. Grass caches the
same test at its root independently of sun visibility. GPU flakes use
a fixed volume around the camera and share the effects pool. The demo
scales emission with frame time and drives the cycle from the tick count.
A local trial expires automatically and is cleared on load.

**Grass.** `lushness` in grass.wgsl, a field of two noises, says how well
grass does at a place; the `grass` recipe colours the turf by the same
field. Each square of 34 cm may hold a tuft, more likely where the field
is high. The scan gives every 5 cm column within a tuft one of its
blades, rooted near the tuft's foot: tall and upright in the middle,
shorter and arching over at the edge. All blades of a tuft share its
colour and draw distance. Each blade knows how the ground rises under it
(`ground_slope`) and leans along it, not into the hill. The GPU keeps the
blades of each square tile of
land in a window round the eye. A tile is scanned again only when it comes
into the window or something in it changed, a few a frame, so running and
digging cost about what standing does. Each frame the tiles in view are gone
over for the blades to draw.

**Trees in the wind.** All that the wind moves goes by one field of gusts
(`wind_gust` in params.wgsl): crooked fronts that travel with the wind. Trees
lean and swing in it whole, at any distance, blades bend, leaves blow off, and a
pale sheen runs over crowns and meadows (`Renderer::gust_at` is the same for the
sound). A tree is not moved in the world. The rays walk through the land as it
stands at rest, and each group of bricks, 32 cells of a level, is shown a little
way off its place (`sway.wgsl`, `Course::sways`), so every cell stays a whole
cube. How far is what the wind does over a column of groups, worked out for
every frame, times how much the group gives way. That grows with its way,
through the air too, to the nearest thing that stands still: ground, rock, a
house. So neighbours hardly move apart and no tree comes off its roots. The way
is measured in windows of 96 groups each way round the eye, one for the fine
cells and one for each of three coarse levels, and only when the land there
changed or the eye went on (`sway.rs`). The first mask of a group's record
(`STILL_BIT`) says whether it holds anything that stands still, and only where
that is no longer as it was (`Touched::still`) is a window measured again. The
beams that find the way clear for a tile of pixels look as much wider round
themselves as the groups beside one may be off it (`sway_round`). The sun's maps
hold the trees at rest: what looks into them goes back by the sway first
(`swayed_shadow`), up to where a shadow moves by less than a texel. The temporal
filter gets how far each pixel's cell went since the last frame.

**Near leaves, grass and highlight.** Blades within 10 m have four boxes,
farther ones a single box. `vs_grass` shifts each box sideways as a unit,
keeping faces square. Near the eye the primary trace also bends exposed foliage
faces inward, cluster by cluster, in the box and on the near land past it alike,
and holds them still where a cell is a pixel or less (a sway of part of a pixel
only flickers). Faces adjoining solid cells stay connected across voxel and
brick boundaries. The object under the crosshair is outlined from a bitmask over
its bounding box (binding 27, `FrameSettings::highlight`), uploaded only when
the object changes; a loose piece is tinted by its body index instead.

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

**Sunlight on the land.** `sun.rs` keeps maps of the land as the sun sees it:
for every texel of a lattice square to its rays, how far up the ray the first
thing in the way lies. A map has cascades round the eye, each twice as wide
as the one before with texels twice as large. The lattice is fixed to the
world and wraps round, so an eye that moves only has the strips that come
into view traced. Each map is of one moment. While the day goes on the next
one is traced behind the two in use, a few tiles a frame, and the light goes
over from one whole map to the next bit by bit: a shadow never jumps, and a
frame costs the same whatever the sun does. Edits trace the texels whose rays
cross the edited bricks before the same frame is shaded. The rays cross the
land past the editable grid too, so a hill out there shades the ground, the
leaves and the haze. Horizontal faces filter four depth comparisons against
the receiver's plane, and blockers further off blur the edge of their shadow.
On other faces the comparisons move off the face, into the open, the flatter
the light falls along it: the plane would otherwise rise past the end of the
wall within a texel, and light it in a closed room.
A layer of its own holds the panes on the way to the sun and what they leave
of its colour. Moving bodies shade the land through a ray test against
their hierarchy.
A camera ray first tests the body hierarchy and uses its closest hit to
bound the terrain walk. Terrain wins ties. Water in front of a moving
object still contributes to the view.

**Falling leaves.** The runtime samples upward near the eye for exposed
foliage, then hands the source colour and wind velocity to the particle
system. Leaves flutter, shrink near the end of their lifetime and disappear
on contact with terrain or water. They use the visual effects budget.

Those of a tree that comes down are more than an effect (`leaves.rs`). The crash
shakes some of them off, the others wilt on the twigs for minutes. A leaf on its
way is where it came off, where it lands and when, all known as soon as it lets
go: it costs the simulation nothing while it falls, a save keeps it, and the
GPU brings it to the very place where its cells become part of the land. It
looks again when it gets there and falls on if the ground has gone. They have a
ring of particles of their own, so that rain does not push them out.

**Cloth.** A cloth (`papinvox-core/src/cloth.rs`) is a net of knots 10 cm apart,
and 8 by 8 cells go with each of them, a bit for each. The cells are what there
is of it: the sight, the axe and a blast meet them, a mesh that has lost its own
catches no wind, and a thread holds as much as there are cells on it.
`Command::Cut` takes those out that are within a radius of a line (`Cut`); what
no cell joins any more goes on as a cloth of its own, and less than 24 of them
fly off as scraps (`Sim::scraps`). The knots are moved four steps a tick. The
air goes at every mesh the harder the more it stands across the wind, threads
keep their length, and what walks or falls into it pushes it aside. They are
worked out side by side on all threads, and one that lies on the ground rests:
ten of them take 0.6 ms of a tick. `papinvox-render/src/cloth.rs` hands the GPU
the knots and the cells in view, and `cloth.wgsl` makes an upright cube of each,
on a smooth surface through the knots. That surface lies in the layers of cells
of the land, so that a fold goes down in steps. Far off, where a cube would be
less than a pixel, one stands for 4, 16 or 64 cells.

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
contains 2×2×2 separately shaded fire cubes. The transport grid aims for eight samples over the
flame height and snaps to a whole number of fire cubes. For a 42 cm
source this gives a 5 cm pitch. The grid
coarsens if the active region would overflow the page budget.
`shaders/fire_grid.wgsl` walks to the first hot cube, samples its heat
once at its centre and shades its visible face. Eight temperature
bands run from deep red exhaust to a gold core. The amount of burning
gas in a cube modulates emission across its entire opaque face. A hot
pixel rejects temporal history. Smoke, sparks and steam also have cubic geometry.
The visual field never feeds back into the deterministic simulation.

**Glass and polish.** The trace walks through glass and marks pixels for
`finish.rs` (`shaders/finish.wgsl`), which tints and offsets the view through
a pane, highlights exposed cut edges, blurs behind frost and mirrors. It goes
in three steps: what one pixel of a square of four finds in its mirror and
can lend to the others (`finish_lend`), then all marked pixels (`finish`),
and last those that need rays of their own (`finish_own`). Reflected rays in glass, polished surfaces
and water step across occupied gas pages and visit exactly the same
fire cubes as the primary view.

**Sky.** `sky.rs` turns a sun direction into the key light (the sun, or the
moon once the sun is down). The trace draws the sky, the stars and the moon,
and the clouds: a layer of 20 m voxels from 560 to 720 m, found by a grid walk
along the view ray and lit per face, with a short walk towards the light for
their own shadows. The clouds are fixed to the world and drift with the wind.
Their shadow on the land is a map round the eye worked out for each frame
(`clouds.rs`), which pixels, leaves and the steps of a light shaft all read.
Rain greys the sky and dims the key light; up-facing
surfaces with open sky above (one ray straight up) are darkened and pick up
a sheen of the sky.

**Appearance recipes** (`crates/papinvox-render/assets/looks.txt`, compiled by `looks.rs`) describe
how a material looks: gradients and noise in world space, written in a small
language that is compiled into the trace shader. Editing the file while the
demo runs reloads it.

### Measuring

`cargo run --release -p papinvox-demo -- --bench` plays the scene at
1920 × 1080 and full resolution: standing, a full turn, running over new
land, digging, felling trees, and putting up a tower that is taken back and
put up again. Each part prints frame rate and percentiles, the mean
time of the graphics passes, the slowest tick with its parts and the most
uploaded in a frame. A game measures itself the same way with
`Offscreen::measure`.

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
The terrain collider reads one brick per physics cell and counts it as solid
when at least half of it is.

## The app layer

`papinvox-app` owns the window and the loop. `Engine` holds no window or GPU
objects, so a game's logic can be stepped and tested headless. A tick is
`Engine::step`: built-in edits, `Game::tick`, `Sim::step`, the mirror of the
grid for the GPU. A frame is `Engine::frame` (mouse look, `Game::frame`) and
the drawing.

**Frames and ticks.** A frame is never kept waiting for the world (`pace.rs`).
The ticks that come due with it run first, as long as what the last one left
to other threads is back (`Sim::waits_for`) and there is time. One that cannot
run yet comes after the drawing, when the graphics card is busy and the
processor would stand by. What cannot be caught up is given up, and the world
then runs slower than the clock.

**A tick in halves.** When a slope or a wall comes down, moving the bodies
takes longer than all the rest of a tick together. So a tick is cut in two
where the solver has them: `Sim::begin` does everything up to there and lends
the bodies out (`crew::Lent`), and `Sim::finish` takes them back, breaks what
they hit and sends the water on. `Sim::step` is both at once and comes to the
same, bit for bit. In between any number of frames can be drawn. The world is
what the first half made of it, the bodies are where the tick before left
them, and whoever walks among them meets copies of their shapes there
(`physics::Shells`), so that nobody waits for the solver. A command that is
given meanwhile is for the next tick (`Sim::next_tick`, `Sim::awaits`). Saving,
loading, and putting a body into the world by hand finish the tick first. The
bodies are drawn on their way from the last tick but one to the last at the
rate at which the ticks come, so what falls in a world that is late falls more
slowly, but does not stutter.

**The player's clock.** Whoever plays does not wait for the world either
(`engine/stride.rs`). The walker steps 60 times a second whether the world is
there or late, and is seen between its last two steps, as moving bodies are.
The hands go by the same clock (`Engine::clock`): the pace of a tool, the
swing of an axe and the pose of the hand are as quick in a world that lags as
in one that does not. Each stroke still finds the land as the one before left
it, so there is one a tick of the world at most. Only the axe does not ask
for that: a blow is heard and its chips fly when it lands, on the beat, and
what it cut the world shows when it has come round to it.

**The land in the distance.** `engine/distance.rs` has workers build the coarse
levels for distant pixels and the far land round the eye in fine cells, from
snapshots of the world, while the frame goes on with what it has. Edits made
meanwhile are brought in when a piece is done.

**Construction tools.** A game registers a `BuildTool` (`engine/builder.rs`).
Large works are drawn up away from the frame: `Engine::land` gives another
thread the land as it is now (`Land`: the simulation's world, round it the far
land, and the open sky over both), and what comes back is a `Cast`
(`papinvox-core/src/cast.rs`), cells kept by the bricks of the world with each
kind of brick held once. A cast can be previewed (`Blueprint::cast`,
`Blueprint::cuts`), put up (`Engine::raise`) and taken away again
(`Engine::raze`). Make a large one ready for the preview where it is drawn up
(`Ghost::of`, shown with `Blueprint::ghost`): the frame then only sends it.

A work is many commands, slices of a cast in the order they stand on each
other. `Sim::submit_work` (`sim/work.rs`) gives each tick as many of them as
write 2000 bricks, a third of its time, and begins when the work before is
done. Undo and redo of a work go the same way, and all of it is one step to
undo. Half a work may well hang in the air: `Command::Underway` has the
support searches wait for the last of it, and one search then goes through all
that changed. What is planned meanwhile goes by the land as it will be:
`Engine::land` does what is still to come (`Sim::coming`) on a copy, on the
thread that reads it. A save has the commands that are left, so a load goes on
with them. `BuildEvent::Settle` has a tool finish what it draws up before a
save.

A game asks for renderer
changes (render scale, vsync, recipes on or off) through `Engine::view`;
`Gfx` holds the device and renderer and is shared by the window and by
`Offscreen`, which draws into a texture. `Offscreen::live_frame` and the
window share the tick budget, player catch-up and dynamic resolution.
No swap chain holds `Offscreen` back, so it waits for the graphics card
itself once two frames are under way: the driver keeps memory for each.
With GPU timestamps, `autoscale.rs` estimates how much of the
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

While the cursor is free the loop runs no ticks and the engine draws the pause screen. Sounds are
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
