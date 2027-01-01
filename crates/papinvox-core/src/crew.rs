//! The threads of the engine.
//!
//! They are made once and stay. Nothing in a tick or a frame waits for a
//! thread to begin or to end: on Windows both take a lock that the whole
//! process shares, and a thread that gives way to the frame's may be kept
//! from the cores while it holds it. (A tick that joined a thread long done
//! with its work stood for 25 to 74 ms, now and then in a run over new
//! land.)
//!
//! Ticks have a crew, and what is worked out ahead of them has others
//! (`spawn`), because a tick may wait for that. Were it done by the threads
//! that also take up ticks, a thread in the middle of it could take up
//! another simulation's tick, and the two wait for each other for good. What
//! no frame waits for has threads for each kind of it ([`Background`]).

use rayon::prelude::*;
use rayon::ThreadPool;
use std::cell::Cell;
use std::ops::{Deref, DerefMut};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, TryRecvError};
use std::sync::{Condvar, Mutex, OnceLock};

/// So much is taken up by a thread at a time.
const BATCH: usize = 8;
/// And of what takes well under a microsecond.
const BRICKS: usize = 256;

/// Kinds of work done while the game runs that no frame waits for, the most
/// urgent first. Between them they take half of the cores
/// ([`background_cores`]): a piece of work waits while there is a more
/// urgent one, except that the coarse levels always keep one core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Background {
    /// The land the simulation loads next ([`crate::stream`]).
    Ahead = 0,
    /// What a game draws up while the player looks on, like the wall that
    /// follows the pointer.
    Draft = 1,
    /// The far land drawn in fine cells round the eye.
    Near = 2,
    /// The coarse levels of the distant land.
    Coarse = 3,
}

thread_local! {
    /// Is this a thread for ticks, or for what is worked out ahead of them?
    static OURS: Cell<bool> = const { Cell::new(false) };
    /// Does this one draw the frames or step a simulation?
    static HOST: Cell<bool> = const { Cell::new(false) };
    /// The background work this thread is for.
    static KIND: Cell<Option<Background>> = const { Cell::new(None) };
}

/// None if the system gives no threads.
type Crew = OnceLock<Option<ThreadPool>>;

fn crew(name: &'static str, count: usize, start: impl Fn() + Send + Sync + 'static) -> Option<ThreadPool> {
    let threads = rayon::ThreadPoolBuilder::new().num_threads(count.max(1));
    threads.thread_name(move |i| format!("{name} {i}")).start_handler(move |_| start()).build().ok()
}

/// Whoever draws the frame waits for these: they are as urgent.
fn urgent(name: &'static str, count: usize) -> Option<ThreadPool> {
    crew(name, count, || {
        OURS.set(true);
        frame_thread();
    })
}

fn cores() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from))
}

/// Do `f` on the threads that ticks are worked out on, and wait for it. They
/// do nothing else: no tick has to wait for some long job that one of them
/// has taken up. (Right here if this is one of them.)
pub(crate) fn run<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    static TICKS: Crew = OnceLock::new();
    // (one core stays with whoever has them work, who has a frame to draw)
    match TICKS.get_or_init(|| urgent("tick", cores() - 1)) {
        Some(crew) if !OURS.get() => crew.install(f),
        _ => f(),
    }
}

/// A tick of a simulation. Whoever steps one waits for it, and so for all it
/// asks for between two ticks.
pub(crate) fn tick<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    HOST.set(true);
    run(f)
}

/// The threads that move the bodies of a tick, a few of their own: the
/// solver has them wait for each other without sleep, and more than half of
/// the cores would be no faster and take the frame's. (How many there are
/// makes no difference to what comes out.)
fn solvers() -> Option<&'static ThreadPool> {
    static SOLVERS: Crew = OnceLock::new();
    SOLVERS.get_or_init(|| urgent("solver", (cores() / 2).saturating_sub(1).clamp(1, 4))).as_ref()
}

/// Do `f` on those, and wait for it. They are at one step at a time: the
/// solver has one thread wait, asleep, for what it gave another one of its
/// crew, and with a step of its own simulation on each of them there was none
/// left for that. All of them waited for good.
pub(crate) fn solve<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    static TURN: Mutex<()> = Mutex::new(());
    match solvers() {
        Some(crew) if crew.current_thread_index().is_none() => {
            // (what went wrong in another step is no concern of this one)
            let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
            crew.install(f)
        }
        _ => f(),
    }
}

/// Let them do it while the caller goes on. (No other work that is under way
/// keeps them from it.)
pub(crate) fn have_solved(job: Job) {
    static ROW: Row = OnceLock::new();
    line_up(&ROW, "solver row", || solve, job);
}

// What a tick is soon to wait for has threads for each kind of it, too. What
// is short and wanted at once must not stand in a row behind what is long, nor
// may a thread that is at it take up a piece of that in between: when they had
// the same threads, ticks waited half a second in thirteen for water that took
// a fifth of a millisecond at most.

/// Let the others do `f` while the caller goes on: searches, and the parts
/// they find.
pub(crate) fn spawn(f: impl FnOnce() + Send + 'static) {
    static AHEAD: Crew = OnceLock::new();
    match AHEAD.get_or_init(|| urgent("ahead", cores() / 2)) {
        Some(crew) => crew.spawn(f),
        None => f(),
    }
}

/// Let the water have its turn while the caller goes on. (A sea on the move is
/// the most there is to do in a tick, and nothing else is then.)
pub(crate) fn pour(job: Job) {
    static WATER: Crew = OnceLock::new();
    match WATER.get_or_init(|| urgent("water", cores().saturating_sub(2))) {
        Some(crew) => crew.spawn(job),
        None => job(),
    }
}

/// Jobs that are done one after the other. None if the system gives no
/// thread to see to that.
type Row = OnceLock<Option<Sender<Job>>>;

/// Put `job` in a row that has `each` of them done in its turn.
fn line_up<F: Fn(Job) + Send + 'static>(row: &'static Row, name: &str, each: impl FnOnce() -> F, job: Job) {
    let begin = || {
        let (row, jobs) = channel::<Job>();
        let each = each();
        let work = move || {
            frame_thread();
            jobs.into_iter().for_each(each);
        };
        std::thread::Builder::new().name(name.into()).spawn(work).ok().map(|_| row)
    };
    match row.get_or_init(begin) {
        Some(row) => row.send(job).expect("the row goes on for good"),
        None => job(),
    }
}

/// So many rows of long jobs go on beside each other.
pub(crate) const ROWS: usize = 3;

/// Let a long job be done in row `row` while the caller goes on. The jobs of
/// a row are done one after the other, each by the threads of the row
/// together: all at once, a thread that waited for a piece of a small one took
/// up the whole of a large one, and what takes 10 ms took half a second.
pub(crate) fn queue(row: usize, job: Job) {
    static QUEUES: [Row; ROWS] = [const { OnceLock::new() }; ROWS];
    let each = || {
        let crew = urgent("loads", cores() / ROWS);
        move |job: Job| match &crew {
            Some(crew) => crew.install(job),
            None => job(),
        }
    };
    line_up(&QUEUES[row], &format!("loads row {row}"), each, job);
}

/// The threads for background work of `kind`. They give way to the frame's,
/// but for those that make the land loaded next, which a tick may come to
/// wait for: below normal they held back 113 to 320 ticks in 600 frames of
/// fast flight instead of 51 to 128.
fn hands(kind: Background) -> Option<&'static ThreadPool> {
    static HANDS: [Crew; 4] = [const { OnceLock::new() }; 4];
    let name = ["land ahead", "draft", "near land", "far land"][kind as usize];
    let begin = move || {
        KIND.set(Some(kind));
        if kind != Background::Ahead {
            give_way();
        }
    };
    HANDS[kind as usize].get_or_init(|| crew(name, background_cores(), begin)).as_ref()
}

/// Do `f` on the threads for `kind`, and wait for it. What it [`map`]s is
/// shared out among them.
pub(crate) fn work<R: Send>(kind: Background, f: impl FnOnce() -> R + Send) -> R {
    match hands(kind) {
        Some(crew) => crew.install(f),
        None => f(),
    }
}

/// Free what takes long to free (thousands of chunks) where nobody waits.
pub fn discard(old: impl Send + 'static) {
    static TIDY: Crew = OnceLock::new();
    match TIDY.get_or_init(|| crew("tidy", 1, give_way)) {
        Some(crew) => crew.spawn(move || drop(old)),
        None => drop(old),
    }
}

/// What is worked out while the caller goes on, until it asks for it. What
/// goes wrong with it goes wrong there. (It must not wait for another one
/// itself.)
pub struct Task<T>(Mutex<State<T>>);

enum State<T> {
    Away(Receiver<std::thread::Result<T>>),
    Here(std::thread::Result<T>),
}

pub(crate) type Job = Box<dyn FnOnce() + Send>;

impl<T: Send + 'static> Task<T> {
    /// What a tick or a frame will soon wait for.
    pub(crate) fn new(f: impl FnOnce() -> T + Send + 'static) -> Self {
        Self::begin(spawn, f)
    }

    /// The same of what `to` hands out.
    pub(crate) fn given(to: impl FnOnce(Job), f: impl FnOnce() -> T + Send + 'static) -> Self {
        Self::begin(to, f)
    }

    /// What no frame waits for.
    pub fn background(kind: Background, f: impl FnOnce() -> T + Send + 'static) -> Self {
        let on = |job: Job| match hands(kind) {
            Some(crew) => crew.spawn(job),
            None => job(),
        };
        Self::begin(on, f)
    }

    /// What there is nothing to show without: on every core.
    pub fn loading(f: impl FnOnce() -> T + Send + 'static) -> Self {
        Self::begin(rayon::spawn, f)
    }

    fn begin(on: impl FnOnce(Job), f: impl FnOnce() -> T + Send + 'static) -> Self {
        let (done, away) = sync_channel(1);
        // (nobody waits any more if whoever asked is gone)
        on(Box::new(move || drop(done.send(catch_unwind(AssertUnwindSafe(f))))));
        Self(Mutex::new(State::Away(away)))
    }

    /// Is it done?
    pub fn done(&mut self) -> bool {
        let state = self.0.get_mut().expect("nobody panics with it");
        let State::Away(away) = state else { return true };
        match away.try_recv() {
            Err(TryRecvError::Empty) => false,
            done => {
                *state = State::Here(done.expect("a task ends"));
                true
            }
        }
    }

    /// Wait for it. `Err` if it panicked.
    pub fn result(self) -> std::thread::Result<T> {
        match self.0.into_inner().expect("nobody panics with it") {
            State::Away(away) => away.recv().expect("a task ends"),
            State::Here(done) => done,
        }
    }

    pub(crate) fn wait(self) -> T {
        self.result().unwrap_or_else(|panic| resume_unwind(panic))
    }
}

/// A part of a simulation, here or away for its turn on other threads.
/// Whoever asks for it meanwhile waits until it is back, and so sees the same
/// as if it had never been away.
pub struct Lent<T> {
    here: OnceLock<T>,
    away: Mutex<Option<Task<T>>>,
}

impl<T: Send + 'static> Lent<T> {
    pub(crate) fn new(it: T) -> Self {
        Self { here: OnceLock::from(it), away: Mutex::new(None) }
    }

    /// Let it have its `turn` on other threads, those that `to` hands it to.
    pub(crate) fn lend(&mut self, to: fn(Job), turn: impl FnOnce(&mut T) + Send + 'static) {
        self.wait();
        let mut it = self.here.take().expect("it has just come back");
        *self.away.get_mut().expect("nobody panics with it") = Some(Task::begin(to, move || {
            turn(&mut it);
            it
        }));
    }

    /// Wait until it is back.
    pub(crate) fn wait(&mut self) {
        if self.here.get().is_none() {
            self.here = OnceLock::from(self.fetch());
        }
    }

    /// Is it back?
    pub(crate) fn back(&mut self) -> bool {
        if self.here.get().is_none() {
            let away = self.away.get_mut().expect("nobody panics with it");
            let Some(turn) = away.take_if(Task::done) else { return false };
            self.here = OnceLock::from(turn.wait());
        }
        true
    }

    fn fetch(&self) -> T {
        self.away.lock().expect("nobody panics with it").take().expect("it is here or away").wait()
    }
}

impl<T: Send + 'static> Deref for Lent<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.here.get_or_init(|| self.fetch())
    }
}

impl<T: Send + 'static> DerefMut for Lent<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.wait();
        self.here.get_mut().expect("it has just come back")
    }
}

/// Do `f`, that shares its work out, where the caller is one of several
/// threads: among those. For the host (that asks how much water there is, in
/// the middle of its frame) on the threads for ticks: rayon's own are no more
/// urgent than any other program's, and a frame that waited for them stood
/// for 25 to 110 ms now and then. And on rayon's own for a thread that is
/// neither, one that a game began itself: what it does may take long, and
/// ticks would wait for it, 120 to 145 ms each.
fn among<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match rayon::current_thread_index() {
        None if HOST.get() => run(f),
        _ => f(),
    }
}

/// What `f` makes of each of `of`, in their order: a few big jobs, that are
/// handed out one by one.
pub(crate) fn share<T: Sync, F: Send>(of: &[T], f: impl Fn(&T) -> F + Sync + Send) -> Vec<F> {
    among(|| of.par_iter().with_max_len(1).map(f).collect())
}

/// The same with each of `of` handed over to `f`.
pub(crate) fn hand_out<T: Send, F: Send>(of: Vec<T>, f: impl Fn(T) -> F + Sync + Send) -> Vec<F> {
    match of.len() < 2 {
        true => of.into_iter().map(f).collect(),
        false => among(|| of.into_par_iter().with_max_len(1).map(f).collect()),
    }
}

/// What `f` makes of each of `of`, in their order: many small things, like
/// the bricks of a body. (A few are not worth waking anybody for.)
pub(crate) fn each<T: Sync, F: Send>(of: &[T], f: impl Fn(&T) -> F + Sync + Send) -> Vec<F> {
    match of.len() < 4 * BRICKS {
        true => of.iter().map(f).collect(),
        false => among(|| of.par_iter().with_min_len(BRICKS).map(f).collect()),
    }
}

/// What `f` makes of every few of `of`, in their order.
pub(crate) fn batches<T: Sync, F: Send>(of: &[T], f: impl Fn(&[T]) -> F + Sync + Send) -> Vec<F> {
    match of.len() < 2 * BATCH {
        true => of.chunks(BATCH).map(f).collect(),
        false => among(|| of.par_chunks(BATCH).map(f).collect()),
    }
}

/// The same where each of them takes no more than a brick does.
pub(crate) fn heaps<T: Sync, F: Send>(of: &[T], f: impl Fn(&[T]) -> F + Sync + Send) -> Vec<F> {
    match of.len() < 2 * BRICKS {
        true => of.chunks(BRICKS).map(f).collect(),
        false => among(|| of.par_chunks(BRICKS).map(f).collect()),
    }
}

/// What `f` finds out about each of `of`, in their order. Every thread
/// starts with `tools` of its own, that hold on to what they have read.
pub(crate) fn survey<W, T: Sync, F: Send>(tools: impl Fn() -> W + Sync + Send, of: &[T], f: impl Fn(&mut W, &T) -> F + Sync + Send) -> Vec<F> {
    if of.len() < 2 * BATCH {
        let mut tools = tools();
        return of.iter().map(|t| f(&mut tools, t)).collect();
    }
    let found = of.par_chunks(BATCH).map_init(tools, |tools, some| some.iter().map(|t| f(tools, t)).collect::<Vec<_>>());
    among(|| found.collect::<Vec<_>>()).into_iter().flatten().collect()
}

/// What `f` makes of each of `of`, in their order: long jobs, on the threads
/// that this one is of (background work takes its share of the cores for
/// each), or else on every core.
pub(crate) fn map<T: Sync, F: Send>(of: &[T], f: impl Fn(&T) -> F + Sync + Send) -> Vec<F> {
    let kind = KIND.get();
    share(of, |x| {
        let _core = kind.map(|kind| Gate::shared().take(kind));
        f(x)
    })
}

/// Cores that background work may use at once: half of them. The other half
/// keeps the frame, the simulation (whose own parallel work takes every
/// core for a moment) and the graphics driver's threads from waiting for a
/// time slice: with all but two given away, fast flight over new land had
/// a tick median of 7 ms and 15 dropped ticks in 20 s, with half 2 ms and 1.
pub fn background_cores() -> usize {
    (cores() / 2).max(1)
}

/// The cores for background work, and who has them.
struct Gate {
    cores: usize,
    state: Mutex<Cores>,
    /// Per kind: woken one at a time, the most urgent waiting kind first (a
    /// crowd of waiters woken at every freed core would take the frame's core).
    freed: [Condvar; 4],
}

#[derive(Default)]
struct Cores {
    busy: usize,
    /// Waiting and running pieces of work of each kind.
    waiting: [usize; 4],
    running: [usize; 4],
    /// The last piece to get a core was one of the coarse levels.
    coarse_last: bool,
}

/// A core for a piece of background work, until dropped.
struct Core<'a>(&'a Gate, usize);

const COARSE: usize = Background::Coarse as usize;

impl Gate {
    fn new(cores: usize) -> Self {
        Self { cores, state: Mutex::default(), freed: Default::default() }
    }

    fn shared() -> &'static Self {
        static CORES: OnceLock<Gate> = OnceLock::new();
        CORES.get_or_init(|| Gate::new(background_cores()))
    }

    /// Is the next free core kept for the coarse levels? They have one
    /// whatever else waits, or every other turn where there is only one.
    /// Whoever gives a core back and asks again at once would else have it
    /// before the thread that was woken for it is up.
    fn kept(&self, c: &Cores) -> bool {
        c.waiting[COARSE] > 0 && c.running[COARSE] == 0 && (self.cores > 1 || !c.coarse_last)
    }

    fn take(&self, kind: Background) -> Core<'_> {
        let k = kind as usize;
        let mut c = self.state.lock().unwrap();
        c.waiting[k] += 1;
        loop {
            let (kept, urgent_waits) = (self.kept(&c), c.waiting[..k].iter().any(|&n| n > 0));
            let may = match k {
                COARSE => c.busy < self.cores && (kept || !urgent_waits),
                _ => c.busy + usize::from(kept) < self.cores && !urgent_waits,
            };
            if may {
                break;
            }
            c = self.freed[k].wait(c).unwrap();
        }
        c.waiting[k] -= 1;
        c.running[k] += 1;
        c.busy += 1;
        c.coarse_last = k == COARSE;
        // a core may still be free for the next waiter
        self.wake_next(&c);
        Core(self, k)
    }

    /// Wake the waiter that may take a free core: the most urgent kind
    /// waiting, or the coarse levels when it is kept for them.
    fn wake_next(&self, c: &Cores) {
        if c.busy >= self.cores {
            return;
        }
        if self.kept(c) {
            self.freed[COARSE].notify_one();
        } else if let Some(k) = (0..4).find(|&k| c.waiting[k] > 0) {
            self.freed[k].notify_one();
        }
    }
}

impl Drop for Core<'_> {
    fn drop(&mut self) {
        let mut c = self.0.state.lock().unwrap();
        c.busy -= 1;
        c.running[self.1] -= 1;
        self.0.wake_next(&c);
    }
}

/// Make the calling thread the one that draws the frames and steps the
/// simulation: above normal priority on Windows (elsewhere nothing), so
/// that the land made on the other cores never makes it wait for a core.
/// At normal priority, in flight at 30 m/s over new land, it waited 1.4
/// to 1.6 s in all over 1,500 frames, up to 275 ms at once, and the
/// simulation kept 60 ticks a second; above normal it does not wait, and
/// keeps 77. The thread mostly sleeps waiting for the display, so the
/// other cores lose little.
pub fn frame_thread() {
    HOST.set(true);
    set_priority(1);
}

/// Let the calling thread, one that does only background work, give way
/// to the frame's: at the same priority the frame's thread waited for the
/// cores in fast flight over new land, between two frames with nothing to
/// do, up to half a second (2.4 to 3.5 s in 40 waits over 5 ms in 1,500
/// frames; with this 0.3 to 0.5 s, none over 80 ms).
fn give_way() {
    set_priority(-1);
}

/// 1 is above normal and -1 below, as Windows has them.
fn set_priority(priority: i32) {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
        }
        // SAFETY: the pseudo handle of the calling thread is always valid,
        // and a failure leaves the priority as it was.
        unsafe {
            SetThreadPriority(GetCurrentThread(), priority);
        }
    }
    #[cfg(not(windows))]
    let _ = priority;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn who_asks_for_what_is_lent_waits_for_it() {
        let mut n = Lent::new(1);
        for to in [|job| spawn(job), have_solved] as [fn(Job); 2] {
            for _ in 0..50 {
                let was = *n;
                n.lend(to, |n| *n += 1);
                assert_eq!(*n, was + 1);
                n.lend(to, |n| *n *= 2);
                while !n.back() {
                    std::thread::yield_now();
                }
                *n -= was;
                assert_eq!(*n, was + 2);
            }
        }
    }

    /// Many simulations at once, each with ticks that wait for what was
    /// worked out ahead, on several threads both: none waits for good.
    #[test]
    fn ticks_that_wait_for_tasks_never_wait_for_each_other() {
        let work = |n: usize| (0..200 + n).collect::<Vec<_>>().par_iter().with_max_len(1).map(|i| (0..500 * (i % 3)).sum::<usize>()).sum::<usize>();
        std::thread::scope(|s| {
            for n in 0..16 {
                s.spawn(move || {
                    let mut ahead: Option<Task<usize>> = None;
                    for _ in 0..200 {
                        let done = run(|| {
                            work(n);
                            ahead.take().map(Task::wait)
                        });
                        assert!(done.is_none_or(|sum| sum == work(n)));
                        ahead = Some(Task::new(move || work(n)));
                    }
                });
            }
        });
    }

    /// The solver's threads wait for each other in the middle of a step. With
    /// more simulations than there are of them none waits for good.
    #[test]
    fn many_simulations_have_their_bodies_moved_at_once() {
        use rapier3d::prelude::*;
        let (done, all) = channel();
        for k in 0..12 {
            let done = done.clone();
            std::thread::spawn(move || {
                // (what moves has the solver look after its tree in every step)
                let mut pw = PhysicsWorld::new();
                for i in 0..400 {
                    let at = Vector::new((i % 20) as f32 * 3.0, (i / 20) as f32 * 3.0, 0.0);
                    let body = pw.insert_body(RigidBodyBuilder::dynamic().translation(at).linvel(Vector::new(0.0, 0.0, 9.0)).can_sleep(false).build());
                    pw.insert_collider(ColliderBuilder::cuboid(0.5, 0.5, 0.5).build(), Some(body));
                }
                let mut pw = Lent::new(pw);
                for _ in 0..500 {
                    if k % 2 == 0 {
                        pw.lend(have_solved, |pw| solve(|| pw.step()));
                    } else {
                        solve(|| pw.step());
                    }
                }
                pw.wait();
                done.send(()).unwrap();
            });
        }
        for k in 0..12 {
            all.recv_timeout(std::time::Duration::from_secs(120)).unwrap_or_else(|_| panic!("after {k} of 12 simulations the solver stands still"));
        }
    }

    #[test]
    fn what_goes_wrong_with_a_task_goes_wrong_where_it_is_asked_for() {
        let mut task: Task<()> = Task::new(|| std::panic::panic_any("no"));
        while !task.done() {
            std::thread::yield_now();
        }
        let wrong = catch_unwind(AssertUnwindSafe(|| task.wait())).unwrap_err();
        assert_eq!(wrong.downcast_ref(), Some(&"no"));
    }

    /// Whatever is shared out comes back in the order it was asked for, few
    /// things or many.
    #[test]
    fn what_is_shared_out_comes_back_in_order() {
        for n in [0, 1, 7, 2 * BATCH, 4 * BRICKS + 3] {
            let of: Vec<usize> = (0..n).collect();
            let twice: Vec<usize> = of.iter().map(|i| 2 * i).collect();
            assert_eq!(share(&of, |i| 2 * i), twice);
            assert_eq!(each(&of, |i| 2 * i), twice);
            assert_eq!(map(&of, |i| 2 * i), twice);
            assert_eq!(batches(&of, |some| some.iter().map(|i| 2 * i).collect::<Vec<_>>()).concat(), twice);
            // (each of its threads has tools of its own)
            assert_eq!(survey(Vec::new, &of, |seen, &i| (seen.push(i), 2 * i).1), twice);
        }
    }

    /// A host in the middle of its frame has its work done by the threads for
    /// ticks. A thread that a game began itself does not: its long jobs would
    /// keep ticks waiting.
    #[test]
    fn only_the_host_has_the_threads_for_ticks() {
        let on_ticks = || share(&[(); 32], |()| std::thread::current().name().is_some_and(|name| name.starts_with("tick"))).into_iter().filter(|&t| t).count();
        let of = |begin: fn()| std::thread::scope(|s| s.spawn(move || (begin(), on_ticks()).1).join().unwrap());
        assert_eq!(of(|| ()), 0);
        assert_eq!(of(|| tick(|| ())), 32);
        assert_eq!(of(frame_thread), 32);
    }

    /// Kinds of background work at once take no more cores than they may, and
    /// all of it gets done.
    #[test]
    fn background_work_keeps_to_its_cores() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        for cores in [1, 2, 4] {
            let (gate, busy, done) = (Gate::new(cores), AtomicUsize::new(0), AtomicUsize::new(0));
            std::thread::scope(|s| {
                for i in 0..12 {
                    let kind = [Background::Ahead, Background::Draft, Background::Near, Background::Coarse][i % 4];
                    let (gate, busy, done) = (&gate, &busy, &done);
                    s.spawn(move || {
                        for n in 0..200 {
                            let _core = gate.take(kind);
                            assert!(busy.fetch_add(1, SeqCst) < cores);
                            if n % 8 == i % 8 {
                                std::thread::yield_now();
                            }
                            busy.fetch_sub(1, SeqCst);
                            done.fetch_add(1, SeqCst);
                        }
                    });
                }
            });
            assert_eq!(done.into_inner(), 12 * 200);
            let c = gate.state.into_inner().unwrap();
            assert_eq!((c.busy, c.waiting, c.running), (0, [0; 4], [0; 4]));
        }
    }

    /// A core that comes free goes to the coarse levels if they have none,
    /// also when whoever had it wants it back at once.
    #[test]
    fn the_coarse_levels_get_the_next_core() {
        for cores in [1, 2, 4] {
            let (gate, order) = (Gate::new(cores), Mutex::new(vec![]));
            let mut held: Vec<Core> = (0..cores).map(|_| gate.take(Background::Ahead)).collect();
            std::thread::scope(|s| {
                s.spawn(|| {
                    let _core = gate.take(Background::Coarse);
                    order.lock().unwrap().push(Background::Coarse);
                });
                while gate.state.lock().unwrap().waiting[COARSE] == 0 {
                    std::thread::yield_now();
                }
                for _ in 0..3 {
                    drop(held.pop());
                    held.push(gate.take(Background::Ahead));
                    order.lock().unwrap().push(Background::Ahead);
                }
                held.clear();
            });
            assert_eq!(order.into_inner().unwrap()[0], Background::Coarse, "of {cores}");
        }
    }

    /// Where there is one core the coarse levels have it by turns only.
    #[test]
    fn the_coarse_levels_leave_the_only_core_to_others() {
        let (gate, order) = (Gate::new(1), Mutex::new(vec![]));
        let first = gate.take(Background::Ahead);
        std::thread::scope(|s| {
            for kind in [Background::Coarse, Background::Coarse, Background::Ahead, Background::Ahead] {
                let (gate, order) = (&gate, &order);
                s.spawn(move || {
                    let _core = gate.take(kind);
                    order.lock().unwrap().push(kind);
                });
            }
            while gate.state.lock().unwrap().waiting != [2, 0, 0, 2] {
                std::thread::yield_now();
            }
            drop(first);
        });
        use Background::{Ahead, Coarse};
        assert_eq!(order.into_inner().unwrap(), [Coarse, Ahead, Coarse, Ahead]);
    }
}
