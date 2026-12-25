//! GPU timestamps of the passes of a frame.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// GPU time per pass of the last frame, in ms (0 for a pass that did not run).
#[derive(Clone, Copy, Debug, Default)]
pub struct PassTimes {
    pub trace: f64,
    /// Primary traversal and shading are included in trace. Available
    /// when the device enables timestamps inside compute passes.
    pub primary: Option<f64>,
    pub shading: Option<f64>,
    /// Also inside trace: the sun map and sky probes before the primary
    /// rays, and the water reflections after the shading.
    pub before: Option<f64>,
    pub after: Option<f64>,
    /// Particles, grass and flames.
    pub particles: f64,
    /// Glass and polished surfaces.
    pub glass: f64,
    /// The water the eye is in.
    pub water: f64,
    pub taa: f64,
    pub blit: f64,
}

impl PassTimes {
    pub fn total(&self) -> f64 {
        self.trace + self.particles + self.glass + self.water + self.taa + self.blit
    }
}

/// The timed parts of a frame, in [`GpuTimer`]'s order: each has a query
/// where it begins and one where it ends, and may span several passes.
#[derive(Clone, Copy)]
pub(crate) enum Timed {
    Trace,
    Particles,
    Glass,
    Water,
    Taa,
    Blit,
}

const TIMED: [Timed; 6] = [Timed::Trace, Timed::Particles, Timed::Glass, Timed::Water, Timed::Taa, Timed::Blit];
/// The queries inside the trace, after those: before the primary rays,
/// before the shading and after it.
const INSIDE: u32 = TIMED.len() as u32 * 2;
pub(crate) const PRIMARY: u32 = INSIDE;
pub(crate) const SHADING: u32 = INSIDE + 1;
pub(crate) const SHADED: u32 = INSIDE + 2;

/// Which parts ran in a frame.
type Ran = [bool; TIMED.len()];

/// Timestamp queries around the frame's passes (when the device has
/// `TIMESTAMP_QUERY`): resolved into a buffer read back on demand.
pub(crate) struct GpuTimer {
    set: wgpu::QuerySet,
    /// The device takes timestamps inside compute passes.
    detailed: bool,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    period_ns: f32,
    /// What ran in the frame whose times are in the read buffer.
    ran: Ran,
    /// Live mode ([`crate::Renderer::set_live_times`]): the read buffer is
    /// mapped without waiting and read a few frames later. `MAP_*` below.
    pub(crate) live: bool,
    map_state: Arc<AtomicU8>,
    /// The times read last in live mode.
    last: Option<PassTimes>,
}

/// The read buffer is free: the next frame's times may be copied into it.
const MAP_IDLE: u8 = 0;
/// Waiting for the GPU to map it.
const MAP_PENDING: u8 = 1;
/// Mapped: ready to read.
const MAP_READY: u8 = 2;

impl GpuTimer {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let detailed = device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
        let count = if detailed { SHADED + 1 } else { INSIDE };
        let buffer =
            |label, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: u64::from(count) * 8, usage, mapped_at_creation: false });
        use wgpu::BufferUsages as U;
        Some(Self {
            detailed,
            set: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("pass times"), ty: wgpu::QueryType::Timestamp, count }),
            resolve: buffer("pass times resolve", U::QUERY_RESOLVE | U::COPY_SRC),
            read: buffer("pass times read", U::COPY_DST | U::MAP_READ),
            period_ns: queue.get_timestamp_period(),
            ran: Ran::default(),
            live: false,
            map_state: Default::default(),
            last: None,
        })
    }

    /// A compute pass of `part`: its first (`begins`), its last (`ends`) or both.
    pub(crate) fn compute(&self, part: Timed, begins: bool, ends: bool) -> wgpu::ComputePassTimestampWrites<'_> {
        let i = part as u32 * 2;
        wgpu::ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: begins.then_some(i),
            end_of_pass_write_index: ends.then_some(i + 1),
        }
    }

    /// The same for a render pass.
    pub(crate) fn render(&self, part: Timed, begins: bool, ends: bool) -> wgpu::RenderPassTimestampWrites<'_> {
        let w = self.compute(part, begins, ends);
        wgpu::RenderPassTimestampWrites {
            query_set: w.query_set,
            beginning_of_pass_write_index: w.beginning_of_pass_write_index,
            end_of_pass_write_index: w.end_of_pass_write_index,
        }
    }

    /// Take the time inside the trace, if the device can.
    pub(crate) fn mark(&self, pass: &mut wgpu::ComputePass<'_>, query: u32) {
        if self.detailed {
            pass.write_timestamp(&self.set, query);
        }
    }

    /// End the frame `enc`, in which the parts `ran`. Returns whether its
    /// times go to the read buffer to be mapped ([`Self::map`], once it is
    /// submitted).
    pub(crate) fn finish(&mut self, enc: &mut wgpu::CommandEncoder, ran: impl Fn(Timed) -> bool) -> bool {
        let ran = TIMED.map(ran);
        // every query must be written before it is resolved (Vulkan waits
        // for it otherwise): empty passes stand in for the skipped ones
        for part in TIMED.into_iter().filter(|&p| !ran[p as usize]) {
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("timer filler"), timestamp_writes: Some(self.compute(part, true, true)) });
        }
        enc.resolve_query_set(&self.set, 0..(self.read.size() / 8) as u32, &self.resolve, 0);
        // live: only into a read buffer that is not mapped or waiting
        if self.live && self.map_state.load(Ordering::Acquire) != MAP_IDLE {
            return false;
        }
        enc.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, self.read.size());
        self.ran = ran;
        self.live
    }

    /// Have the read buffer mapped in the background.
    pub(crate) fn map(&self) {
        let state = self.map_state.clone();
        state.store(MAP_PENDING, Ordering::Release);
        self.read.slice(..).map_async(wgpu::MapMode::Read, move |r| state.store(if r.is_ok() { MAP_READY } else { MAP_IDLE }, Ordering::Release));
    }

    /// The latest times read in live mode; collects a mapped result.
    pub(crate) fn live_times(&mut self, device: &wgpu::Device) -> Option<PassTimes> {
        if !self.live {
            return None;
        }
        device.poll(wgpu::Maintain::Poll);
        if self.map_state.load(Ordering::Acquire) == MAP_READY {
            self.last = Some(self.take());
            self.map_state.store(MAP_IDLE, Ordering::Release);
        }
        self.last
    }

    /// The times of the last frame, waited for (in live mode: the latest read).
    pub(crate) fn times(&self, device: &wgpu::Device) -> Option<PassTimes> {
        if self.live {
            return self.last;
        }
        self.read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        Some(self.take())
    }

    /// The times in the mapped read buffer (ticks to ms), which is unmapped.
    fn take(&self) -> PassTimes {
        let times = {
            let data = self.read.slice(..).get_mapped_range();
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            let span = |a: u32, b: u32| ticks[b as usize].saturating_sub(ticks[a as usize]) as f64 * self.period_ns as f64 / 1e6;
            let part = |p: Timed| if self.ran[p as usize] { span(p as u32 * 2, p as u32 * 2 + 1) } else { 0.0 };
            let inside = |a, b| self.detailed.then(|| span(a, b));
            let (begin, end) = (Timed::Trace as u32 * 2, Timed::Trace as u32 * 2 + 1);
            PassTimes {
                trace: part(Timed::Trace),
                primary: inside(PRIMARY, SHADING),
                shading: inside(SHADING, SHADED),
                before: inside(begin, PRIMARY),
                after: inside(SHADED, end).filter(|_| self.ran[Timed::Particles as usize]),
                particles: part(Timed::Particles),
                glass: part(Timed::Glass),
                water: part(Timed::Water),
                taa: part(Timed::Taa),
                blit: part(Timed::Blit),
            }
        };
        self.read.unmap();
        times
    }
}
