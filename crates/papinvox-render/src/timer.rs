//! GPU timestamps of the passes of a frame.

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
    /// Particles, grass and flames, and glass and polished surfaces after.
    pub particles: f64,
    pub taa: f64,
    pub blit: f64,
}

impl PassTimes {
    pub fn total(&self) -> f64 {
        self.trace + self.particles + self.taa + self.blit
    }
}

/// Timestamp queries around the frame's passes (when the device has
/// `TIMESTAMP_QUERY`): two per pass, resolved into a buffer read back on demand.
pub(crate) struct GpuTimer {
    pub(crate) set: wgpu::QuerySet,
    pub(crate) detailed: bool,
    pub(crate) resolve: wgpu::Buffer,
    pub(crate) read: wgpu::Buffer,
    pub(crate) period_ns: f32,
    pub(crate) ran: [bool; TIMER_PASSES],
    /// Live mode ([`crate::Renderer::set_live_times`]): the read buffer is
    /// mapped without waiting and read a few frames later. `MAP_*` below.
    pub(crate) live: bool,
    pub(crate) map_state: std::sync::Arc<std::sync::atomic::AtomicU8>,
    /// The times read last in live mode.
    pub(crate) last: Option<PassTimes>,
    /// Which passes ran in the frame whose times are being mapped.
    pub(crate) mapped_ran: [bool; TIMER_PASSES],
}

/// The read buffer is free: the next frame's times may be copied into it.
pub(crate) const MAP_IDLE: u8 = 0;
/// Waiting for the GPU to map it.
pub(crate) const MAP_PENDING: u8 = 1;
/// Mapped: ready to read.
pub(crate) const MAP_READY: u8 = 2;

pub(crate) const TIMER_PASSES: usize = 4; // trace, particles, taa, blit

impl GpuTimer {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let detailed = device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
        let n = (TIMER_PASSES * 2) as u32 + if detailed { 3 } else { 0 };
        let size = n as u64 * 8;
        Some(Self {
            detailed,
            set: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("pass times"), ty: wgpu::QueryType::Timestamp, count: n }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pass times resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            read: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pass times read"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            period_ns: queue.get_timestamp_period(),
            ran: [false; TIMER_PASSES],
            live: false,
            map_state: Default::default(),
            last: None,
            mapped_ran: [false; TIMER_PASSES],
        })
    }

    /// The pass times in the mapped read buffer (ticks to ms).
    pub(crate) fn times_of(&self, ticks: &[u64], ran: [bool; TIMER_PASSES]) -> PassTimes {
        let ms = |i: usize| if ran[i] { ticks[i * 2 + 1].saturating_sub(ticks[i * 2]) as f64 * self.period_ns as f64 / 1e6 } else { 0.0 };
        let interval = |i: usize| self.detailed.then(|| ticks[i + 1].saturating_sub(ticks[i]) as f64 * self.period_ns as f64 / 1e6);
        let span = |a: usize, b: usize| self.detailed.then(|| ticks[b].saturating_sub(ticks[a]) as f64 * self.period_ns as f64 / 1e6);
        PassTimes {
            trace: ms(0),
            primary: interval(8),
            shading: interval(9),
            before: span(0, 8),
            after: span(10, 1).filter(|_| ran[1]),
            particles: ms(1),
            taa: ms(2),
            blit: ms(3),
        }
    }

    pub(crate) fn compute(&self, pass: usize) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(pass as u32 * 2),
            end_of_pass_write_index: Some(pass as u32 * 2 + 1),
        }
    }
}
