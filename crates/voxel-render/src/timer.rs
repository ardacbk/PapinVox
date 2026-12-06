//! GPU timestamps of the passes of a frame.

/// GPU time per pass of the last frame, in ms (0 for a pass that did not run).
#[derive(Clone, Copy, Debug, Default)]
pub struct PassTimes {
    pub trace: f64,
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
    pub(crate) resolve: wgpu::Buffer,
    pub(crate) read: wgpu::Buffer,
    pub(crate) period_ns: f32,
    pub(crate) ran: [bool; TIMER_PASSES],
}

pub(crate) const TIMER_PASSES: usize = 4; // trace, particles, taa, blit

impl GpuTimer {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let n = (TIMER_PASSES * 2) as u32;
        let size = n as u64 * 8;
        Some(Self {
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
        })
    }

    pub(crate) fn compute(&self, pass: usize) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(pass as u32 * 2),
            end_of_pass_write_index: Some(pass as u32 * 2 + 1),
        }
    }
}
