//! Card time per submission, for lane A's meter (PLAN 17.2): each of the game's executes on a
//! direct or compute queue is bracketed by two timestamps of ours; once the submission's fence
//! value has passed, the difference goes to `host::meter::card`, and calibrated QPC intervals go
//! to `host::frames::card_interval` for per-frame GPU busy time (`card_busy_ms`, I1).

use std::time::{Duration, Instant};

use windows::core::{Interface, Result};
use windows::Win32::Graphics::Direct3D12::*;

/// Submissions in flight that can be timed at once per queue (more go untimed, counted).
const SLOTS: usize = 64;

/// How often to refresh `ID3D12CommandQueue::GetClockCalibration` to avoid long-run oscillator
/// drift between the GPU timestamp counter and the processor's QPC clock.
const CAL_REFRESH: Duration = Duration::from_secs(30);

pub(crate) static TIMED: host::Counter = host::Counter::new("gfx: submissions timed on the card");
static UNTIMED: host::Counter = host::Counter::new("gfx: submissions not timed (every timestamp slot in flight)");

struct Slot {
    _alloc: ID3D12CommandAllocator,
    begin: ID3D12GraphicsCommandList,
    end: ID3D12GraphicsCommandList,
    /// The queue's fence value this slot's submission signals (0: free).
    value: u64,
    /// 1-based present frame number active when this submission was recorded (0: none).
    present: u64,
    /// The game queue object pointer (for lazy formatting only on slow/hung submissions).
    queue: usize,
    /// Its game lists (their objects), whose call traces a stall report writes (trace.rs).
    lists: Vec<usize>,
}

fn describe(queue: usize, lists: &[usize]) -> String {
    let names: Vec<String> = lists
        .iter()
        .take(40)
        .map(|&l| crate::object_name(crate::real_of(l as *mut std::ffi::c_void)))
        .collect();
    format!("queue {queue:#x}, {} lists {names:x?}", lists.len())
}

/// Sample a correlated `(gpu_tick, cpu_qpc)` clock pair from `q`, or `None` if unsupported
/// (e.g. WARP or a queue without clock calibration).
fn calibrate(q: &ID3D12CommandQueue) -> Option<(u64, u64)> {
    let (mut gpu, mut cpu) = (0u64, 0u64);
    unsafe { q.GetClockCalibration(&mut gpu, &mut cpu) }.ok()?;
    Some((gpu, cpu))
}

/// Convert a GPU timestamp tick `ts` onto the processor's QPC clock using a calibrated
/// `(cal_gpu, cal_cpu)` pair and the respective counter frequencies. Returns `None` if either
/// frequency is zero, signed `i128` arithmetic overflows, or the result is negative / exceeds
/// `u64::MAX`.
fn gpu_to_qpc(ts: u64, cal_gpu: u64, cal_cpu: u64, gpu_freq: u64, qpc_freq: u64) -> Option<u64> {
    if gpu_freq == 0 || qpc_freq == 0 {
        return None;
    }
    let delta = ts as i128 - cal_gpu as i128;
    let scaled = delta.checked_mul(qpc_freq as i128)?;
    let qpc_delta = scaled / gpu_freq as i128;
    let res = (cal_cpu as i128).checked_add(qpc_delta)?;
    u64::try_from(res).ok()
}

pub(crate) struct Stamps {
    _heap: ID3D12QueryHeap,
    _readback: ID3D12Resource,
    times: *const u64,
    /// Queue timestamp counter frequency in ticks per second.
    gpu_freq: u64,
    /// Milliseconds per tick.
    ms: f64,
    /// Queue reference kept for periodic `GetClockCalibration` refreshes.
    queue: ID3D12CommandQueue,
    /// Latest `(cal_gpu, cal_cpu_qpc)` clock calibration pair (`None` if unsupported).
    calibration: Option<(u64, u64)>,
    /// When `calibration` was last refreshed.
    last_cal: Instant,
    slots: Vec<Slot>,
    /// The slot the last `bracket` handed out, waiting for its value.
    open: Option<usize>,
}
unsafe impl Send for Stamps {}

impl Stamps {
    /// Timestamps for a queue (None for a copy queue, which may not have them).
    pub(crate) fn make(dev: &ID3D12Device, q: &ID3D12CommandQueue) -> Result<Option<Stamps>> {
        let ty = unsafe { q.GetDesc() }.Type;
        // `VICTORY_STAMPS=0`: no card-time bracket (for isolating a failure).
        if (ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE) || std::env::var("VICTORY_STAMPS").as_deref() == Ok("0") {
            return Ok(None);
        }
        let mut heap: Option<ID3D12QueryHeap> = None;
        unsafe { dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * SLOTS as u32, NodeMask: 0 }, &mut heap) }?;
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 16 * SLOTS as u64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut rb: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb) }?;
        let rb = rb.unwrap();
        let mut times = std::ptr::null_mut();
        unsafe { rb.Map(0, None, Some(&mut times)) }?;
        let heap = heap.unwrap();
        // Each slot's two lists recorded once: the same commands every use (a slot is used again
        // only after its last submission completed), so a submit records nothing.
        let mut slots = Vec::with_capacity(SLOTS);
        for k in 0..SLOTS {
            let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(ty) }?;
            let q = k as u32 * 2;
            let list = |end: &str, f: &dyn Fn(&ID3D12GraphicsCommandList)| -> Result<ID3D12GraphicsCommandList> {
                let l: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, ty, &alloc, None) }?;
                crate::name_object(&l.cast()?, &format!("timing {end} {k}"));
                f(&l);
                unsafe { l.Close() }?;
                Ok(l)
            };
            let begin = list("begin", &|l| unsafe { l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, q) })?;
            let end = list("end", &|l| unsafe {
                l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, q + 1);
                l.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, q, 2, &rb, 8 * q as u64);
            })?;
            slots.push(Slot { begin, end, _alloc: alloc, value: 0, present: 0, queue: 0, lists: Vec::new() });
        }
        let gpu_freq = unsafe { q.GetTimestampFrequency() }?;
        let ms = 1e3 / gpu_freq as f64;
        let calibration = calibrate(q);
        let last_cal = Instant::now();
        Ok(Some(Stamps {
            _heap: heap,
            _readback: rb,
            times: times as *const u64,
            gpu_freq,
            ms,
            queue: q.clone(),
            calibration,
            last_cal,
            slots,
            open: None,
        }))
    }

    /// Report every timed submission whose value `completed` has reached.
    pub(crate) fn collect(&mut self, completed: u64) {
        if self.calibration.is_some() && self.last_cal.elapsed() >= CAL_REFRESH {
            self.last_cal = Instant::now();
            if let Some(cal) = calibrate(&self.queue) {
                self.calibration = Some(cal);
            }
        }
        let qpc_freq = host::frames::qpc_freq();
        for (i, s) in self.slots.iter_mut().enumerate() {
            if s.value != 0 && s.value <= completed {
                let (t0, t1) = unsafe { (*self.times.add(2 * i), *self.times.add(2 * i + 1)) };
                let ms = t1.saturating_sub(t0) as f64 * self.ms;
                host::meter::card(ms, false);
                if let Some((cal_gpu, cal_cpu)) = self.calibration {
                    if s.present != 0 && t1 > t0 {
                        if let (Some(start_qpc), Some(end_qpc)) = (
                            gpu_to_qpc(t0, cal_gpu, cal_cpu, self.gpu_freq, qpc_freq),
                            gpu_to_qpc(t1, cal_gpu, cal_cpu, self.gpu_freq, qpc_freq),
                        ) {
                            host::frames::card_interval(s.present, start_qpc, end_qpc);
                        }
                    }
                }
                if ms > 200.0 {
                    host::log!("gfx: a submission took {ms:.0} ms on the card: value {}, {}", s.value, describe(s.queue, &s.lists));
                }
                TIMED.hit();
                s.value = 0;
                s.present = 0;
            }
        }
    }

    /// The two lists to run before and after the game's (None: every slot is in flight).
    pub(crate) fn bracket(&mut self) -> Option<(*mut std::ffi::c_void, *mut std::ffi::c_void)> {
        let Some(i) = self.slots.iter().position(|s| s.value == 0) else {
            UNTIMED.hit();
            return None;
        };
        let s = &self.slots[i];
        self.open = Some(i);
        Some((s.begin.as_raw(), s.end.as_raw()))
    }

    /// The timed submissions the card has not finished: (the value each signals, what it is, its
    /// game lists).
    pub(crate) fn in_flight(&self, completed: u64) -> Vec<(u64, String, Vec<usize>)> {
        self.slots
            .iter()
            .filter(|s| s.value != 0 && s.value > completed)
            .map(|s| (s.value, describe(s.queue, &s.lists), s.lists.clone()))
            .collect()
    }

    /// The submission `bracket` timed signals `value`.
    pub(crate) fn submitted(&mut self, value: u64, queue: usize, lists: &[*mut std::ffi::c_void]) {
        if let Some(i) = self.open.take() {
            let s = &mut self.slots[i];
            s.value = value;
            s.present = host::frames::current_frame();
            s.queue = queue;
            s.lists.clear();
            s.lists.extend(lists.iter().map(|&l| l as usize));
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn gpu_to_qpc_converts_after_before_and_at_calibration() {
        // 25 MHz GPU counter vs 10 MHz QPC counter (ratio 2.5 GPU ticks per QPC tick).
        let gpu_freq = 25_000_000u64;
        let qpc_freq = 10_000_000u64;
        let cal_gpu = 1_000_000_000u64;
        let cal_cpu = 500_000_000u64;

        // Exact calibration point.
        assert_eq!(gpu_to_qpc(cal_gpu, cal_gpu, cal_cpu, gpu_freq, qpc_freq), Some(cal_cpu));

        // 1.5 seconds after calibration: +37.5M GPU ticks => +15M QPC ticks.
        assert_eq!(
            gpu_to_qpc(cal_gpu + 37_500_000, cal_gpu, cal_cpu, gpu_freq, qpc_freq),
            Some(cal_cpu + 15_000_000)
        );

        // 2.0 seconds before calibration: -50M GPU ticks => -20M QPC ticks.
        assert_eq!(
            gpu_to_qpc(cal_gpu - 50_000_000, cal_gpu, cal_cpu, gpu_freq, qpc_freq),
            Some(cal_cpu - 20_000_000)
        );

        // 100 MHz GPU vs 10 MHz QPC (10:1), short 4 ms submission interval.
        let s0 = gpu_to_qpc(10_000_000_000, 10_000_000_000, 1_000_000_000, 100_000_000, 10_000_000).unwrap();
        let s1 = gpu_to_qpc(10_000_400_000, 10_000_000_000, 1_000_000_000, 100_000_000, 10_000_000).unwrap();
        assert_eq!(s1 - s0, 40_000); // 4 ms at 10 MHz QPC
    }

    #[test]
    fn gpu_to_qpc_rejects_zero_freq_negative_and_overflow() {
        // Zero frequencies must return None without dividing by zero.
        assert_eq!(gpu_to_qpc(100, 100, 100, 0, 10_000_000), None);
        assert_eq!(gpu_to_qpc(100, 100, 100, 25_000_000, 0), None);

        // Timestamp far enough before calibration that the resulting QPC tick would be negative.
        assert_eq!(gpu_to_qpc(0, 25_000_000, 5_000_000, 25_000_000, 10_000_000), None);

        // Result exceeding u64::MAX.
        assert_eq!(gpu_to_qpc(200, 100, u64::MAX - 5, 10, 10), None);

        // Multiplication overflow in i128 (u64::MAX * u64::MAX > i128::MAX).
        assert_eq!(gpu_to_qpc(u64::MAX, 0, 1000, 1, u64::MAX), None);
    }
}
