//! Card time per submission, for lane A's meter (PLAN 17.2): each of the game's executes on a
//! direct or compute queue is bracketed by two timestamps of ours; once the submission's fence
//! value has passed, the difference goes to `host::meter::card`.

use windows::core::{Interface, Result};
use windows::Win32::Graphics::Direct3D12::*;

/// Submissions in flight that can be timed at once per queue (more go untimed, counted).
const SLOTS: usize = 64;

pub(crate) static TIMED: host::Counter = host::Counter::new("gfx: submissions timed on the card");
static UNTIMED: host::Counter = host::Counter::new("gfx: submissions not timed (every timestamp slot in flight)");

struct Slot {
    _alloc: ID3D12CommandAllocator,
    begin: ID3D12GraphicsCommandList,
    end: ID3D12GraphicsCommandList,
    /// The queue's fence value this slot's submission signals (0: free).
    value: u64,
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

pub(crate) struct Stamps {
    _heap: ID3D12QueryHeap,
    _readback: ID3D12Resource,
    times: *const u64,
    /// Milliseconds per tick.
    ms: f64,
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
            slots.push(Slot { begin, end, _alloc: alloc, value: 0, queue: 0, lists: Vec::new() });
        }
        let ms = 1e3 / unsafe { q.GetTimestampFrequency() }? as f64;
        Ok(Some(Stamps { _heap: heap, _readback: rb, times: times as *const u64, ms, slots, open: None }))
    }

    /// Report every timed submission whose value `completed` has reached.
    pub(crate) fn collect(&mut self, completed: u64) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if s.value != 0 && s.value <= completed {
                let (t0, t1) = unsafe { (*self.times.add(2 * i), *self.times.add(2 * i + 1)) };
                let ms = t1.saturating_sub(t0) as f64 * self.ms;
                host::meter::card(ms, false);
                if ms > 200.0 {
                    host::log!("gfx: a submission took {ms:.0} ms on the card: value {}, {}", s.value, describe(s.queue, &s.lists));
                }
                TIMED.hit();
                s.value = 0;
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
            s.queue = queue;
            s.lists.clear();
            s.lists.extend(lists.iter().map(|&l| l as usize));
        }
    }
}
