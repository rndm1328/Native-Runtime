//! CARD (`VICTORY_CARD=1`, run alone): where a batched build call's time goes on the real card,
//! by the stages the frame meter's columns carry (`rt::stage`), for geometry in the game's packed
//! forms at the sizes a world gives. Its own process: native ray tracing's images are a switch
//! read once (`VICTORY_NATIVE_RT=1` times the calls with images).
//!
//! `VICTORY_CARD=1 cargo test --release --offline -p rt --test stages -- --ignored --nocapture`

use std::ffi::c_void;
use std::sync::Mutex;

use rt::BatchedDesc2;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

struct Gpu {
    dev: ID3D12Device5,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList4,
    fence: ID3D12Fence,
    value: u64,
}

impl Gpu {
    /// The first hardware adapter by performance, with no debug layer (its checks are not timed).
    fn new() -> Gpu {
        unsafe {
            let f: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter1 = f.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE).unwrap();
            let d = a.GetDesc1().unwrap();
            assert!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0, "the software renderer is no card");
            println!("card: {}", String::from_utf16_lossy(&d.Description).trim_end_matches('\0'));
            let mut dev: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut dev).unwrap();
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList4 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            Gpu { dev, queue, alloc, list, fence, value: 0 }
        }
    }

    /// The list runs to its end on the card; milliseconds from the submit to the fence.
    fn submit(&mut self) -> f64 {
        unsafe {
            self.list.Close().unwrap();
            let t = std::time::Instant::now();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            self.fence.SetEventOnCompletion(self.value, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            self.dev.GetDeviceRemovedReason().unwrap();
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
            ms
        }
    }

    unsafe fn buffer(&self, heap: D3D12_HEAP_PROPERTIES, flags: D3D12_HEAP_FLAGS, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        self.dev.CreateCommittedResource(&heap, flags, &desc, state, None, &mut r).unwrap();
        r.unwrap()
    }
}

/// The game's memory for the test: one buffer the processor reads and the card reads and writes,
/// homed at the address the processor reads it at, carved in order.
struct GameMemory {
    base: *mut u8,
    size: usize,
    used: usize,
    _buf: ID3D12Resource,
}

impl GameMemory {
    fn new(g: &Gpu, size: usize) -> GameMemory {
        unsafe {
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
            let buf = g.buffer(hp, D3D12_HEAP_FLAG_NONE, size as u64, true, D3D12_RESOURCE_STATE_COMMON);
            let mut p = std::ptr::null_mut();
            buf.Map(0, None, Some(&mut p)).unwrap();
            mem::set_home(p as usize, size, &buf, 0);
            GameMemory { base: p as *mut u8, size, used: 0, _buf: buf }
        }
    }

    /// `bytes` in the game's memory (256-aligned); their address. `room`: bytes kept after them.
    fn put(&mut self, bytes: &[u8], room: usize) -> u64 {
        let at = self.used;
        let n = (bytes.len() + room).next_multiple_of(256);
        assert!(at + n <= self.size, "the test's game memory is full");
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.base.add(at), bytes.len()) };
        self.used += n;
        self.base as u64 + at as u64
    }
}

/// A grid of `side` by `side` quads in the two forms only the game's builder reads: its indices
/// as a cluster stream (index format R16_TYPELESS; clusters of 32 quads of one row) and its
/// vertices quantized (vertex format R32G32_FLOAT, 8 bytes each, the header just before them).
/// Returns the description and its triangle count.
fn packed_grid(m: &mut GameMemory, side: usize, lift: f32) -> (D3D12_RAYTRACING_GEOMETRY_DESC, u32) {
    let row = side + 1;
    assert!(row * row <= 65536, "a stream's vertex numbers are 16 bits");
    let mut clusters: Vec<u32> = Vec::new();
    let mut triangles: Vec<u32> = Vec::new();
    let mut pool: Vec<u16> = Vec::new();
    for y in 0..side {
        for x0 in (0..side).step_by(32) {
            let n = (side - x0).min(32);
            let cluster = clusters.len() as u32 / 4;
            let base = pool.len() as u32;
            // The cluster's part of the pool: the quads' upper vertices, then their lower ones.
            for dy in 0..2 {
                for dx in 0..=n {
                    pool.push(((y + dy) * row + x0 + dx) as u16);
                }
            }
            clusters.extend([(base >> 16 & 1) << 14, base & 0xffff, 0, 0]);
            for q in 0..n as u32 {
                let (a, b, c, d) = (q, q + 1, n as u32 + 1 + q, n as u32 + 2 + q);
                triangles.push(cluster << 21 | c << 14 | b << 7 | a);
                triangles.push(cluster << 21 | c << 14 | d << 7 | b);
            }
        }
    }
    let count = triangles.len() as u32;
    let mut stream: Vec<u8> = Vec::new();
    for w in [clusters.len() as u32 / 4, count, pool.len() as u32].iter().chain(&clusters).chain(&triangles) {
        stream.extend_from_slice(&w.to_le_bytes());
    }
    for v in &pool {
        stream.extend_from_slice(&v.to_le_bytes());
    }
    // Before the vertices: origin, the axis order word, scale and a word not read.
    let mut verts: Vec<u8> = vec![0u8; 96];
    for f in [0.0f32, 0.0, lift] {
        verts.extend_from_slice(&f.to_le_bytes());
    }
    verts.extend_from_slice(&2u32.to_le_bytes());
    for f in [0.01f32, 0.01, 0.01, 0.0] {
        verts.extend_from_slice(&f.to_le_bytes());
    }
    for y in 0..row as u32 {
        for x in 0..row as u32 {
            let (q0, q1, q2) = (x * 16, y * 16, (x ^ y) & 15);
            verts.extend_from_slice(&(q0 << 8 | (q1 & 0xff)).to_le_bytes());
            verts.extend_from_slice(&(q2 << 16 | q1 >> 8).to_le_bytes());
        }
    }
    let ib = m.put(&stream, 0);
    let vb = m.put(&verts, 0) + 128;
    let d = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                IndexFormat: DXGI_FORMAT_R16_TYPELESS,
                VertexFormat: DXGI_FORMAT_R32G32_FLOAT,
                IndexCount: count * 3,
                VertexCount: (row * row) as u32,
                IndexBuffer: ib,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: 8 },
                ..Default::default()
            },
        },
    };
    (d, count)
}

fn home(a: u64, n: u64) -> Option<u64> {
    rt::mem_home(a, n)
}

const UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
const REFIT: i32 = UPDATE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
const FAST_TRACE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0;

fn bottom(geom: &D3D12_RAYTRACING_GEOMETRY_DESC, flags: i32) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags),
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geom },
    }
}

/// The game's description of one build at `dest` (a refit: of what is there).
fn desc(inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, dest: u64, post: &[D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC]) -> BatchedDesc2 {
    BatchedDesc2 {
        desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: dest,
            Inputs: inputs,
            SourceAccelerationStructureData: if inputs.Flags.0 & REFIT == REFIT { dest } else { 0 },
            ScratchAccelerationStructureData: 0,
        },
        num_postbuild: post.len() as u32,
        postbuild: post.as_ptr(),
        stream_bytes: 0,
        stream: std::ptr::null(),
    }
}

fn builder(this: &[u64; 3]) -> &Mutex<rt::Builder> {
    unsafe { &*(this[0] as *const Mutex<rt::Builder>) }
}

/// The list runs, then the builder's retired buffers go back to its pools, as after a frame's
/// fence in a run. Milliseconds the card took.
fn frame_ends(g: &mut Gpu, this: &[u64; 3]) -> f64 {
    let card = g.submit();
    let (retired, then) = builder(this).lock().unwrap().drain_for_release();
    drop(retired);
    if let Some(f) = then {
        f();
    }
    card
}

/// `work` (builder calls on the list) timed by stage, then the frame ends. Milliseconds of `work`.
/// The calls are one list recording's, as gfx numbers them in a run (`VICTORY_RT_TEST_UNSHARED=1`:
/// no number, so each call takes buffers of its own).
fn timed(g: &mut Gpu, this: &[u64; 3], what: &str, work: impl FnOnce(&ID3D12GraphicsCommandList4)) -> f64 {
    static RECORDINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let shared = std::env::var_os("VICTORY_RT_TEST_UNSHARED").is_none();
    let _recording = rt::builder::in_recording(if shared { RECORDINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 } else { 0 });
    let call = rt::stage::Call::begin();
    work(&g.list);
    let (total, stages) = call.end();
    let ms = |ticks: u64| ticks as f64 * host::frames::ms_per_tick();
    let parts: Vec<String> = host::frames::RT_STAGE_NAMES.iter().zip(stages).filter(|(_, t)| ms(*t) >= 0.005).map(|(n, t)| format!("{n} {:.2}", ms(t))).collect();
    let card = frame_ends(g, this);
    println!("{:8.2} ms, the card {card:7.2} ms: {what}: {}", ms(total), parts.join(", "));
    ms(total)
}

#[test]
#[ignore = "the card, alone: VICTORY_CARD=1"]
fn a_build_calls_stages_on_the_card() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    // `VICTORY_RT_PREWARM=0`: no spares made ahead and no kind of work done at the builder's
    // making, for what a call costs when its buffers and the driver's first uses fall to it.
    let mut g = Gpu::new();
    println!("native ray tracing's images: {}, spares and first uses at the builder's making: {}, calls share their recording's buffers: {}", rt::images(), std::env::var("VICTORY_RT_PREWARM").as_deref() != Ok("0"), std::env::var_os("VICTORY_RT_TEST_UNSHARED").is_none());

    // The device's own cost of the buffers the builder makes, by kind and size.
    unsafe {
        let heap = |t| D3D12_HEAP_PROPERTIES { Type: t, ..Default::default() };
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        let mib = |n: u64| n << 20;
        let cases: [(&str, D3D12_HEAP_TYPE, D3D12_HEAP_FLAGS, u64, bool, D3D12_RESOURCE_STATES); 9] = [
            ("scratch (card, written by the card, not zeroed) 64 KiB", D3D12_HEAP_TYPE_DEFAULT, not_zeroed, 64 << 10, true, D3D12_RESOURCE_STATE_COMMON),
            ("scratch 1 MiB", D3D12_HEAP_TYPE_DEFAULT, not_zeroed, mib(1), true, D3D12_RESOURCE_STATE_COMMON),
            ("scratch 16 MiB", D3D12_HEAP_TYPE_DEFAULT, not_zeroed, mib(16), true, D3D12_RESOURCE_STATE_COMMON),
            ("scratch 64 MiB", D3D12_HEAP_TYPE_DEFAULT, not_zeroed, mib(64), true, D3D12_RESOURCE_STATE_COMMON),
            ("scratch 256 MiB", D3D12_HEAP_TYPE_DEFAULT, not_zeroed, mib(256), true, D3D12_RESOURCE_STATE_COMMON),
            ("scratch 64 MiB, zeroed", D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, mib(64), true, D3D12_RESOURCE_STATE_COMMON),
            ("structure pool chunk 32 MiB", D3D12_HEAP_TYPE_DEFAULT, not_zeroed, mib(32), true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
            ("upload slab 16 MiB, mapped", D3D12_HEAP_TYPE_UPLOAD, not_zeroed, mib(16), false, D3D12_RESOURCE_STATE_GENERIC_READ),
            ("read-back 4 KiB, mapped", D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_FLAG_NONE, 4096, false, D3D12_RESOURCE_STATE_COPY_DEST),
        ];
        for (name, kind, flags, size, uav, state) in cases {
            let mut made = Vec::new();
            let mut ms = Vec::new();
            let mut address_ms = 0.0f64;
            for _ in 0..4 {
                let t = std::time::Instant::now();
                let b = g.buffer(heap(kind), flags, size, uav, state);
                if kind != D3D12_HEAP_TYPE_DEFAULT {
                    let mut p = std::ptr::null_mut();
                    b.Map(0, None, Some(&mut p)).unwrap();
                }
                ms.push(t.elapsed().as_secs_f64() * 1e3);
                // The first question of a new buffer's card address, apart: a spare made on another
                // thread is asked it on the recording thread.
                let t = std::time::Instant::now();
                b.GetGPUVirtualAddress();
                address_ms = address_ms.max(t.elapsed().as_secs_f64() * 1e3);
                made.push(b);
            }
            let t = std::time::Instant::now();
            drop(made);
            println!("buffer made in {:7.3} {:7.3} {:7.3} {:7.3} ms (its address then asked in at most {address_ms:.3} ms), four released in {:7.3} ms: {name}", ms[0], ms[1], ms[2], ms[3], t.elapsed().as_secs_f64() * 1e3);
        }
    }

    let mut this = Box::new([0u64; 3]);
    let t = std::time::Instant::now();
    unsafe { rt::at::make(this.as_mut_ptr() as *mut c_void, g.dev.clone()) };
    println!("{:8.2} ms: the builder made", t.elapsed().as_secs_f64() * 1e3);
    assert!(this[0] != 0, "no builder on this card");
    let this_p = this.as_ptr() as *mut c_void;
    let compact = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;

    for (label, count, side) in [("256 bottom levels of 512 triangles", 256usize, 16usize), ("128 bottom levels of 4,050 triangles", 128, 45), ("16 bottom levels of 28,800 triangles", 16, 120), ("2 bottom levels of 125,000 triangles", 2, 250)] {
        let mut m = GameMemory::new(&g, 1024 << 20);
        // Destinations: game memory the card writes (an image's place, with images on), of the
        // size the builder answers for the geometry, as the game sizes them.
        let dest = |m: &mut GameMemory, geom: &D3D12_RAYTRACING_GEOMETRY_DESC| {
            let size = builder(&this).lock().unwrap().prebuild(&bottom(geom, UPDATE | FAST_TRACE)).ResultDataMaxSizeInBytes;
            m.put(&[], size as usize)
        };
        let mut geoms = Vec::new();
        // [0], [1]: builds; [2]: builds a compacted size is asked of; [3]: their compacted copies.
        let mut dests: [Vec<u64>; 4] = Default::default();
        let mut sizes = Vec::new();
        for i in 0..count {
            let (d, _) = packed_grid(&mut m, side, i as f32);
            for ds in &mut dests {
                ds.push(dest(&mut m, &d));
            }
            sizes.push(m.put(&[], 8));
            geoms.push(d);
        }
        let batch = |dests: &[u64], flags: i32| -> Vec<BatchedDesc2> { geoms.iter().zip(dests).map(|(geom, &d)| desc(bottom(geom, flags), d, &[])).collect() };

        // A world's arrival in one call, the same at new destinations (the pools hold the first
        // call's buffers by then), and their refit.
        let d = batch(&dests[0], UPDATE | FAST_TRACE);
        timed(&mut g, &this, &format!("{label}, built in one call"), |l| unsafe {
            rt::at::build(this_p, l, &d, &home);
        });
        let d = batch(&dests[1], UPDATE | FAST_TRACE);
        timed(&mut g, &this, &format!("{label}, built in one call at new destinations"), |l| unsafe {
            rt::at::build(this_p, l, &d, &home);
        });
        let d = batch(&dests[0], REFIT | FAST_TRACE);
        timed(&mut g, &this, &format!("{label}, refitted in one call"), |l| unsafe {
            rt::at::build(this_p, l, &d, &home);
        });
        // One call a bottom level, as a frame of many small calls on one list: twice, the second
        // with the first's buffers back in the pools.
        for round in ["", " again"] {
            timed(&mut g, &this, &format!("{label}, refitted one a call{round}"), |l| {
                for one in &d {
                    unsafe { rt::at::build(this_p, l, std::slice::from_ref(one), &home) };
                }
            });
        }
        // Built one a call with a compacted size asked, then each copied to its compacted size.
        let posts: Vec<[D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC; 1]> =
            sizes.iter().map(|&at| [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: at, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }]).collect();
        timed(&mut g, &this, &format!("{label}, built one a call, a compacted size asked of each"), |l| {
            for ((geom, &at), post) in geoms.iter().zip(&dests[2]).zip(&posts) {
                unsafe { rt::at::build(this_p, l, &[desc(bottom(geom, compact | FAST_TRACE), at, post)], &home) };
            }
        });
        timed(&mut g, &this, &format!("{label}, copied one a call to their compacted sizes"), |l| {
            for (&to, &from) in dests[3].iter().zip(&dests[2]) {
                unsafe { rt::at::copy(this_p, l, to, from, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT) };
            }
        });
        // A top level of every bottom level built first, twice.
        let mut instances: Vec<u8> = Vec::new();
        for (i, &blas) in dests[0].iter().enumerate() {
            let transform: [f32; 12] = [1.0, 0.0, 0.0, i as f32 * 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            for f in transform {
                instances.extend_from_slice(&f.to_le_bytes());
            }
            instances.extend_from_slice(&(0xff00_0000u32 | i as u32).to_le_bytes());
            instances.extend_from_slice(&0u32.to_le_bytes());
            instances.extend_from_slice(&blas.to_le_bytes());
        }
        let at = m.put(&instances, 0);
        let top = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(FAST_TRACE),
            NumDescs: count as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: at },
        };
        let top_dest = m.put(&[], builder(&this).lock().unwrap().prebuild(&top).ResultDataMaxSizeInBytes as usize);
        for round in ["", " again"] {
            timed(&mut g, &this, &format!("a top level of {count} instances{round}"), |l| unsafe {
                rt::at::build(this_p, l, &[desc(top, top_dest, &[])], &home);
            });
        }
        mem::clear_home(m.base as usize, m.size);
    }
    for (name, n) in host::counters() {
        if name.starts_with("rt:") {
            println!("  count {n:>10}  {name}");
        }
    }
}
