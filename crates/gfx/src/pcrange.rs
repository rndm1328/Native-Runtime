//! Values from a fixed set (enums) that the game hands gfx and gfx passes on to Direct3D 12.
//! Each is checked here before it reaches the PC driver. A value the PC lacks is a named
//! translation or a named stop, never passed raw: a raw rect-list topology hung the card.
//!
//! The console's enum values mapped against the Windows SDK's, by value and
//! by meaning. Some numbers the PC has mean something else on the console
//! (formats 189..191, resource flag 0x80 and 0x100, query heap type 7, descriptor heap type 4,
//! resource state 0x100000), so being in the PC's range is not enough.
//!
//! The only console-only value seen in the game so far is the rect list: list slot 20's
//! topology 17, and the pipeline topology type 0x13 in four of 53,152 pipelines. Console
//! sampler address modes are checked in `console_sampler`.

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// The console's rect list: three corners per rect, the hardware makes the fourth.
pub(crate) const RECTLIST: i32 = 17;
/// The console's pipeline topology type for rect lists.
const TYPE_RECT: u32 = 0x13;

static RECTLISTS: host::Counter = host::Counter::new("gfx: rect-list topology (17) set as a triangle list (the rect pipeline's geometry program makes the 4th corner)");
static RECT_PIPELINES: host::Counter = host::Counter::new("gfx: rect-list pipelines (topology type 0x13) made as triangle pipelines");
static D16S8_FORMATS: host::Counter = host::Counter::new("gfx: the console's 16-bit depth with stencil (D16_UNORM_S8_UINT family) made as the PC's 32-bit float one");
static MESH_STREAMS: host::Counter = host::Counter::new("gfx: pipeline streams with the console's mesh or amplification subobject numbers moved to the PC's");
static FEEDBACK_FORMATS: host::Counter = host::Counter::new("gfx: the console's sampler-feedback format numbers translated to the PC's");
static STAND_IN_TARGETS: host::Counter = host::Counter::new("gfx: pipeline target formats this card cannot render to, named as their stand-in (as the textures are made)");
static INTEGER_BLENDS: host::Counter = host::Counter::new("gfx: pipelines blending on an integer target (blending off there: the PC refuses it)");
static NO_SYNC_QUERIES: host::Counter = host::Counter::new("gfx: the console's no-sync query heaps made as the plain kind");

/// List slot 20's topology.
pub(crate) fn topology(t: D3D_PRIMITIVE_TOPOLOGY) -> D3D_PRIMITIVE_TOPOLOGY {
    match t.0 {
        0..=5 | 10..=13 | 33..=64 => t,
        RECTLIST => {
            RECTLISTS.hit();
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        }
        v => {
            host::log!("gfx: primitive topology {v} (6 triangle fan, 18 line loop, 19 quad list, 20 quad strip)");
            host::stop!("gfx: a primitive topology the PC lacks (console-only or unknown; a triangle list)", D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST)
        }
    }
}

/// A DXGI format number as the PC's: its own; the console's sampler-feedback numbers (187,
/// 188) moved to the PC's (189, 190); the console's 16-bit depth-stencil family (118
/// D16_UNORM_S8_UINT, 119 R16_UNORM_X8_TYPELESS, 120 X16_TYPELESS_G8_UINT; the game handles 118
/// as a depth format, X-655) as the PC's 32-bit float family (20, 21, 22: every 16-bit depth
/// value exactly, the same stencil). Not the 24-bit one: shaders write the console's depth plane
/// (its unordered views), and a 24-bit plane has no colour form of its bytes to take those
/// writes, where the float plane's twin is R32 (twin.rs), copied both ways. The cost: 8 bytes a
/// texel against 4. None for the console's other own formats (116, 117: 7E3 and 6E4 floats; 189..191:
/// R10G10B10_SNORM_A2_UNORM, R4G4_UNORM, R24G8_UNORM, numbers the PC uses for other formats)
/// and unknown numbers.
fn format_number(v: u32) -> Option<u32> {
    match v {
        0..=115 | 130..=132 => Some(v),
        118..=120 => {
            D16S8_FORMATS.hit();
            Some(v - 118 + 20)
        }
        187 | 188 => {
            FEEDBACK_FORMATS.hit();
            Some(v + 2)
        }
        _ => None,
    }
}

/// A DXGI format on its way to the PC: translated, or a named stop.
pub(crate) fn format(f: DXGI_FORMAT, at: &str) -> DXGI_FORMAT {
    match format_number(f.0 as u32) {
        Some(v) => DXGI_FORMAT(v as i32),
        None => {
            host::log!("gfx: format {} in {at} (116, 117 and 189..191 are the console's own)", f.0);
            host::stop!("gfx: a format the PC lacks (console-only or unknown; R8G8B8A8_UNORM in its place)", DXGI_FORMAT(28))
        }
    }
}

/// A query heap type: the console's no-sync kinds (9, 10, 11) are made as their plain kinds.
pub(crate) fn query_heap_type(t: D3D12_QUERY_HEAP_TYPE) -> D3D12_QUERY_HEAP_TYPE {
    match t.0 {
        0..=6 => t,
        // The console's copy-engine timestamps (7) and its no-sync kinds (9, 10, 11).
        7 => D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
        9 | 10 | 11 => {
            NO_SYNC_QUERIES.hit();
            [D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP][t.0 as usize - 9]
        }
        v => {
            host::log!("gfx: query heap type {v}");
            host::stop!("gfx: a query heap type the PC lacks (console-only or unknown; an occlusion heap)", D3D12_QUERY_HEAP_TYPE_OCCLUSION)
        }
    }
}

/// A query type in BeginQuery, EndQuery and ResolveQueryData: the PC's (0..8, 10); the
/// console's predication status (12) and unknown types: None (the call left out, counted).
pub(crate) fn query_type(t: D3D12_QUERY_TYPE) -> Option<D3D12_QUERY_TYPE> {
    if !matches!(t.0, 0..=8 | 10) {
        if host::go_on("gfx: a query type the PC lacks (console-only or unknown; the query call left out)") {
            host::log!("gfx: query type {}", t.0);
        }
        return None;
    }
    Some(t)
}

/// Console bits a flag word loses on its way to the PC, logged once per word and pattern.
fn dropped(what: &str, bits: i32) {
    static SEEN: std::sync::Mutex<Vec<(String, i32)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap();
    if bits != 0 && !seen.iter().any(|(w, b)| w == what && *b == bits) {
        seen.push((what.to_string(), bits));
        host::log!("gfx: console {what} bits {bits:#x} dropped (no PC meaning)");
    }
}

/// Resource flags: the PC's 0x1..0x40 are the console's; the console's acceleration-structure
/// flag (0x80) is the PC's 0x100; its compression and placement hints (0x100, 0x200 and 0x10000
/// up) are dropped. (The PC's 0x80 is video-encode-only, which no game resource is.)
pub(crate) fn resource_flags(f: i32) -> i32 {
    dropped("resource flag", f & !0xff);
    f & 0x7f | if f & 0x80 != 0 { 0x100 } else { 0 }
}

/// A legacy resource state: the console's present state (0x100000) is the PC's common (0); its
/// preserve-compression bits (0x2000000..0x40000000) are dropped. A write state goes alone on the
/// PC (the console takes it with others): with others, the write state.
pub(crate) fn state(s: i32) -> i32 {
    dropped("resource state", s & 0x7e00_0000);
    let s = s & !(0x0010_0000 | 0x7e00_0000);
    // Render target, unordered access, depth write, stream out, copy and resolve destination.
    let writes = s & (0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000);
    if writes != 0 && (writes != s || writes.count_ones() > 1) {
        WRITE_MIXES.hit();
        return writes & writes.wrapping_neg();
    }
    s
}

static WRITE_MIXES: host::Counter = host::Counter::new("gfx: legacy states with a write state among others (the write state alone)");

/// A legacy state the PC takes for a resource with flags `flags` (the PC's, after `pc_desc1`): a
/// target, unordered or depth state needs its flag (a depth texture the console made in the
/// unordered state, its flag dropped, starts in depth-write); vertex, index and indirect states
/// are buffers'.
pub(crate) fn legal_for(s: i32, flags: i32, buffer: bool) -> i32 {
    let mut s = s;
    if flags & 0x1 == 0 {
        s &= !0x4;
    }
    if flags & 0x4 == 0 && s & 0x8 != 0 {
        s &= !0x8;
        if flags & 0x2 != 0 {
            s |= 0x10;
        }
    }
    if flags & 0x2 == 0 {
        s &= !(0x10 | 0x20);
    }
    if !buffer {
        s &= !(0x1 | 0x2 | 0x200);
    }
    s
}

/// A legacy barrier's flags: the PC has begin-only and end-only (the console's 0x10000, keep the
/// pipeline unflushed, is dropped).
pub(crate) fn barrier_flags(f: i32) -> i32 {
    dropped("barrier flag", f & !3);
    f & 3
}

/// A command list or queue type: the console's copy engine (0x10, DMA) is the PC's copy type.
pub(crate) fn list_type(t: D3D12_COMMAND_LIST_TYPE) -> D3D12_COMMAND_LIST_TYPE {
    match t.0 {
        0..=6 => t,
        0x10 => D3D12_COMMAND_LIST_TYPE_COPY,
        v => {
            host::log!("gfx: command list type {v}");
            host::stop!("gfx: a command list type the PC lacks (a direct list)", D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
    }
}

/// A queue description: its type as above, the PC's one flag (no GPU timeout), and a priority the
/// PC knows (normal, high, real time); the console's priority words are normal.
pub(crate) fn queue(d: &mut D3D12_COMMAND_QUEUE_DESC) {
    d.Type = list_type(d.Type);
    dropped("queue flag", d.Flags.0 & !1);
    d.Flags = D3D12_COMMAND_QUEUE_FLAGS(d.Flags.0 & 1);
    if !matches!(d.Priority, 0 | 100 | 10000) {
        dropped("queue priority", d.Priority);
        d.Priority = 0;
    }
}

/// A fence's flags: the PC's shared, cross-adapter and non-monitored (the console's 0x80, a
/// storage debug aid, is dropped).
pub(crate) fn fence_flags(f: D3D12_FENCE_FLAGS) -> D3D12_FENCE_FLAGS {
    dropped("fence flag", f.0 & !7);
    D3D12_FENCE_FLAGS(f.0 & 7)
}

/// A heap's flags: the console's indirect-buffer permission (0x2) has no PC meaning.
pub(crate) fn heap_flags(f: D3D12_HEAP_FLAGS) -> D3D12_HEAP_FLAGS {
    dropped("heap flag", f.0 & 2);
    D3D12_HEAP_FLAGS(f.0 & !2)
}

/// A descriptor heap type: the console's unbounded sampler heap (4) is a sampler heap.
pub(crate) fn descriptor_heap_type(t: D3D12_DESCRIPTOR_HEAP_TYPE) -> D3D12_DESCRIPTOR_HEAP_TYPE {
    match t.0 {
        0..=3 => t,
        4 => D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        v => {
            host::log!("gfx: descriptor heap type {v}");
            host::stop!("gfx: a descriptor heap type the PC lacks (a view heap)", D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        }
    }
}

/// Root signature flags: the PC's 0x1..0x800; the console's memory-based ABI and spill-area bits
/// are dropped.
pub(crate) fn root_flags(f: D3D12_ROOT_SIGNATURE_FLAGS) -> D3D12_ROOT_SIGNATURE_FLAGS {
    dropped("root signature flag", f.0 & !0xfff);
    D3D12_ROOT_SIGNATURE_FLAGS(f.0 & 0xfff)
}

/// A buffer view's flags: the PC has raw (1) only; the console's strided typed view (2) is a
/// named stop.
pub(crate) fn buffer_view_flags(f: i32, at: &str) {
    if f & !1 != 0 {
        host::log!("gfx: buffer view flags {f:#x} in {at} (2 is the console's strided typed view)");
        host::stop!("gfx: a buffer view flag the PC lacks (left out)", ());
    }
}

/// A comparison function from a console description (samplers): 1..8.
pub(crate) fn comparison(c: u32) -> D3D12_COMPARISON_FUNC {
    if !(1..=8).contains(&c) {
        host::log!("gfx: comparison function {c}");
        return host::stop!("gfx: a comparison function the PC lacks (always)", D3D12_COMPARISON_FUNC_ALWAYS);
    }
    D3D12_COMPARISON_FUNC(c as i32)
}

/// The pipeline stream (X-160 offsets), checked and translated in place before Direct3D 12 sees
/// it. Ok(true) for a rect-list pipeline (made as a triangle one). Err names the first field
/// outside the PC's set.
pub(crate) fn stream(s: &mut [u8], layout_formats: &[u32]) -> Result<bool, String> {
    if s.len() < 0x2b0 {
        return Err(format!("a pipeline stream of {} bytes (0x2b0 expected)", s.len()));
    }
    let u = |s: &[u8], o: usize| u32::from_le_bytes(s[o..o + 4].try_into().unwrap());
    let bad = |what: &str, v: u32| Err(format!("pipeline {what} {v} is not one of the PC's"));
    // The subobject numbers at their fixed places (X-160). The console numbers amplification and
    // mesh one below the PC (0x17, 0x18 against 0x18, 0x19): a mesh pipeline's stream has 0x18 at
    // the first stage place and 0x17 at the fourth (X-655), which the PC would read as
    // amplification and nothing. The others mean the same on both.
    let mut mesh = false;
    for (o, pc) in [(0x00, 0), (0x10, 1), (0x28, 2), (0x40, 3), (0x58, 4), (0x70, 5), (0x88, 8), (0x1d8, 9), (0x1e0, 10), (0x210, 0x15), (0x250, 0x11), (0x260, 0xc), (0x278, 0xe), (0x280, 0xf), (0x2a8, 0x10)] {
        let v = match u(s, o) {
            0x17 if o == 0x58 => 0x18,
            0x18 if o == 0x10 => 0x19,
            v if v == pc => v,
            v => return bad(&format!("subobject number at +{o:#x} (expected {pc:#x})"), v),
        };
        if v != u(s, o) {
            mesh = true;
            s[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    if mesh {
        MESH_STREAMS.hit();
    }
    for i in 0..8 {
        let b = 0x94 + 40 * i;
        if u(s, b) != 0 {
            for (o, what) in [(8, "blend source"), (12, "blend destination"), (20, "blend alpha source"), (24, "blend alpha destination")] {
                if !(1..=19).contains(&u(s, b + o)) {
                    return bad(what, u(s, b + o));
                }
            }
            for o in [16, 28] {
                if !(1..=5).contains(&u(s, b + o)) {
                    return bad("blend op", u(s, b + o));
                }
            }
        }
        if u(s, b + 4) != 0 && u(s, b + 32) > 15 {
            return bad("logic op", u(s, b + 32));
        }
    }
    let r = 0x1e4;
    if !(2..=3).contains(&u(s, r)) {
        return bad("fill mode", u(s, r));
    }
    if !(1..=3).contains(&u(s, r + 4)) {
        return bad("cull mode", u(s, r + 4));
    }
    if u(s, r + 40) > 1 {
        return bad("conservative raster mode", u(s, r + 40));
    }
    let d = 0x214;
    if u(s, d) != 0 && !(1..=8).contains(&u(s, d + 8)) {
        return bad("depth function", u(s, d + 8));
    }
    if u(s, d + 12) != 0 {
        for side in [20, 36] {
            for o in [0, 4, 8] {
                if !(1..=8).contains(&u(s, d + side + o)) {
                    return bad("stencil op (9..16 are the console's own)", u(s, d + side + o));
                }
            }
            if !(1..=8).contains(&u(s, d + side + 12)) {
                return bad("stencil function", u(s, d + side + 12));
            }
        }
    }
    let rect = match u(s, 0x27c) {
        1..=4 => false,
        TYPE_RECT => {
            RECT_PIPELINES.hit();
            s[0x27c..0x280].copy_from_slice(&(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0 as u32).to_le_bytes());
            true
        }
        v => return bad("topology type (0x20 is the console's quad)", v),
    };
    let n = u(s, 0x2a4).min(8) as usize;
    for f in (0..n).map(|i| 0x284 + 4 * i).chain([0x2ac]) {
        let v = u(s, f);
        let Some(mut pc) = format_number(v) else { return bad("target format", v) };
        // A colour target this card cannot render to: its texture is made in a stand-in
        // (`packed_form`), and the pipeline names that.
        if let Some(sf) = (f != 0x2ac).then(|| crate::target_stand_in(DXGI_FORMAT(pc as i32))).flatten() {
            STAND_IN_TARGETS.hit();
            pc = sf.0 as u32;
        }
        s[f..f + 4].copy_from_slice(&pc.to_le_bytes());
    }
    // Blending on an integer target: the PC refuses the pipeline, the console blends nothing
    // there. With one blend for all targets, each target gets target 0's first.
    let int = |f: u32| matches!(f, 3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64);
    let ints: Vec<usize> = (0..n).filter(|&i| int(u(s, 0x284 + 4 * i))).collect();
    if !ints.is_empty() && (0..n).any(|i| u(s, 0x94 + 40 * i) != 0) {
        if u(s, 0x90) == 0 {
            let rt0 = s[0x94..0x94 + 40].to_vec();
            for i in 1..8 {
                s[0x94 + 40 * i..0x94 + 40 * (i + 1)].copy_from_slice(&rt0);
            }
            s[0x90..0x94].copy_from_slice(&1u32.to_le_bytes());
        }
        for i in ints {
            if u(s, 0x94 + 40 * i) != 0 {
                INTEGER_BLENDS.hit();
                s[0x94 + 40 * i..0x98 + 40 * i].copy_from_slice(&0u32.to_le_bytes());
            }
        }
    }
    if let Some(&v) = layout_formats.iter().find(|&&v| format_number(v).is_none_or(|pc| pc != v)) {
        return bad("vertex format", v);
    }
    Ok(rect)
}

/// A graphics stream's colour target formats as the pipeline made from it names them (the PC's
/// numbers, stand-ins included; 0 for none or one `stream` refuses).
pub(crate) fn target_formats(s: &[u8]) -> [u32; 8] {
    let mut out = [0; 8];
    if s.len() < 0x2b0 {
        return out;
    }
    let u = |o: usize| u32::from_le_bytes(s[o..o + 4].try_into().unwrap());
    for (i, f) in out.iter_mut().enumerate().take(u(0x2a4).min(8) as usize) {
        *f = format_number(u(0x284 + 4 * i)).map_or(0, |pc| crate::target_stand_in(DXGI_FORMAT(pc as i32)).map_or(pc, |sf| sf.0 as u32));
    }
    out
}

#[cfg(test)]
mod tests {
    /// A stream as the game fills it (X-160): solid fill, no culling, one target.
    fn plain() -> Vec<u8> {
        let mut s = vec![0u8; 0x2b0];
        let mut put = |o: usize, v: u32| s[o..o + 4].copy_from_slice(&v.to_le_bytes());
        for (o, t) in [(0x10, 1), (0x28, 2), (0x40, 3), (0x58, 4), (0x70, 5), (0x88, 8), (0x1d8, 9), (0x1e0, 10), (0x210, 0x15), (0x250, 0x11), (0x260, 0xc), (0x278, 0xe), (0x280, 0xf), (0x2a8, 0x10)] {
            put(o, t);
        }
        put(0x1e4, 3);
        put(0x1e8, 1);
        put(0x27c, 3);
        put(0x2a4, 1);
        put(0x284, 28);
        s
    }

    #[test]
    fn stream_values() {
        let w = |s: &[u8], o: usize| u32::from_le_bytes(s[o..o + 4].try_into().unwrap());
        assert_eq!(super::stream(&mut plain(), &[]), Ok(false));
        // The console's rect type: made as a triangle pipeline.
        let mut s = plain();
        s[0x27c..0x280].copy_from_slice(&0x13u32.to_le_bytes());
        assert_eq!(super::stream(&mut s, &[]), Ok(true));
        assert_eq!(w(&s, 0x27c), 3);
        // The console's sampler-feedback number for a target: moved to the PC's.
        let mut s = plain();
        s[0x284..0x288].copy_from_slice(&187u32.to_le_bytes());
        assert_eq!(super::stream(&mut s, &[]), Ok(false));
        assert_eq!(w(&s, 0x284), 189);
        // A console-only stencil op, a console-only format, an unknown topology type: refused.
        let mut s = plain();
        s[0x214 + 12..0x214 + 16].copy_from_slice(&1u32.to_le_bytes());
        for side in [20, 36] {
            for o in [0, 4, 8, 12] {
                s[0x214 + side + o..0x214 + side + o + 4].copy_from_slice(&1u32.to_le_bytes());
            }
        }
        assert_eq!(super::stream(&mut s.clone(), &[]), Ok(false));
        s[0x214 + 28..0x214 + 32].copy_from_slice(&9u32.to_le_bytes());
        assert!(super::stream(&mut s, &[]).is_err());
        assert!(super::stream(&mut plain(), &[116]).is_err());
        let mut s = plain();
        s[0x27c..0x280].copy_from_slice(&0x20u32.to_le_bytes());
        assert!(super::stream(&mut s, &[]).is_err());
        // A mesh pipeline's console subobject numbers: moved to the PC's.
        let mut s = plain();
        s[0x10..0x14].copy_from_slice(&0x18u32.to_le_bytes());
        s[0x58..0x5c].copy_from_slice(&0x17u32.to_le_bytes());
        assert_eq!(super::stream(&mut s, &[]), Ok(false));
        assert_eq!((w(&s, 0x10), w(&s, 0x58)), (0x19, 0x18));
        // A subobject number out of its place: refused.
        let mut s = plain();
        s[0x28..0x2c].copy_from_slice(&0x1au32.to_le_bytes());
        assert!(super::stream(&mut s, &[]).is_err());
        // The console's 16-bit depth-stencil: the PC's 32-bit float one.
        let mut s = plain();
        s[0x2ac..0x2b0].copy_from_slice(&118u32.to_le_bytes());
        assert_eq!(super::stream(&mut s, &[]), Ok(false));
        assert_eq!(w(&s, 0x2ac), 20);
        // Blending on an integer target, one blend for all: each target its own, off on the integer one.
        let mut s = plain();
        s[0x2a4..0x2a8].copy_from_slice(&2u32.to_le_bytes());
        s[0x288..0x28c].copy_from_slice(&57u32.to_le_bytes());
        s[0x94..0x98].copy_from_slice(&1u32.to_le_bytes());
        for (o, v) in [(8, 2), (12, 1), (16, 1), (20, 2), (24, 1), (28, 1)] {
            s[0x94 + o..0x98 + o].copy_from_slice(&(v as u32).to_le_bytes());
        }
        assert_eq!(super::stream(&mut s, &[]), Ok(false));
        assert_eq!((w(&s, 0x90), w(&s, 0x94), w(&s, 0x94 + 40)), (1, 1, 0));
        // The console's 189..191 are its own formats, not the PC's.
        let mut s = plain();
        s[0x284..0x288].copy_from_slice(&191u32.to_le_bytes());
        assert!(super::stream(&mut s, &[]).is_err());
    }

    #[test]
    fn flag_words() {
        assert_eq!(super::resource_flags(0x85), 0x105);
        assert_eq!(super::resource_flags(0x300104), 0x4);
        assert_eq!(super::state(0x100000), 0);
        assert_eq!(super::state(0x4000_0000 | 0x80), 0x80);
        assert_eq!(super::barrier_flags(0x10001), 1);
        // Write states alone; flags the PC took.
        assert_eq!(super::state(0x10 | 0x80), 0x10);
        assert_eq!(super::state(0x8 | 0x4), 0x4);
        assert_eq!(super::legal_for(0x8, 0x2, false), 0x10);
        assert_eq!(super::legal_for(0x8 | 0x1, 0x0, false), 0);
        assert_eq!(super::legal_for(0x1 | 0x40, 0x0, true), 0x41);
    }
}
