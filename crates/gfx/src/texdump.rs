//! Opt-in deterministic draw-input GPU texture readback diagnostic (debug-assert builds only).
//!
//! Enabled only when `VICTORY_DUMP_DRAW_TEX=<stage_substr>[,...]` is set in the environment.
//! Zero overhead when disabled.
//!
//! When enabled:
//! - Tracks every texture SRV created at a game descriptor handle (`dev_create_srv`,
//!   `dev_view_at`, `pending` remakes) and follows descriptor copies (`views::copy_remainder`,
//!   `views::copy_descriptor`).
//! - On graphics draws (`engine_apply(..., false)`) of watched pipelines, collects unique
//!   texture SRVs referenced directly in bound descriptor tables and/or indirectly through
//!   generic caller-supplied walk rules (`VICTORY_DUMP_DRAW_TEX_WALK`).
//! - When a still frame is captured (`present.rs`), copies mip 0, `MostDetailedMip` (if > 0),
//!   and the tail mip of each collected texture from the actual GPU `ID3D12Resource` into
//!   readback buffers, computes full + 4-quadrant + 4-band nonzero statistics, checks console
//!   PC bytes and `stream` residency state, saves DX10 `.dds` dumps, and writes
//!   `<logs>/<run>.draw-tex.tsv`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

/// Opt-in gate: debug-assert builds with non-empty `VICTORY_DUMP_DRAW_TEX`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(debug_assertions)
            && std::env::var("VICTORY_DUMP_DRAW_TEX")
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false)
    })
}

/// Optional callback registered by `stream` to report residency state for a texture VA.
static STREAM_DIAG: OnceLock<fn(u64) -> Option<String>> = OnceLock::new();

pub(crate) fn set_stream_diag(f: fn(u64) -> Option<String>) {
    let _ = STREAM_DIAG.set(f);
}

fn stream_diag(va: u64) -> String {
    if va == 0 {
        return "va=0".into();
    }
    STREAM_DIAG
        .get()
        .and_then(|f| f(va))
        .unwrap_or_else(|| "not_in_stream".into())
}

/// Watched pipeline numbers (populated from `leave_out_note` / pipeline creation).
static WATCHED_PIPES: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
static WATCHED_COUNT: AtomicU32 = AtomicU32::new(0);

pub(crate) fn note_pipeline(n: u64, stages: &str) {
    if !on() {
        return;
    }
    static WANT: OnceLock<Vec<String>> = OnceLock::new();
    let want = WANT.get_or_init(|| {
        std::env::var("VICTORY_DUMP_DRAW_TEX")
            .map(|v| {
                v.split(',')
                    .map(|w| w.trim().to_lowercase())
                    .filter(|w| !w.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    });
    let low = stages.to_lowercase();
    if want.iter().any(|w| low.contains(w.as_str())) {
        let mut g = WATCHED_PIPES.lock().unwrap_or_else(|e| e.into_inner());
        if g.get_or_insert_with(HashSet::new).insert(n) {
            WATCHED_COUNT.fetch_add(1, Relaxed);
            host::log!("gfx: texdump watching pipeline {n} ({stages})");
        }
    }
}

fn is_watched(n: u64) -> bool {
    if WATCHED_COUNT.load(Relaxed) == 0 {
        return false;
    }
    WATCHED_PIPES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&n))
}

/// Generic bindless buffer walk rule parsed from `VICTORY_DUMP_DRAW_TEX_WALK`.
///
/// Syntax (semicolon-separated):
/// - `tbl:<tb>:<sb>:cb:<to>:<so>:<off_bytes>:<scan_bytes>`
///   Read a `u32` byte offset at `table[to][so] + off_bytes`, then scan
///   `[offset .. offset + scan_bytes]` of `table[tb][sb]` for `u32` words whose
///   low 27 bits index a tracked texture SRV in the view table.
/// - `tbl:<tb>:<sb>:rc:<stage|last>:<dword_idx>:<scan_bytes>`
///   Read a `u32` byte offset from `a.user[stage][dword_idx]` (`last` = final stage),
///   then scan `[offset .. offset + scan_bytes]` of `table[tb][sb]`.
#[derive(Clone, Debug, PartialEq, Eq)]
enum WalkOffset {
    Cb { table: usize, slot: usize, off: usize },
    Rc { stage: Option<usize>, dword: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct WalkRule {
    buf_table: usize,
    buf_slot: usize,
    offset: WalkOffset,
    scan_bytes: usize,
}

fn parse_walk_rules(spec: &str) -> Vec<WalkRule> {
    let mut out = Vec::new();
    for raw in spec.split(';') {
        let parts: Vec<&str> = raw.trim().split(':').collect();
        if parts.len() < 7 || parts[0] != "tbl" {
            continue;
        }
        let (Ok(buf_table), Ok(buf_slot)) = (parts[1].parse(), parts[2].parse()) else {
            continue;
        };
        match parts[3] {
            "cb" if parts.len() == 8 => {
                let (Ok(table), Ok(slot), Ok(off), Ok(scan_bytes)) = (
                    parts[4].parse(),
                    parts[5].parse(),
                    parts[6].parse(),
                    parts[7].parse(),
                ) else {
                    continue;
                };
                out.push(WalkRule {
                    buf_table,
                    buf_slot,
                    offset: WalkOffset::Cb { table, slot, off },
                    scan_bytes,
                });
            }
            "rc" if parts.len() == 7 => {
                let stage = if parts[4] == "last" {
                    None
                } else {
                    match parts[4].parse() {
                        Ok(s) => Some(s),
                        Err(_) => continue,
                    }
                };
                let (Ok(dword), Ok(scan_bytes)) = (parts[5].parse(), parts[6].parse()) else {
                    continue;
                };
                out.push(WalkRule {
                    buf_table,
                    buf_slot,
                    offset: WalkOffset::Rc { stage, dword },
                    scan_bytes,
                });
            }
            _ => {}
        }
    }
    out
}

fn walk_rules() -> &'static [WalkRule] {
    static RULES: OnceLock<Vec<WalkRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        let spec = std::env::var("VICTORY_DUMP_DRAW_TEX_WALK").unwrap_or_default();
        let rules = parse_walk_rules(&spec);
        if !rules.is_empty() {
            host::log!("gfx: texdump parsed {} walk rule(s): {rules:?}", rules.len());
        }
        rules
    })
}

/// Tracked texture SRV metadata keyed by game CPU descriptor handle.
#[derive(Clone)]
struct SrvInfo {
    va: u64,
    real: Option<ID3D12Resource>,
    streamed: bool,
    srv_fmt: u32,
    srv_dim: i32,
    most_detailed_mip: u32,
    mip_levels: u32,
    min_lod: f32,
    first_slice: u32,
    array_size: u32,
    comp_map: u32,
    subchain_shift: u32,
    is_null: bool,
    made_present: u64,
}
unsafe impl Send for SrvInfo {}

static SRV_MAP: Mutex<Option<HashMap<usize, SrvInfo>>> = Mutex::new(None);

fn extract_srv_fields(d: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> (u32, i32, u32, u32, f32, u32, u32, u32) {
    let Some(d) = d else {
        return (0, 0, 0, u32::MAX, 0.0, 0, 1, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
    };
    let (mdm, mips, min_lod, first_slice, array_size) = unsafe {
        match d.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => (
                d.Anonymous.Texture1D.MostDetailedMip,
                d.Anonymous.Texture1D.MipLevels,
                d.Anonymous.Texture1D.ResourceMinLODClamp,
                0,
                1,
            ),
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => (
                d.Anonymous.Texture1DArray.MostDetailedMip,
                d.Anonymous.Texture1DArray.MipLevels,
                d.Anonymous.Texture1DArray.ResourceMinLODClamp,
                d.Anonymous.Texture1DArray.FirstArraySlice,
                d.Anonymous.Texture1DArray.ArraySize,
            ),
            D3D12_SRV_DIMENSION_TEXTURE2D => (
                d.Anonymous.Texture2D.MostDetailedMip,
                d.Anonymous.Texture2D.MipLevels,
                d.Anonymous.Texture2D.ResourceMinLODClamp,
                0,
                1,
            ),
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => (
                d.Anonymous.Texture2DArray.MostDetailedMip,
                d.Anonymous.Texture2DArray.MipLevels,
                d.Anonymous.Texture2DArray.ResourceMinLODClamp,
                d.Anonymous.Texture2DArray.FirstArraySlice,
                d.Anonymous.Texture2DArray.ArraySize,
            ),
            D3D12_SRV_DIMENSION_TEXTURE2DMS => (0, 1, 0.0, 0, 1),
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => (
                0,
                1,
                0.0,
                d.Anonymous.Texture2DMSArray.FirstArraySlice,
                d.Anonymous.Texture2DMSArray.ArraySize,
            ),
            D3D12_SRV_DIMENSION_TEXTURE3D => (
                d.Anonymous.Texture3D.MostDetailedMip,
                d.Anonymous.Texture3D.MipLevels,
                d.Anonymous.Texture3D.ResourceMinLODClamp,
                0,
                1,
            ),
            D3D12_SRV_DIMENSION_TEXTURECUBE => (
                d.Anonymous.TextureCube.MostDetailedMip,
                d.Anonymous.TextureCube.MipLevels,
                d.Anonymous.TextureCube.ResourceMinLODClamp,
                0,
                6,
            ),
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => (
                d.Anonymous.TextureCubeArray.MostDetailedMip,
                d.Anonymous.TextureCubeArray.MipLevels,
                d.Anonymous.TextureCubeArray.ResourceMinLODClamp,
                d.Anonymous.TextureCubeArray.First2DArrayFace,
                d.Anonymous.TextureCubeArray.NumCubes.saturating_mul(6),
            ),
            _ => (0, 0, 0.0, 0, 0),
        }
    };
    (d.Format.0 as u32, d.ViewDimension.0, mdm, mips, min_lod, first_slice, array_size, d.Shader4ComponentMapping)
}

pub(crate) fn note_srv(
    game: usize,
    va: u64,
    real: Option<&ID3D12Resource>,
    streamed: bool,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    subchain_shift: u32,
    is_null: bool,
) {
    if !on() {
        return;
    }
    let is_tex_desc = desc.is_some_and(|d| (2..=10).contains(&d.ViewDimension.0));
    let is_tex_res = real.is_some_and(|r| unsafe { r.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER);
    if !is_tex_desc && !is_tex_res {
        clear(game);
        return;
    }
    let (srv_fmt, srv_dim, most_detailed_mip, mip_levels, min_lod, first_slice, array_size, comp_map) =
        extract_srv_fields(desc);
    let info = SrvInfo {
        va,
        real: real.cloned(),
        streamed,
        srv_fmt,
        srv_dim,
        most_detailed_mip,
        mip_levels,
        min_lod,
        first_slice,
        array_size,
        comp_map,
        subchain_shift,
        is_null: is_null || real.is_none(),
        made_present: host::meter::presents(),
    };
    SRV_MAP
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(game, info);
}

pub(crate) fn clear(game: usize) {
    if !on() {
        return;
    }
    if let Some(m) = SRV_MAP.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&game);
    }
}

pub(crate) fn copied(dst: usize, src: usize) {
    if !on() {
        return;
    }
    let mut g = SRV_MAP.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    match m.get(&src).cloned() {
        Some(v) => {
            m.insert(dst, v);
        }
        None => {
            m.remove(&dst);
        }
    }
}

/// Unique texture seen on watched draws during the current frame.
struct FrameTex {
    game_slot: usize,
    host_slot: u32,
    written: Option<bool>,
    holds_own: Option<bool>,
    info: SrvInfo,
    source: String,
    is_walk: bool,
    pipe: u64,
    rt_count: u8,
    draws: u32,
}
unsafe impl Send for FrameTex {}

/// Keyed by `(game_slot, va, most_detailed_mip)` to avoid duplicate readbacks per frame.
static FRAME_TEXS: Mutex<Option<BTreeMap<(usize, u64, u32), FrameTex>>> = Mutex::new(None);
static WALK_LOGS: AtomicU32 = AtomicU32::new(0);
static UNREADABLE_LOGS: AtomicU32 = AtomicU32::new(0);

/// Read `len` bytes from title address `addr` if readable on the CPU.
fn read_title_bytes(addr: u64, len: usize) -> Option<Vec<u8>> {
    if addr == 0 || len == 0 {
        return None;
    }
    let a = addr as usize;
    if crate::readable(a, len) {
        let mut buf = vec![0u8; len];
        unsafe { std::ptr::copy_nonoverlapping(a as *const u8, buf.as_mut_ptr(), len) };
        return Some(buf);
    }
    None
}

fn read_title_u32(addr: u64) -> Option<u32> {
    let b = read_title_bytes(addr, 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn record_slot(
    slot: usize,
    source: String,
    is_walk: bool,
    pipe: u64,
    rt_count: u8,
    v: &crate::views::Views,
    srv_map: &HashMap<usize, SrvInfo>,
    out: &mut BTreeMap<(usize, u64, u32), FrameTex>,
) -> bool {
    let game = v.base + crate::views::RECORD * slot;
    let Some(info) = srv_map.get(&game) else {
        return false;
    };
    let key = (slot, info.va, info.most_detailed_mip);
    match out.get_mut(&key) {
        Some(existing) => {
            existing.draws = existing.draws.saturating_add(1);
            if is_walk && !existing.is_walk {
                existing.is_walk = true;
                existing.source = source;
            }
        }
        None => {
            out.insert(
                key,
                FrameTex {
                    game_slot: slot,
                    host_slot: crate::views::host_slot_of(slot).unwrap_or(u32::MAX),
                    written: crate::views::written(game),
                    holds_own: crate::views::holds_own(game),
                    info: info.clone(),
                    source,
                    is_walk,
                    pipe,
                    rt_count,
                    draws: 1,
                },
            );
        }
    }
    true
}

/// Called from `engine_apply(list, false)` on every graphics draw when `on()` is true.
pub(crate) fn on_draw(list: *mut c_void, pipe: u64, user: &[(u32, Vec<u32>)]) {
    if !on() || !is_watched(pipe) {
        return;
    }
    let Some(v) = crate::views::get() else { return };
    let rts = *crate::pre(list).rt_formats.lock().unwrap_or_else(|e| e.into_inner());
    let rt_count = rts.iter().filter(|&&f| f != 0).count() as u8;
    // Only record color-producing passes (skip shadow/depth-only draws to keep frame table focused).
    if rt_count == 0 {
        return;
    }
    let tables: [u64; 8] = std::array::from_fn(|i| crate::pre(list).tables[i].load(Relaxed));

    // Collect candidate (slot, source, is_walk) outside SRV_MAP lock where possible.
    let mut walk_hits: Vec<(usize, String)> = Vec::new();
    let rules = walk_rules();
    let log_this = WALK_LOGS.load(Relaxed) < 12;
    let mut rule_notes: Vec<String> = Vec::new();

    for (ri, rule) in rules.iter().enumerate() {
        let Some(&bt_handle) = tables.get(rule.buf_table).filter(|&&h| h != 0) else {
            continue;
        };
        let buf_va = crate::views::address(bt_handle as usize + crate::views::RECORD * rule.buf_slot);
        if buf_va == 0 {
            if log_this {
                rule_notes.push(format!("r{ri}:buf_va=0(t{}[{}])", rule.buf_table, rule.buf_slot));
            }
            continue;
        }
        let byte_off = match rule.offset {
            WalkOffset::Cb { table, slot, off } => {
                let Some(&ot_handle) = tables.get(table).filter(|&&h| h != 0) else { continue };
                let cb_va = crate::views::address(ot_handle as usize + crate::views::RECORD * slot);
                if cb_va == 0 {
                    if log_this {
                        rule_notes.push(format!("r{ri}:cb_va=0(t{table}[{slot}])"));
                    }
                    continue;
                }
                match read_title_u32(cb_va + off as u64) {
                    Some(o) => o as u64,
                    None => {
                        if UNREADABLE_LOGS.fetch_add(1, Relaxed) < 12 {
                            host::log!("gfx: texdump r{ri} unreadable cb {cb_va:#x}+{off}");
                        }
                        continue;
                    }
                }
            }
            WalkOffset::Rc { stage, dword } => {
                let entry = match stage {
                    Some(s) => user.get(s),
                    None => user.last(),
                };
                match entry.and_then(|(_, vals)| vals.get(dword)).copied() {
                    Some(o) => o as u64,
                    None => {
                        if log_this {
                            rule_notes.push(format!("r{ri}:rc_missing(stages={},dw={dword})", user.len()));
                        }
                        continue;
                    }
                }
            }
        };
        let scan_va = buf_va.saturating_add(byte_off);
        let Some(bytes) = read_title_bytes(scan_va, rule.scan_bytes) else {
            if UNREADABLE_LOGS.fetch_add(1, Relaxed) < 12 {
                host::log!("gfx: texdump r{ri} unreadable buf {buf_va:#x}+{byte_off:#x} ({} B)", rule.scan_bytes);
            }
            continue;
        };
        let mut found_here = 0usize;
        for (wi, chunk) in bytes.chunks_exact(4).enumerate() {
            let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let slot = (word & 0x07ff_ffff) as usize;
            if slot == 0 || slot >= (1 << 21) {
                continue;
            }
            walk_hits.push((slot, format!("r{ri}+{}", wi * 4)));
            found_here += 1;
        }
        if log_this {
            rule_notes.push(format!("r{ri}:buf={buf_va:#x}+off={byte_off:#x}->cand={found_here}"));
        }
    }

    let srv_guard = SRV_MAP.lock().unwrap_or_else(|e| e.into_inner());
    let Some(srv_map) = srv_guard.as_ref() else { return };
    let mut fg = FRAME_TEXS.lock().unwrap_or_else(|e| e.into_inner());
    let out = fg.get_or_insert_with(BTreeMap::new);

    let mut matched_walk = 0usize;
    for (slot, src) in walk_hits {
        if record_slot(slot, src, true, pipe, rt_count, v, srv_map, out) {
            matched_walk += 1;
        }
    }

    // Also scan direct texture SRVs in bound descriptor tables 0..3.
    let direct_limits = [(0usize, 256usize), (1, 64), (2, 64)];
    for (ti, limit) in direct_limits {
        let th = tables[ti] as usize;
        if th < v.base {
            continue;
        }
        let base_slot = (th - v.base) / crate::views::RECORD;
        for e in 0..limit {
            let slot = base_slot + e;
            let game = v.base + crate::views::RECORD * slot;
            if srv_map.contains_key(&game) {
                record_slot(slot, format!("direct:t{ti}[{e}]"), false, pipe, rt_count, v, srv_map, out);
            }
        }
    }

    if log_this && WALK_LOGS.fetch_add(1, Relaxed) < 12 {
        host::log!(
            "gfx: texdump draw pipe={pipe} rts={rt_count} rules=[{}] matched_tex={matched_walk} frame_total={}",
            rule_notes.join(", "),
            out.len()
        );
    }
}

pub(crate) fn clear_frame() {
    if !on() {
        return;
    }
    if let Some(m) = FRAME_TEXS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.clear();
    }
}

struct SubJob {
    sub: u32,
    mip: u32,
    w: u32,
    h: u32,
    fmt: DXGI_FORMAT,
    pitch: usize,
    row_bytes: usize,
    num_rows: u32,
    buf: ID3D12Resource,
}
unsafe impl Send for SubJob {}

struct TexJob {
    ft: FrameTex,
    tex_w: u64,
    tex_h: u32,
    tex_slices: u16,
    tex_mips: u16,
    tex_fmt: u32,
    tex_dim: i32,
    subs: Vec<SubJob>,
}
unsafe impl Send for TexJob {}

unsafe fn copy_subresource(
    dev: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    l7: &ID3D12GraphicsCommandList7,
    res: &ID3D12Resource,
    desc: &D3D12_RESOURCE_DESC,
    sub: u32,
    mip: u32,
    budget_left: &mut u64,
) -> Option<SubJob> {
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut num_rows = 0u32;
    let mut row_bytes = 0u64;
    let mut total = 0u64;
    unsafe {
        dev.GetCopyableFootprints(
            desc,
            sub,
            1,
            0,
            Some(&mut fp),
            Some(&mut num_rows),
            Some(&mut row_bytes),
            Some(&mut total),
        );
    }
    if total == 0 || total > *budget_left || num_rows == 0 || row_bytes == 0 {
        return None;
    }
    let bd = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let hp = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut buf: Option<ID3D12Resource> = None;
    if unsafe {
        dev.CreateCommittedResource(
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &bd,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut buf,
        )
    }
    .is_err()
    {
        return None;
    }
    let buf = buf?;
    let mv = crate::layouts::own_move(l7, res, Some(sub), D3D12_BARRIER_LAYOUT_COPY_SOURCE, 0);
    let dst = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&buf) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
    };
    let src = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(res) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
    };
    unsafe { list.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
    mv.back(l7);
    *budget_left -= total;
    Some(SubJob {
        sub,
        mip,
        w: fp.Footprint.Width,
        h: fp.Footprint.Height,
        fmt: fp.Footprint.Format,
        pitch: fp.Footprint.RowPitch as usize,
        row_bytes: row_bytes as usize,
        num_rows,
        buf,
    })
}

/// Statistics on row-pitched texture subresource bytes.
#[derive(Debug, PartialEq, Eq)]
struct ByteStats {
    total: usize,
    nz: usize,
    quads: [u8; 4], // TL, TR, BL, BR nonzero % (0..=100)
    bands: [u8; 4], // 4 vertical bands top->bottom nonzero % (0..=100)
}

fn analyze_rows(data: &[u8], pitch: usize, row_bytes: usize, num_rows: u32) -> ByteStats {
    let rows = num_rows as usize;
    let total = row_bytes * rows;
    if total == 0 || pitch < row_bytes || data.len() < (rows.saturating_sub(1) * pitch + row_bytes) {
        return ByteStats { total: 0, nz: 0, quads: [0; 4], bands: [0; 4] };
    }
    let half_r = (rows / 2).max(1);
    let half_x = (row_bytes / 2).max(1);
    let mut nz = 0usize;
    let mut q_nz = [0usize; 4];
    let mut q_tot = [0usize; 4];
    let mut b_nz = [0usize; 4];
    let mut b_tot = [0usize; 4];
    for r in 0..rows {
        let row = &data[r * pitch..r * pitch + row_bytes];
        let band = ((r * 4) / rows).min(3);
        let qy = if r < half_r { 0 } else { 2 };
        let mut r_nz = 0usize;
        for (x, &b) in row.iter().enumerate() {
            let qi = qy + if x < half_x { 0 } else { 1 };
            q_tot[qi] += 1;
            if b != 0 {
                r_nz += 1;
                q_nz[qi] += 1;
            }
        }
        nz += r_nz;
        b_nz[band] += r_nz;
        b_tot[band] += row_bytes;
    }
    let pct = |n: usize, t: usize| if t == 0 { 0 } else { ((n * 100) / t).min(100) as u8 };
    ByteStats {
        total,
        nz,
        quads: std::array::from_fn(|i| pct(q_nz[i], q_tot[i])),
        bands: std::array::from_fn(|i| pct(b_nz[i], b_tot[i])),
    }
}

/// Build a 148-byte DX10 `.dds` header for a single 2D mip image.
fn dds_dx10_header(w: u32, h: u32, dxgi_format: u32, linear_size: u32) -> [u8; 148] {
    let mut hdr = [0u8; 148];
    hdr[0..4].copy_from_slice(b"DDS ");
    // DDS_HEADER (124 bytes at offset 4..128)
    hdr[4..8].copy_from_slice(&124u32.to_le_bytes()); // dwSize
    hdr[8..12].copy_from_slice(&0x0000_1007u32.to_le_bytes()); // CAPS | HEIGHT | WIDTH | PIXELFORMAT
    hdr[12..16].copy_from_slice(&h.to_le_bytes());
    hdr[16..20].copy_from_slice(&w.to_le_bytes());
    hdr[20..24].copy_from_slice(&linear_size.to_le_bytes());
    hdr[28..32].copy_from_slice(&1u32.to_le_bytes()); // dwMipMapCount = 1
    // DDS_PIXELFORMAT (32 bytes at offset 76..108)
    hdr[76..80].copy_from_slice(&32u32.to_le_bytes()); // dwSize
    hdr[80..84].copy_from_slice(&0x4u32.to_le_bytes()); // DDPF_FOURCC
    hdr[84..88].copy_from_slice(b"DX10");
    // dwCaps = DDSCAPS_TEXTURE
    hdr[108..112].copy_from_slice(&0x1000u32.to_le_bytes());
    // DDS_HEADER_DXT10 (20 bytes at offset 128..148)
    hdr[128..132].copy_from_slice(&dxgi_format.to_le_bytes());
    hdr[132..136].copy_from_slice(&3u32.to_le_bytes()); // D3D10_RESOURCE_DIMENSION_TEXTURE2D
    hdr[140..144].copy_from_slice(&1u32.to_le_bytes()); // arraySize = 1
    hdr
}

fn write_dds(path: &std::path::Path, w: u32, h: u32, dxgi_format: u32, data: &[u8], pitch: usize, row_bytes: usize, num_rows: u32) -> std::io::Result<()> {
    if let Some(p) = path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    let linear_size = row_bytes.saturating_mul(num_rows as usize) as u32;
    let hdr = dds_dx10_header(w, h, dxgi_format, linear_size);
    let mut f = std::fs::File::create(path)?;
    f.write_all(&hdr)?;
    for r in 0..num_rows as usize {
        f.write_all(&data[r * pitch..r * pitch + row_bytes])?;
    }
    Ok(())
}

/// Called from `present.rs` on a still frame, right alongside `dump_frame_rtvs`.
pub(crate) unsafe fn dump_frame(
    queue: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    l7: &ID3D12GraphicsCommandList7,
    fence: ID3D12Fence,
    fence_val: u64,
    present_n: u64,
) {
    if !on() {
        return;
    }
    let mut items: Vec<FrameTex> = {
        let mut fg = FRAME_TEXS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = fg.as_mut() else { return };
        std::mem::take(m).into_values().collect()
    };
    if items.is_empty() {
        host::log!("gfx: texdump p{present_n}: 0 watched textures collected on this frame");
        return;
    }
    // Prioritize walk-discovered material textures first, then larger textures, then most-drawn.
    let min_dim: u64 = std::env::var("VICTORY_DUMP_DRAW_TEX_MIN_DIM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if min_dim > 0 {
        items.retain(|ft| {
            ft.info.real.as_ref().is_some_and(|r| {
                let d = unsafe { r.GetDesc() };
                d.Width >= min_dim || d.Height as u64 >= min_dim
            })
        });
    }
    items.sort_by(|a, b| {
        let area = |ft: &FrameTex| {
            ft.info.real.as_ref().map_or(0u64, |r| {
                let d = unsafe { r.GetDesc() };
                d.Width.saturating_mul(d.Height as u64)
            })
        };
        b.is_walk
            .cmp(&a.is_walk)
            .then_with(|| area(b).cmp(&area(a)))
            .then_with(|| b.draws.cmp(&a.draws))
            .then_with(|| a.game_slot.cmp(&b.game_slot))
    });
    let max_textures: usize = std::env::var("VICTORY_DUMP_DRAW_TEX_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    const MAX_BYTES: u64 = 512 * 1024 * 1024;
    if items.len() > max_textures {
        host::log!("gfx: texdump p{present_n}: truncating {} textures to {max_textures}", items.len());
        items.truncate(max_textures);
    }
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { crate::typed::<ID3D12CommandQueue>(queue).GetDevice(&mut dev) }.is_err() {
        return;
    }
    let Some(dev) = dev else { return };

    let mut budget = MAX_BYTES;
    let mut jobs: Vec<TexJob> = Vec::with_capacity(items.len());
    for ft in items {
        if let Some(res) = ft.info.real.clone() {
            let d = unsafe { res.GetDesc() };
            let mips = d.MipLevels.max(1) as u32;
            let slice = ft.info.first_slice.min(d.DepthOrArraySize.saturating_sub(1) as u32);
            let mut want_mips: Vec<u32> = vec![0];
            let mdm = ft.info.most_detailed_mip;
            if mdm > 0 && mdm < mips {
                want_mips.push(mdm);
            }
            let tail = mips - 1;
            if tail > 0 && !want_mips.contains(&tail) {
                want_mips.push(tail);
            }
            let mut subs = Vec::new();
            if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.SampleDesc.Count <= 1 {
                for m in want_mips {
                    let sub = m + slice * mips;
                    if let Some(sj) = unsafe { copy_subresource(&dev, list, l7, &res, &d, sub, m, &mut budget) } {
                        subs.push(sj);
                    }
                }
            }
            jobs.push(TexJob {
                ft,
                tex_w: d.Width,
                tex_h: d.Height,
                tex_slices: d.DepthOrArraySize,
                tex_mips: d.MipLevels,
                tex_fmt: d.Format.0 as u32,
                tex_dim: d.Dimension.0,
                subs,
            });
        } else {
            jobs.push(TexJob {
                ft,
                tex_w: 0,
                tex_h: 0,
                tex_slices: 0,
                tex_mips: 0,
                tex_fmt: 0,
                tex_dim: 0,
                subs: Vec::new(),
            });
        }
    }

    let run = std::env::var("VICTORY_RUN").unwrap_or_else(|_| "run".into());
    let logs_dir = host::paths::logs_dir();
    let tsv_path: PathBuf = logs_dir.join(format!("{run}.draw-tex.tsv"));
    let dds_dir: PathBuf = logs_dir.join(format!("{run}-stills")).join(format!("frame-{present_n:05}-tex"));

    std::thread::spawn(move || {
        unsafe {
            let Ok(ev) = CreateEventW(None, false, false, None) else { return };
            let ok = fence.SetEventOnCompletion(fence_val, ev).is_ok()
                && WaitForSingleObject(ev, 15_000) == WAIT_OBJECT_0;
            let _ = CloseHandle(ev);
            if !ok {
                host::log!("gfx: texdump p{present_n}: fence wait timed out");
                return;
            }
        }
        let need_header = !tsv_path.exists();
        let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&tsv_path) else {
            host::log!("gfx: texdump p{present_n}: failed to open {}", tsv_path.display());
            return;
        };
        if need_header {
            let _ = writeln!(
                f,
                "present\tpipe\tsource\trts\tdraws\tgame_slot\thost_slot\twritten\tholds_own\tva\tstreamed\tis_null\ttex_w\ttex_h\ttex_slices\ttex_mips\ttex_fmt\tsrv_fmt\tsrv_dim\tsrv_mip\tsrv_mips\tmin_lod\tsubchain_shift\tcomp_map\tmade_present\tpc_nz_64k\tm0_nz_pct\tm0_quads\tm0_bands\tsrvmip_nz_pct\ttail_nz_pct\tstream_diag\tdds_file"
            );
        }
        let mut dds_written = 0usize;
        let mut zero_m0 = 0usize;
        let mut partial_m0 = 0usize;
        for job in jobs {
            let ft = &job.ft;
            let info = &ft.info;
            let pc_nz: i64 = if info.va == 0 {
                -1
            } else if let Some(b) = read_title_bytes(info.va, 65536) {
                b.iter().filter(|&&x| x != 0).count() as i64
            } else {
                -2
            };
            let sdiag = stream_diag(info.va);

            let mut m0_pct = String::from("-");
            let mut m0_quads = String::from("-");
            let mut m0_bands = String::from("-");
            let mut srvmip_pct = String::from("-");
            let mut tail_pct = String::from("-");
            let mut dds_name = String::from("-");

            for sj in &job.subs {
                let mut ptr = std::ptr::null_mut();
                if unsafe { sj.buf.Map(0, None, Some(&mut ptr)) }.is_err() {
                    continue;
                }
                let slice_len = (sj.num_rows as usize).saturating_sub(1) * sj.pitch + sj.row_bytes;
                let data = unsafe { std::slice::from_raw_parts(ptr as *const u8, slice_len) };
                let st = analyze_rows(data, sj.pitch, sj.row_bytes, sj.num_rows);
                let pct = if st.total == 0 { 0.0 } else { (st.nz as f64 * 100.0) / st.total as f64 };
                if sj.mip == 0 {
                    m0_pct = format!("{pct:.1}");
                    m0_quads = format!("{}/{}/{}/{}", st.quads[0], st.quads[1], st.quads[2], st.quads[3]);
                    m0_bands = format!("{}/{}/{}/{}", st.bands[0], st.bands[1], st.bands[2], st.bands[3]);
                    if st.nz == 0 {
                        zero_m0 += 1;
                    } else if st.quads.iter().any(|&q| q < 5) && st.quads.iter().any(|&q| q > 30) {
                        partial_m0 += 1;
                    }
                    // Save DDS for walk-discovered textures (using SRV format when known so cast views decode cleanly).
                    if ft.is_walk && st.total > 0 {
                        let dds_fmt = if info.srv_fmt != 0 { info.srv_fmt } else { sj.fmt.0 as u32 };
                        let fname = format!(
                            "s{}_va{:x}_{}x{}_f{}_m0.dds",
                            ft.game_slot, info.va, sj.w, sj.h, dds_fmt
                        );
                        let p = dds_dir.join(&fname);
                        if write_dds(&p, sj.w, sj.h, dds_fmt, data, sj.pitch, sj.row_bytes, sj.num_rows).is_ok() {
                            dds_name = fname;
                            dds_written += 1;
                        }
                    }
                }
                if sj.mip == info.most_detailed_mip && info.most_detailed_mip > 0 {
                    srvmip_pct = format!("{pct:.1}");
                    if ft.is_walk && st.total > 0 {
                        let dds_fmt = if info.srv_fmt != 0 { info.srv_fmt } else { sj.fmt.0 as u32 };
                        let fname = format!(
                            "s{}_va{:x}_{}x{}_f{}_m{}.dds",
                            ft.game_slot, info.va, sj.w, sj.h, dds_fmt, sj.mip
                        );
                        let p = dds_dir.join(&fname);
                        let _ = write_dds(&p, sj.w, sj.h, dds_fmt, data, sj.pitch, sj.row_bytes, sj.num_rows);
                    }
                }
                if sj.mip + 1 == job.tex_mips as u32 && sj.mip > 0 {
                    tail_pct = format!("{pct:.1}");
                }
                unsafe { sj.buf.Unmap(0, None) };
            }
            if info.most_detailed_mip == 0 {
                srvmip_pct = m0_pct.clone();
            }

            let _ = writeln!(
                f,
                "{present_n}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{:?}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                ft.pipe,
                ft.source,
                ft.rt_count,
                ft.draws,
                ft.game_slot,
                ft.host_slot,
                ft.written,
                ft.holds_own,
                info.va,
                info.streamed as u8,
                info.is_null as u8,
                job.tex_w,
                job.tex_h,
                job.tex_slices,
                job.tex_mips,
                job.tex_fmt,
                info.srv_fmt,
                info.srv_dim,
                info.most_detailed_mip,
                info.mip_levels,
                info.min_lod,
                info.subchain_shift,
                info.comp_map,
                info.made_present,
                pc_nz,
                m0_pct,
                m0_quads,
                m0_bands,
                srvmip_pct,
                tail_pct,
                sdiag,
                dds_name,
            );
        }
        host::log!(
            "gfx: texdump p{present_n}: wrote {} (dds={dds_written}, zero_m0={zero_m0}, partial_m0={partial_m0})",
            tsv_path.display()
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_generic_walk_rules() {
        let rules = parse_walk_rules("tbl:0:3:cb:1:2:16:128;tbl:0:5:rc:last:4:64;bad:rule");
        assert_eq!(rules.len(), 2);
        assert_eq!(
            rules[0],
            WalkRule {
                buf_table: 0,
                buf_slot: 3,
                offset: WalkOffset::Cb { table: 1, slot: 2, off: 16 },
                scan_bytes: 128,
            }
        );
        assert_eq!(
            rules[1],
            WalkRule {
                buf_table: 0,
                buf_slot: 5,
                offset: WalkOffset::Rc { stage: None, dword: 4 },
                scan_bytes: 64,
            }
        );
    }

    #[test]
    fn dds_header_is_valid_148_byte_dx10() {
        let h = dds_dx10_header(1024, 512, 98, 524288);
        assert_eq!(&h[0..4], b"DDS ");
        assert_eq!(u32::from_le_bytes(h[4..8].try_into().unwrap()), 124);
        assert_eq!(u32::from_le_bytes(h[12..16].try_into().unwrap()), 512);
        assert_eq!(u32::from_le_bytes(h[16..20].try_into().unwrap()), 1024);
        assert_eq!(&h[84..88], b"DX10");
        assert_eq!(u32::from_le_bytes(h[128..132].try_into().unwrap()), 98);
        assert_eq!(u32::from_le_bytes(h[132..136].try_into().unwrap()), 3);
    }

    #[test]
    fn row_stats_detects_partial_quadrants_and_bands() {
        // 4 rows, pitch 16, row_bytes 8: top-left filled, top-right & bottom blank.
        let mut buf = vec![0u8; 4 * 16];
        for r in 0..2 {
            for x in 0..4 {
                buf[r * 16 + x] = 0x7f;
            }
        }
        let st = analyze_rows(&buf, 16, 8, 4);
        assert_eq!(st.total, 32);
        assert_eq!(st.nz, 8);
        assert_eq!(st.quads, [100, 0, 0, 0]);
        assert_eq!(st.bands, [50, 50, 0, 0]);
    }
}
