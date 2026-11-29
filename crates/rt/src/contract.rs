//! The contract checks of the builder's calls (lane F, `scratch\port\contracts\f.md` part A): what
//! the game passes, against what the console's builder takes and what our answer handles. On in
//! diag and test builds (`VICTORY_CONTRACT=0` turns them off), off in release. Each kind is
//! reported the first time each shape is seen: counted ("rt: contract: ..."), logged once with
//! what was expected and what was found. Never a stop.

use std::collections::HashSet;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;

use crate::builder::BatchedDesc2;

/// A kind of mismatch, by its row in the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A11: Dest not 256-byte aligned (the console's builder throws).
    DestAlign,
    /// A7: build flags outside Direct3D 12's (dropped).
    Flags,
    /// A10: a postbuild type we do not answer.
    PostbuildType,
    /// A6: build-quality hint records (no Direct3D 12 counterpart).
    Hints,
    /// A12: a top level's instance descs as an array of pointers.
    InstancePointers,
    /// A19: a copy mode other than COMPACT (the game's two sites pass COMPACT).
    CopyMode,
    /// A22: a rehydrated bottom level whose desc does not carry its geometry.
    RehydrateGeometry,
    /// A16, A23: an image that does not fit the room the game gave its destination.
    ImageRoom,
}

static COUNTERS: [host::Counter; 8] = [
    host::Counter::new("rt: contract: Dest not 256-byte aligned"),
    host::Counter::new("rt: contract: build flags outside Direct3D 12"),
    host::Counter::new("rt: contract: postbuild type not answered"),
    host::Counter::new("rt: contract: build-quality hint records"),
    host::Counter::new("rt: contract: instance descs as pointers"),
    host::Counter::new("rt: contract: copy mode other than COMPACT"),
    host::Counter::new("rt: contract: rehydrate desc without its geometry"),
    host::Counter::new("rt: contract: image larger than its destination's room"),
];

fn counter(k: Kind) -> &'static host::Counter {
    &COUNTERS[k as usize]
}

/// The checks run.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| (cfg!(debug_assertions) || cfg!(test)) && std::env::var("VICTORY_CONTRACT").as_deref() != Ok("0"))
}

/// (kind, shape) pairs already reported; cleared at 2^16.
static SEEN: Mutex<Option<HashSet<(Kind, u64)>>> = Mutex::new(None);

/// A mismatch: counted and logged the first time this kind and shape are seen. Whether it was new.
pub fn found(kind: Kind, shape: u64, what: impl FnOnce() -> String) -> bool {
    if !on() {
        return false;
    }
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = g.get_or_insert_with(HashSet::new);
    if seen.len() >= 1 << 16 {
        seen.clear();
    }
    if !seen.insert((kind, shape)) {
        return false;
    }
    counter(kind).hit();
    host::log!("rt: contract: {kind:?}: {}", what());
    true
}

/// The flags a Direct3D 12 build takes (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`).
const D3D12_FLAGS: i32 = 0x3f;

/// What one batched build description breaks, without looking anything up: (kind, shape, what).
/// The postbuild records and instance layout are read where the game's pointers say.
pub unsafe fn build_mismatches(d: &BatchedDesc2) -> Vec<(Kind, u64, String)> {
    let mut out = Vec::new();
    let dest = d.desc.DestAccelerationStructureData;
    if dest % 256 != 0 {
        out.push((Kind::DestAlign, dest & 0xFF, format!("Dest {dest:#x}: 256-byte aligned expected")));
    }
    let i = &d.desc.Inputs;
    let extra = i.Flags.0 & !D3D12_FLAGS;
    if extra != 0 {
        out.push((Kind::Flags, extra as u64, format!("build flags {:#x}: bits {extra:#x} have no Direct3D 12 meaning (dropped)", i.Flags.0)));
    }
    if d.stream_bytes != 0 {
        out.push((Kind::Hints, d.stream_bytes, format!("{} bytes of build-quality hints at {:p}: ignored", d.stream_bytes, d.stream)));
    }
    if d.num_postbuild != 0 && !d.postbuild.is_null() {
        for p in std::slice::from_raw_parts(d.postbuild, d.num_postbuild as usize) {
            let t = p.InfoType;
            if t != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE && t != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION && t != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE {
                out.push((Kind::PostbuildType, t.0 as u64, format!("postbuild type {:#x} at {:#x}: compacted size, serialization or current size expected", t.0, p.DestBuffer)));
            }
        }
    }
    if i.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL && i.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS {
        out.push((Kind::InstancePointers, 0, format!("top level of {} instances at Dest {dest:#x}: an array of descs expected, an array of pointers found", i.NumDescs)));
    }
    out
}

/// A copy's mismatch, if any.
pub fn copy_mismatch(mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE, dest: u64, src: u64) -> Option<(Kind, u64, String)> {
    (mode != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT).then(|| (Kind::CopyMode, mode.0 as u64, format!("copy {src:#x} -> {dest:#x} in mode {}: COMPACT (1) expected", mode.0)))
}

/// What one rehydrate description breaks: a bottom level must carry its geometry (the
/// rebuild reads it), with vertex addresses.
pub unsafe fn rehydrate_mismatches(d: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC) -> Vec<(Kind, u64, String)> {
    let i = &d.Inputs;
    if i.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL {
        return Vec::new();
    }
    let dest = d.DestAccelerationStructureData;
    let mut out = Vec::new();
    if dest % 256 != 0 {
        out.push((Kind::DestAlign, dest & 0xFF, format!("rehydrate Dest {dest:#x}: 256-byte aligned expected")));
    }
    let geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC] = if i.NumDescs == 0 || i.Anonymous.pGeometryDescs.is_null() {
        &[]
    } else if i.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY {
        std::slice::from_raw_parts(i.Anonymous.pGeometryDescs, i.NumDescs as usize)
    } else {
        out.push((Kind::RehydrateGeometry, 2, format!("rehydrate Dest {dest:#x}: geometry as pointers, an array expected")));
        &[]
    };
    if geoms.is_empty() && out.is_empty() {
        out.push((Kind::RehydrateGeometry, 0, format!("rehydrate Dest {dest:#x}: a bottom level with no geometry descs ({} named)", i.NumDescs)));
    }
    if let Some(g) = geoms.iter().find(|g| g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES && (g.Anonymous.Triangles.VertexBuffer.StartAddress == 0 || g.Anonymous.Triangles.VertexCount == 0)) {
        let t = &g.Anonymous.Triangles;
        out.push((Kind::RehydrateGeometry, 1, format!("rehydrate Dest {dest:#x}: a triangle geometry with vertices at {:#x}, {} of them: its source geometry expected", t.VertexBuffer.StartAddress, t.VertexCount)));
    }
    out
}

/// Reports each of `m` the first time its kind and shape are seen.
pub fn report(m: Vec<(Kind, u64, String)>) {
    for (k, shape, what) in m {
        found(k, shape, || what);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(m: &[(Kind, u64, String)]) -> Vec<Kind> {
        m.iter().map(|x| x.0).collect()
    }

    fn desc() -> BatchedDesc2 {
        BatchedDesc2 { desc: Default::default(), num_postbuild: 0, postbuild: std::ptr::null(), stream_bytes: 0, stream: std::ptr::null() }
    }

    #[test]
    fn a_build_the_game_can_pass_breaks_nothing() {
        let mut d = desc();
        d.desc.DestAccelerationStructureData = 0x5_0000_0100;
        d.desc.Inputs.Flags.0 = 0x3f;
        let post = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: 0x1000, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }];
        (d.num_postbuild, d.postbuild) = (1, post.as_ptr());
        assert!(unsafe { build_mismatches(&d) }.is_empty());
        assert!(copy_mismatch(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT, 0x100, 0x200).is_none());
    }

    #[test]
    fn each_broken_build_contract_is_named() {
        let mut d = desc();
        d.desc.DestAccelerationStructureData = 0x5_0000_0140;
        d.desc.Inputs.Flags.0 = 0x3f | 0x100;
        d.desc.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        d.desc.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS;
        d.stream_bytes = 32;
        let post = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: 0x1000, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE(0x10) }];
        (d.num_postbuild, d.postbuild) = (1, post.as_ptr());
        let m = unsafe { build_mismatches(&d) };
        assert_eq!(kinds(&m), [Kind::DestAlign, Kind::Flags, Kind::Hints, Kind::PostbuildType, Kind::InstancePointers]);
        assert!(m[1].2.contains("0x100"), "the dropped bits named: {}", m[1].2);
        let c = copy_mismatch(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE, 0x100, 0x200).unwrap();
        assert_eq!(c.0, Kind::CopyMode);
    }

    #[test]
    fn a_rehydrate_without_its_geometry_is_named() {
        let mut d = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC::default();
        d.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        d.DestAccelerationStructureData = 0x5_0000_0000;
        assert_eq!(kinds(&unsafe { rehydrate_mismatches(&d) }), [Kind::RehydrateGeometry]);
        let mut g = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        g.Anonymous.Triangles.VertexCount = 3;
        (d.Inputs.NumDescs, d.Inputs.Anonymous.pGeometryDescs) = (1, &g);
        let m = unsafe { rehydrate_mismatches(&d) };
        assert_eq!(kinds(&m), [Kind::RehydrateGeometry]);
        assert!(m[0].2.contains("vertices at 0x0"), "{}", m[0].2);
        g.Anonymous.Triangles.VertexBuffer.StartAddress = 0x10_0000_0000;
        assert!(unsafe { rehydrate_mismatches(&d) }.is_empty());
    }

    #[test]
    fn a_mismatch_is_reported_once_a_shape() {
        let name = "rt: contract: copy mode other than COMPACT";
        let count = || host::counters().iter().find(|(n, _)| *n == name).map_or(0, |c| c.1);
        let before = count();
        assert!(found(Kind::CopyMode, 77, || "first".into()));
        assert!(!found(Kind::CopyMode, 77, || "again".into()));
        assert!(found(Kind::CopyMode, 78, || "another shape".into()));
        assert_eq!(count(), before + 2);
    }
}
