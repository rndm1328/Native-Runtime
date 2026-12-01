//! xlate: the conversion engine (PLAN Decision 9). Brought over from the old layer's
//! `victory-shader` crate at its last commit (4690d05b, `wt-int`; the upstream fork, GPL-3),
//! by the owner's decision, for a one-time offline run that builds the cache the game loads.
//! Private build only: nothing of it is packaged. Changes made bringing it over: the four
//! third-party crates it used are cut (blake3: a local FNV hash names containers for the old
//! native-RT lists, which Decision 9 drops; thiserror: written out; zlib-rs: `host::inflate`;
//! windows-sys: the `windows` crate). Everything else is the old crate as it was.
//!
//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
/// The engine cache's files for one container (`xlate build`, and the game's process).
pub mod cache;
pub use cache::cache_files;
/// The engine cache's programs as one file (`shader.pack`): gfx reads and adds through it.
pub mod cachepack;
// ported from our batch-eco 7bcc900e (the card guard)
pub mod card;
pub mod census;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod io;
pub mod ir;
// (lane G) mesh programs over D3D12's 32 KiB, made per pixel program.
pub mod meshfit;
// (lane G) legacy geometry programs as gs_6_6.
pub mod legacy_gs;
pub mod native;
// Native ray tracing (`VICTORY_NATIVE_RT`), ported from our own night base
// (batch-night): the images the host writes at a structure's Dest, the
// traversal-site finder, verify mode's rewrite.
pub mod nativert;
pub mod rtsites;
pub mod rtplain;
// (translator lane) option 2 stage 1: which traversals the hardware may commit.
pub mod rtcommit;
pub mod rtverify;
pub mod resource;
pub mod spill;
pub mod structure;
#[cfg(windows)]
pub(crate) mod win32;

/// The version of what the translator makes, part of the key of every
/// cached translation (`victory-gpu`'s `shader_cache`): **bump it with any
/// change that changes the translation of a shader** (its DXIL or what the
/// host binds for it). Changes that do not (speed, diagnostics, tests,
/// shaders that did not translate before) leave it, and every shader
/// translated before is kept across the rebuild. `victory shaders`
/// translates again what an earlier build of the translator cached and says
/// how many came out different: if any did, the bump was due.
/// Exclusive runtime identifier stamped into every engine shader cache (`index.tsv`)
/// built by this fork so caches from legacy/other Victory projects are never cross-loaded.
pub const RUNTIME_ID: &str = "native-runtime-amd";

pub const TRANSLATOR_VERSION: u32 = 2;

/// Content hash of the translator source tree baked at compile time (`xlate/build.rs`).
pub const SHADER_SOURCE_HASH: &str = env!("VICTORY_SHADER_SOURCE_HASH");

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

/// Whether the title's ray-tracing structure builder runs, so that its rays
/// have structures to trace: only with `VICTORY_BVH_BUILDER=1` (off by
/// default). Read once; every crate that asks goes through here, so they
/// cannot disagree.
pub fn bvh_builder_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| builder_setting(std::env::var_os("VICTORY_BVH_BUILDER").as_deref()))
}

/// [`bvh_builder_on`] for a value of the setting.
fn builder_setting(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

#[cfg(test)]
mod builder_setting_tests {
    use super::builder_setting;
    use std::ffi::OsStr;

    #[test]
    fn the_builder_is_off_unless_asked_for() {
        assert!(!builder_setting(None));
        assert!(builder_setting(Some(OsStr::new("1"))));
        assert!(!builder_setting(Some(OsStr::new("0"))));
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ShaderError {
    NotDxbc,
    Malformed(&'static str),
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    Unsupported { offset: usize, what: &'static str },
}

impl std::fmt::Display for ShaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShaderError::NotDxbc => write!(f, "not a DXBC container"),
            ShaderError::Malformed(m) => write!(f, "malformed shader: {m}"),
            ShaderError::Isa { offset, reason } => write!(f, "GFX10 code at {offset:#x}: {reason}"),
            ShaderError::Unsupported { offset, what } => write!(f, "GFX10 code at {offset:#x}: {what} is not supported"),
        }
    }
}

impl std::error::Error for ShaderError {}

/// xlate: a container's name for the native ray-tracing lists (`VICTORY_NATIVE_RT_ONLY`,
/// `VICTORY_RT_PROGRAMS`), 64 hex digits in place of the old crate's blake3 hash (four FNV-1a
/// 64 lanes). Lists written with blake3 names no longer match: that mode is not the route
/// (PLAN Decision 9, item 3).
pub fn name_hash(bytes: &[u8]) -> String {
    let mut lanes = [0xcbf2_9ce4_8422_2325u64; 4];
    for (k, l) in lanes.iter_mut().enumerate() {
        *l ^= k as u64;
        for &b in bytes {
            *l = (*l ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    lanes.iter().map(|l| format!("{l:016x}")).collect()
}
