//! stream: DirectStorage's objects, the streaming pool's two windows, arrival to the card, texture layout.

/// A first-use contract check (host::contract!, CONTRACTS.md; diagnostic builds or
/// `VICTORY_CONTRACTS=1`, the first calls at each site): `$why` is the mismatch named, None when
/// the contract holds. Evaluated only while the site is checked; never stops the run.
macro_rules! contract {
    ($name:literal, $why:expr) => {{
        #[allow(unused_assignments)]
        let mut why: Option<String> = None;
        host::contract!($name, {
            why = $why;
            why.is_none()
        }, "{}", why.clone().unwrap_or_default())
    }};
}

/// A slot of ours with no answer was called (DirectStorage's or XG's): named once a slot.
pub(crate) fn stub_called(name: &str) {
    contract!("stream: a DirectStorage or XG slot with no answer of ours is called", Some(name.to_string()));
}

/// The decoded length against the request's `dest_size`.
pub(crate) fn decoded_len(kind: &str, produced: usize, dest: usize) -> Option<String> {
    (produced != dest).then(|| format!("{kind}: {produced} bytes for a dest_size of {dest}"))
}

mod bink;
pub mod bcpack;
pub mod bcpack_learn;
mod bcpack_models;
pub mod card;
pub mod dstorage;
pub mod layout;
pub mod ledger;
mod swizzle;
pub mod pool;
pub mod readback;
mod runs;
mod submit;
#[cfg(test)]
mod testdev;
pub mod wire;
mod watchdog;
mod xg;

use std::ffi::c_void;

// exe: X-101 (the three console-only imports of this crate)
static EXPORTS: [host::Export; 3] = [
    host::Export { dll: "XCRDAPI.dll", name: "DStorageGetFactory", addr: dstorage::get_factory as *const c_void },
    host::Export { dll: "xg_xs.dll", name: "XGCreateTextureComputer", addr: xg::create_texture_computer as *const c_void },
    host::Export { dll: "xg_xs.dll", name: "XGSuggestSwizzleMode", addr: xg::suggest_swizzle_mode as *const c_void },
];

/// The console-only imports this crate answers, for the binder in `host`.
pub fn exports() -> host::Exports {
    // The pool listens to mem's map events from the start (it exists once mem has both windows).
    wire::start();
    bink::wrap();
    &EXPORTS
}

/// Real-data checks. The cases are made outside the repository from the game's own files
/// (`scratch\port\cases\stream\cases.txt`, or `VICTORY_STREAM_CASES`): one line per chunk,
/// `<kind> <file under the game folder> <offset> <source bytes> <decoded bytes> [<expected file>]`.
/// A test whose cases are absent says so by name and passes; one whose cases are present must
/// check at least one.
#[cfg(test)]
pub(crate) mod cases {
    use std::path::PathBuf;

    pub struct Case {
        pub kind: String,
        pub file: PathBuf,
        pub offset: u64,
        pub src_len: usize,
        pub dst_len: usize,
        pub expected: Option<PathBuf>,
    }

    impl Case {
        pub fn source(&self) -> Vec<u8> {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = std::fs::File::open(&self.file).unwrap();
            f.seek(SeekFrom::Start(self.offset)).unwrap();
            let mut v = vec![0; self.src_len];
            f.read_exact(&mut v).unwrap();
            v
        }
    }

    pub fn dir() -> PathBuf {
        std::env::var_os("VICTORY_STREAM_CASES")
            .map(PathBuf::from)
            .unwrap_or_else(|| host::paths::sites_dir().join(r"..\cases\stream"))
    }

    /// The cases of the given kinds, or None (logged) when the list or the game is absent.
    pub fn load(test: &str, kinds: &[&str]) -> Option<Vec<Case>> {
        let list = dir().join("cases.txt");
        let game = host::paths::game_dir();
        let Ok(text) = std::fs::read_to_string(&list) else {
            eprintln!("SKIPPED {test}: no case list at {}", list.display());
            return None;
        };
        if !game.is_dir() {
            eprintln!("SKIPPED {test}: no game folder at {}", game.display());
            return None;
        }
        let cases: Vec<Case> = text
            .lines()
            .filter_map(|l| {
                let w: Vec<&str> = l.split('\t').collect();
                if w.len() < 5 || !kinds.contains(&w[0]) {
                    return None;
                }
                Some(Case {
                    kind: w[0].to_string(),
                    file: game.join(w[1]),
                    offset: w[2].parse().unwrap(),
                    src_len: w[3].parse().unwrap(),
                    dst_len: w[4].parse().unwrap(),
                    expected: w.get(5).map(|e| dir().join(e)),
                })
            })
            .collect();
        assert!(!cases.is_empty(), "{test}: the case list has no {kinds:?} cases");
        Some(cases)
    }
}

#[cfg(test)]
mod real {
    #[test]
    fn real_zlib_chunks_inflate_exactly() {
        let Some(cases) = super::cases::load("real_zlib_chunks_inflate_exactly", &["zlib"]) else {
            return;
        };
        let (mut bytes_in, mut bytes_out) = (0, 0);
        let mut took = std::time::Duration::ZERO;
        for c in &cases {
            let src = c.source();
            let mut dst = vec![0u8; c.dst_len];
            let t = std::time::Instant::now();
            let r = host::inflate::zlib(&src, &mut dst);
            took += t.elapsed();
            assert_eq!(r, Ok((c.src_len, c.dst_len)), "{} {} at {}", c.kind, c.file.display(), c.offset);
            bytes_in += c.src_len;
            bytes_out += c.dst_len;
        }
        eprintln!(
            "zlib: {} real chunks, {bytes_in} bytes in, {bytes_out} out, Adler-32 and sizes exact, {:.0} MB/s out",
            cases.len(),
            bytes_out as f64 / took.as_secs_f64() / 1e6
        );
    }

    /// A request's option word picks the decoder: one real chunk of every kind, through it.
    #[test]
    fn real_chunks_through_the_option_word() {
        let kinds = ["zlib", "bc1", "bc3", "bc4", "bc5", "bc6", "bc7"];
        let Some(cases) = super::cases::load("real_chunks_through_the_option_word", &kinds) else {
            return;
        };
        for k in kinds {
            let c = cases.iter().find(|c| c.kind == k).unwrap();
            // exe: X-148 (bit 0 zlib); E-01.8 (bits 1-4 the BC format: inferred).
            let options = if k == "zlib" { 1 } else { u64::from(k[2..].parse::<u8>().unwrap()) << 1 };
            let mut dst = vec![0u8; c.dst_len];
            assert_eq!(super::dstorage::decode(options, &c.source(), &mut dst), 0, "{k}");
            if let Some(e) = &c.expected {
                assert!(std::fs::read(e).unwrap() == dst, "{k}");
            }
        }
    }

    /// Plain zlib entries of the .rpf packs, found by their header on 16-byte lines (the
    /// table that would place them is encrypted): every candidate that decodes must carry a
    /// good Adler-32, and the packs must hold many.
    #[test]
    fn rpf_entries_inflate() {
        let Some(cases) = super::cases::load("rpf_entries_inflate", &["rpfscan"]) else {
            return;
        };
        let mut dst = vec![0u8; 16 << 20];
        for c in &cases {
            let src = c.source();
            let (mut good, mut bytes) = (0, 0);
            for at in (0..src.len().saturating_sub(2)).step_by(16) {
                if src[at] != 0x78 || src[at + 1] != 0xda {
                    continue;
                }
                // A false header fails to decode or fails its checksum; zlib() checks both.
                if let Ok((_, n)) = host::inflate::zlib(&src[at..], &mut dst) {
                    good += 1;
                    bytes += n;
                }
            }
            eprintln!("{}: {good} zlib entries in the first {} bytes, {bytes} bytes out, each with a good Adler-32", c.file.display(), c.src_len);
            assert!(good > 500, "{}: only {good} entries", c.file.display());
        }
    }
}
