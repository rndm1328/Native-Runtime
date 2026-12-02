//! The texture ledger (the owner's "did every texture get its bytes?"): one row per texture
//! address the game makes, streams, writes or views, what stream made there, how its bytes came
//! and whether they did, and whether its console layout is verified
//! (`layout::verified_layout`). Written to `<run>.textures.tsv` (logs folder, `VICTORY_RUN`) with
//! the run's other files at exit, a stop, a crash and a stall, with one SUMMARY line in the log.
//! A leaf lock: nothing is called under it, and the writer only tries it.

use std::collections::HashMap;
use std::sync::{mpsc, Mutex, OnceLock};

/// How a texture gets its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// From the game's files into the streaming window (DirectStorage), converted per range.
    Streamed,
    /// Written by the processor outside the window (XG copies, the game's own writes), converted
    /// from the game's bytes at its view.
    ProcessorWritten,
    /// Mapped by the processor (Bink planes and other mapped textures), converted at each unmap.
    ProcessorMapped,
    /// A target, depth or shader-written texture: gfx's, the card writes it.
    CardWritten,
    /// A view at address 0: no texture (unbound on the console too).
    Unbound,
}

impl Route {
    fn name(self) -> &'static str {
        match self {
            Route::Streamed => "streamed",
            Route::ProcessorWritten => "processor-written",
            Route::ProcessorMapped => "processor-mapped",
            Route::CardWritten => "card-written",
            Route::Unbound => "unbound",
        }
    }
}

/// Whether a texture's console layout is proven.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proof {
    /// Its mode, element size and dimension use a verified GFX10 console layout.
    Verified,
    /// A swizzled 1D texture read as the verified 2D one a row high (inferred).
    VerifiedAs2D,
    /// Read by our layout, not yet verified across all shapes.
    SourceWord,
    /// Not read by our layout: no bytes of it can be converted.
    NotRead,
    /// No console layout to read (card-written, unbound).
    None,
}

#[derive(Clone, Debug)]
struct Row {
    route: Route,
    /// dim, width, height, depth or slices, levels, DXGI format, layout word.
    desc: (i32, u64, u32, u16, u16, i32, i32),
    proof: Proof,
    /// Times a card texture was made at the address.
    made: u32,
    /// Console bytes the texture holds.
    expected: u64,
    /// Console bytes converted onto the card, all told (sent again counts again).
    arrived: u64,
    /// Console bytes of streamed ranges on the card now.
    on_card: u64,
    /// Fills: streamed ranges, XG row copies, processor-map conversions, XG copies before any
    /// texture of ours was there, conversions of a written texture at its view.
    fills: [u32; 5],
    /// The last problem named for it.
    note: Option<&'static str>,
    released: bool,
}

static ROWS: Mutex<Option<HashMap<u64, Row>>> = Mutex::new(None);

enum LedgerOp {
    Made { va: u64, route: Route, desc: (i32, u64, u32, u16, u16, i32, i32), expected: u64, proof: Proof },
    Arrived { va: u64, kind: usize, bytes: u64 },
    Held { va: u64, len: i64 },
    Note { va: u64, what: &'static str },
    Released { va: u64 },
    Drain(mpsc::Sender<()>),
}

fn ledger_tx() -> &'static mpsc::Sender<LedgerOp> {
    static TX: OnceLock<mpsc::Sender<LedgerOp>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<LedgerOp>();
        let _ = std::thread::Builder::new().name("stream ledger".into()).spawn(move || {
            while let Ok(op) = rx.recv() {
                match op {
                    LedgerOp::Drain(ack) => {
                        let _ = ack.send(());
                    }
                    first => {
                        let mut g = ROWS.lock().unwrap_or_else(|e| e.into_inner());
                        let m = g.get_or_insert_with(HashMap::new);
                        apply_op(m, first);
                        let mut acks = Vec::new();
                        while let Ok(next) = rx.try_recv() {
                            match next {
                                LedgerOp::Drain(ack) => acks.push(ack),
                                other => apply_op(m, other),
                            }
                        }
                        drop(g);
                        for ack in acks {
                            let _ = ack.send(());
                        }
                    }
                }
            }
        });
        tx
    })
}

fn apply_op(m: &mut HashMap<u64, Row>, op: LedgerOp) {
    match op {
        LedgerOp::Made { va, route, desc, expected, proof } => {
            let r = m.entry(va).or_insert(Row { route, desc, proof, made: 0, expected, arrived: 0, on_card: 0, fills: [0; 5], note: None, released: false });
            (r.route, r.desc, r.proof, r.expected, r.released) = (route, desc, proof, expected, false);
            if !matches!(route, Route::CardWritten | Route::Unbound) || r.made == 0 {
                r.made += 1;
            }
        }
        LedgerOp::Arrived { va, kind, bytes } => {
            let r = m.entry(va).or_insert_with(|| Row { route: if kind == 3 { Route::ProcessorWritten } else { Route::Streamed }, desc: (0, 0, 0, 0, 0, 0, 0), proof: Proof::None, made: 0, expected: 0, arrived: 0, on_card: 0, fills: [0; 5], note: None, released: false });
            r.fills[kind] += 1;
            r.arrived += bytes;
        }
        LedgerOp::Held { va, len } => {
            if let Some(r) = m.get_mut(&va) {
                r.on_card = r.on_card.saturating_add_signed(len);
            }
        }
        LedgerOp::Note { va, what } => {
            if let Some(r) = m.get_mut(&va) {
                r.note = Some(what);
            }
        }
        LedgerOp::Released { va } => {
            if let Some(r) = m.get_mut(&va) {
                r.released = true;
                r.on_card = 0;
            }
        }
        LedgerOp::Drain(_) => {}
    }
}

/// A texture at `va` described: queued asynchronously off `wire_lock` onto the ledger worker.
pub(crate) fn made(va: u64, route: Route, desc: (i32, u64, u32, u16, u16, i32, i32), expected: u64, proof: Proof) {
    let _ = ledger_tx().send(LedgerOp::Made { va, route, desc, expected, proof });
}

/// `bytes` converted onto the card at `va` by fill kind `kind` (0 a streamed range, 1 XG rows,
/// 2 a processor map, 4 a written texture converted at its view; 3 an XG copy that found no
/// texture: no bytes).
pub(crate) fn arrived(va: u64, kind: usize, bytes: u64) {
    let _ = ledger_tx().send(LedgerOp::Arrived { va, kind, bytes });
}

/// A streamed range of the texture at `va` came onto the card (`len` > 0) or left it.
pub(crate) fn held(va: u64, len: i64) {
    let _ = ledger_tx().send(LedgerOp::Held { va, len });
}

/// A problem with the texture at `va`, named (the last one is kept).
pub(crate) fn note(va: u64, what: &'static str) {
    let _ = ledger_tx().send(LedgerOp::Note { va, what });
}

/// The card texture at `va` was let go (its address reused or released).
pub(crate) fn released(va: u64) {
    let _ = ledger_tx().send(LedgerOp::Released { va });
}

/// A row's state at the run's end.
fn state(r: &Row) -> &'static str {
    match r.route {
        Route::CardWritten => "card-written",
        Route::Unbound => "unbound",
        // Only XG copies, and no view of the address all run: not a texture the game drew with.
        _ if r.made == 0 && r.fills[3] > 0 && r.arrived == 0 => "copied, never viewed",
        _ if r.made == 0 => "never made",
        _ if r.proof == Proof::NotRead => "empty (layout not read)",
        _ if r.arrived == 0 => "empty (no bytes arrived)",
        Route::Streamed if r.released => "released",
        Route::Streamed if r.on_card == 0 => "evicted (bytes came, then left)",
        Route::Streamed if r.on_card < r.expected => "partial (some ranges on the card)",
        _ => "filled",
    }
}

/// The counts the summary line gives: made, filled, empty, layout unproven, card-written,
/// unbound, copied but never viewed.
fn counts(rows: &HashMap<u64, Row>) -> [usize; 7] {
    let mut c = [0; 7];
    for r in rows.values() {
        let s = state(r);
        match r.route {
            Route::CardWritten => c[4] += 1,
            Route::Unbound => c[5] += 1,
            _ if s == "copied, never viewed" => c[6] += 1,
            _ => {
                c[0] += (r.made > 0) as usize;
                c[1] += s.starts_with("filled") as usize;
                c[2] += (s.starts_with("empty") || s == "never made") as usize;
                c[3] += matches!(r.proof, Proof::SourceWord | Proof::NotRead) as usize;
            }
        }
    }
    c
}

/// `<run>.textures.tsv` and the SUMMARY line. Drains pending async ledger ops (bounded wait) and
/// tries the lock only (a stopped thread may hold it).
pub fn write() {
    let (ack_tx, ack_rx) = mpsc::channel();
    if ledger_tx().send(LedgerOp::Drain(ack_tx)).is_ok() {
        let _ = ack_rx.recv_timeout(std::time::Duration::from_millis(250));
    }
    let Ok(g) = ROWS.try_lock() else {
        host::log!("stream: texture ledger not written (its lock is held)");
        return;
    };
    let mut text = String::from("address\troute\tstate\tdim\twidth\theight\tdepth_or_slices\tlevels\tformat\tlayout\tswizzle_mode\tlayout_proof\tbytes_expected\tbytes_arrived\tbytes_on_card_at_end\tstreamed_fills\txg_row_fills\tmap_fills\txg_copies_before_texture\tview_conversions\tmade\treleased\tnote\n");
    let c = if let Some(m) = g.as_ref() {
        let mut entries: Vec<(u64, &Row)> = m.iter().map(|(&va, r)| (va, r)).collect();
        entries.sort_unstable_by_key(|&(va, _)| va);
        for (va, r) in entries {
            let (dim, w, h, d, mips, fmt, layout) = r.desc;
            let proof = match r.proof {
                Proof::Verified => "verified",
                Proof::VerifiedAs2D => "verified as 2D (1D swizzled, inferred)",
                Proof::SourceWord => "source's word",
                Proof::NotRead => "not read",
                Proof::None => "-",
            };
            let mode = if layout & !0xff == 0x100 { (layout & 0xff).to_string() } else { "-".into() };
            text += &format!(
                "{va:#x}\t{}\t{}\t{dim}\t{w}\t{h}\t{d}\t{mips}\t{fmt}\t{layout:#x}\t{mode}\t{proof}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                r.route.name(),
                state(r),
                r.expected,
                r.arrived,
                r.on_card,
                r.fills[0],
                r.fills[1],
                r.fills[2],
                r.fills[3],
                r.fills[4],
                r.made,
                r.released,
                r.note.unwrap_or("-")
            );
        }
        counts(m)
    } else {
        [0; 7]
    };
    drop(g);
    host::log!("SUMMARY textures: made {}, filled {}, empty {}, layout unproven {}; card-written {}, unbound views {}, XG-copied addresses never viewed {}", c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
    let p = host::paths::logs_dir().join(format!("{}.textures.tsv", host::run_name()));
    let _ = std::fs::create_dir_all(p.parent().unwrap());
    if let Err(e) = std::fs::write(&p, text) {
        host::log!("stream: {}: {e}", p.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn states_and_counts() {
        let d = (3, 64, 64, 1, 1, 71, 0x105);
        let mut g = HashMap::new();
        let row = |route, proof, expected, arrived, on_card| Row { route, desc: d, proof, made: 1, expected, arrived, on_card, fills: [0; 5], note: None, released: false };
        g.insert(1, row(Route::Streamed, Proof::Verified, 100, 100, 100));
        g.insert(2, row(Route::Streamed, Proof::Verified, 100, 0, 0));
        g.insert(3, row(Route::Streamed, Proof::SourceWord, 100, 40, 40));
        g.insert(4, row(Route::ProcessorWritten, Proof::NotRead, 100, 0, 0));
        g.insert(5, row(Route::CardWritten, Proof::None, 0, 0, 0));
        g.insert(6, row(Route::Streamed, Proof::Verified, 100, 100, 0));
        let mut copied = row(Route::ProcessorWritten, Proof::None, 0, 0, 0);
        (copied.made, copied.fills[3]) = (0, 2);
        g.insert(7, copied);
        let s: Vec<&str> = (1..=7).map(|k| state(&g[&k])).collect();
        assert_eq!(s, ["filled", "empty (no bytes arrived)", "partial (some ranges on the card)", "empty (layout not read)", "card-written", "evicted (bytes came, then left)", "copied, never viewed"]);
        assert_eq!(counts(&g), [5, 1, 2, 2, 1, 0, 1]);
    }
}
