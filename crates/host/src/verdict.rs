//! The verdict table (PLAN-NEXT section 3): every counter that means "we gave the game a wrong or
//! missing answer", each beside the count of the check or path that could have fired it (a zero
//! is only evidence beside a path that ran). One block at the end of every run (`exit`) and the
//! file `<run>.verdict.md`. A good run reads zero in every count column.
//!
//! The rows are counter names: the counters live in the crates above host, which host cannot
//! name. gfx's test `every_contract_kind_is_a_verdict_row` keeps the contract kinds in step.

/// A row: the counter, and the counter of the path that could fire it ("": the row is a failed
/// answer whenever it counts; the run itself is its path).
type Row = (&'static str, &'static str);

const CHECKS: &str = "gfx: contract: pipelines and binding sets checked";
const DRAWS: &str = "gfx: draws";
const DISPATCHES: &str = "gfx: dispatches";
const MESHES: &str = "gfx: mesh dispatches";
const VIEWS: &str = "gfx: views made into the view cache (first of their kind)";
const DEBUG: &str = "gfx: devices whose debug-layer messages reach the log";
const READ_BACKS: &str = "stream: read-backs of textures the card writes, into the game's memory in the console layout";
const CELLS: &str = "gfx: cells the card waits on or writes (list slots 74, 72), each with a PC fence";
const SENDS: &str = "stream: sends converted and copied on a stream worker, outside the pool's lock";

const ROWS: &[Row] = &[
    // First-use pipeline compiles (P1: zero; the hang-trap stand-in X-731 must not hide them).
    ("gfx: draws and dispatches that waited for their pipeline (made at first use: neither the prebuild nor the library held it)", DRAWS),
    ("gfx: the longest one draw or dispatch waited for its pipeline (ms)", DRAWS),
    ("gfx: the game's hang handler ran and its trap was not taken (the render thread took over 30 s: a first-use pipeline compile; a PC game hitches there, it does not end)", ""),
    // The contract check at engine draws (gfx engine/contract.rs): what a program's .bind says it
    // reads against what gfx bound. Each kind's meaning and false causes: lanes/i1-handback.md.
    ("gfx: contract: a root view the program reads at a place nothing on the list wrote (the sink buffer: reads give 0)", CHECKS),
    ("gfx: contract: a root view with no home or under 16 bytes behind it (limit 0: reads give 0)", CHECKS),
    ("gfx: acceleration-structure views (the structure's title address kept for the view-address words rt's registry is keyed by; the PC slot a null view)", VIEWS),
    ("gfx: view slots holding a texture view at address 0 made again with an address (the game's streamer placed it, or the slot was reused)", VIEWS),
    ("gfx: null views given at entries whose game record is zero (the console reads a null descriptor there too)", DRAWS),
    ("gfx: null views given at entries where the game made a view through the API (its host slot another's since, or a retaken ring chunk: the console reads that view there, a lost view)", DRAWS),
    ("gfx: slot truth: entries whose game record does not hold the view their host slot was published with (an unseen copy or write, a retaken ring chunk, a view not yet remade, gfx's null fill)", DRAWS),
    ("gfx: slot truth: entries whose host view is not over the memory the game's record names now (another resource or range, or null)", DRAWS),
    ("gfx: slot truth: entries the engine slot table sends to another host slot than the game slot's, or whose host slot another game slot owns", DRAWS),
    ("gfx: slot truth: watched entries whose host slot was written again between the call and the list's submission", DRAWS),
    ("gfx: slot truth: entries of the card's last indirect call (stall report) whose host slot was written again after the call", DRAWS),
    ("gfx: slot truth: watched entries whose game record holds no tag and whose host slot none (made before the switch, or never through the API: not judged)", DRAWS),
    ("gfx: slot truth: watched entries not kept for the submission check (a list over 16384 between submissions: counted, not judged later)", DRAWS),
    ("gfx: null views given at entries whose game record is not zero but reads as a null descriptor on the console (a buffer of 0 records, or only its first dword set: the game's free-list link)", DRAWS),
    ("gfx: null views given at entries whose game record is a console descriptor gfx never saw made (decoded in the log: a lost view)", DRAWS),
    ("gfx: buffer views off the 16-byte line in a CPU-only heap (the remainder kept by handle; a copy into the view table carries it)", VIEWS),
    ("gfx: contract: a root view with fewer bytes behind it than the program reads", CHECKS),
    ("gfx: contract: a program reading a texture through a root view (a root view is a buffer)", CHECKS),
    ("gfx: contract: a root constant buffer off the 256-byte line (not set)", CHECKS),
    ("gfx: contract: a root-view limit word (Other(272)) for a parameter with no root view", CHECKS),
    ("gfx: contract: a descriptor table the program reads at a place nothing on the list wrote (0 given)", CHECKS),
    ("gfx: contract: a constant the program reads at a place nothing on the list wrote (0 given)", CHECKS),
    ("gfx: contract: a root argument the program reads at a place another kind of argument wrote (the console reads those dwords as it)", CHECKS),
    ("gfx: contract: a view-address word with no buffer view's address behind it (0 given)", CHECKS),
    ("gfx: contract: a table entry the program reads outside the view table", CHECKS),
    ("gfx: contract: a table entry the program reads that gfx never put a view in (a stale or never-made descriptor)", CHECKS),
    ("gfx: contract: a table entry the program reads holding a view made at address 0 (no texture placed: the console's descriptor names address 0 too)", CHECKS),
    ("gfx: contract: a table entry of another access than the program's (SRV, UAV, constant buffer)", CHECKS),
    ("gfx: contract: a table entry of another kind than the program's (buffer or texture)", CHECKS),
    ("gfx: contract: a buffer entry of another form than the program's (raw, typed, structured, element size)", CHECKS),
    ("gfx: contract: a texture entry of another dimension than the program's", CHECKS),
    ("gfx: contract: a buffer entry with fewer bytes than the program reads", CHECKS),
    ("gfx: contract: buffer entries with fewer bytes than the program reads whose view is structured (the console checks only the index there: it reads the bytes after the view, ours 0)", CHECKS),
    ("gfx: contract: buffer entries with fewer bytes than the program reads whose view is typed (the console's range check for it not traced)", CHECKS),
    ("gfx: contract: a texture entry in a layout the program's access does not allow", CHECKS),
    ("gfx: contract: a heap-indexing program with no slot table", CHECKS),
    ("gfx: contract: a program reading the remainder table (t244) with none made", CHECKS),
    ("gfx: contract: a tracing program with no ray-tracing registry", CHECKS),
    ("gfx: contract: a title-memory program with no directory", CHECKS),
    // Null fills: a view the program reads made null (it reads zeros, its writes are lost).
    ("gfx: engine draws whose programs read a table entry with no view of its own (given a null view)", DRAWS),
    ("gfx: table entries a program reads given a null view (never written, or their host slot another slot's)", DRAWS),
    ("gfx: texture views at an address with no texture there (null views: skip mode)", VIEWS),
    ("gfx: views at an address whose texture is of another kind (null views: skip mode)", VIEWS),
    ("gfx: views in a format of another family than their texture (made null: the texture at the address is not the one the view describes)", VIEWS),
    ("gfx: views whose dimension does not fit the resource handed to the driver (made null)", VIEWS),
    ("gfx: buffer views of 0 elements (null views: the PC refuses them)", VIEWS),
    ("gfx: buffer views whose resource is a texture (null: the PC refuses them)", VIEWS),
    ("gfx: shader-resource views of a texture made to deny them (null)", VIEWS),
    ("gfx: unordered-access views on a texture whose UAV flag was dropped (made null: its shader writes are lost; run-judged)", VIEWS),
    ("gfx: unordered-access views on a depth plane with no twin (the console's 16-bit depth with stencil, made 24-bit: null)", VIEWS),
    ("gfx: descriptor copies from a game slot gfx never made a view in (a record the game wrote itself; the card gets a stale or never-made descriptor)", VIEWS),
    // Sink binds: a root view, index or vertex buffer bound at the sink (reads give 0).
    ("gfx: engine draws with a root view at a place nothing on the list wrote (the sink buffer, limit 0: the program reads 0 there)", DRAWS),
    ("gfx: root views with under 16 bytes behind them (bound to the sink buffer, limit 0)", DRAWS),
    ("gfx: engine root constant buffers off the 256-byte line (bound at the sink: zeros)", DRAWS),
    ("WENT ON gfx: a root view at an address with no home (bound to the sink buffer)", DRAWS),
    ("WENT ON gfx: an index or vertex buffer at an address with no home (bound to the sink buffer)", DRAWS),
    // Unset tables and views (a place nothing on the list wrote; gfx engine.rs, places.rs), a
    // place another kind wrote, and signatures with no place map (their arguments by parameter).
    ("gfx: engine draws with a user-data table at a place nothing on the list wrote (0 given)", DRAWS),
    ("gfx: engine draws reading a root argument at a place another kind of argument wrote (the console reads those dwords as it)", "gfx: engine title root signatures changed on a list (its root arguments kept by place, as the console keeps them)"),
    ("gfx: title root signatures with no place map (a blob gfx did not serialize: their root arguments kept by parameter)", ""),
    ("gfx: title root arguments bound at a parameter the root signature set does not have (no place: kept by parameter only)", DRAWS),
    ("gfx: title root arguments at a parameter past 63 (a root signature has at most 64: dropped)", DRAWS),
    ("gfx: engine-run draws with a pipeline not made from engine programs (its root arguments not set)", DRAWS),
    // Zero-bound root tables: a table the program reads bound at the zero buffer.
    ("gfx: engine root tables bound at the zero buffer (the slot or remainder table not made yet)", DRAWS),
    ("gfx: title-memory binds with no directory (it could not be made: the program reads zeros)", DRAWS),
    // Skipped or cut work: draws and dispatches the console would have run.
    ("gfx: draws skipped (program missing)", DRAWS),
    ("gfx: dispatches skipped (program missing)", DISPATCHES),
    ("gfx: draws and dispatches that waited for their pipeline (made at first use: neither the prebuild nor the library held it)", DRAWS),
    ("gfx: milliseconds draws and dispatches waited for their pipeline, in all", DRAWS),
    ("gfx: the longest one draw or dispatch waited for its pipeline (ms)", DRAWS),
    ("gfx: mesh dispatches over the PC's group limits (65,535 a side, 2^22 in all: left out)", MESHES),
    ("gfx: DIAGNOSTIC mesh dispatches left out by VICTORY_LEAVE_OUT (a dropped pass: never a default)", MESHES),
    ("gfx: dispatches past the PC's 65,535 groups in a dimension it cannot run in parts (cut there)", DISPATCHES),
    ("gfx: DispatchX calls in threads with a partial last group run whole (no bounded form, or not made yet)", "gfx: DispatchX calls in threads (flag 0x20), made groups of the program's size (the last group runs whole)"),
    ("gfx: engine draws with a screen-door mask drawn solid (their pixel program has no fade form, or the pipeline none)", DRAWS),
    // The game's GPU waits and value writes (gfx sched.rs: real fences, no time limits): a wait
    // that may pass early, and one left out.
    ("gfx: value writes lower than their cell's last (a fence only rises: later waits on it may pass early)", CELLS),
    ("WENT ON gfx: a cell's fence could not be made (its waits and writes left out)", CELLS),
    // Direct3D errors (the debug layer's, routed into the log): total and distinct.
    ("gfx: debug layer errors", DEBUG),
    ("gfx: distinct Direct3D errors (<run>.d3d-messages.tsv)", DEBUG),
    // Read-backs that failed: the game reads its memory's old bytes.
    ("stream: read-backs that failed (the game reads its memory's old bytes)", READ_BACKS),
    ("stream: read-backs and write-backs refused because gfx did not know the texture's layout", READ_BACKS),
    ("WENT ON gfx: the processor maps a texture the GPU writes and its read-back failed (the game reads its memory's old bytes)", READ_BACKS),
    ("gfx: copies out of a texture's home whose read-back failed (the destination gets the game memory's old bytes)", "gfx: memory copies out of a texture's home read back in list order (list slot 62: stream's read-back, before the game's next signal)"),
    ("gfx: memory copies out of a texture's home into a buffer, NOT copied (list slot 62: the readback gets stale bytes)", "gfx: memory-to-memory copies between game addresses (list slot 62)"),
    // Sends dropped: bytes the game wrote that never reach the card.
    ("stream: card sends before the device (dropped)", SENDS),
    ("stream: sends dropped at their finish (the range was freed or sent again meanwhile)", SENDS),
    // Ray tracing asked before the builder (or with no registry): no ray traced.
    ("WENT ON rt: builder used before it was made", "rt: builds"),
    ("gfx: engine draws that trace with no ray-tracing registry yet (t249 the empty one: no ray traced)", DRAWS),
    ("gfx: ray-tracing pipelines asked (device slot 101: answered failed until their libraries are converted; the game goes on without that pipeline)", ""),
];

/// Families: every fired counter whose name starts so, not a row above, gets a row of its own.
const FAMILIES: &[Row] = &[
    // Every stop that went on (`stop!`, `go_on`): each a named wrong or missing answer.
    ("WENT ON ", ""),
    // A contract kind added since the rows above were written.
    ("gfx: contract: ", CHECKS),
];

/// A row of the table: (counter, its count, the path's counter, its count).
pub type Line = (String, u64, &'static str, u64);

/// The table from the fired counters (`crate::counters()`; an unhit one counts 0).
pub fn table(fired: &[(&'static str, u64)]) -> Vec<Line> {
    let count = |n: &str| fired.iter().filter(|c| c.0 == n).map(|c| c.1).sum::<u64>();
    let mut t: Vec<Line> = ROWS.iter().map(|&(n, p)| (n.to_string(), count(n), p, if p.is_empty() { 0 } else { count(p) })).collect();
    for &(prefix, p) in FAMILIES {
        for &(n, c) in fired {
            let named = ROWS.iter().chain(FAMILIES).any(|r| r.0 == n || r.1 == n) || t.iter().any(|l| l.0 == n);
            if n.starts_with(prefix) && !named {
                t.push((n.to_string(), c, p, if p.is_empty() { 0 } else { count(p) }));
            }
        }
    }
    t
}

/// Whether a counter is a row of the table (gfx's test of its contract kinds).
pub fn has_row(name: &str) -> bool {
    ROWS.iter().any(|r| r.0 == name)
}

fn path_text(p: &str, c: u64) -> String {
    if p.is_empty() { "(the run)".into() } else { format!("{c} {p}") }
}

/// The block in the log and `<run>.verdict.md` beside it: at every stop, crash and stall
/// (`stop_counts`) and at the end (`exit`); the same table twice in a row is written once.
pub(crate) fn write() {
    let t = table(&crate::counters());
    static LAST: std::sync::Mutex<Vec<Line>> = std::sync::Mutex::new(Vec::new());
    match LAST.try_lock() {
        Ok(mut last) if *last != t => *last = t.clone(),
        _ => return,
    }
    let wrong = t.iter().filter(|l| l.1 != 0).count();
    let run = crate::run_name();
    crate::log!("VERDICT {run}: {wrong} of {} rows count a wrong or missing answer (count | row | path count and path)", t.len());
    let mut md = format!("# Verdict: {run}\n\n{wrong} of {} rows count a wrong or missing answer. A 0 is evidence only beside a path count above 0.\n\n| count | row | path count | path |\n|---:|---|---:|---|\n", t.len());
    for (n, c, p, pc) in &t {
        crate::log!("VERDICT {c:>10} | {n} | {}", path_text(p, *pc));
        md.push_str(&format!("| {c} | {} | {} | {} |\n", n.replace('|', "\\|"), if p.is_empty() { String::new() } else { pc.to_string() }, if p.is_empty() { "(the run)" } else { p }));
    }
    let f = crate::paths::logs_dir().join(format!("{run}.verdict.md"));
    if let Err(e) = std::fs::write(&f, md) {
        crate::log!("host: {}: {e}", f.display());
    }
}

#[cfg(test)]
#[test]
fn a_hit_row_shows_its_count_and_an_unhit_one_zero_beside_its_path() {
    let fired = [
        ("gfx: contract: a texture entry of another dimension than the program's", 7),
        (CHECKS, 40),
        ("WENT ON gfx: something new", 2),
        ("gfx: contract: a kind not in the rows", 1),
        ("an unrelated counter", 9),
    ];
    let t = table(&fired);
    let row = |n: &str| t.iter().find(|l| l.0 == n).cloned().unwrap_or_else(|| panic!("no row {n}"));
    assert_eq!(row("gfx: contract: a texture entry of another dimension than the program's"), ("gfx: contract: a texture entry of another dimension than the program's".into(), 7, CHECKS, 40));
    assert_eq!(row("gfx: contract: a constant the program reads at a place nothing on the list wrote (0 given)").1, 0);
    assert_eq!(row("gfx: contract: a constant the program reads at a place nothing on the list wrote (0 given)").3, 40, "the zero beside its path's count");
    assert_eq!(row("gfx: draws skipped (program missing)").1..=row("gfx: draws skipped (program missing)").3, 0..=0, "unhit, and its path never ran");
    assert_eq!(row("WENT ON gfx: something new").1, 2, "a stop that went on has a row by its family");
    assert_eq!(row("gfx: contract: a kind not in the rows").3, 40);
    assert!(!t.iter().any(|l| l.0 == "an unrelated counter"));
    assert_eq!(t.iter().filter(|l| l.1 != 0).count(), 3);
}
