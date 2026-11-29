//! Pages of the placeholder regions a view at a GPU address was made over (gfx slots 70 and 71),
//! for the map events after it. A view made at an address is turned into (buffer, offset) once,
//! when it is made: the buffer over the page section and the page's offset in it, as the page
//! mapped there then lies. On the console the view holds the address and the card reads whatever
//! page is mapped there at the time. So a page unmapped or remapped at a viewed address while the
//! view lives leaves the view reading the old page. A page stays noted after the game writes the
//! view's slot again (views are not followed to their end), so a count is "a page once viewed was
//! remapped": an upper bound on stale views, and 0 proves there are none.

use std::collections::HashSet;
use std::sync::Mutex;

use crate::pages::PAGE;
use crate::MapEvent;

static VIEWED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static STALE: host::Counter = host::Counter::new("mem: pages of the write-only placeholder area unmapped or remapped after a view was made at their address (an upper bound: a view still live there reads the old page)");

/// A view at a GPU address over `[va, va+len)`: its pages in placeholder regions are noted.
pub fn viewed(va: u64, len: u64) {
    let (va, len) = (va as usize, len.max(1) as usize);
    // The write-only placeholder area only (row G's region): the streaming windows remap their
    // pages all the time by design, and stream follows those maps itself.
    // ponytail: a global lock and a region lookup per view made at an address; drop once a run shows 0.
    if !crate::region_at(va).is_some_and(|r| r.what == "write-only placeholder area") {
        return;
    }
    let mut g = VIEWED.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(HashSet::new);
    let mut p = va / PAGE * PAGE;
    while p < va + len {
        s.insert(p);
        p += PAGE;
    }
}

/// The map events: each viewed page they touch is counted once and forgotten (a view made after
/// the event reads the new page).
pub(crate) fn mapped(ev: &[MapEvent]) {
    let mut g = VIEWED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = g.as_mut().filter(|s| !s.is_empty()) else { return };
    for e in ev {
        let (MapEvent::Mapped { va, len, .. } | MapEvent::Unmapped { va, len }) = *e;
        let mut p = va / PAGE * PAGE;
        while p < va + len {
            if s.remove(&p) && STALE.hit() <= 16 {
                host::log!("mem: the page at {p:#x} was {} after a view was made at its address (the view may be gone)", if matches!(e, MapEvent::Mapped { .. }) { "mapped again" } else { "unmapped" });
            }
            p += PAGE;
        }
    }
}

#[cfg(test)]
pub(crate) fn stale() -> u64 {
    STALE.get()
}
