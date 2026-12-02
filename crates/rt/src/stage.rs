//! Where a builder call's time goes. A call ([`Call`]) is in one stage at every moment
//! (`host::frames`' `RT_*`); [`enter`] moves it to another until the guard is dropped, charging
//! the time so far to the stage it leaves. The stages therefore add up to the call. The times
//! are kept in the calling thread's own cells and handed to the frame meter once, when the
//! call ends. Outside a call `enter` does nothing.

use std::cell::Cell;

pub(crate) use host::frames::{RT_ALLOC, RT_EVICT, RT_HOME, RT_IMAGE, RT_LIST, RT_LOCK, RT_OTHER, RT_PLACE, RT_READ, RT_RECORD, RT_RELEASE, RT_SIZES, RT_STAGES, RT_TABLES, RT_UNPACK};

thread_local! {
    /// The stage the thread's call is in and since when (counter ticks; 0: no call).
    static NOW: Cell<(usize, u64)> = const { Cell::new((RT_OTHER, 0)) };
    /// Counter ticks by stage of the thread's call.
    static SPENT: Cell<[u64; RT_STAGES]> = const { Cell::new([0; RT_STAGES]) };
}

/// The time since the last change of stage goes to the stage left; `to` is the stage from `t`.
fn change(to: usize, t: u64) -> usize {
    let (from, since) = NOW.get();
    let mut spent = SPENT.get();
    spent[from] += t.saturating_sub(since);
    SPENT.set(spent);
    NOW.set((to, t));
    from
}

/// One builder call on this thread, from `begin` to `end` (or its drop).
pub struct Call {
    began: u64,
}

impl Call {
    pub fn begin() -> Call {
        let t = host::frames::qpc();
        SPENT.set([0; RT_STAGES]);
        NOW.set((RT_OTHER, t));
        Call { began: t }
    }

    /// The call is over: its length and its time by stage, in counter ticks.
    pub fn end(self) -> (u64, [u64; RT_STAGES]) {
        let t = host::frames::qpc();
        change(RT_OTHER, t);
        (t - self.began, SPENT.get())
    }

    /// The call is over: its times go to the frame meter.
    pub fn report(self) {
        let (total, stages) = self.end();
        host::frames::add_rt_call(total, &stages);
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        NOW.set((RT_OTHER, 0));
    }
}

/// The stage a call was in before [`enter`], returned to when this is dropped.
pub(crate) struct Stage(Option<usize>);

/// The thread's call is in `stage` until the guard is dropped.
#[inline]
pub(crate) fn enter(stage: usize) -> Stage {
    if NOW.get().1 == 0 {
        return Stage(None);
    }
    Stage(Some(change(stage, host::frames::qpc())))
}

impl Drop for Stage {
    #[inline]
    fn drop(&mut self) {
        if let Some(back) = self.0 {
            if NOW.get().1 != 0 {
                change(back, host::frames::qpc());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stages of a call add up to its length, a stage left is returned to, and nothing is
    /// measured outside a call.
    #[test]
    fn the_stages_of_a_call_add_up_to_it() {
        let wait = || std::thread::sleep(std::time::Duration::from_millis(3));
        {
            let _outside = enter(RT_UNPACK);
            wait();
        }
        let call = Call::begin();
        wait();
        {
            let _u = enter(RT_UNPACK);
            wait();
            {
                let _r = enter(RT_READ);
                wait();
            }
            wait();
        }
        let (total, stages) = call.end();
        assert_eq!(stages.iter().sum::<u64>(), total);
        let ms = |ticks: u64| ticks as f64 * host::frames::ms_per_tick();
        assert!(ms(stages[RT_OTHER]) >= 2.9 && ms(stages[RT_READ]) >= 2.9 && ms(stages[RT_UNPACK]) >= 5.8, "{stages:?}");
        assert!(ms(total) < 60.0 && ms(stages[RT_UNPACK]) < ms(total), "the wait before the call is in no stage: {stages:?}");
        assert_eq!(stages[RT_ALLOC], 0);
        let _after = enter(RT_ALLOC);
        assert_eq!(NOW.get().1, 0, "no call: nothing is measured");
    }
}
