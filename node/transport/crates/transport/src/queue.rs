//! The sending side's frame queues and the link's closure, under one lock.
//!
//! Admitting a frame and closing the link are one transition. `admit` and `close` take the same
//! lock, so a frame either joins the queues that the first `close` drains, and ends with the close,
//! or is refused with the close's reason. Without that, a frame could join a queue after the drain,
//! where no egress owner would ever take it, and its ticket and buffer would be held for as long as
//! the link's handle lives. The egress owner takes frames, and a caller cancels one, under the same
//! lock. The core is synchronous and generic over the queued item, so loom checks every
//! interleaving of a submission and a close (`--cfg transport_loom`).

use std::collections::VecDeque;

use crate::error::CloseReason;
use crate::port::Priority;
use crate::sync::{Mutex, MutexGuard};

/// The queues of both priorities and whether the link is closed.
struct State<T> {
    decode: VecDeque<T>,
    prefill: VecDeque<T>,
    closed: Option<CloseReason>,
}

impl<T> State<T> {
    const fn lane(&mut self, priority: Priority) -> &mut VecDeque<T> {
        match priority {
            Priority::Decode => &mut self.decode,
            Priority::Prefill => &mut self.prefill,
        }
    }
}

/// What the egress owner finds when it looks for the next frame of a priority.
pub(crate) enum Next<T> {
    /// The link is closed, for this reason; nothing more is taken.
    Closed(CloseReason),
    /// The front frame, which the credit check let go.
    Ready(T),
    /// No frame waits, or the front one has no credit.
    Waiting,
}

/// The frames of both priorities waiting at the egress owner, and the link's closure.
pub(crate) struct Queues<T> {
    state: Mutex<State<T>>,
}

impl<T> Queues<T> {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(State {
                decode: VecDeque::new(),
                prefill: VecDeque::new(),
                closed: None,
            }),
        }
    }

    /// Queue `item` at the back of its priority, or hand it back with the reason the link closed.
    pub(crate) fn admit(&self, priority: Priority, item: T) -> Result<(), (T, CloseReason)> {
        let mut state = self.lock();
        if let Some(reason) = &state.closed {
            return Err((item, reason.clone()));
        }
        state.lane(priority).push_back(item);
        Ok(())
    }

    /// Close once with `reason`. The first close returns every queued item, decode first, for its caller to end
    /// outside the lock; a later close returns none and the first reason stands.
    pub(crate) fn close(&self, reason: CloseReason) -> Option<Vec<T>> {
        let mut state = self.lock();
        if state.closed.is_some() {
            return None;
        }
        state.closed = Some(reason);
        let mut drained: Vec<T> = state.decode.drain(..).collect();
        drained.extend(state.prefill.drain(..));
        Some(drained)
    }

    /// The front item of `priority` when `credit` lets it go. `credit` runs under the lock only when an item waits,
    /// and counts the item as sent when it returns true.
    pub(crate) fn next(&self, priority: Priority, credit: impl FnOnce() -> bool) -> Next<T> {
        let mut state = self.lock();
        if let Some(reason) = &state.closed {
            return Next::Closed(reason.clone());
        }
        let lane = state.lane(priority);
        if lane.is_empty() || !credit() {
            return Next::Waiting;
        }
        lane.pop_front().map_or(Next::Waiting, Next::Ready)
    }

    /// Remove the first item of `priority` that `matches`, if it still waits.
    pub(crate) fn remove(&self, priority: Priority, matches: impl Fn(&T) -> bool) -> Option<T> {
        let mut state = self.lock();
        let lane = state.lane(priority);
        let position = lane.iter().position(matches)?;
        lane.remove(position)
    }

    /// How many items of `priority` wait.
    pub(crate) fn len(&self, priority: Priority) -> usize {
        self.lock().lane(priority).len()
    }

    fn lock(&self) -> MutexGuard<'_, State<T>> {
        // why: nothing panics while the lock is held (no indexing, no arithmetic that can panic), so a poisoned lock
        // is unreachable; see the pool's lock
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(all(test, not(transport_loom)))]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use super::{Next, Queues};
    use crate::error::CloseReason;
    use crate::port::Priority;

    #[test]
    fn admit_1__a_frame_admitted_before_the_close_is_drained_and_one_after_it_is_refused() {
        let queues = Queues::new();
        assert!(queues.admit(Priority::Prefill, 1_u32).is_ok());
        assert!(queues.admit(Priority::Decode, 2).is_ok());
        assert_eq!(queues.close(CloseReason::Local), Some(vec![2, 1]));
        assert_eq!(
            queues.admit(Priority::Decode, 3),
            Err((3, CloseReason::Local))
        );
        assert_eq!(queues.close(CloseReason::Peer), None);
        assert!(matches!(
            queues.next(Priority::Decode, || true),
            Next::Closed(CloseReason::Local)
        ));
    }
}

#[cfg(all(test, transport_loom))]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod loom_tests {
    use super::Queues;
    use crate::error::CloseReason;
    use crate::port::Priority;
    use crate::sync::Arc;

    #[test]
    fn admit_1__a_submission_racing_the_close_is_either_drained_or_refused() {
        loom::model(|| {
            let queues = Arc::new(Queues::new());
            let sender = {
                let queues = Arc::clone(&queues);
                loom::thread::spawn(move || queues.admit(Priority::Decode, 7_u32).is_ok())
            };
            let drained = queues.close(CloseReason::Local).unwrap();
            let admitted = sender.join().unwrap();
            assert_eq!(
                drained.contains(&7),
                admitted,
                "an admitted frame was not drained"
            );
            assert_eq!(
                queues.len(Priority::Decode),
                0,
                "a frame was left in a queue"
            );
        });
    }
}
