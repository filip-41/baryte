//! Bounded-RAM deterministic reorder queue ([`OrderedStream`]) for parallel pipelines and
//! writers (`#![forbid(unsafe_code)]`, `no_std + alloc`, Layer 4).

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::host::{CancelToken, SyncLock};

/// Monotonic ordering key for [`OrderedStream`] items.
///
/// [`Self::primary_seq`] is compared against per-worker watermarks so items whose primary
/// sequence strictly precedes the minimum active worker frontier are eligible for in-order drain.
pub trait OrderedKey: Ord {
    /// Primary monotonic sequence number compared against worker frontiers.
    fn primary_seq(&self) -> u64;
}

impl OrderedKey for u64 {
    #[inline]
    fn primary_seq(&self) -> u64 {
        *self
    }
}

impl OrderedKey for (u64, u32) {
    #[inline]
    fn primary_seq(&self) -> u64 {
        self.0
    }
}

#[cfg(feature = "__columnar")]
impl OrderedKey for crate::model::columnar::BatchSeq {
    #[inline]
    fn primary_seq(&self) -> u64 {
        self.0
    }
}

/// Optional byte-usage accounting hook attached to an [`OrderedStream`].
pub trait OrderedUsageHook<E> {
    /// Updates the tracked buffered byte count, returning `Err(E)` if the reservation fails.
    fn set_usage(&mut self, bytes: usize) -> Result<(), E>;
}

/// No-op [`OrderedUsageHook`] for streams without an external memory-budget reservation.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopUsageHook;

impl<E> OrderedUsageHook<E> for NoopUsageHook {
    #[inline]
    fn set_usage(&mut self, _bytes: usize) -> Result<(), E> {
        Ok(())
    }
}

struct OrderedState<T, K, R> {
    frontiers: Vec<u64>,
    claimed: usize,
    tie: u64,
    map: BTreeMap<(K, u64), (T, usize)>,
    bytes: usize,
    res: Option<R>,
}

/// Bounded-RAM deterministic reorder queue owning output sink `O` (lock order: always `out` ->
/// `state`, ensuring ready items emit strictly in order without blocking `state`).
pub struct OrderedStream<T, O, K = (u64, u32), R = NoopUsageHook> {
    state: SyncLock<OrderedState<T, K, R>>,
    /// Locked output sink owned by this stream (lock order: acquire `out` before internal state).
    pub(crate) out: SyncLock<O>,
    caps: (usize, usize),
}

impl<T, O, K, R> OrderedStream<T, O, K, R> {
    /// Creates a new [`OrderedStream`] pre-sized for `workers` producers with optional usage hook
    /// `res`, backpressure caps `(max_bytes, max_items)` (`0` items = `max(8, 2 * workers)`), and
    /// owned sink `out`.
    #[must_use]
    pub fn new(workers: usize, res: Option<R>, caps: (usize, usize), out: O) -> Self {
        Self {
            state: SyncLock::new(OrderedState {
                frontiers: alloc::vec![0; workers],
                claimed: 0,
                tie: 0,
                map: BTreeMap::new(),
                bytes: 0,
                res,
            }),
            out: SyncLock::new(out),
            caps,
        }
    }

    /// Claims the next worker slot, lazily sizing the frontier vector to at least `workers`.
    pub fn claim(&self, workers: usize) -> usize {
        self.state.with(|s| {
            if s.frontiers.is_empty() {
                s.frontiers.resize(workers.max(1), 0);
            }
            let w = s.claimed;
            s.claimed += 1;
            if w >= s.frontiers.len() {
                s.frontiers.push(0);
            }
            w
        })
    }

    /// Resets worker frontiers and claimed slot count before reusing the stream for a new stage.
    pub fn reset(&self) {
        self.state.with(|s| {
            s.frontiers.clear();
            s.claimed = 0;
        });
    }

    /// Executes `f` with exclusive mutable access to the owned output sink.
    #[inline]
    pub fn with_out<U>(&self, f: impl FnOnce(&mut O) -> U) -> U {
        self.out.with(f)
    }

    /// Consumes this stream and returns the owned output sink.
    #[inline]
    pub fn into_out(self) -> O {
        self.out.into_inner()
    }
}

impl<T, O, K: OrderedKey, R> OrderedStream<T, O, K, R> {
    fn drain_ready<E>(&self, mut emit: impl FnMut(&mut O, T) -> Result<(), E>) -> Result<(), E>
    where
        R: OrderedUsageHook<E>,
    {
        self.out.with(|o| -> Result<(), E> {
            while let Some(it) = self.state.with(|s| {
                let wm = s.frontiers.iter().copied().min().unwrap_or(u64::MAX);
                s.map
                    .first_key_value()
                    .is_some_and(|(k, _)| k.0.primary_seq() < wm)
                    .then(|| {
                        let (_, (it, est)) = s.map.pop_first().unwrap();
                        s.bytes = s.bytes.saturating_sub(est);
                        if let Some(r) = s.res.as_mut() {
                            let _ = r.set_usage(s.bytes);
                        }
                        it
                    })
            }) {
                emit(o, it)?;
            }
            Ok(())
        })
    }

    /// Inserts an optional `(key, frontier, value, est_bytes)` item from worker `wid` (or marks
    /// worker `wid` finished when `item` is `None`), drains any items below the global watermark,
    /// and applies cooperative backpressure when buffered bytes or items exceed `caps`.
    pub fn step<E>(
        &self,
        wid: usize,
        mut item: Option<(K, u64, T, usize)>,
        cancel: Option<&dyn CancelToken>,
        mut emit: impl FnMut(&mut O, T) -> Result<(), E>,
    ) -> Result<(), E>
    where
        R: OrderedUsageHook<E>,
    {
        let nf = item.as_ref().map_or(u64::MAX, |x| x.1);
        loop {
            let (ready, over) = self.state.with(|s| -> Result<_, E> {
                if let Some((seq, f, val, est)) = item.take() {
                    let next_bytes = s.bytes.saturating_add(est);
                    if let Some(r) = s.res.as_mut() {
                        r.set_usage(next_bytes)?;
                    }
                    s.bytes = next_bytes;
                    s.tie += 1;
                    s.map.insert((seq, s.tie), (val, est));
                    s.frontiers[wid] = f;
                } else if nf == u64::MAX {
                    s.frontiers[wid] = u64::MAX;
                }
                let wm = s.frontiers.iter().copied().min().unwrap_or(u64::MAX);
                let cap = if self.caps.1 == 0 {
                    s.frontiers.len().saturating_mul(2).max(8)
                } else {
                    self.caps.1
                };
                let ready = s
                    .map
                    .first_key_value()
                    .is_some_and(|(k, _)| k.0.primary_seq() < wm);
                let over = cancel.is_some_and(|c| !c.is_cancelled())
                    && nf < u64::MAX
                    && nf > wm
                    && (s.bytes >= self.caps.0 || s.map.len() >= cap);
                Ok((ready, over))
            })?;
            if ready {
                self.drain_ready(&mut emit)?;
            }
            if !over {
                return Ok(());
            }
            (0..64).for_each(|_| core::hint::spin_loop());
        }
    }

    /// Clears all worker frontiers and drains every remaining buffered item in strict key order.
    pub fn drain_all<E>(&self, emit: impl FnMut(&mut O, T) -> Result<(), E>) -> Result<(), E>
    where
        R: OrderedUsageHook<E>,
    {
        self.state.with(|s| s.frontiers.clear());
        self.drain_ready(emit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::NeverCancel;

    #[test]
    fn ordered_stream_reorders_out_of_order_workers_and_tracks_usage() {
        #[derive(Default)]
        struct PeakHook {
            cur: usize,
            peak: usize,
        }
        impl OrderedUsageHook<()> for PeakHook {
            fn set_usage(&mut self, bytes: usize) -> Result<(), ()> {
                self.cur = bytes;
                self.peak = self.peak.max(bytes);
                Ok(())
            }
        }

        let stream: OrderedStream<u32, Vec<u32>, u64, PeakHook> =
            OrderedStream::new(2, Some(PeakHook::default()), (1024, 16), Vec::new());
        let emit = |out: &mut Vec<u32>, v: u32| -> Result<(), ()> {
            out.push(v);
            Ok(())
        };

        // Worker 1 submits seq 2 before worker 0 submits seq 0 and seq 1.
        stream
            .step(1, Some((2, 2, 200, 10)), Some(&NeverCancel), emit)
            .unwrap();
        assert!(stream.with_out(|o| o.is_empty()));

        stream
            .step(0, Some((0, 0, 100, 10)), Some(&NeverCancel), emit)
            .unwrap();
        stream
            .step(0, Some((1, 2, 150, 10)), Some(&NeverCancel), emit)
            .unwrap();
        // Watermark is now 2, so seq 0 and seq 1 drained strictly in order.
        assert_eq!(stream.with_out(|o| o.clone()), alloc::vec![100, 150]);

        stream.step(0, None, None, emit).unwrap();
        stream.step(1, None, None, emit).unwrap();
        stream.drain_all(emit).unwrap();
        assert_eq!(stream.into_out(), alloc::vec![100, 150, 200]);
    }
}
