//! The buffer pool and the leases that move its buffers, a [`SendBuffer`] on the sending side and a
//! [`ReceivedFrame`](crate::received::ReceivedFrame) on the receiving side.
//!
//! Each link side holds one pool per priority, sized to that priority's window, so a link never holds more buffers
//! than its window. A pool allocates all its buffers when the link is established, each one the priority's frame bound
//! rounded up to whole [`BUFFER_ALIGN`] units and starting on a [`BUFFER_ALIGN`] boundary, and never resizes or moves
//! one, so a buffer keeps its address until its pool is dropped and an engine can page-lock each buffer once
//! ([`BufferRegion`]) and copy frames between the GPU and the buffer directly. A send buffer is acquired, filled,
//! submitted, and returns to its pool once its bytes are written (reusable) or its frame is cancelled; a frame is
//! received into a buffer and returns it when the frame is dropped (consumed), and only then is its credit granted back
//! to the sender, so a grant never runs ahead of a free buffer. Every lent buffer is a `Lent` guard, so a task aborted
//! while it holds one still returns it. The pool's synchronous core is checked under loom (`--cfg transport_loom`); the
//! asynchronous wait sits on top of it.

use std::fmt;
use std::sync::Arc;

use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::sync::{Notify, watch};

use crate::error::{CloseReason, Error};
use crate::port::{Incarnation, LinkState, Priority};
use crate::sync::{Mutex, MutexGuard};

/// Every buffer starts on a multiple of this, 64 KiB, and spans a whole number of it. 64 KiB is a multiple of the page
/// size of every host the transport runs on (4 KiB on x86-64, 16 KiB on Apple silicon, up to 64 KiB on arm64 Linux), so
/// a buffer covers whole pages and no two buffers share a page, which page-locking each buffer on its own needs. Both
/// production frame bounds, 2 MiB and 16 MiB, are whole multiples, so no production buffer is rounded up.
pub const BUFFER_ALIGN: usize = 64 * 1024;

/// The address of one buffer's first byte and its length, both multiples of [`BUFFER_ALIGN`], for an engine that
/// page-locks the buffer. A frame always starts at its buffer's first byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferRegion {
    /// The address of the buffer's first byte.
    pub address: usize,
    /// The buffer's length in bytes, at least its priority's frame bound.
    pub length: usize,
}

/// One buffer's memory, `length` bytes from `start` within a zeroed allocation one [`BUFFER_ALIGN`] unit less a byte
/// longer, so `start` can always sit on a [`BUFFER_ALIGN`] boundary. A boxed slice cannot grow, so the buffer never
/// moves while its block lives.
#[derive(Default)]
struct Block {
    memory: Box<[u8]>,
    start: usize,
    length: usize,
}

/// The room an allocation needs beyond a buffer to hold it on a [`BUFFER_ALIGN`] boundary wherever it starts.
const ALIGN_ROOM: usize = BUFFER_ALIGN - 1;

/// How many bytes past `address` the next [`BUFFER_ALIGN`] boundary lies, 0 on a boundary; at most [`ALIGN_ROOM`].
const fn to_boundary(address: usize) -> usize {
    match address % BUFFER_ALIGN {
        0 => 0,
        past => BUFFER_ALIGN.saturating_sub(past),
    }
}

impl Block {
    /// A zeroed buffer of `bytes` rounded up to whole [`BUFFER_ALIGN`] units, on a [`BUFFER_ALIGN`] boundary.
    fn new(bytes: usize) -> Self {
        // invariant: a frame bound is at most the production prefill bound of 16 MiB, so the sum never overflows and
        // the fallback is never taken
        let length = bytes
            .checked_next_multiple_of(BUFFER_ALIGN)
            .unwrap_or(usize::MAX);
        // why: `vec![0; n]` asks the allocator for zeroed memory (`calloc`), which a fresh large allocation gets as
        // untouched pages that the system commits only when they are first written or locked, so a buffer no frame
        // has used usually costs address space alone
        let memory = vec![0_u8; length.saturating_add(ALIGN_ROOM)].into_boxed_slice();
        let start = to_boundary(Box::as_ptr(&memory).cast::<u8>().addr());
        Self {
            memory,
            start,
            length,
        }
    }

    /// Where the buffer lies.
    fn region(&self) -> BufferRegion {
        BufferRegion {
            address: self.first_byte().addr(),
            length: self.length,
        }
    }

    /// The buffer's first `length` bytes, or all of them when `length` is longer.
    fn prefix(&self, length: usize) -> &[u8] {
        let end = self.start.saturating_add(length.min(self.length));
        self.memory.get(self.start..end).unwrap_or(&[])
    }

    /// The buffer's first `length` bytes to write, or all of them when `length` is longer.
    fn prefix_mut(&mut self, length: usize) -> &mut [u8] {
        let end = self.start.saturating_add(length.min(self.length));
        self.memory.get_mut(self.start..end).unwrap_or(&mut [])
    }

    /// The buffer's first byte, without creating a reference to the memory (`Box::as_ptr` guarantees it).
    fn first_byte(&self) -> *const u8 {
        Box::as_ptr(&self.memory)
            .cast::<u8>()
            .wrapping_add(self.start)
    }

    /// The buffer's first byte to write through, without creating a reference to the memory, so the pointers handed out
    /// before stay valid beside it (`Box::as_mut_ptr` guarantees it).
    fn first_byte_mut(&mut self) -> *mut u8 {
        Box::as_mut_ptr(&mut self.memory)
            .cast::<u8>()
            .wrapping_add(self.start)
    }
}

/// The pool's bookkeeping covers the free buffers and how many are out.
struct PoolState {
    free: Vec<Block>,
    outstanding: usize,
}

/// The synchronous core of a pool. Its buffers are allocated once, at most all of them are out at
/// once, and every returned buffer is kept for reuse.
pub(crate) struct PoolCore {
    regions: Box<[BufferRegion]>,
    state: Mutex<PoolState>,
}

impl PoolCore {
    /// A pool of `capacity` buffers of at least `buffer_bytes` each, allocated now.
    pub(crate) fn new(capacity: usize, buffer_bytes: usize) -> Self {
        let free: Vec<Block> = (0..capacity).map(|_| Block::new(buffer_bytes)).collect();
        let regions = free.iter().map(Block::region).collect();
        Self {
            regions,
            state: Mutex::new(PoolState {
                free,
                outstanding: 0,
            }),
        }
    }

    /// A free buffer, or none while every buffer is out.
    fn try_take(&self) -> Option<Block> {
        let mut state = self.lock();
        let block = state.free.pop()?;
        state.outstanding = state.outstanding.saturating_add(1);
        Some(block)
    }

    /// Take back a buffer that was out.
    fn put(&self, block: Block) {
        let mut state = self.lock();
        // invariant: only a buffer this pool lent comes back, so the count is positive and the free list stays
        // within the pool's buffers
        state.outstanding = state.outstanding.saturating_sub(1);
        state.free.push(block);
    }

    /// How many buffers are out.
    pub(crate) fn outstanding(&self) -> usize {
        self.lock().outstanding
    }

    /// How many buffers wait for reuse.
    #[cfg_attr(
        not(any(test, transport_loom)),
        expect(dead_code, reason = "read by the tests only")
    )]
    pub(crate) fn free(&self) -> usize {
        self.lock().free.len()
    }

    /// Where every buffer of the pool lies, fixed for the pool's life.
    pub(crate) fn regions(&self) -> &[BufferRegion] {
        &self.regions
    }

    fn lock(&self) -> MutexGuard<'_, PoolState> {
        // why: nothing panics while the lock is held (no indexing, no arithmetic that can panic), so a poisoned lock
        // is unreachable; taking the guard back keeps the pool usable rather than turning one bug into a second
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl fmt::Debug for PoolCore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PoolCore")
            .field("regions", &self.regions)
            .finish_non_exhaustive()
    }
}

/// A pool with an asynchronous wait for a free buffer, ended by the link closing.
#[derive(Debug)]
pub(crate) struct Pool {
    core: PoolCore,
    returned: Notify,
}

impl Pool {
    /// A pool of `capacity` buffers of at least `buffer_bytes` each, allocated now.
    pub(crate) fn new(capacity: usize, buffer_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            core: PoolCore::new(capacity, buffer_bytes),
            returned: Notify::new(),
        })
    }

    /// Wait for a buffer, or for the link to close.
    pub(crate) async fn take(
        self: &Arc<Self>,
        state: &mut watch::Receiver<LinkState>,
    ) -> Result<Lent, Error> {
        loop {
            let returned = self.returned.notified();
            tokio::pin!(returned);
            returned.as_mut().enable();
            if let LinkState::Closed(reason) = &*state.borrow_and_update() {
                return Err(Error::Closed(reason.clone()));
            }
            if let Some(block) = self.core.try_take() {
                return Ok(Lent {
                    block,
                    length: 0,
                    home: Arc::clone(self),
                });
            }
            tokio::select! {
                () = &mut returned => {}
                changed = state.changed() => {
                    if changed.is_err() {
                        return Err(Error::Closed(CloseReason::Local));
                    }
                }
            }
        }
    }

    fn put(&self, block: Block) {
        self.core.put(block);
        self.returned.notify_one();
    }

    /// How many buffers are out.
    pub(crate) fn outstanding(&self) -> usize {
        self.core.outstanding()
    }

    /// Where every buffer of the pool lies.
    pub(crate) fn regions(&self) -> &[BufferRegion] {
        self.core.regions()
    }
}

/// A buffer lent by a pool, exposing its first `length` bytes, one frame's; dropping it returns the buffer, so an
/// aborted task never leaks one.
pub(crate) struct Lent {
    block: Block,
    length: usize,
    home: Arc<Pool>,
}

impl Lent {
    /// Expose the buffer's first `length` bytes as an earlier frame of the link left them, for a sending caller that
    /// writes every one of them. `check_length` holds `length` to the priority's frame bound before a buffer is taken,
    /// and every buffer of the pool holds the bound.
    pub(crate) fn expose(&mut self, length: usize) {
        self.length = self.block.prefix_mut(length).len();
    }

    /// Expose the buffer's first `length` bytes, zeroed. The sending side uses it. The caller fills
    /// the bytes in place, so a filler that skips a byte never shows an earlier frame's.
    pub(crate) fn reset(&mut self, length: usize) {
        // why: zeroing a reused buffer costs 1.4 us for a 345,641-byte V4 Pro decode frame and 29 us for a 128-position
        // prefill chunk (the frame_overhead bench on an Apple M5 Pro); a decode round pays it once on each of 11 hops,
        // 0.015 ms of its 5.38 ms copy budget, so it stays where a filler might skip a byte
        self.expose(length);
        self.bytes_mut().fill(0);
    }

    /// Read one frame of `length` bytes into the buffer. Its `prefix` comes first, then the rest
    /// from `reader`, over whatever an earlier frame left. Nothing is zeroed, since the frame is
    /// exposed only once all `length` bytes are in and its length is zero until then, so no caller
    /// can see a byte the read did not write, and the read never takes a byte past the frame. A
    /// stream that ends before `length` bytes is `UnexpectedEof`, and a `prefix` longer than
    /// `length`, or a `length` past the buffer, is `InvalidInput`.
    pub(crate) async fn read_frame<R: AsyncRead + Unpin>(
        &mut self,
        prefix: &[u8],
        length: usize,
        reader: &mut R,
    ) -> std::io::Result<()> {
        self.length = 0;
        let frame = self.block.prefix_mut(length);
        if frame.len() < length {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "a {length}-byte frame is longer than its {}-byte buffer",
                    frame.len()
                ),
            ));
        }
        let Some((head, body)) = frame.split_at_mut_checked(prefix.len()) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("a {length}-byte frame is shorter than its prefix"),
            ));
        };
        head.copy_from_slice(prefix);
        reader.read_exact(body).await?;
        self.length = length;
        Ok(())
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        self.block.prefix(self.length)
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        self.block.prefix_mut(self.length)
    }

    /// The address of the buffer's first byte, which is the frame's first byte.
    pub(crate) fn address(&self) -> usize {
        self.block.first_byte().addr()
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.block.first_byte_mut()
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        self.home.put(std::mem::take(&mut self.block));
    }
}

/// A send buffer is acquired from its link's pool, filled by the caller, and then submitted with
/// `Outbound::send`. It returns to the pool when it is dropped, which the link does once its bytes
/// are written or its frame is cancelled.
pub struct SendBuffer {
    lent: Lent,
    priority: Priority,
    incarnation: Incarnation,
}

impl SendBuffer {
    pub(crate) const fn new(lent: Lent, priority: Priority, incarnation: Incarnation) -> Self {
        Self {
            lent,
            priority,
            incarnation,
        }
    }

    /// The bytes to fill are exactly the frame's length, zeroed when acquired.
    #[must_use]
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        self.lent.bytes_mut()
    }

    /// The bytes as filled.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.lent.bytes()
    }

    /// The address of the first byte, which starts one of its link's [`BufferRegion`]s.
    #[must_use]
    pub fn address(&self) -> usize {
        self.lent.address()
    }

    /// The address of the bytes, for a caller that hands them out as raw views, the Python bridge's buffer protocol.
    /// It creates no `&mut [u8]`, so the addresses it returned before stay usable beside it (`Box::as_mut_ptr`
    /// guarantees this), and it stays valid until the buffer is sent or dropped, since a buffer never moves. Writing
    /// through it is the caller's unsafe contract.
    #[must_use]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.lent.as_mut_ptr()
    }

    /// The priority the buffer was acquired for.
    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    /// The incarnation of the link that lent it.
    #[must_use]
    pub const fn incarnation(&self) -> Incarnation {
        self.incarnation
    }
}

impl fmt::Debug for SendBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SendBuffer")
            .field("length", &self.bytes().len())
            .field("priority", &self.priority)
            .field("incarnation", &self.incarnation)
            .finish_non_exhaustive()
    }
}

#[cfg(all(test, not(transport_loom)))]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use super::{BUFFER_ALIGN, Block, BufferRegion, PoolCore, to_boundary};

    #[test]
    fn pool_1__the_core_lends_at_most_its_capacity_and_reuses_what_returns() {
        let pool = PoolCore::new(2, 4096);
        let first = pool.try_take().unwrap();
        let mut second = pool.try_take().unwrap();
        assert!(pool.try_take().is_none());
        second.prefix_mut(4).copy_from_slice(b"kept");
        let kept_at = second.region();
        pool.put(second);
        let again = pool.try_take().unwrap();
        assert_eq!((again.region(), again.prefix(4)), (kept_at, &b"kept"[..]));
        pool.put(again);
        pool.put(first);
        assert_eq!((pool.outstanding(), pool.free()), (0, 2));
    }

    /// The buffers a pool lends are exactly the regions it reports, each on a 64 KiB boundary and its bound rounded up
    /// to whole 64 KiB units, and no two overlap. A buffer that moved or grew, or a region reported for memory the pool
    /// does not lend, would have an engine page-lock memory no frame uses and copy frames through memory it never
    /// locked, and two regions on one page would fail the second page-lock.
    #[test]
    fn pool_2__the_core_lends_only_its_regions_each_aligned_whole_and_apart() {
        // units: bytes; a 1,000-byte bound rounds each buffer up to one 64 KiB unit
        let pool = PoolCore::new(8, 1_000);
        let reported = pool.regions().to_vec();
        let lent: Vec<Block> = (0..8).map(|_| pool.try_take().unwrap()).collect();
        let mut seen: Vec<BufferRegion> = lent.iter().map(Block::region).collect();
        let mut sorted = reported.clone();
        seen.sort_unstable_by_key(|region| region.address);
        sorted.sort_unstable_by_key(|region| region.address);
        let misaligned: Vec<usize> = sorted
            .iter()
            .map(|region| region.address % BUFFER_ALIGN)
            .filter(|&offset| offset != 0)
            .collect();
        let lengths: Vec<usize> = sorted.iter().map(|region| region.length).collect();
        let overlapping = sorted
            .windows(2)
            .filter(|pair| pair[0].address + pair[0].length > pair[1].address)
            .count();
        assert_eq!(seen, sorted);
        assert_eq!(
            (misaligned, lengths, overlapping),
            (vec![], vec![65_536; 8], 0)
        );
        for block in lent {
            pool.put(block);
        }
        assert_eq!(pool.regions(), reported.as_slice());
    }

    /// A buffer starts at the first 64 KiB boundary its allocation holds, wherever the allocator put the allocation.
    /// macOS happens to put a large allocation on a 64 KiB boundary, so the test above alone could not show a buffer
    /// placed at its allocation's start there, while glibc puts one 16 bytes past a page.
    #[test]
    fn pool_2__a_buffer_starts_on_the_first_boundary_of_its_allocation() {
        let addresses = [0x10_0000, 0x10_0001, 0x10_0010, 0x10_4000, 0x10_FFFF];
        assert_eq!(addresses.map(to_boundary), [0, 65_535, 65_520, 49_152, 1]);
    }
}

#[cfg(all(test, transport_loom))]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod loom_tests {
    use super::PoolCore;
    use crate::sync::Arc;

    #[test]
    fn pool_1__concurrent_take_and_return_never_exceed_the_capacity_or_lose_a_buffer() {
        loom::model(|| {
            let pool = Arc::new(PoolCore::new(1, 64));
            let threads: Vec<_> = (0..2)
                .map(|_| {
                    let pool = Arc::clone(&pool);
                    loom::thread::spawn(move || {
                        if let Some(buffer) = pool.try_take() {
                            assert!(pool.outstanding() <= 1);
                            pool.put(buffer);
                        }
                    })
                })
                .collect();
            for thread in threads {
                thread.join().unwrap();
            }
            assert_eq!((pool.outstanding(), pool.free()), (0, 1));
        });
    }
}
