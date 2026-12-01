use bytemuck::{Pod, Zeroable};

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
struct Block([u8; AlignedBuf::ALIGN]);

const _: () = assert!(align_of::<Block>() == AlignedBuf::ALIGN);
const _: () = assert!(size_of::<Block>() == AlignedBuf::ALIGN);

/// Growable byte buffer whose contents are always one contiguous slice starting at an
/// address aligned to [`Self::ALIGN`]. This makes it suitable as a streaming window for
/// SIMD code that uses aligned loads.
///
/// The alignment guarantee comes from the type system: the bytes are stored as a `Vec` of
/// over-aligned blocks, and `Vec` allocates (and reallocates) with the alignment of its
/// element type. Bytes are only discarded from the front in whole blocks, so the start of
/// the contents never leaves a block boundary.
///
/// The backing storage is kept fully initialized (zeroed on allocation), which makes it
/// possible to hand the spare capacity to `Read::read` as an ordinary `&mut [u8]`.
pub struct AlignedBuf {
    /// Backing store; always fully initialized, `head` and `len` pick the live window.
    blocks: Vec<Block>,
    /// Offset in bytes of the first live byte. Always a multiple of `ALIGN`.
    head: usize,
    /// Number of live bytes: the contents are `bytes()[head..head + len]`.
    len: usize,
}

impl AlignedBuf {
    /// Alignment of the address of the first live byte.
    pub const ALIGN: usize = 64;

    /// Create an empty buffer with at least `cap` bytes of spare capacity.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            blocks: vec![Block::zeroed(); cap.div_ceil(Self::ALIGN).max(1)],
            head: 0,
            len: 0,
        }
    }

    /// The number of live bytes in the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// The contents as a contiguous slice, whose address is aligned to [`Self::ALIGN`].
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes()[self.head..self.head + self.len]
    }

    /// The contents as a mutable contiguous slice, whose address is aligned to [`Self::ALIGN`].
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let live = self.head..self.head + self.len;
        &mut self.bytes_mut()[live]
    }

    /// The unused (but initialized) capacity behind the contents, available for reading
    /// into; extend the contents with [`Self::commit`] after writing to it.
    #[inline]
    pub fn spare_capacity_mut(&mut self) -> &mut [u8] {
        let end = self.head + self.len;
        &mut self.bytes_mut()[end..]
    }

    /// Extend the contents by `n` bytes previously written into
    /// [`Self::spare_capacity_mut`].
    #[inline]
    pub fn commit(&mut self, n: usize) {
        assert!(
            n <= self.capacity() - self.head - self.len,
            "committing more bytes than the spare capacity holds"
        );
        self.len += n;
    }

    /// Discard `n` bytes from the front. `n` must be a multiple of [`Self::ALIGN`] so
    /// that the contents remain aligned.
    pub fn discard_front(&mut self, n: usize) {
        assert!(
            n.is_multiple_of(Self::ALIGN),
            "discarding {n} bytes would misalign the buffer start"
        );
        assert!(n <= self.len, "discarding more bytes than the buffer holds");
        self.head += n;
        self.len -= n;
    }

    /// Append a single byte to the end of the contents.
    pub fn push_back(&mut self, b: u8) {
        self.reserve(1);
        self.spare_capacity_mut()[0] = b;
        self.len += 1;
    }

    /// Ensure at least `additional` bytes of spare capacity behind the contents, first by
    /// compacting the contents to the front of the store (which preserves alignment since
    /// the store itself is aligned), and only growing the store if compaction cannot free
    /// enough room. Growth copies just the live bytes, once, into a freshly zero-allocated
    /// store.
    pub fn reserve(&mut self, additional: usize) {
        if self.capacity() - self.head - self.len >= additional {
            return;
        }
        if self.capacity() - self.len >= additional {
            let live = self.head..self.head + self.len;
            self.bytes_mut().copy_within(live, 0);
            self.head = 0;
            return;
        }
        let new_len = (self.len + additional)
            .div_ceil(Self::ALIGN)
            .max(self.blocks.len() * 2);
        let mut new_blocks = vec![Block::zeroed(); new_len];
        bytemuck::cast_slice_mut(&mut new_blocks)[..self.len]
            .copy_from_slice(&self.bytes()[self.head..self.head + self.len]);
        self.blocks = new_blocks;
        self.head = 0;
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.blocks.len() * Self::ALIGN
    }

    #[inline]
    fn bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.blocks)
    }

    #[inline]
    fn bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(&mut self.blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALIGN: usize = AlignedBuf::ALIGN;

    fn assert_aligned(buf: &AlignedBuf) {
        assert!((buf.as_slice().as_ptr() as usize).is_multiple_of(ALIGN));
    }

    #[test]
    fn basic_ops() {
        let mut buf = AlignedBuf::with_capacity(4 * ALIGN);
        assert_aligned(&buf);
        assert_eq!(buf.len(), 0);

        for i in 0..3 * ALIGN {
            buf.push_back(i as u8);
        }
        buf.discard_front(2 * ALIGN);
        assert_aligned(&buf);
        assert_eq!(buf.len(), ALIGN);

        // Requires compaction (the spare capacity behind the contents is now too small),
        // but not growth.
        buf.reserve(3 * ALIGN);
        assert_aligned(&buf);
        let expected: Vec<u8> = (2 * ALIGN..3 * ALIGN).map(|i| i as u8).collect();
        assert_eq!(buf.as_slice(), &expected[..]);
        assert!(buf.spare_capacity_mut().len() >= 3 * ALIGN);

        // Requires growth.
        buf.reserve(64 * ALIGN);
        assert_aligned(&buf);
        assert_eq!(buf.as_slice(), &expected[..]);
        assert!(buf.spare_capacity_mut().len() >= 64 * ALIGN);
    }

    #[test]
    fn spare_capacity_is_writable_and_zeroed() {
        let mut buf = AlignedBuf::with_capacity(ALIGN);
        buf.reserve(8);

        let spare = buf.spare_capacity_mut();
        assert!(spare.len() >= 8);
        assert!(spare.iter().all(|&b| b == 0));

        spare[..4].copy_from_slice(b"abcd");
        buf.commit(4);
        assert_eq!(buf.as_slice(), b"abcd");
    }

    #[test]
    #[should_panic(expected = "would misalign the buffer start")]
    fn discard_front_rejects_unaligned_counts() {
        let mut buf = AlignedBuf::with_capacity(2 * ALIGN);
        for _ in 0..2 * ALIGN {
            buf.push_back(0);
        }
        buf.discard_front(1);
    }

    #[test]
    #[should_panic(expected = "more bytes than the spare capacity")]
    fn commit_rejects_overflow() {
        let mut buf = AlignedBuf::with_capacity(ALIGN);
        buf.commit(buf.capacity() + 1);
    }
}
