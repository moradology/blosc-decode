//! Incremental input, including headers and permuted block tables.
use super::*;

/// Optional override for compressed Blosc streams. Zero runs and verbatim streams
/// bypass the provider. A split block can call this once per byte plane.
pub trait CodecProvider {
    /// Decode the complete stream into the exact-sized destination, returning
    /// `Some(Ok(bytes_written))`, or `Some(Err(reason))` on failure. A wrong
    /// length is a codec error. Return `None` to use the built-in decoder.
    ///
    /// Implementations are responsible for validating their format, including
    /// checksums and window limits, and budgeting their own workspace.
    fn decode(
        &mut self,
        compressor: Compressor,
        src: &[u8],
        dst: &mut [u8],
    ) -> Option<Result<usize, &'static str>>;
}

/// Push arbitrary fragments of one Blosc 1.x chunk, starting with its header.
/// Blocks arrive in **physical order** with logical decoded byte ranges.
/// Call [`Self::finish`] at EOF and [`Self::reset`] between chunks or after an error.
///
/// Scratch holds at most one fragmented input block (up to twice the block size
/// plus 64 bytes of stream headers), one decoded block for the sink, and
/// [`Header::block_working_bytes_estimate`]. Larger encoded blocks are rejected.
/// Forward-only compressed input also needs 8 bytes of metadata per block to
/// associate permuted offsets with logical indices. All are charged against
/// `max_working_bytes`, excluding caller buffers, external codec state and unused
/// capacity retained from prior chunks. Drop the decoder to release that capacity.
/// For independent range reads with a borrowed table see [`Header::decode_block_slice_into`].
#[derive(Debug)]
#[non_exhaustive]
pub struct StreamingBloscDecoder {
    limits: DecodeLimits,
    prefix: [u8; Header::LEN],
    header: Option<Header>,
    pos: usize,
    order: Vec<(u32, u32)>,
    next: usize,
    group_end: usize,
    pending: Vec<u8>,
    decoded: Vec<u8>,
    scratch: Scratch,
    failed: bool,
}

impl StreamingBloscDecoder {
    /// Create an empty decoder. No heap allocation until input arrives.
    pub fn new(limits: DecodeLimits) -> Self {
        Self {
            limits,
            prefix: [0; Header::LEN],
            header: None,
            pos: 0,
            order: Vec::new(),
            next: 0,
            group_end: 0,
            pending: Vec::new(),
            decoded: Vec::new(),
            scratch: Scratch::new(),
            failed: false,
        }
    }

    /// Begin a new chunk, retaining scratch and table capacity.
    pub fn reset(&mut self) {
        self.header = None;
        self.pos = 0;
        self.next = 0;
        self.group_end = 0;
        self.order.clear();
        self.pending.clear();
        self.failed = false;
    }

    /// Parsed header once all 16 bytes have arrived.
    pub fn header(&self) -> Option<&Header> {
        self.header.as_ref()
    }

    /// Retained heap estimate, including metadata and [`Scratch::allocated_bytes`].
    pub fn allocated_bytes(&self) -> usize {
        self.order.capacity() * size_of::<(u32, u32)>()
            + self.pending.capacity()
            + self.decoded.capacity()
            + self.scratch.allocated_bytes()
    }

    /// Feed a fragment and deliver each complete block to `sink`. Returns the
    /// number of input bytes consumed, stopping at the declared chunk end.
    /// Errors (including sink errors) stop delivery until reset. Earlier writes remain.
    pub fn push(
        &mut self,
        input: &[u8],
        mut sink: impl FnMut(Range<usize>, &[u8]) -> Result<(), Error>,
    ) -> Result<usize, Error> {
        self.feed(input, None, Destination::Sink(&mut sink))
    }

    /// Like [`Self::push`] with an external provider. Use from the first fragment
    /// to accept headers for disabled zlib/zstd features. Declining a compressed
    /// stream with no built-in decoder produces [`Error::Codec`].
    pub fn push_with_codec(
        &mut self,
        input: &[u8],
        provider: &mut dyn CodecProvider,
        mut sink: impl FnMut(Range<usize>, &[u8]) -> Result<(), Error>,
    ) -> Result<usize, Error> {
        self.feed(input, Some(provider), Destination::Sink(&mut sink))
    }

    /// Like [`Self::push`], writing directly to the same full decoded output
    /// buffer on every call. Returns input bytes consumed, not output bytes.
    pub fn push_into(&mut self, input: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        self.feed(input, None, Destination::Buffer(out))
    }

    /// Like [`Self::push_into`] with the codec override of [`Self::push_with_codec`].
    pub fn push_into_with_codec(
        &mut self,
        input: &[u8],
        out: &mut [u8],
        provider: &mut dyn CodecProvider,
    ) -> Result<usize, Error> {
        self.feed(input, Some(provider), Destination::Buffer(out))
    }

    /// Verify that the chunk is complete and return its decoded byte count.
    pub fn finish(&self) -> Result<usize, Error> {
        self.check_state()?;
        let h = self
            .header
            .ok_or(HeaderError::Truncated { len: self.pos })?;
        if self.pos != h.cbytes {
            return Err(HeaderError::CbytesOutOfBounds {
                cbytes: h.cbytes,
                available: self.pos,
            }
            .into());
        }
        Ok(h.nbytes)
    }

    fn check_state(&self) -> Result<(), Error> {
        if self.failed {
            return Err(Error::InvalidArgument("reset decoder after a failed push"));
        }
        Ok(())
    }

    fn feed(
        &mut self,
        input: &[u8],
        provider: Option<&mut dyn CodecProvider>,
        dest: Destination<'_>,
    ) -> Result<usize, Error> {
        self.check_state()?;
        self.failed = true;
        let n = self.consume(input, provider, dest)?;
        self.failed = false;
        Ok(n)
    }

    fn check_budget(&self, required: usize) -> Result<(), Error> {
        let limit = self.limits.max_working_bytes;
        if required > limit {
            return Err(Error::WorkingLimitExceeded { required, limit });
        }
        Ok(())
    }

    fn read_table(&mut self, input: &mut &[u8], h: Header, table_end: usize) -> Result<(), Error> {
        if self.pos < table_end {
            reserve_work(&mut self.order, h.nblocks())?;
            // Reuse the header array for a possibly fragmented offset word.
            while self.pos < table_end && !input.is_empty() {
                let offset = self.pos % 4;
                let n = input.len().min(4 - offset);
                self.prefix[offset..offset + n].copy_from_slice(&input[..n]);
                self.pos += n;
                *input = &input[n..];
                if offset + n == 4 {
                    let start = u32::from_le_bytes(self.prefix[..4].try_into().unwrap());
                    let j = self.order.len();
                    if start > i32::MAX as u32
                        || (start as usize) < table_end
                        || start as usize >= h.cbytes
                    {
                        return Err(Error::Corrupt {
                            block: Some(j),
                            reason: "block offset outside the compressed payload",
                        });
                    }
                    self.order.push((start, j as u32));
                }
            }
            if self.pos < table_end {
                return Ok(());
            }
            self.order.sort_unstable();
        }

        Ok(())
    }

    fn consume(
        &mut self,
        mut input: &[u8],
        mut provider: Option<&mut dyn CodecProvider>,
        mut dest: Destination<'_>,
    ) -> Result<usize, Error> {
        let initial = self.pos;
        if self.header.is_none() {
            let n = input.len().min(Header::LEN - self.pos);
            self.prefix[self.pos..self.pos + n].copy_from_slice(&input[..n]);
            self.pos += n;
            input = &input[n..];
            if self.pos < Header::LEN {
                return Ok(n);
            }
            let h = Header::parse_impl(&self.prefix, provider.is_some())?;
            if h.nbytes > self.limits.max_decoded_bytes {
                return Err(Error::DecodedLimitExceeded {
                    declared: h.nbytes,
                    limit: self.limits.max_decoded_bytes,
                });
            }
            self.header = Some(h);
        }
        let h = self.header.unwrap();
        if let Destination::Buffer(out) = &dest
            && out.len() < h.nbytes
        {
            return Err(Error::OutputTooSmall {
                needed: h.nbytes,
                got: out.len(),
            });
        }
        let table_end = h.block_table_range().map_or(Header::LEN, |r| r.end);
        let metadata = (table_end - Header::LEN).saturating_mul(2);
        let output = if matches!(dest, Destination::Sink(_)) {
            h.max_block_len()
        } else {
            0
        };
        let base = metadata
            .saturating_add(output)
            .saturating_add(h.block_working_bytes_estimate());
        self.check_budget(base)?;
        self.read_table(&mut input, h, table_end)?;

        while self.pos < h.cbytes && !input.is_empty() {
            let (start, j) = if self.next == h.nblocks() {
                // Empty chunks and padding after the last stream.
                let n = input.len().min(h.cbytes - self.pos);
                self.pos += n;
                break;
            } else if self.order.is_empty() {
                (Header::LEN + self.next * h.blocksize, self.next)
            } else {
                let (offset, index) = self.order[self.next];
                (offset as usize, index as usize)
            };
            if self.pos < start {
                let skip = input.len().min(start - self.pos);
                self.pos += skip;
                input = &input[skip..];
                continue;
            }
            // Cache the run across fragmented pushes. Equal starts are sorted
            // by logical index, so the first block is also the largest.
            if self.next == self.group_end {
                self.group_end += 1;
                while self.group_end < self.order.len()
                    && self.order[self.group_end].0 as usize == start
                {
                    self.group_end += 1;
                }
            }
            let range = h.block_range(j).unwrap();
            let len = if self.order.is_empty() {
                range.len()
            } else {
                let end = self
                    .order
                    .get(self.group_end)
                    .map_or(h.cbytes, |p| p.0 as usize);
                (end - start).min(
                    range
                        .len()
                        .saturating_mul(2)
                        .saturating_add(4 * BLOSC_MAX_SPLITS),
                )
            };
            let n = input.len().min(len - self.pending.len());
            let bytes = if self.pending.is_empty() && n == len {
                &input[..n]
            } else {
                self.check_budget(base.saturating_add(len))?;
                reserve_work(&mut self.pending, len)?;
                self.pending.extend_from_slice(&input[..n]);
                &self.pending
            };
            self.pos += n;
            input = &input[n..];
            if bytes.len() < len {
                break;
            }
            for index in self.next..self.group_end {
                let j = self.order.get(index).map_or(index, |p| p.1 as usize);
                let range = h.block_range(j).unwrap();
                let (out, sink) = match &mut dest {
                    Destination::Buffer(out) => (&mut out[range.clone()], None),
                    Destination::Sink(sink) => {
                        grow_buffer(&mut self.decoded, h.max_block_len())?;
                        (&mut self.decoded[..range.len()], Some(sink))
                    }
                };
                let codec = provider
                    .as_mut()
                    .map(|p| &mut **p as &mut dyn CodecProvider);
                match h.decode_block_slice_into_with_codec(j, bytes, out, &mut self.scratch, codec)
                {
                    Err(Error::OutOfPrefix { .. }) => {
                        return Err(Error::Corrupt {
                            block: Some(j),
                            reason: "stream exceeds physical block or streaming size bound",
                        });
                    }
                    result => {
                        result?;
                    }
                }
                if let Some(sink) = sink {
                    sink(range, out)?;
                }
            }
            self.pending.clear();
            self.next = self.group_end;
        }
        Ok(self.pos - initial)
    }
}

type Sink<'a> = dyn FnMut(Range<usize>, &[u8]) -> Result<(), Error> + 'a;

enum Destination<'a> {
    Buffer(&'a mut [u8]),
    Sink(&'a mut Sink<'a>),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_stored_block_budget_and_reuse() {
        let chunk = [
            2, 1, 2, 1, 8, 0, 0, 0, 4, 0, 0, 0, 24, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        let decoder =
            |limit| StreamingBloscDecoder::new(DecodeLimits::new(8).with_max_working_bytes(limit));
        let mut d = decoder(7);
        assert_eq!(
            d.push(&chunk[..17], |_, _| Ok(())),
            Err(Error::WorkingLimitExceeded {
                required: 8,
                limit: 7
            })
        );
        assert_eq!(d.allocated_bytes(), 0);
        let mut d = decoder(8);
        for _ in 0..2 {
            d.reset();
            for b in chunk.chunks(1) {
                d.push(b, |r, data| {
                    assert_eq!(data, &chunk[Header::LEN + r.start..Header::LEN + r.end]);
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(d.finish(), Ok(8));
            assert_eq!(d.allocated_bytes(), 8);
        }
        // Complete input and direct output require no staging at all.
        assert_eq!(decoder(0).push_into(&chunk, &mut [0; 8]), Ok(chunk.len()));
    }

    #[test]
    fn provider_errors_and_wrong_lengths_stop_delivery() {
        struct Override(Result<usize, &'static str>);
        impl CodecProvider for Override {
            fn decode(
                &mut self,
                _: Compressor,
                _: &[u8],
                _: &mut [u8],
            ) -> Option<Result<usize, &'static str>> {
                Some(self.0)
            }
        }
        let b = [
            2, 1, 32, 1, 8, 0, 0, 0, 8, 0, 0, 0, 25, 0, 0, 0, 20, 0, 0, 0, 1, 0, 0, 0, 42,
        ];
        for (result, reason) in [
            (Err("provider failed"), "provider failed"),
            (Ok(7), "decoded length mismatch"),
            (Ok(9), "decoded length mismatch"),
        ] {
            let mut d = StreamingBloscDecoder::new(DecodeLimits::default());
            assert_eq!(
                d.push_with_codec(&b, &mut Override(result), |_, _| panic!()),
                Err(Error::Codec {
                    compressor: Compressor::Lz4,
                    block: 0,
                    reason
                })
            );
        }
    }
}
