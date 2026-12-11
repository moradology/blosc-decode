import BloscProofs

-- Shuffle & Bitshuffle
#print axioms BloscProofs.Shuffle.unshuffle_tile_bounds
#print axioms BloscProofs.Shuffle.unshuffle_planes_tile_bounds
#print axioms BloscProofs.Shuffle.unshuffle_prefix_and_tail_bounds
#print axioms BloscProofs.Shuffle.unshuffle_tile_exact_zero_slack
#print axioms BloscProofs.Shuffle.transpose_bit_plane_tile_bounds
#print axioms BloscProofs.Shuffle.bitshuffle_tiled_bounds
#print axioms BloscProofs.Shuffle.bitshuffle_remainder_bound
#print axioms BloscProofs.Shuffle.bitshuffle_remainder_output_exact

-- Zlib (DEFLATE + Adler-32)
#print axioms BloscProofs.Zlib.refill_fast_ptr_recurrence
#print axioms BloscProofs.Zlib.refill_advance_le_of_ge
#print axioms BloscProofs.Zlib.fastloop_in_readable
#print axioms BloscProofs.Zlib.fastloop_four_literals
#print axioms BloscProofs.Zlib.fastloop_prefix_literals
#print axioms BloscProofs.Zlib.fastloop_subtable_literal
#print axioms BloscProofs.Zlib.fastloop_direct_length_match
#print axioms BloscProofs.Zlib.fastloop_subtable_length_match
#print axioms BloscProofs.Zlib.fastloop_out_writable
#print axioms BloscProofs.Zlib.wildcopy_64_bound
#print axioms BloscProofs.Zlib.wildcopy_32_bound
#print axioms BloscProofs.Zlib.smallDistStep_table_exact
#print axioms BloscProofs.Zlib.smallDistStep_bounds
#print axioms BloscProofs.Zlib.wildcopy_small_dist_bound
#print axioms BloscProofs.Zlib.wildcopy_small_dist_all_bound
#print axioms BloscProofs.Zlib.adler32_chunk_size_bound
#print axioms BloscProofs.Zlib.adler32_paired_maddubs_i16_bound
#print axioms BloscProofs.Zlib.adler32_new_s2_u32_bound
#print axioms BloscProofs.Zlib.adler32_lane_sum_u32_bound

-- Zstd FSE & Sequence Reload
#print axioms BloscProofs.ZstdFse.fse_entry_bounds
#print axioms BloscProofs.ZstdFse.fse_entry_bounds_le9
#print axioms BloscProofs.ZstdFse.fse_step_in_bounds
#print axioms BloscProofs.ZstdFse.fse_inductive_in_bounds
#print axioms BloscProofs.ZstdFse.fse_next_lut_all_valid
#print axioms BloscProofs.ZstdFse.fse_next_lut_seq_pair_count
#print axioms BloscProofs.ZstdFse.fse_next_lut_equiv
#print axioms BloscProofs.ZstdFse.seq_bitstream_reload_bound

-- Zstd 4-Stream Huffman & Sequence Wild-Copy
#print axioms BloscProofs.ZstdHufAndSeq.huf_lane_partition
#print axioms BloscProofs.ZstdHufAndSeq.huf_batch_input_cursor_bound
#print axioms BloscProofs.ZstdHufAndSeq.huf_batch_input_cursor_inductive
#print axioms BloscProofs.ZstdHufAndSeq.huf_4x1_output_bound
#print axioms BloscProofs.ZstdHufAndSeq.huf_4x2_output_bound
#print axioms BloscProofs.ZstdHufAndSeq.huf_4x2_output_inductive
#print axioms BloscProofs.ZstdHufAndSeq.huf_sentinel_tzcnt_invariant
#print axioms BloscProofs.ZstdHufAndSeq.zstd_wildcopy_64_bound
#print axioms BloscProofs.ZstdHufAndSeq.zstd_wildcopy_16_31_bound
#print axioms BloscProofs.ZstdHufAndSeq.zstd_wildcopy_small_dist_bound
