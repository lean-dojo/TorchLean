// The C ABI of the GPU backend: every function that a Lean `@[extern]` of `TorchLean.CUDA` calls,
// with its return type, its parameters and what a build without LibTorch does in its place.
// Intentionally included more than once, with the four kinds defined by the includer:
//
//   TORCHLEAN_ABI_IO(NAME, ...)          an `IO` action; without LibTorch it fails with the
//                                        unavailable error.
//   TORCHLEAN_ABI_ZERO(BOX, NAME, ...)   an `IO` reading; without LibTorch it reads `BOX(0)`.
//   TORCHLEAN_ABI_PURE(TYPE, NAME, ...)  a pure function, reached only through a buffer; without
//                                        LibTorch, where no buffer exists, it panics.
//   TORCHLEAN_ABI_OWN(TYPE, NAME, ...)   defined by hand in both builds.
//
// `...` is the parameter list, and an `IO` entry returns `lean_obj_res`. `torchlean_libtorch.h`
// declares every entry, so the LibTorch definitions are compiled against these signatures, and
// `unavailable.c` generates its definitions from them.

// Status and settings. The status is 0 without LibTorch, 1 with LibTorch and a visible device,
// 2 with LibTorch and none; settings read as off and memory statistics as zero.
TORCHLEAN_ABI_ZERO(lean_box_uint32, torchlean_cuda_runtime_status, void)
TORCHLEAN_ABI_OWN(lean_obj_res, torchlean_libtorch_version, void)
TORCHLEAN_ABI_OWN(lean_obj_res, torchlean_libtorch_platform, void)
TORCHLEAN_ABI_OWN(lean_obj_res, torchlean_runtime_collect_allocator, void)
TORCHLEAN_ABI_OWN(lean_obj_res, torchlean_libtorch_get_setting, uint32_t setting)
TORCHLEAN_ABI_IO(torchlean_libtorch_set_setting, uint32_t setting, uint32_t enabled)
TORCHLEAN_ABI_ZERO(lean_box_float, torchlean_libtorch_get_memory_fraction, void)
TORCHLEAN_ABI_IO(torchlean_libtorch_set_memory_fraction, double fraction)

// Devices and memory. The allocator counters track payloads owned by TorchLean buffers, and the
// wrapper counters track Lean external objects from boxing through finalization.
TORCHLEAN_ABI_ZERO(lean_box_uint32, torchlean_libtorch_device_count, void)
TORCHLEAN_ABI_ZERO(lean_box_uint32, torchlean_libtorch_get_device, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_libtorch_allocated_bytes, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_libtorch_reserved_bytes, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_libtorch_peak_allocated_bytes, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_libtorch_peak_reserved_bytes, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_allocator_live_bytes, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_allocator_peak_bytes, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_allocator_alloc_count, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_allocator_free_count, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_wrapper_live_count, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_wrapper_peak_count, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_wrapper_alloc_count, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_wrapper_finalize_count, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_allocator_device_free_bytes, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_cuda_allocator_device_total_bytes, void)
TORCHLEAN_ABI_ZERO(lean_box_uint32, torchlean_libtorch_compute_capability, uint32_t device)
TORCHLEAN_ABI_IO(torchlean_libtorch_set_device, uint32_t index)
TORCHLEAN_ABI_IO(torchlean_libtorch_set_thread_device, uint32_t selection)
TORCHLEAN_ABI_IO(torchlean_libtorch_synchronize, void)
TORCHLEAN_ABI_IO(torchlean_libtorch_empty_cache, void)
TORCHLEAN_ABI_IO(torchlean_libtorch_reset_peak_memory, void)

// Replays. Without LibTorch no replay has launched a graph, or missed a guard.
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_replay_launches, void)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_replay_misses, void)
TORCHLEAN_ABI_IO(torchlean_replay_new, void)
TORCHLEAN_ABI_IO(torchlean_replay_begin, b_lean_obj_arg replay)
TORCHLEAN_ABI_IO(torchlean_replay_finish, b_lean_obj_arg replay)
TORCHLEAN_ABI_IO(torchlean_replay_cancel, b_lean_obj_arg replay)
TORCHLEAN_ABI_IO(torchlean_replay_stats, b_lean_obj_arg replay)
TORCHLEAN_ABI_IO(torchlean_replay_set_check, uint8_t on)

// The profiler's device marks, native-call records, scope and counters (`controls.cpp`). Without
// LibTorch no mark is taken (id 0), every id reads no time, no call is recorded and every counter
// reads zero.
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_profiler_mark, uint32_t selection)
TORCHLEAN_ABI_OWN(lean_obj_res, torchlean_profiler_resolve, b_lean_obj_arg marks)
TORCHLEAN_ABI_OWN(lean_obj_res, torchlean_profiler_calls, uint32_t owner)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_profiler_scope, uint64_t id)
TORCHLEAN_ABI_ZERO(lean_box_uint64, torchlean_profiler_counter, uint32_t which)

// Generated kernels and device tree arenas.
TORCHLEAN_ABI_IO(torchlean_kernel_run_bytes,
    b_lean_obj_arg source, uint32_t format, uint64_t width, b_lean_obj_arg inputs, uint64_t count)
// A pure `Except String Buffer`: without LibTorch it is the unavailable error, which a launch of
// no input buffer reaches too.
TORCHLEAN_ABI_OWN(lean_obj_res, torchlean_kernel_run_resident,
    b_lean_obj_arg source, uint32_t format, b_lean_obj_arg encoding, uint64_t width,
    b_lean_obj_arg inputs, uint64_t count, uint8_t pointwise)
TORCHLEAN_ABI_IO(torchlean_tree_upload,
    uint32_t format, b_lean_obj_arg descriptor, uint64_t width, uint64_t index_slots,
    uint64_t scalar_slots, b_lean_obj_arg sizes, b_lean_obj_arg words, b_lean_obj_arg scalars)
TORCHLEAN_ABI_IO(torchlean_tree_sizes, b_lean_obj_arg tree)
TORCHLEAN_ABI_IO(torchlean_tree_words,
    b_lean_obj_arg tree, uint32_t format, b_lean_obj_arg descriptor, uint64_t width)
TORCHLEAN_ABI_IO(torchlean_tree_scalars,
    b_lean_obj_arg tree, uint32_t format, b_lean_obj_arg descriptor, uint64_t width)
TORCHLEAN_ABI_IO(torchlean_tree_fold,
    b_lean_obj_arg tree, uint32_t format, b_lean_obj_arg descriptor, uint64_t width,
    uint64_t index_slots, uint64_t scalar_slots, b_lean_obj_arg source, uint64_t arity,
    b_lean_obj_arg inputs)
TORCHLEAN_ABI_IO(torchlean_tree_expand,
    uint32_t format, b_lean_obj_arg descriptor, uint64_t width, uint64_t index_slots,
    uint64_t scalar_slots, uint64_t count, b_lean_obj_arg words, b_lean_obj_arg scalars,
    b_lean_obj_arg calls, b_lean_obj_arg arguments, b_lean_obj_arg nodes, uint64_t node_index_slots,
    uint64_t node_scalar_slots, uint64_t arity, b_lean_obj_arg inputs, uint64_t capacity)

// Buffer constructors and readers.
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_zeros_io, uint32_t n, uint8_t dtype)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_zeros_like_io, b_lean_obj_arg reference, uint32_t n)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_full_io, uint32_t n, double v, uint8_t dtype)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_full_like_io, b_lean_obj_arg reference, double v, uint32_t n)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_rand_uniform_io,
    uint32_t n, b_lean_obj_arg key, uint8_t dtype)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_bernoulli_mask_io,
    uint32_t n, double keepProb, b_lean_obj_arg key, uint8_t dtype)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_of_float_array_io, b_lean_obj_arg AObj, uint8_t dtype)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_of_binary32_array_io, b_lean_obj_arg AObj, uint8_t dtype)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_of_constant_io, b_lean_obj_arg AObj, uint8_t dtype)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_of_encoded_io,
    b_lean_obj_arg bytes, b_lean_obj_arg format, uint64_t width)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_to_encoded_io, b_lean_obj_arg buffer)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_to_float_array_io, b_lean_obj_arg BObj)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_size_io, b_lean_obj_arg BObj)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_release_io, b_lean_obj_arg BObj)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_to_bytes_io, b_lean_obj_arg BObj, uint8_t dtype)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_of_bytes_io,
    b_lean_obj_arg BytesObj, uint8_t dtype, uint8_t source)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_conv_io,
    b_lean_obj_arg input, b_lean_obj_arg kernel, b_lean_obj_arg bias, b_lean_obj_arg input_dims,
    b_lean_obj_arg kernel_dims, b_lean_obj_arg stride, b_lean_obj_arg padding_before,
    b_lean_obj_arg padding_after, b_lean_obj_arg dilation, uint32_t groups)
TORCHLEAN_ABI_IO(torchlean_cuda_buffer_conv_windows,
    b_lean_obj_arg input, b_lean_obj_arg input_dims, b_lean_obj_arg kernel_dims,
    b_lean_obj_arg stride, b_lean_obj_arg padding_before, b_lean_obj_arg padding_after,
    b_lean_obj_arg dilation, uint32_t groups)

// Buffer operations.
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_conv_bwd,
    b_lean_obj_arg input, b_lean_obj_arg kernel, b_lean_obj_arg gradient, b_lean_obj_arg input_dims,
    b_lean_obj_arg kernel_dims, b_lean_obj_arg stride, b_lean_obj_arg padding_before,
    b_lean_obj_arg padding_after, b_lean_obj_arg dilation, uint32_t groups, uint32_t need)
TORCHLEAN_ABI_PURE(uint8_t, torchlean_cuda_buffer_largest_nonfinite, b_lean_obj_arg object)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_convtranspose_fwd,
    b_lean_obj_arg inputObj, b_lean_obj_arg kernelObj, b_lean_obj_arg biasObj,
    b_lean_obj_arg inSpatialObj, b_lean_obj_arg kernelSpatialObj, b_lean_obj_arg strideObj,
    b_lean_obj_arg padLowObj, b_lean_obj_arg padHighObj, b_lean_obj_arg outputPaddingObj,
    b_lean_obj_arg dilationObj, uint32_t samples, uint32_t inC, uint32_t outC, uint32_t groups)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_convtranspose_bwd,
    b_lean_obj_arg inputObj, b_lean_obj_arg kernelObj, b_lean_obj_arg gradObj,
    b_lean_obj_arg inSpatialObj, b_lean_obj_arg kernelSpatialObj, b_lean_obj_arg strideObj,
    b_lean_obj_arg padLowObj, b_lean_obj_arg padHighObj, b_lean_obj_arg outputPaddingObj,
    b_lean_obj_arg dilationObj, uint32_t samples, uint32_t inC, uint32_t outC, uint32_t groups,
    uint32_t need)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_maxpool_fwd,
    b_lean_obj_arg inputObj, b_lean_obj_arg inSpatialObj, b_lean_obj_arg kernelObj,
    b_lean_obj_arg strideObj,
    b_lean_obj_arg paddingObj, b_lean_obj_arg paddingHighObj, b_lean_obj_arg dilationObj,
    uint32_t mode, uint32_t inC)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_maxpool_bwd,
    b_lean_obj_arg inputObj, b_lean_obj_arg gradObj, b_lean_obj_arg inSpatialObj,
    b_lean_obj_arg kernelObj, b_lean_obj_arg strideObj,
    b_lean_obj_arg paddingObj, b_lean_obj_arg paddingHighObj, b_lean_obj_arg dilationObj,
    uint32_t mode, uint32_t inC)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_avgpool_fwd,
    b_lean_obj_arg inputObj, b_lean_obj_arg inSpatialObj, b_lean_obj_arg kernelObj,
    b_lean_obj_arg strideObj,
    b_lean_obj_arg paddingObj, b_lean_obj_arg paddingHighObj, b_lean_obj_arg dilationObj,
    uint32_t mode, uint32_t inC)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_avgpool_bwd,
    b_lean_obj_arg gradObj, b_lean_obj_arg inSpatialObj, b_lean_obj_arg kernelObj,
    b_lean_obj_arg strideObj,
    b_lean_obj_arg paddingObj, b_lean_obj_arg paddingHighObj, b_lean_obj_arg dilationObj,
    uint32_t mode, uint32_t inC)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_smooth_maxpool_fwd,
    b_lean_obj_arg inputObj, double beta, b_lean_obj_arg inSpatialObj, b_lean_obj_arg kernelObj,
    b_lean_obj_arg strideObj,
    b_lean_obj_arg paddingObj, b_lean_obj_arg paddingHighObj, b_lean_obj_arg dilationObj,
    uint32_t mode, uint32_t inC)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_smooth_maxpool_bwd,
    b_lean_obj_arg inputObj, b_lean_obj_arg gradObj, double beta, b_lean_obj_arg inSpatialObj,
    b_lean_obj_arg kernelObj, b_lean_obj_arg strideObj,
    b_lean_obj_arg paddingObj, b_lean_obj_arg paddingHighObj, b_lean_obj_arg dilationObj,
    uint32_t mode, uint32_t inC)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_reduce_max_by_row,
    b_lean_obj_arg BObj, uint32_t rows, uint32_t cols)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_argmax_mask_by_row,
    b_lean_obj_arg BObj, uint32_t rows, uint32_t cols)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_distill,
    b_lean_obj_arg student, b_lean_obj_arg teacher, b_lean_obj_arg dimensions, uint32_t axis,
    uint8_t mean, uint8_t gradient)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_cross_entropy,
    b_lean_obj_arg logits, b_lean_obj_arg target, b_lean_obj_arg dimensions, uint32_t axis,
    uint8_t mean)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_cross_entropy_bwd,
    b_lean_obj_arg logits, b_lean_obj_arg target, b_lean_obj_arg seed, b_lean_obj_arg dimensions,
    uint32_t axis, uint8_t mean, uint32_t need)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_top_k_mask_by_row,
    b_lean_obj_arg BObj, uint32_t rows, uint32_t cols, uint32_t k)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_extremum_axis,
    b_lean_obj_arg inputObj, uint32_t outer, uint32_t extent, uint32_t inner, uint8_t largest)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_extremum_axis_bwd,
    b_lean_obj_arg inputObj, b_lean_obj_arg gradObj, uint32_t outer, uint32_t extent,
    uint32_t inner, uint8_t largest)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_hard_masked_softmax_by_row,
    b_lean_obj_arg ScoresObj, b_lean_obj_arg MaskObj, uint32_t rows, uint32_t cols)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_concat1d,
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, uint32_t n, uint32_t m)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_slice1d,
    b_lean_obj_arg BObj, uint32_t n, uint32_t start, uint32_t len)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_layer_norm_fwd,
    b_lean_obj_arg XObj, b_lean_obj_arg GammaObj, b_lean_obj_arg BetaObj, uint32_t rows,
    uint32_t cols, double epsilonArg)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_layer_norm_bwd,
    b_lean_obj_arg DOutObj, b_lean_obj_arg NormalizedObj, b_lean_obj_arg InvStdObj,
    b_lean_obj_arg GammaObj, uint32_t rows, uint32_t cols, uint32_t need)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_batch_norm_rows,
    b_lean_obj_arg XObj, b_lean_obj_arg RootObj, uint32_t outer, uint32_t channels,
    uint32_t inner, double epsilonArg)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_batch_norm_rows_bwd,
    b_lean_obj_arg DOutObj, b_lean_obj_arg NormalizedObj, b_lean_obj_arg GammaObj,
    b_lean_obj_arg InvStdObj, uint32_t outer, uint32_t channels, uint32_t inner)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_div_count,
    b_lean_obj_arg XObj, uint64_t count)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_mse_mean,
    b_lean_obj_arg XObj, uint64_t count)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_mse_slope,
    b_lean_obj_arg XObj, uint64_t count)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_bmm_with_transpose,
    uint8_t reproducible, b_lean_obj_arg generate, b_lean_obj_arg variant, b_lean_obj_arg AObj,
    b_lean_obj_arg BObj, uint32_t batch, uint32_t m, uint32_t n, uint32_t p, uint32_t transposeA,
    uint32_t transposeB)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_bmm_shared,
    uint8_t reproducible, b_lean_obj_arg generate, b_lean_obj_arg variant, b_lean_obj_arg AObj,
    b_lean_obj_arg BObj, uint32_t batch, uint32_t m, uint32_t n, uint32_t p, uint32_t transposeA,
    uint32_t transposeB, uint32_t sharedA, uint32_t sharedB)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_householder_q,
    b_lean_obj_arg AObj, uint32_t n)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_reindex,
    b_lean_obj_arg XObj, uint32_t m, uint32_t n, b_lean_obj_arg rowsObj, b_lean_obj_arg colsObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_eigen_order,
    b_lean_obj_arg BasisObj, b_lean_obj_arg ProductObj, uint32_t k, uint8_t wide)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_scaled_bmm_groups,
    uint8_t reproducible, b_lean_obj_arg generate, b_lean_obj_arg variant, b_lean_obj_arg AObj,
    b_lean_obj_arg BObj, uint32_t batch, uint32_t m, uint32_t n, uint32_t p, uint32_t transposeA,
    uint32_t transposeB, double scale, uint8_t recover)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_scaled_bmm_pair,
    uint8_t reproducible, b_lean_obj_arg generateB, b_lean_obj_arg variantB,
    b_lean_obj_arg generateC, b_lean_obj_arg variantC, b_lean_obj_arg sharedObj,
    b_lean_obj_arg bObj, b_lean_obj_arg cObj, uint32_t batch, uint32_t m, uint32_t n, uint32_t p,
    uint32_t q, double scale)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_attention_active,
    b_lean_obj_arg weightsObj, b_lean_obj_arg gradientObj, uint32_t count, uint32_t keys,
    uint32_t width)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_attention_values_finish,
    b_lean_obj_arg weightsObj, b_lean_obj_arg gradientObj, b_lean_obj_arg valueObj,
    b_lean_obj_arg multiplierObj, b_lean_obj_arg dpObj, b_lean_obj_arg dvObj,
    b_lean_obj_arg rangeObj, b_lean_obj_arg activeObj, uint32_t batch, uint32_t rows,
    uint32_t keys, uint32_t width, uint8_t requested)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_rfft1d_packed,
    b_lean_obj_arg XObj, uint32_t batch, uint32_t n)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_irfft1d_packed,
    b_lean_obj_arg SpecObj, uint32_t batch, uint32_t n, uint8_t normalized)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_selective_scan_diag_fwd,
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg XObj, b_lean_obj_arg H0Obj,
    uint32_t seqLen, uint32_t stateDim, uint8_t layoutA, uint8_t layoutB)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_selective_scan_diag_bwd,
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg XObj, b_lean_obj_arg H0Obj,
    b_lean_obj_arg OutObj, b_lean_obj_arg DYObj, uint32_t seqLen, uint32_t stateDim,
    uint8_t layoutA, uint8_t layoutB, uint32_t need)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_broadcast_to,
    b_lean_obj_arg XObj, b_lean_obj_arg InDimsObj, b_lean_obj_arg OutDimsObj,
    b_lean_obj_arg AxisMapObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_reduce_from_broadcast,
    b_lean_obj_arg DOutObj, b_lean_obj_arg InDimsObj, b_lean_obj_arg OutDimsObj,
    b_lean_obj_arg AxisMapObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_swap_adjacent_at_depth,
    b_lean_obj_arg XObj, b_lean_obj_arg DimsObj, uint32_t depth)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_reduce_sum_axis,
    b_lean_obj_arg XObj, b_lean_obj_arg DimsObj, uint32_t axis)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_gather_outer,
    b_lean_obj_arg XObj, uint32_t count, b_lean_obj_arg BaseObj, b_lean_obj_arg RestObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_scatter_add_outer,
    b_lean_obj_arg XObj, b_lean_obj_arg ValuesObj, uint32_t count, b_lean_obj_arg BaseObj,
    b_lean_obj_arg RestObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_scatter_extremum_outer,
    b_lean_obj_arg XObj, b_lean_obj_arg ValuesObj, uint32_t count, b_lean_obj_arg BaseObj,
    b_lean_obj_arg RestObj, uint8_t maximum)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_scatter_extremum_outer_bwd,
    b_lean_obj_arg XObj, b_lean_obj_arg ValuesObj, b_lean_obj_arg OutputObj,
    b_lean_obj_arg GradientObj, uint32_t count, b_lean_obj_arg BaseObj, b_lean_obj_arg RestObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_flip,
    b_lean_obj_arg XObj, b_lean_obj_arg DimsObj, b_lean_obj_arg AxesObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_strided_slice,
    b_lean_obj_arg XObj, b_lean_obj_arg DimsObj, b_lean_obj_arg StartsObj, b_lean_obj_arg StepsObj,
    b_lean_obj_arg CountsObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_strided_embed,
    b_lean_obj_arg BaseObj, b_lean_obj_arg XObj, b_lean_obj_arg DimsObj, b_lean_obj_arg StartsObj,
    b_lean_obj_arg StepsObj, b_lean_obj_arg CountsObj)
TORCHLEAN_ABI_PURE(uint32_t, torchlean_cuda_buffer_size, b_lean_obj_arg BObj)
TORCHLEAN_ABI_PURE(uint8_t, torchlean_cuda_buffer_dtype, b_lean_obj_arg BObj)
TORCHLEAN_ABI_PURE(uint32_t, torchlean_cuda_buffer_device, b_lean_obj_arg BObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_to_device,
    b_lean_obj_arg BObj, uint32_t index)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_format, b_lean_obj_arg buffer)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_fail, b_lean_obj_arg message)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_conv_windows_bwd,
    b_lean_obj_arg cotangent, b_lean_obj_arg input_dims, b_lean_obj_arg kernel_dims,
    b_lean_obj_arg stride, b_lean_obj_arg padding_before, b_lean_obj_arg padding_after,
    b_lean_obj_arg dilation, uint32_t groups)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_zeros, uint32_t n, uint8_t dtype)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_zeros_like,
    b_lean_obj_arg reference, uint32_t n)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_copy, b_lean_obj_arg reference)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_duplicate, b_lean_obj_arg reference)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_clone, b_lean_obj_arg reference)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_full, uint32_t n, double v, uint8_t dtype)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_full_like,
    b_lean_obj_arg reference, double v, uint32_t n)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_of_float_array,
    b_lean_obj_arg AObj, uint8_t dtype)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_of_mask,
    b_lean_obj_arg AObj, uint8_t dtype)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_to_float_array, b_lean_obj_arg BObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_of_encoded,
    b_lean_obj_arg bytes, b_lean_obj_arg format, uint64_t width)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_to_encoded,
    b_lean_obj_arg buffer, uint64_t width)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_abs_bwd,
    b_lean_obj_arg XObj, b_lean_obj_arg GObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_cast, b_lean_obj_arg BObj, uint8_t dtype)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_sqrt_clamp_negative_bwd,
    b_lean_obj_arg XObj, b_lean_obj_arg GObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_clamp,
    b_lean_obj_arg BObj, double lo, double hi)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_clamp_bwd,
    b_lean_obj_arg XObj, b_lean_obj_arg GObj, double lo, double hi)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_nan_to_num,
    b_lean_obj_arg BObj, double nan, double posinf, double neginf)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_nan_to_num_bwd,
    b_lean_obj_arg XObj, b_lean_obj_arg GObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_dropout,
    b_lean_obj_arg XObj, b_lean_obj_arg UObj, double p)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_mul_div,
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg CObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_quotient_at,
    b_lean_obj_arg OrdinaryObj, b_lean_obj_arg FlagsObj, b_lean_obj_arg AObj, b_lean_obj_arg BObj,
    b_lean_obj_arg CObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_mul_div_tangent,
    b_lean_obj_arg aObj, b_lean_obj_arg bObj, b_lean_obj_arg cObj, b_lean_obj_arg daObj,
    b_lean_obj_arg dbObj, b_lean_obj_arg dcObj, b_lean_obj_arg t1Obj, b_lean_obj_arg t2Obj,
    b_lean_obj_arg t3Obj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_mul_div_tangent_backward_divisor,
    b_lean_obj_arg gObj, b_lean_obj_arg aObj, b_lean_obj_arg bObj, b_lean_obj_arg cObj,
    b_lean_obj_arg daObj, b_lean_obj_arg dbObj, b_lean_obj_arg dcObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_batch_norm_rescaled,
    b_lean_obj_arg xObj, b_lean_obj_arg flagObj, b_lean_obj_arg xHatObj,
    b_lean_obj_arg invStdObj, b_lean_obj_arg rootObj, uint32_t outer, uint32_t rows,
    uint32_t inner, uint8_t negative)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_batch_norm_halved,
    b_lean_obj_arg xHatObj, b_lean_obj_arg xObj, b_lean_obj_arg meanObj,
    b_lean_obj_arg denominatorObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_rescaled_moments,
    b_lean_obj_arg xObj, b_lean_obj_arg meanObj, b_lean_obj_arg varianceObj, uint64_t rows,
    uint64_t cols)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_max_bwd,
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg GObj, uint32_t need)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_min_bwd,
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, b_lean_obj_arg GObj, uint32_t need)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_mean_updates,
    b_lean_obj_arg MeansObj, b_lean_obj_arg SamplesObj, double weight)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_adam_step,
    b_lean_obj_arg ParametersObj, b_lean_obj_arg GradientObj, b_lean_obj_arg FirstMomentObj,
    b_lean_obj_arg SecondMomentObj, double beta1, double oneMinusBeta1, double beta2,
    double oneMinusBeta2, double firstMomentDenominator, double secondMomentDenominator,
    double epsilon, b_lean_obj_arg DecayObj, double updateScale)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_adam_steps,
    b_lean_obj_arg ParametersObj, b_lean_obj_arg GradientsObj, b_lean_obj_arg FirstMomentsObj,
    b_lean_obj_arg SecondMomentsObj, double beta1, double oneMinusBeta1, double beta2,
    double oneMinusBeta2, b_lean_obj_arg FirstMomentDenominatorsObj,
    b_lean_obj_arg SecondMomentDenominatorsObj, double epsilon, b_lean_obj_arg DecayObj,
    double updateScale)
// The flat layout of several buffers of one dtype, and the parts of a flat buffer.
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_flatten, b_lean_obj_arg PartsObj)
TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_unflatten,
    b_lean_obj_arg FlatObj, b_lean_obj_arg LikeObj, uint8_t copy)
// The optimizer steps on values held in host memory as the bytes of a dtype.
TORCHLEAN_ABI_IO(torchlean_host_axpy, b_lean_obj_arg A, b_lean_obj_arg B, uint8_t dtype, double c)
TORCHLEAN_ABI_IO(torchlean_host_adam_step,
    b_lean_obj_arg ParametersObj, b_lean_obj_arg GradientObj, b_lean_obj_arg FirstMomentObj,
    b_lean_obj_arg SecondMomentObj, uint8_t dtype, double beta1, double oneMinusBeta1,
    double beta2, double oneMinusBeta2, double firstMomentDenominator,
    double secondMomentDenominator, double epsilon, b_lean_obj_arg DecayObj, double updateScale)

// OCP MX tensors, whose codes and scales are buffers of bytes.
TORCHLEAN_ABI_IO(torchlean_mx_decode_io,
    b_lean_obj_arg codes, b_lean_obj_arg scales, b_lean_obj_arg values, b_lean_obj_arg powers,
    uint32_t elements, uint8_t packed)
TORCHLEAN_ABI_IO(torchlean_mx_quantize_io,
    b_lean_obj_arg input, b_lean_obj_arg breakpoints, b_lean_obj_arg positive,
    b_lean_obj_arg negative, b_lean_obj_arg powers, b_lean_obj_arg given, b_lean_obj_arg format,
    uint32_t elements, uint8_t maxPower, uint8_t packed)

// The elementwise operations of `operations.h`, each a pure function of its buffers.
#define TORCHLEAN_UNARY_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_##NAME, b_lean_obj_arg x)
#define TORCHLEAN_BINARY_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_##NAME, b_lean_obj_arg a, b_lean_obj_arg b)
#define TORCHLEAN_TERNARY_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_##NAME, \
      b_lean_obj_arg a, b_lean_obj_arg b, b_lean_obj_arg c)
#define TORCHLEAN_UNARY_SCALAR_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_##NAME, b_lean_obj_arg x, double scalar)
#define TORCHLEAN_BINARY_SCALAR_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_ABI_PURE(lean_obj_res, torchlean_cuda_buffer_##NAME, \
      b_lean_obj_arg a, b_lean_obj_arg b, double scalar)
#define TORCHLEAN_VJP_EXPORT(NAME, EXPRESSION) \
  TORCHLEAN_BINARY_EXPORT(NAME##_bwd, EXPRESSION)

#include "operations.h"

#undef TORCHLEAN_VJP_EXPORT
#undef TORCHLEAN_BINARY_SCALAR_EXPORT
#undef TORCHLEAN_UNARY_SCALAR_EXPORT
#undef TORCHLEAN_TERNARY_EXPORT
#undef TORCHLEAN_BINARY_EXPORT
#undef TORCHLEAN_UNARY_EXPORT
