"""Exact weight enumeration of binary linear codes, compiled with numba (k <= 26).

All 2**k messages are enumerated in Gray-code order: each step adds one row of the generator matrix, packed into 64-bit
words, and counts the bits of the codeword. A single matrix is split across threads by the top bits of the message;
a batch runs one matrix per thread. With abort_below=T, the enumeration stops at the first nonzero codeword of weight
< T and reports (that weight, -1): the distance is then only known to be < T.

The functions are compiled on first use and cached by numba (in `__pycache__`, for the CPU they were compiled on).
They use numba's threads: `set_threads` sets how many.
"""

if __name__ != "fast_weight":
    # numba's cache records the name of the module: a cache written under another name can't be loaded where that name
    # can't be imported, e.g. "examples.linear_codes_tk.fast_weight" in an evaluation that only has this folder on sys.path
    raise ImportError(f"import fast_weight by its bare name, with its folder on sys.path, not as {__name__!r}")

import numba
import numpy as np
from llvmlite import ir
from numba import njit, prange, types
from numba.core import cgutils
from numba.extending import intrinsic

MAX_K = 26
_SPLIT_BITS = 8  # a single matrix is split into 2**8 chunks of messages


@intrinsic
def _trailing_zeros(typingctx, x):
    def codegen(context, builder, signature, args):
        function_type = ir.FunctionType(ir.IntType(32), [ir.IntType(32), ir.IntType(1)])
        function = cgutils.get_or_insert_function(builder.module, function_type, "llvm.cttz.i32")
        return builder.call(function, [args[0], ir.Constant(ir.IntType(1), 0)])

    return types.uint32(types.uint32), codegen


@intrinsic
def _popcount(typingctx, x):
    def codegen(context, builder, signature, args):
        function_type = ir.FunctionType(ir.IntType(64), [ir.IntType(64)])
        function = cgutils.get_or_insert_function(builder.module, function_type, "llvm.ctpop.i64")
        return builder.call(function, [args[0]])

    return types.uint64(types.uint64), codegen


@njit(cache=True, inline="always")
def _weight(word):
    total = 0
    for t in range(word.shape[0]):
        total += _popcount(word[t])
    return total


@njit(cache=True, inline="always")
def _add_row(word, rows, row):
    for t in range(word.shape[0]):
        word[t] ^= rows[row, t]


@njit(cache=True)
def _enumerate_chunk(rows, split_bits, chunk, abort_below, histogram, stop):
    """(minimum weight, its count, aborted) over the nonzero messages whose top `split_bits` bits are `chunk`. Adds
    the weights to `histogram` unless it is empty. Sets `stop[0]` when aborting, and returns early when it is set."""
    k = rows.shape[0]
    low_bits = k - split_bits
    word = np.zeros(rows.shape[1], np.uint64)
    for j in range(split_bits):
        if (chunk >> j) & 1:
            _add_row(word, rows, low_bits + j)
    keep_histogram = histogram.shape[0] > 0
    minimum, count = 1 << 30, 0
    for step in range(1 << low_bits):
        if step:
            _add_row(word, rows, _trailing_zeros(np.uint32(step)))
        elif chunk == 0:
            if keep_histogram:
                histogram[0] += 1
            continue
        weight = _weight(word)
        if keep_histogram:
            histogram[weight] += 1
        if weight < minimum:
            minimum, count = weight, 1
        elif weight == minimum:
            count += 1
        if abort_below > 0 and weight < abort_below:
            stop[0] = 1
            return minimum, count, True
        if (step & 4095) == 0 and stop[0]:
            return minimum, count, True
    return minimum, count, False


@njit(parallel=True, cache=True)
def _single(rows, length, abort_below, with_histogram):
    split_bits = min(rows.shape[0], _SPLIT_BITS)
    chunks = 1 << split_bits
    histograms = np.zeros((chunks, length + 1 if with_histogram else 0), np.int64)
    minimums = np.full(chunks, 1 << 30, np.int64)
    counts = np.zeros(chunks, np.int64)
    aborted = np.zeros(chunks, np.bool_)
    stop = np.zeros(1, np.int64)
    for chunk in prange(chunks):
        if stop[0]:
            aborted[chunk] = True
            continue
        minimums[chunk], counts[chunk], aborted[chunk] = _enumerate_chunk(
            rows, split_bits, chunk, abort_below, histograms[chunk], stop
        )
    minimum, count = 1 << 30, 0
    for chunk in range(chunks):
        if minimums[chunk] < minimum:
            minimum, count = minimums[chunk], counts[chunk]
        elif minimums[chunk] == minimum:
            count += counts[chunk]
    return minimum, (-1 if aborted.any() else count), histograms.sum(axis=0)


@njit(parallel=True, cache=True)
def _batch(words, abort_below):
    matrices = words.shape[0]
    minimums = np.zeros(matrices, np.int64)
    counts = np.zeros(matrices, np.int64)
    no_histogram = np.zeros(0, np.int64)
    for index in prange(matrices):
        stop = np.zeros(1, np.int64)
        minimum, count, aborted = _enumerate_chunk(words[index], 0, 0, abort_below, no_histogram, stop)
        minimums[index] = minimum
        counts[index] = -1 if aborted else count
    return minimums, counts


@njit(parallel=True, cache=True)
def _weight_vector(rows):
    k = rows.shape[0]
    split_bits = min(k, _SPLIT_BITS)
    low_bits = k - split_bits
    weights = np.empty(1 << k, np.int16)
    for chunk in prange(1 << split_bits):
        word = np.zeros(rows.shape[1], np.uint64)
        for j in range(split_bits):
            if (chunk >> j) & 1:
                _add_row(word, rows, low_bits + j)
        start = chunk << low_bits
        for step in range(1 << low_bits):
            if step:
                _add_row(word, rows, _trailing_zeros(np.uint32(step)))
            weights[start + (step ^ (step >> 1))] = _weight(word)  # step `step` of the Gray code is at that message
    return weights


def set_threads(count: int) -> None:
    """Sets the number of threads of the enumeration, at most the number of CPUs (or NUMBA_NUM_THREADS)."""
    numba.set_num_threads(max(1, min(int(count), numba.config.NUMBA_NUM_THREADS)))


def _pack(matrices) -> np.ndarray:
    """The rows of (..., k, n) 0/1 matrices as little-endian 64-bit words: (..., k, ceil(n / 64))."""
    matrices = np.ascontiguousarray(matrices, dtype=np.uint8) & 1
    *lead, k, length = matrices.shape
    if not 1 <= k <= MAX_K:
        raise ValueError(f"fast_weight supports 1 <= k <= {MAX_K}, got k = {k}")
    words_per_row = (length + 63) // 64
    padded = np.zeros((*lead, k, words_per_row * 64), dtype=np.uint8)
    padded[..., :length] = matrices
    packed = np.packbits(padded, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u8").astype(np.uint64)


def min_distance(G, abort_below=None):
    """Exact (d, A_d) of one matrix."""
    minimum, count, _ = _single(_pack(G), np.shape(G)[-1], int(abort_below or 0), False)
    return int(minimum), int(count)


def min_distance_batch(matrices, abort_below=None):
    """Exact (d, A_d) of each matrix of a (B, k, n) array, as two arrays."""
    matrices = np.asarray(matrices)
    return _batch(_pack(matrices.reshape(-1, *matrices.shape[-2:])), int(abort_below or 0))


def weight_distribution(G):
    """Exact weight distribution [A_0, ..., A_n] of one matrix."""
    _, _, histogram = _single(_pack(G), np.shape(G)[-1], 0, True)
    return [int(count) for count in histogram]


def weight_vector(G):
    """int16 array of length 2**k: the weight of the codeword of every message u (bit i of u = coefficient of row i)."""
    return _weight_vector(_pack(G))


def compile_all() -> None:
    """Compiles every function, or loads it from numba's cache."""
    G = np.eye(2, 3, dtype=np.uint8)
    min_distance(G)
    min_distance_batch(G[None])
    weight_distribution(G)
    weight_vector(G)
