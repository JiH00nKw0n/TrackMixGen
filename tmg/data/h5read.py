"""Reading many hdf5 datasets into preallocated arrays, with the chunk decompression on several threads.

HDF5 decompresses on the calling thread and h5py serialises every call behind one lock, so a plain read of a
gzip-compressed image dataset uses one core however many are free (1,000 demos of two 224x224 cameras are 61 GiB
of deflate output). ``read_datasets`` takes ``(dataset, destination)`` pairs and, for the datasets whose stored
chunks can be decoded outside HDF5 (``chunk_decoder``: no filter, or gzip alone), reads the stored chunk bytes
(``read_direct_chunk``, file access only) and decodes them with ``zlib``, which releases the interpreter lock, on a
thread pool. Every other dataset (contiguous layout, other filters, never written chunks, a destination of another
dtype) is read by HDF5 itself, as is a single chunk written with a filter switched off. The result is the same bytes
either way.

Who touches the file. Every HDF5 call is made by the calling thread, dataset after dataset in the order the datasets
lie in the file (``file_position``); a pool thread gets the stored bytes of one dataset and only decodes them
(``decode_chunks``: ``zlib`` and numpy, no h5py object). The image datasets store one frame per chunk, about 500,000
chunks per file. When the pool threads made the HDF5 calls themselves, every chunk cost several hand-overs of h5py's
lock and of the interpreter lock between them, and a hand-over that has to wait (for a thread that holds the
interpreter lock, or for a slow read made under both locks) waits a whole switch interval of 5 ms: a file that loads
in under a minute then loaded at about 200 chunks a second (A100, 2026-12-03), and eight interleaved readers on one
file descriptor defeated the kernel's read-ahead. Now a chunk costs one hand-over (the return from ``zlib``) and
the file is read front to back. The calling thread reads at most ``PENDING_PER_WORKER`` datasets per pool thread
ahead of the decoding, so the stored bytes held in memory stay a few datasets' worth.
"""
from __future__ import annotations

import itertools
import math
import threading
import zlib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

ChunkDecoder = Callable[[bytes], bytes]

PENDING_PER_WORKER = 2             # datasets whose stored bytes the calling thread may hold per pool thread (read ahead)

# filter pipelines that can run outside HDF5: the stored chunk as is, or one deflate stream
_DECODERS: dict[tuple[int, ...], ChunkDecoder] = {(): bytes, (h5py.h5z.FILTER_DEFLATE,): zlib.decompress}


def chunk_decoder(dset: h5py.Dataset) -> ChunkDecoder | None:
    """The function that turns one stored chunk of ``dset`` into its raw bytes, or None when the dataset has to be
    read by HDF5: not chunked, a filter pipeline other than none / gzip alone, or chunks that were never written
    (those read as the fill value and have no stored bytes)."""
    if dset.chunks is None:
        return None
    plist = dset.id.get_create_plist()
    decoder = _DECODERS.get(tuple(plist.get_filter(i)[0] for i in range(plist.get_nfilters())))
    if decoder is None or dset.id.get_num_chunks() != math.prod(-(-n // c) for n, c in zip(dset.shape, dset.chunks)):
        return None
    return decoder


def chunk_regions(shape: Sequence[int], chunks: Sequence[int]) -> Iterator[tuple[tuple[int, ...], tuple[slice, ...]]]:
    """``(offset, region)`` of every chunk of a dataset of ``shape``: the chunk's first index along each axis and the
    slices of the dataset it covers (chunks on the far edges are stored whole but cover less)."""
    for offset in itertools.product(*(range(0, n, c) for n, c in zip(shape, chunks))):
        yield offset, tuple(slice(o, min(o + c, n)) for o, c, n in zip(offset, chunks, shape))


def read_dataset(dset: h5py.Dataset, out: np.ndarray) -> None:
    """Fill ``out`` (the dataset's shape) with ``dset``, read by HDF5 and converted to ``out``'s dtype."""
    check_shape(dset, out)
    if dset.size:
        dset.read_direct(out)


def check_shape(dset: h5py.Dataset, out: np.ndarray) -> None:
    if out.shape != dset.shape:
        raise ValueError(f"{dset.name}: shape {dset.shape} does not fit the destination {out.shape}")


Region = tuple[slice, ...]


def stored_chunks(dset: h5py.Dataset, out: np.ndarray) -> list[tuple[Region, bytes]]:
    """``(region, stored bytes)`` of every chunk of ``dset`` that passed its filters, in chunk order (the calling
    thread's part of a threaded read). A chunk written with a filter switched off is read by HDF5 into ``out`` here."""
    shape, chunks, stored = dset.shape, dset.chunks, []
    for offset, region in chunk_regions(shape, chunks):
        filter_mask, data = dset.id.read_direct_chunk(offset)
        if filter_mask:
            out[region] = dset[region]
        else:
            stored.append((region, data))
    return stored


def decode_chunks(out: np.ndarray, chunk_shape: tuple[int, ...], decode: ChunkDecoder, stored: Sequence[tuple[Region, bytes]]) -> None:
    """Decode the stored chunks of one dataset into their regions of ``out`` (a pool thread's part: no HDF5 call)."""
    for region, data in stored:
        chunk = np.frombuffer(decode(data), dtype=out.dtype).reshape(chunk_shape)
        out[region] = chunk[tuple(slice(0, r.stop - r.start) for r in region)]


def file_position(dset: h5py.Dataset) -> int:
    """Where the stored chunks of a chunked dataset begin in the file (the byte offset of its first chunk)."""
    return int(dset.id.get_chunk_info(0).byte_offset)


def read_datasets(pairs: Sequence[tuple[h5py.Dataset, np.ndarray]], workers: int = 1) -> None:
    """Fill every destination of ``pairs`` with its dataset, the chunks of ``workers`` datasets decoded at a time.

    The calling thread makes every HDF5 call (module docstring): it reads the datasets without a ``chunk_decoder``, and
    those whose destination has another dtype, whole (``read_dataset``), and of the others the stored chunks, in file
    order, which the pool threads decode. Destinations must not overlap.

    Raises:
        ValueError: a destination does not have its dataset's shape.
    """
    threaded = []
    for dset, out in pairs:
        decode = chunk_decoder(dset) if workers > 1 and dset.dtype == out.dtype and dset.size else None
        if decode is None:
            read_dataset(dset, out)
        else:
            check_shape(dset, out)
            threaded.append((file_position(dset), len(threaded), dset, out, decode))
    if not threaded:
        return
    ahead = threading.BoundedSemaphore(PENDING_PER_WORKER * workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for _, _, dset, out, decode in sorted(threaded, key=lambda job: job[:2]):
            ahead.acquire()
            if any(f.done() and f.exception() is not None for f in futures):
                ahead.release()
                break                                     # a decode failed: stop reading, the error is raised below
            future = pool.submit(decode_chunks, out, dset.chunks, decode, stored_chunks(dset, out))
            future.add_done_callback(lambda _future: ahead.release())
            futures.append(future)
        for future in futures:
            future.result()
