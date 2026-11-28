"""Reading many hdf5 datasets into preallocated arrays, with the chunk decompression on several threads.

HDF5 decompresses on the calling thread and h5py serialises every call behind one lock, so a plain read of a
gzip-compressed image dataset uses one core however many are free (1,000 demos of two 224x224 cameras are 61 GiB
of deflate output). ``read_datasets`` takes ``(dataset, destination)`` pairs and, for the datasets whose stored
chunks can be decoded outside HDF5 (``chunk_decoder``: no filter, or gzip alone), reads the stored chunk bytes
(``read_direct_chunk``, under h5py's lock, file access only) and decodes them with ``zlib``, which releases the
interpreter lock, on a thread pool. Every other dataset (contiguous layout, other filters, never written chunks,
a destination of another dtype) is read by HDF5 itself, as is a single chunk written with a filter switched off.
The result is the same bytes either way.
"""
from __future__ import annotations

import itertools
import math
import zlib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

ChunkDecoder = Callable[[bytes], bytes]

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


def read_dataset(dset: h5py.Dataset, out: np.ndarray, decode: ChunkDecoder | None = None) -> None:
    """Fill ``out`` (the dataset's shape) with ``dset``. With ``decode`` (``chunk_decoder(dset)``) and a destination of
    the dataset's dtype the chunks are read as stored and decoded here; otherwise HDF5 reads the dataset, converting to
    ``out``'s dtype."""
    if out.shape != dset.shape:
        raise ValueError(f"{dset.name}: shape {dset.shape} does not fit the destination {out.shape}")
    if decode is None or dset.dtype != out.dtype:
        if dset.size:
            dset.read_direct(out)
        return
    for offset, region in chunk_regions(dset.shape, dset.chunks):
        filter_mask, stored = dset.id.read_direct_chunk(offset)
        if filter_mask:                                   # this chunk was written with a filter switched off
            out[region] = dset[region]
            continue
        chunk = np.frombuffer(decode(stored), dtype=dset.dtype).reshape(dset.chunks)
        out[region] = chunk[tuple(slice(0, r.stop - r.start) for r in region)]


def read_datasets(pairs: Sequence[tuple[h5py.Dataset, np.ndarray]], workers: int = 1) -> None:
    """Fill every destination of ``pairs`` with its dataset (``read_dataset``), ``workers`` datasets at a time.

    Only the datasets with a ``chunk_decoder`` go to the thread pool; the others are read first on the calling
    thread, where more threads would only wait for h5py's lock. Destinations must not overlap.
    """
    threaded = []
    for dset, out in pairs:
        decode = chunk_decoder(dset) if workers > 1 else None
        if decode is None:
            read_dataset(dset, out)
        else:
            threaded.append((dset, out, decode))
    if not threaded:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(read_dataset, *job) for job in threaded]:
            future.result()
