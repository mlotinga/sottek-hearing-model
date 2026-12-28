# -*- coding: utf-8 -*-
# %% Preamble
"""
test_shm_subs.py
----------------

Tests the subfunctions for many time blocks or critical bands at once, which
are used by several metrics.

Requirements
------------
pytest
numpy
scipy

"""

# %% Import block
import pytest  # pyright: ignore[reportMissingImports]
import numpy as np
from scipy.signal import hilbert
from sottek_hearing_model.shm_subs import (shm_auditory_filtbank,
                                           shm_block_chunks,
                                           shm_block_envelopes,
                                           shm_downsample,
                                           shm_signal_blocks,
                                           shm_signal_segment)


# Note: the following tests compare with ==, because the functions are meant to
# give exactly the same values. If one of them fails after an update of NumPy or
# SciPy, and only the last digits are different, the libraries round
# differently, and pytest.approx can be used instead.

# %% test_shm_auditory_filtbank_n_cores
def test_shm_auditory_filtbank_n_cores():
    signal = np.random.default_rng(0).standard_normal(5000)

    signal_filtered = shm_auditory_filtbank(signal, n_cores=3)

    assert np.all(np.std(signal_filtered, axis=0) > 0)
    assert np.all(signal_filtered == shm_auditory_filtbank(signal))


# %% test_shm_block_chunks
@pytest.mark.parametrize("chunk_size", [8, 32])
@pytest.mark.parametrize("n_blocks", [1, 7, 8, 15, 16, 100])
def test_shm_block_chunks(n_blocks, chunk_size):
    chunks = shm_block_chunks(n_blocks, chunk_size)
    l_blocks = [np.arange(n_blocks)[chunk] for chunk in chunks]

    # every block is in one chunk, in the same order
    assert np.all(np.concatenate(l_blocks) == np.arange(n_blocks))

    # the last chunk also takes the remaining blocks
    assert all(l_chunk.size == chunk_size for l_chunk in l_blocks[:-1])
    assert min(n_blocks, chunk_size) <= l_blocks[-1].size < 2*chunk_size


# %% test_shm_signal_blocks
@pytest.mark.parametrize("end_shrink", [False, True])
@pytest.mark.parametrize("n_samples, i_start", [(4096, 0), (4097, 0),
                                                (7168, 512), (9000, 100)])
def test_shm_signal_blocks(n_samples, i_start, end_shrink):
    signal = np.random.default_rng(0).standard_normal(n_samples)
    inputs = {"block_size": 1024, "overlap": 0.75, "i_start": i_start,
              "end_shrink": end_shrink}

    signal_blocks, i_blocks = shm_signal_blocks(signal, **inputs)

    signal_segmented, i_blocks_ref = shm_signal_segment(signal, **inputs)
    assert np.all(i_blocks == i_blocks_ref)
    assert np.all(signal_blocks[i_blocks].T == signal_segmented)


# %% test_shm_block_envelopes
@pytest.mark.parametrize("n_samples", [5121, 17408, 20000, 31000])
def test_shm_block_envelopes(n_samples):
    signal = np.random.default_rng(0).standard_normal(n_samples)
    inputs = {"block_size": 4096, "overlap": 0.75, "i_start": 128}

    envelopes, i_blocks = shm_block_envelopes(signal, downsample=32, **inputs)

    signal_segmented, i_blocks_ref = shm_signal_segment(signal, end_shrink=True,
                                                        **inputs)
    assert np.all(i_blocks == i_blocks_ref)
    assert np.all(envelopes
                  == shm_downsample(np.abs(hilbert(signal_segmented, axis=0)),
                                    downsample=32))
