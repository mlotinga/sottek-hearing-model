# -*- coding: utf-8 -*-
# %% Preamble
"""
test_shm_tonality.py
--------------------

Tests the validity of ECMA-418-2 tonality implementation (Sottek Hearing Model) using the reference signal.

Requirements
------------
pytest
numpy

Ownership and Quality Assurance
-------------------------------
Author: Mike JB Lotinga (m.j.lotinga@edu.salford.ac.uk)
Institution: University of Salford

Date created: 02/10/2025
Date last modified: 13/03/2026
Python version: 3.11

Copyright statement: This code has been developed during work undertaken within
the RefMap project (www.refmap.eu), based on the RefMap code repository
(https://github.com/acoustics-code-salford/refmap-psychoacoustics),
and as such is subject to copyleft licensing as detailed in the code repository
(https://github.com/acoustics-code-salford/sottek-hearing-model).

As per the licensing information, please be aware that this code is WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.

"""

# %% Import block
from contextlib import nullcontext as does_not_raise  # pyright: ignore[reportMissingImports]
import pytest  # pyright: ignore[reportMissingImports]
import numpy as np
from sottek_hearing_model.shm_subs import (shm_basis_loudness,
                                           shm_signal_segment)
from sottek_hearing_model.shm_tonality_ecma import (shm_band_auto_correlation,
                                                    shm_band_loud_components,
                                                    shm_spectrum_max,
                                                    shm_tonality_ecma)
from sottek_hearing_model.shm_reference_signals import shm_generate_ref_signals


# %% test_shm_tonality_ref_48k
def test_shm_tonality_ref_48k():
    tonality_ref_signal, _, _ = shm_generate_ref_signals(5)

    tonality = shm_tonality_ecma(p=tonality_ref_signal, samp_rate_in=48e3,
                                 axis=0, soundfield='free_frontal',
                                 wait_bar=False, out_plot=False,
                                 parallel_cores=None, annoy_weight=False)

    assert tonality['tonality_avg'] == pytest.approx(1.0, abs=1e-4)
    assert tonality['spec_tonality_avg'][17] == pytest.approx(1.0, abs=1e-4)
    assert tonality['spec_tonality_avg_freqs'][17] == pytest.approx(1000, abs=1)
    assert np.all(tonality['tonality_t'][57:87] == pytest.approx(1.0, abs=1e-2))
    assert np.all(tonality['tonality_t'][87:] == pytest.approx(1.0, abs=1e-4))
    assert np.all(tonality['spec_tonality'][57:87, 17] == pytest.approx(1.0, abs=1e-2))
    assert np.all(tonality['spec_tonality'][87:, 17] == pytest.approx(1.0, abs=1e-4))
    assert np.all(tonality['tonality_t_freqs'][57:] == pytest.approx(1000, abs=1))
    assert np.all(tonality['spec_tonality_freqs'][57:, 17] == pytest.approx(1000, abs=1))


# %% test_shm_tonality_ref_44k
def test_shm_tonality_ref_44k():
    tonality_ref_signal, _, _ = shm_generate_ref_signals(5, samp_rate=44.1e3)

    tonality = shm_tonality_ecma(p=tonality_ref_signal, samp_rate_in=44.1e3,
                                 axis=0, soundfield='free_frontal',
                                 wait_bar=False, out_plot=False,
                                 parallel_cores=None, annoy_weight=False)

    assert tonality['tonality_avg'] == pytest.approx(1.0, abs=1e-3)
    assert tonality['spec_tonality_avg'][17] == pytest.approx(1.0, abs=1e-3)
    assert tonality['spec_tonality_avg_freqs'][17] == pytest.approx(1000, abs=1)
    assert np.all(tonality['tonality_t'][57:87] == pytest.approx(1.0, abs=1e-2))
    assert np.all(tonality['tonality_t'][87:] == pytest.approx(1.0, abs=1e-3))
    assert np.all(tonality['spec_tonality'][57:87, 17] == pytest.approx(1.0, abs=1e-2))
    assert np.all(tonality['spec_tonality'][87:, 17] == pytest.approx(1.0, abs=1e-3))
    assert np.all(tonality['tonality_t_freqs'][57:] == pytest.approx(1000, abs=1))
    assert np.all(tonality['spec_tonality_freqs'][57:, 17] == pytest.approx(1000, abs=1))


# %% test parallel_cores argument runs without an error (the output value is not important)
@pytest.mark.parametrize("parallel_cores, expectation", [
    (1, does_not_raise()),
    (2, does_not_raise()),
    (None, does_not_raise()),
])
def test_shm_tonality_ref_parallel_cores(parallel_cores, expectation):
    tonality_ref_signal, _, _ = shm_generate_ref_signals(1)

    with expectation:
        assert shm_tonality_ecma(p=tonality_ref_signal, samp_rate_in=48e3,
                                 axis=0, soundfield='free_frontal',
                                 wait_bar=False, out_plot=False,
                                 parallel_cores=parallel_cores) is not None


# Note: the following tests compare with ==, because the functions are meant to
# give exactly the same values. If one of them fails after an update of NumPy or
# SciPy, and only the last digits are different, the libraries round
# differently, and pytest.approx can be used instead.

# %% test_shm_band_auto_correlation
@pytest.mark.parametrize("n_lags", [500, 900])
def test_shm_band_auto_correlation(n_lags):
    # the values must be the same as for the calculation with all blocks and
    # all lags at once
    block_size = 1024
    # centre frequency of the critical band with index 17
    band_centre_freqs = np.array([81.9289/0.1618*np.sinh(0.1618*9)])
    signal = 0.1*np.random.default_rng(0).standard_normal(40*block_size)

    _, acf = shm_band_auto_correlation(0, band_centre_freqs,
                                       np.array([block_size]), 0.75, [signal],
                                       n_lags)

    # Sections 5.1.5 to 5.1.9 ECMA-418-2:2025
    signal_segmented, _ = shm_signal_segment(signal, block_size=block_size,
                                             overlap=0.75)
    (signal_rect_seg, basis_loudness,
     _) = shm_basis_loudness(signal_segmented, band_centre_freqs[0])

    # Section 6.2.2 Equations 27 to 29 ECMA-418-2:2025
    fft_vals = np.fft.rfft(signal_rect_seg, n=2*block_size, axis=0)
    unscaled_acf = np.fft.irfft(fft_vals*np.conj(fft_vals), n=2*block_size, axis=0)
    denom = np.sqrt(np.cumsum(signal_rect_seg[::-1]**2, axis=0)[::-1]
                    * np.cumsum(signal_rect_seg**2, axis=0)[::-1]) + 1e-12
    acf_ref = unscaled_acf[0:block_size]/denom
    acf_ref[int(0.75*block_size):] = 0
    acf_ref *= basis_loudness

    assert np.all(acf == acf_ref[0:n_lags])


# %% test_shm_band_loud_components
def test_shm_band_loud_components():
    # ACF of a 3 kHz tone, with some silent blocks
    n_blocks = 56
    n_lags = 400
    is_silent = np.zeros(n_blocks, dtype=bool)
    is_silent[3] = True
    is_silent[16:36] = True
    acf = np.outer(np.cos(2*np.pi*3000*np.arange(n_lags)/48e3), ~is_silent)

    n_bands = 53
    z_band = 30
    i_num_bands_avg = np.vstack((np.arange(n_bands), np.arange(n_bands) + 1))
    _, _, _, band_tonal_freqs = shm_band_loud_components(
        z_band, np.full(n_bands, 3000.0), np.full(n_bands, 8192), n_blocks - 1,
        np.full(n_bands, 95), np.full(n_bands, n_lags - 1), [acf]*n_bands,
        i_num_bands_avg)

    assert band_tonal_freqs[~is_silent] == pytest.approx(3000, abs=5)
    assert np.all(band_tonal_freqs[is_silent] == 0)


# %% test_shm_spectrum_max
@pytest.mark.parametrize("kind", ["noise", "impulses", "quiet", "nan"])
def test_shm_spectrum_max(kind):
    rng = np.random.default_rng(0)
    signals = rng.standard_normal((20, 400))
    signals[3] = 0
    if kind == "impulses":
        # the magnitude is the same for all frequencies
        signals *= np.arange(400) == 7
    elif kind == "quiet":
        # the values are close to the rounding step, and to epsilon
        signals *= 10.0**np.linspace(-15, -8, 20)[:, np.newaxis]
    elif kind == "nan":
        signals[5, 9] = np.nan
    spectra = np.fft.fft(signals, n=1024, axis=1)

    max_mag, k_max = shm_spectrum_max(spectra, 1e-12)

    mag = np.abs(spectra)
    mag[np.isnan(mag)] = 0.0
    mag[mag <= 1e-12] = 0.0
    assert np.all(max_mag == np.max(mag, axis=1))
    assert np.all(k_max == np.argmax(np.round(mag, 8), axis=1))
