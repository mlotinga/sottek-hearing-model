# -*- coding: utf-8 -*-
# %% Preamble
"""
test_shm_roughness.py
--------------------

Tests the validity of ECMA-418-2 roughness implementation (Sottek Hearing Model) using the reference signal.

Requirements
------------
pytest
numpy

Ownership and Quality Assurance
-------------------------------
Author: Mike JB Lotinga (m.j.lotinga@edu.salford.ac.uk)
Institution: University of Salford

Date created: 09/10/2025
Date last modified: 02/03/2026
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
from sottek_hearing_model.shm_roughness_ecma import (shm_roughness_ecma,
                                                     shm_spectral_weight,
                                                     shm_spectral_weight_band,
                                                     shm_fundamental_mod_rate,
                                                     shm_fundamental_mod_rate_band)
from sottek_hearing_model.shm_reference_signals import shm_generate_ref_signals

# %% test_shm_roughness_ref_48k
def test_shm_roughness_ref_48k():
    _, roughness_ref_signal, _ = shm_generate_ref_signals(5)

    roughness_ref_signal = np.vstack((roughness_ref_signal, roughness_ref_signal))

    roughness = shm_roughness_ecma(p=roughness_ref_signal, samp_rate_in=48e3,
                                   axis=1, soundfield='free_frontal',
                                   wait_bar=False, out_plot=False,
                                   binaural=True, parallel_cores=None)

    assert roughness['roughness90pc'][0] == pytest.approx(1.0, abs=1e-4)
    assert roughness['spec_roughness_avg'][17, 0] == pytest.approx(0.374, abs=1e-3)
    assert np.all(roughness['roughness_t'][16:35, 0] == pytest.approx(1.0, abs=1e-1))
    assert np.all(roughness['roughness_t'][35:, 0] == pytest.approx(1.0, abs=1e-2))
    assert np.all(roughness['spec_roughness'][16:35, 17, 0] == pytest.approx(0.374, abs=1e-1))
    assert np.all(roughness['spec_roughness'][35:, 17, 0] == pytest.approx(0.374, abs=1e-3))
    assert roughness['roughness90pc_bin'] == pytest.approx(1.0, abs=1e-4)
    assert roughness['spec_roughness_avg_bin'][17] == pytest.approx(0.374, abs=1e-3)
    assert np.all(roughness['roughness_t_bin'][16:35] == pytest.approx(1.0, abs=1e-1))
    assert np.all(roughness['roughness_t_bin'][35:] == pytest.approx(1.0, abs=1e-2))
    assert np.all(roughness['spec_roughness_bin'][16:35, 17] == pytest.approx(0.374, abs=1e-1))
    assert np.all(roughness['spec_roughness_bin'][35:, 17] == pytest.approx(0.374, abs=1e-3))


# %% test_shm_roughness_ref_44k
def test_shm_roughness_ref_44k():
    _, roughness_ref_signal, _ = shm_generate_ref_signals(5, samp_rate=44.1e3)

    roughness_ref_signal = np.vstack((roughness_ref_signal, roughness_ref_signal))

    roughness = shm_roughness_ecma(p=roughness_ref_signal, samp_rate_in=44.1e3,
                                   axis=1, soundfield='free_frontal',
                                   wait_bar=False, out_plot=False,
                                   binaural=True, parallel_cores=None)

    assert roughness['roughness90pc'][0] == pytest.approx(1.0, abs=1e-3)
    assert roughness['spec_roughness_avg'][17, 0] == pytest.approx(0.374, abs=1e-3)
    assert np.all(roughness['roughness_t'][16:35, 0] == pytest.approx(1.0, abs=1e-1))
    assert np.all(roughness['roughness_t'][35:, 0] == pytest.approx(1.0, abs=1e-2))
    assert np.all(roughness['spec_roughness'][16:35, 17, 0] == pytest.approx(0.374, abs=1e-1))
    assert np.all(roughness['spec_roughness'][35:, 17, 0] == pytest.approx(0.374, abs=1e-3))
    assert roughness['roughness90pc_bin'] == pytest.approx(1.0, abs=1e-3)
    assert roughness['spec_roughness_avg_bin'][17] == pytest.approx(0.374, abs=1e-3)
    assert np.all(roughness['roughness_t_bin'][16:35] == pytest.approx(1.0, abs=1e-1))
    assert np.all(roughness['roughness_t_bin'][35:] == pytest.approx(1.0, abs=1e-2))
    assert np.all(roughness['spec_roughness_bin'][16:35, 17] == pytest.approx(0.374, abs=1e-1))
    assert np.all(roughness['spec_roughness_bin'][35:, 17] == pytest.approx(0.374, abs=1e-3))


# %% test parallel_cores argument runs without an error (the output value is not important)
@pytest.mark.parametrize("parallel_cores, expectation", [
    (1, does_not_raise()),
    (2, does_not_raise()),
    (None, does_not_raise()),
])
def test_shm_roughness_ref_parallel_cores(parallel_cores, expectation):
    _, roughness_ref_signal, _ = shm_generate_ref_signals(1)

    with expectation:
        assert shm_roughness_ecma(p=roughness_ref_signal, samp_rate_in=48e3,
                                  axis=1, soundfield='free_frontal',
                                  wait_bar=False, out_plot=False,
                                  binaural=False,
                                  parallel_cores=parallel_cores) is not None


# Note: the following tests compare with ==, because the functions are meant to
# give exactly the same values. If one of them fails after an update of NumPy or
# SciPy, and only the last digits are different, the libraries round
# differently, and pytest.approx can be used instead.

# %% test_shm_spectral_weight_band
@pytest.mark.parametrize("kind", ["noise", "few peaks", "plateaus", "infinite"])
def test_shm_spectral_weight_band(kind):
    rng = np.random.default_rng(0)
    n_blocks = 200
    spectra = rng.exponential(size=(256, n_blocks))
    if kind == "few peaks":
        spectra *= rng.random(spectra.shape) < 0.03
    elif kind == "plateaus":
        spectra = np.repeat(spectra[::8], 8, axis=0)
    elif kind == "infinite":
        spectra[100, ::9] = np.inf
    error_correction = 0.3*np.sin(np.pi*np.arange(34)/16)
    inputs = (error_correction, 1500/512, np.arange(34))

    with np.errstate(all="ignore"):
        mod_amp, mod_rate = shm_spectral_weight_band(17, *inputs, spectra)

        for l_block in range(n_blocks):
            _, _, mod_amp_ref, mod_rate_ref = shm_spectral_weight(17, l_block, *inputs,
                                                                  spectra[:, l_block])
            assert np.array_equal(mod_amp[:, l_block], mod_amp_ref, equal_nan=True)
            assert np.array_equal(mod_rate[:, l_block], mod_rate_ref, equal_nan=True)


# %% test_shm_fundamental_mod_rate_band
@pytest.mark.parametrize("kind", ["random", "harmonic", "equal", "gaps"])
def test_shm_fundamental_mod_rate_band(kind):
    rng = np.random.default_rng(0)
    n_blocks = 500
    n_peaks = rng.integers(0, 11, n_blocks)
    is_peak = np.arange(10)[:, np.newaxis] < n_peaks
    if kind == "random":
        mod_rate = rng.uniform(5, 700, is_peak.shape)
    else:
        mod_rate = (rng.uniform(5, 60, n_blocks)*rng.integers(1, 12, is_peak.shape)
                    * (1 + 0.03*rng.random(is_peak.shape)))
    mod_amp = rng.exponential(size=is_peak.shape)
    if kind == "equal":
        mod_rate = np.round(mod_rate/5)*5
        mod_amp = np.round(mod_amp, 1)
    mod_rate = np.where(is_peak, mod_rate, 0)
    mod_amp = np.where(is_peak, mod_amp, 0)
    if kind == "gaps":
        mod_rate[2, ::5] = 0
        mod_rate[3, ::7] = np.nan

    mod_fund_rate, mod_max_weight = shm_fundamental_mod_rate_band(17, mod_rate,
                                                                  mod_amp)

    for l_block in range(n_blocks):
        (_, _, mod_fund_rate_ref,
         mod_max_weight_ref) = shm_fundamental_mod_rate(17, l_block,
                                                        mod_rate[:, l_block],
                                                        mod_amp[:, l_block])
        assert mod_fund_rate[l_block] == mod_fund_rate_ref
        assert np.all(mod_max_weight[:, l_block] == mod_max_weight_ref)
