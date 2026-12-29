# -*- coding: utf-8 -*-
# %% Preamble
"""
test_shm_kernel.py
------------------

Tests that the results with the optional compiled kernel (see the folder kernel)
are identical to those without it. The tests are skipped if it is not installed.

Requirements
------------
pytest
numpy
scipy
sottek_hearing_model_kernel

"""

# %% Import block
import pytest  # pyright: ignore[reportMissingImports]
import numpy as np
from scipy.signal import hilbert
from sottek_hearing_model import (shm_tonality_ecma, shm_loudness_ecma,
                                  shm_roughness_ecma, shm_fluctuation_ecma)
from sottek_hearing_model.shm_subs import shm_kernel

kernel = pytest.importorskip("sottek_hearing_model_kernel")


# %% signals
def noise_and_tone(n_samples):
    """Amplitude-modulated noise with a tone"""
    time = np.arange(n_samples)/48e3
    noise = np.random.default_rng(0).standard_normal(n_samples)

    return (0.02*(1 + np.sin(2*np.pi*8*time))*noise
            + 0.05*np.sin(2*np.pi*1000*time))


def short_burst(n_samples):
    """A burst of 10 ms, so that there are only a few blocks with loudness"""
    signal = np.zeros(n_samples)
    signal[n_samples//2:n_samples//2 + 480] = noise_and_tone(480)

    return signal


def decay(n_samples):
    """A signal that decays below the hearing threshold"""
    time = np.arange(n_samples)/48e3

    return noise_and_tone(n_samples)*np.exp(-8*time)


# %% test_shm_kernel_same_results
@pytest.mark.parametrize("make_signal", [noise_and_tone, short_burst, decay])
@pytest.mark.parametrize("metric", [shm_tonality_ecma, shm_loudness_ecma,
                                    shm_roughness_ecma, shm_fluctuation_ecma])
def test_shm_kernel_same_results(metric, make_signal, monkeypatch):
    signal = make_signal(96000)

    monkeypatch.delenv("SHM_KERNEL", raising=False)
    results = metric(signal, 48e3, wait_bar=False)
    monkeypatch.setenv("SHM_KERNEL", "0")
    results_ref = metric(signal, 48e3, wait_bar=False)

    assert results.keys() == results_ref.keys()
    for name, value in results.items():
        assert np.array_equal(value, results_ref[name]), name


# %% test_shm_kernel_selection
def test_shm_kernel_selection(monkeypatch):
    signal = noise_and_tone(1000)
    name = "rectified_energy"

    monkeypatch.delenv("SHM_KERNEL", raising=False)
    assert shm_kernel(name, signal) is kernel.functions[name]
    assert shm_kernel("unknown") is None
    assert shm_kernel(name, signal.astype(np.float32)) is None

    # special values
    signal[10] = np.nan
    assert shm_kernel(name, signal) is None

    # switched off
    monkeypatch.setenv("SHM_KERNEL", "0")
    assert shm_kernel(name) is None


# %% test_shm_kernel_scipy_factors
@pytest.mark.parametrize("n", [16384, 65536])
def test_shm_kernel_scipy_factors(n):
    factors = kernel.scipy_factors(n)

    assert np.allclose(factors, np.exp(2j*np.pi*np.arange(n)/n), rtol=0, atol=1e-15)

    # the envelopes are the same with the factors that are read from SciPy
    analytic_blocks = kernel.functions.get("analytic_blocks")
    if analytic_blocks is None:
        pytest.skip("SciPy has another FFT")
    signal = noise_and_tone(n + 1000)
    i_blocks = np.array([0, 300, 1000])
    analytic_blocks.__self__.set_scipy_factors(factors)
    analytic = analytic_blocks(signal, i_blocks, n, 32)
    for l_block, i_start in enumerate(i_blocks):
        assert np.array_equal(analytic[l_block],
                              hilbert(signal[i_start:i_start + n])[::32])


# %% test_shm_kernel_sizes
def test_shm_kernel_sizes():
    signal = noise_and_tone(20000)

    for i_blocks in ([-1], [20000 - 16384 + 1], []):
        with pytest.raises(ValueError):
            kernel.functions["rectified_energy"](signal, np.array(i_blocks, dtype=int),
                                                 16384)
