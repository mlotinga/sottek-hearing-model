# -*- coding: utf-8 -*-
# %% Preamble
"""
sottek_hearing_model_kernel
---------------------------

Optional compiled kernel for sottek-hearing-model. If this package is installed,
sottek-hearing-model uses it automatically, and gives the same results faster.

Each function returns exactly the same values as the NumPy or SciPy expression
in its docstring. This depends on how the installed versions of NumPy and SciPy
were compiled, so it is checked when the package is imported: 'functions' only
contains the functions that passed the check.

Requirements
------------
numpy
scipy

Attributes
----------
functions : dict
    The functions that give the same values as the installed NumPy and SciPy,
    with their names. sottek-hearing-model uses NumPy and SciPy for the others.

"""

# %% Import block
import ctypes
from functools import cache
from pathlib import Path

import numpy as np
from scipy.fft import fft
from scipy.signal import hilbert, lfilter

__all__ = ["functions"]


# %% Kernel
class Kernel:
    """The functions of one compiled library"""

    def __init__(self, name):
        library_path = next(Path(__file__).parent.glob(name + ".*"), None)
        if library_path is None:
            raise ImportError(f"The compiled library {name} is missing.")
        try:
            self.library = ctypes.CDLL(str(library_path))
        except OSError as error:
            raise ImportError(str(error)) from error
        self.large_blocks = self  # the kernel to be used for large blocks

    def call(self, name, *args):
        """Calls a function of the library, without holding the GIL"""
        c_args = []
        for arg in args:
            if isinstance(arg, np.ndarray):
                c_args.append(ctypes.c_void_p(arg.ctypes.data))
            elif isinstance(arg, float):
                c_args.append(ctypes.c_double(arg))
            else:
                c_args.append(ctypes.c_int64(arg))

        status = getattr(self.library, name)(*c_args)
        if status == 1:
            raise ValueError(f"{name} does not support these sizes.")
        if status != 0:
            raise MemoryError(f"{name} failed.")

    @staticmethod
    def check_blocks(signal, i_blocks, block_size):
        """Returns contiguous arrays, if all blocks are within the signal"""
        if (signal.dtype != np.float64 or i_blocks.size == 0 or i_blocks.min() < 0
                or i_blocks.max() + block_size > signal.size):
            raise ValueError("The blocks must be within a signal of type float64.")

        return (np.ascontiguousarray(signal),
                np.ascontiguousarray(i_blocks, dtype=np.int64))

    @staticmethod
    def check_output(output, n_rows, n_columns):
        """Raises an exception if the results cannot be written to the array"""
        if (output.dtype != np.float64 or not output.flags.f_contiguous
                or output.shape[0] < n_rows or output.shape[1] < n_columns):
            raise ValueError("The output must be a float64 array in Fortran order.")

    def filter_bands(self, b, a, signal, signal_filtered):
        """Filters a signal for several critical bands. The same as

            for z_band in range(len(b)):
                signal_filtered[:, z_band] = 2*np.real(lfilter(b[z_band], a[z_band],
                                                               signal))

        signal_filtered must be in Fortran order.
        """
        b, a = np.array(b, dtype=complex), np.array(a, dtype=complex)
        b = np.pad(b, ((0, 0), (0, a.shape[1] - b.shape[1])))
        self.check_output(signal_filtered, signal.size, len(b))
        self.call("shm_filter_bands", b, a, len(b), a.shape[1] - 1,
                  np.ascontiguousarray(signal, dtype=np.float64), signal.size,
                  signal_filtered)

    def rectified_energy(self, signal, i_blocks, block_size):
        """Returns the energy of the half-wave rectified blocks. The same as

            np.array([np.cumsum(np.maximum(signal[i:i + block_size], 0)**2)[-1]
                      for i in i_blocks])
        """
        signal, i_blocks = self.check_blocks(signal, i_blocks, block_size)
        energy = np.empty(i_blocks.size)
        self.call("shm_rectified_energy", signal, i_blocks, i_blocks.size,
                  block_size, energy)
        return energy

    def analytic_blocks(self, signal, i_blocks, block_size, step):
        """Returns every step-th sample of the analytic signal of each block. The
        same as

            np.array([hilbert(signal[i:i + block_size])[::step] for i in i_blocks])
        """
        signal, i_blocks = self.check_blocks(signal, i_blocks, block_size)
        analytic = np.empty((i_blocks.size, block_size//step), dtype=complex)
        self.for_block_size(block_size).call("shm_analytic_blocks", signal, i_blocks,
                                             i_blocks.size, block_size, step, analytic)
        return analytic

    def for_block_size(self, block_size):
        """Returns the kernel that analytic_blocks uses for this block size"""
        return self if block_size <= 16384 else self.large_blocks

    def set_scipy_factors(self, factors):
        """Sets the factors of the FFT in analytic_blocks (see scipy_factors)"""
        self.for_block_size(factors.size).call("shm_set_scipy_factors", factors,
                                               factors.size)

    def block_spectra(self, signal, i_blocks, block_size):
        """Returns the spectra of the blocks, padded to twice the length. The
        same as

            np.array([np.fft.rfft(signal[i:i + block_size], n=2*block_size)
                      for i in i_blocks])
        """
        signal, i_blocks = self.check_blocks(signal, i_blocks, block_size)
        spectra = np.empty((i_blocks.size, block_size + 1), dtype=complex)
        self.call("shm_block_spectra", signal, i_blocks, i_blocks.size, block_size,
                  spectra)
        return spectra

    def normalised_acf(self, power, signal, i_blocks, scale, epsilon, n_lags, acf,
                       l_blocks):
        """Calculates the normalised and scaled autocorrelation functions from the
        power spectra of the blocks. The same as

            for l, i in enumerate(i_blocks):
                sq = signal[i:i + block_size]**2
                forward = np.cumsum(sq)[::-1][0:n_lags]
                reverse = np.cumsum(sq[::-1])[::-1][0:n_lags]
                acf[0:n_lags, l_blocks[l]] = (np.fft.irfft(power[l])[0:n_lags]
                                              / (np.sqrt(reverse*forward) + epsilon)
                                              * scale[l])

        acf must be in Fortran order.
        """
        block_size = power.shape[1] - 1
        signal, i_blocks = self.check_blocks(signal, i_blocks, block_size)
        self.check_output(acf, n_lags, l_blocks.max() + 1)
        if not (len(power) == scale.size == l_blocks.size == i_blocks.size
                and 0 < n_lags <= block_size and l_blocks.min() >= 0):
            raise ValueError("The sizes of the arrays are different.")
        self.call("shm_normalised_acf", np.ascontiguousarray(power, dtype=complex),
                  signal, i_blocks, np.ascontiguousarray(scale, dtype=np.float64),
                  i_blocks.size, block_size, n_lags, float(epsilon),
                  np.ascontiguousarray(l_blocks, dtype=np.int64), acf.shape[0], acf)

    def spectrum_peaks(self, signals, n_zeros, n_fft, max_peaks=64):
        """Returns the bins in which the magnitude spectrum of each signal can be
        the maximum, or can be equal to it after rounding to 8 decimal places.
        The spectra are the same as

            np.fft.fft(np.pad(signals.astype(complex), ((n_zeros, 0), (0, 0))),
                       n=n_fft, axis=0)

        Returns the index of the signal, the index of the bin, and the value of
        the spectrum for each of them. Nothing is returned for signals with more
        than max_peaks bins, and for signals that are zero.
        """
        signals = np.asfortranarray(signals, dtype=np.float64)
        i_signals = np.flatnonzero(np.any(signals, axis=0))
        n_peaks = np.empty(i_signals.size, dtype=np.int64)
        k_peaks = np.empty((i_signals.size, max_peaks), dtype=np.int64)
        peaks = np.empty((i_signals.size, max_peaks), dtype=complex)
        self.call("shm_spectrum_peaks", signals, signals.shape[0],
                  i_signals.astype(np.int64), i_signals.size, n_zeros,
                  signals.shape[0], n_fft, max_peaks, n_peaks, k_peaks, peaks)
        found = np.arange(max_peaks) < n_peaks[:, np.newaxis]

        return i_signals[np.nonzero(found)[0]], k_peaks[found], peaks[found]


# %% scipy_factors
@cache
def scipy_factors(n):
    """Returns the factors exp(2j*pi*k/n), with k = 0, 1... n - 1, that the FFT of
    SciPy uses for the length n (16384 or 65536).

    The last digits of a few factors depend on the functions for the sine and
    cosine with which SciPy was compiled. For Windows, these are not the same as
    for NumPy. PocketFFT multiplies two tables to get the factors, with the
    values for k = 0, 1... m - 1, and for k = 0, m, 2*m... n/2. These values are
    in the spectra of unit impulses, without any rounding.
    """
    def table_value(k, n):
        if n == 65536 and k % 4 == 0 and (k < 512 or k % 512 == 0):
            # (faster, and the same value: k/4 is in the tables for this length)
            return table_value(k//4, 16384)
        # (an impulse that only the first pass of the FFT multiplies by a factor)
        k_bin = 4 if n == 16384 and k >= 2048 else 1
        impulse = np.zeros(n, dtype=complex)
        impulse[k//k_bin] = 1
        return np.conj(fft(impulse)[k_bin])

    m = int(np.sqrt(n))
    table_1 = np.array([1] + [table_value(k, n) for k in range(1, m)])
    table_2 = np.array([1] + [table_value(k, n) for k in range(m, n//2, m)] + [-1])

    k = np.arange(n)
    k_half = np.minimum(k, n - k)  # (the others are the conjugate values)
    x, y = table_1[k_half % m], table_2[k_half//m]
    factors = np.empty(n, dtype=complex)
    factors.real = x.real*y.real - x.imag*y.imag
    factors.imag = np.where(k == k_half, 1, -1)*(x.real*y.imag + x.imag*y.real)

    return factors


# %% Checks
def check_filter_bands(kernel, rng):
    signal = rng.standard_normal(2000)
    a = np.array([np.poly(np.full(5, 0.98*np.exp(0.1j*z))) for z in range(1, 8)])
    b = rng.standard_normal((7, 5)) + 1j*rng.standard_normal((7, 5))
    signal_filtered = np.empty((signal.size, 7), order="F")
    kernel.filter_bands(b, a, signal, signal_filtered)

    return np.array_equal(signal_filtered.T,
                          [2*np.real(lfilter(b_m, a_m, signal))
                           for b_m, a_m in zip(b, a)])


def check_rectified_energy(kernel, rng):
    signal = rng.standard_normal(3000)
    i_blocks = np.arange(5)*400

    return np.array_equal(kernel.rectified_energy(signal, i_blocks, 1024),
                          [np.cumsum(np.maximum(signal[i:i + 1024], 0)**2)[-1]
                           for i in i_blocks])


def check_analytic_blocks(kernel, rng):
    signal = rng.standard_normal(65536 + 2000)
    i_blocks = np.arange(3)*1000

    for n in (16384, 65536):
        analytic = hilbert([signal[i:i + n] for i in i_blocks])[:, ::32]
        if not np.array_equal(kernel.analytic_blocks(signal, i_blocks, n, 32),
                              analytic):
            kernel.set_scipy_factors(scipy_factors(n))
            if not np.array_equal(kernel.analytic_blocks(signal, i_blocks, n, 32),
                                  analytic):
                return False

    return True


def check_acf(kernel, rng):
    signal = np.maximum(rng.standard_normal(8192 + 2000), 0)
    i_blocks = np.arange(3)*1000
    scale = np.array([0.5, 1.5, 2.5])

    for n in (1024, 2048, 4096, 8192):
        blocks = np.array([signal[i:i + n] for i in i_blocks])
        spectra = np.fft.rfft(blocks, n=2*n)
        if not np.array_equal(kernel.block_spectra(signal, i_blocks, n), spectra):
            return False

        power = spectra*np.conj(spectra)
        forward = np.cumsum(blocks**2, axis=1)[:, ::-1]
        reverse = np.cumsum(blocks[:, ::-1]**2, axis=1)[:, ::-1]
        acf_ref = (np.fft.irfft(power)[:, 0:n]/(np.sqrt(reverse*forward) + 1e-12)
                   * scale[:, np.newaxis])
        acf = np.zeros((n, 3), order="F")
        kernel.normalised_acf(power, signal, i_blocks, scale, 1e-12, 3*n//4, acf,
                              np.arange(3))
        if not np.array_equal(acf[0:3*n//4].T, acf_ref[:, 0:3*n//4]):
            return False

    return True


def check_spectrum_peaks(kernel, rng):
    for n_zeros, n_samples in ((100, 300), (800, 5000)):
        signals = np.cumsum(rng.standard_normal((n_samples, 6)), axis=0)
        spectra = np.fft.fft(np.pad(signals.T.astype(complex), ((0, 0), (n_zeros, 0))),
                             n=16384)
        mag = np.abs(spectra)
        i_signal, k, peaks = kernel.spectrum_peaks(signals, n_zeros, 16384)
        near = mag >= mag.max(axis=1, keepdims=True)*(1 - 1e-9)
        if not (np.array_equal(peaks, spectra[i_signal, k])
                and np.count_nonzero(near[i_signal, k]) == np.count_nonzero(near)):
            return False

    return True


def select_functions():
    """Returns the functions that give the same values as NumPy and SciPy"""
    kernels = [Kernel("shm_kernel")]
    if kernels[0].library.shm_cpu_has_avx2():
        kernels.insert(0, Kernel("shm_kernel_avx2"))
        # (four large blocks at once do not fit in the processor cache)
        kernels[0].large_blocks = kernels[1]

    selected = {}
    for check, names in ((check_filter_bands, ["filter_bands"]),
                         (check_rectified_energy, ["rectified_energy"]),
                         (check_analytic_blocks, ["analytic_blocks"]),
                         (check_acf, ["block_spectra", "normalised_acf"]),
                         (check_spectrum_peaks, ["spectrum_peaks"])):
        for kernel in kernels:
            if check(kernel, np.random.default_rng(0)):
                selected.update({name: getattr(kernel, name) for name in names})
                break

    return selected


functions = select_functions()
