# sottek-hearing-model-kernel

An optional compiled kernel for [sottek-hearing-model](https://github.com/mlotinga/sottek-hearing-model). If it is installed, `sottek-hearing-model` uses it automatically, and calculates the same results faster.

## How to install

```bash
pip install "git+https://github.com/mlotinga/sottek-hearing-model#subdirectory=kernel"
```

or, from a copy of the repository, `pip install ./kernel`. This needs a 64-bit Intel or AMD processor and a C++ compiler (GCC or Clang, or Microsoft Visual C++ on Windows).

A wheel that is built with `pip wheel ./kernel --no-deps` can be installed on other computers with the same operating system (for Linux: the same or a newer version), without a compiler. The same wheel is used for all versions of Python.

## Identical results

The kernel calculates each value with the same operations, in the same order, as NumPy and SciPy, so that all digits are the same. It is faster because it calculates several time blocks or critical bands at once, keeps their data in the processor cache, and leaves out values that are not used afterwards (for example, 31 of 32 samples of the envelopes).

Whether the last digits are the same also depends on the installed versions of NumPy and SciPy. When the kernel is imported, each function is compared with NumPy and SciPy (this takes about 0.04 s), and is only used if all values are equal. For Windows, SciPy is compiled with other functions for the sine and cosine than NumPy, so a few factors in its FFT have another last digit. The kernel then reads these factors from SciPy (this takes about 0.3 s). NumPy and SciPy are used instead

- for the envelopes, with SciPy 1.18 (which has another FFT),
- for signals with infinite or undefined values.

To see which functions are used:

```python
from sottek_hearing_model_kernel import functions
print(list(functions))
```

To switch the kernel off, set the environment variable `SHM_KERNEL=0`.

## Files

- `src/shm_kernel.cc`: the kernel.
- `src/pocketfft_hdronly.h`: the FFT library PocketFFT, an unchanged copy from NumPy 2.3.5 (`numpy/fft/pocketfft`).
- `sottek_hearing_model_kernel/__init__.py`: the functions for Python, and the comparison with NumPy and SciPy.

The kernel is compiled twice, once for all 64-bit x86 processors and once for those with AVX2. The version is selected when it is imported.

## Licensing

GNU General Public License v3, as for sottek-hearing-model. PocketFFT has a BSD 3-Clause license (see [LICENSE-PocketFFT.txt](LICENSE-PocketFFT.txt)).
