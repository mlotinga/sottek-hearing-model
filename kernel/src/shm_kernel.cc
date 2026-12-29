// shm_kernel.cc
// -------------
// Compiled versions of the most time-consuming steps of sottek-hearing-model.
//
// Every value that is returned is calculated with the same operations, in the
// same order, as in NumPy and SciPy, so it has the same last digits. The FFTs
// are those of PocketFFT (pocketfft_hdronly.h is an unchanged copy from NumPy
// 2.3.5), and the filter is that of scipy.signal.lfilter. The functions are
// faster because
//   - several blocks (or critical bands) are calculated at once, one in each
//     lane of the vector registers,
//   - the data of these blocks stay in the processor cache until the result is
//     complete,
//   - values that are not used afterwards are not calculated.
//
// The compiler must not change the rounding: no -ffast-math, and no fused
// multiply-add (see CMakeLists.txt).

// (the standard headers come first, because of the #define below)
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#pragma fp_contract(off)
#endif

// The single passes of a transform are private in PocketFFT, but are needed to
// leave out some of them.
#define POCKETFFT_NO_MULTITHREADING
#define private public
#include "pocketfft_hdronly.h"
#undef private

namespace {

using pocketfft::detail::arr;
using pocketfft::detail::cfftp;
using pocketfft::detail::cmplx;
using pocketfft::detail::rfftp;

// ---------------------------------------------------------------------------
// Vector registers
// ---------------------------------------------------------------------------

#if defined(__AVX2__)
constexpr size_t n_lanes = 4;
typedef __m256d Register;
#define SHM_SIMD(name) _mm256_##name##_pd
#else
constexpr size_t n_lanes = 2;
typedef __m128d Register;
#define SHM_SIMD(name) _mm_##name##_pd
#endif

// One double in each lane, with the operators that PocketFFT needs
struct Lanes {
    double value[n_lanes];
    Lanes() = default;
    Lanes(double a) { SHM_SIMD(storeu)(value, SHM_SIMD(set1)(a)); }
    Lanes(Register a) { SHM_SIMD(storeu)(value, a); }
    operator Register() const { return SHM_SIMD(loadu)(value); }
    double &operator[](size_t v) { return value[v]; }
    double operator[](size_t v) const { return value[v]; }
    Lanes operator-() const { return SHM_SIMD(xor)(*this, SHM_SIMD(set1)(-0.0)); }
    Lanes &operator+=(Lanes a) { return *this = SHM_SIMD(add)(*this, a); }
    Lanes &operator-=(Lanes a) { return *this = SHM_SIMD(sub)(*this, a); }
    Lanes &operator*=(Lanes a) { return *this = SHM_SIMD(mul)(*this, a); }
};
inline Lanes operator+(Lanes a, Lanes b) { return SHM_SIMD(add)(a, b); }
inline Lanes operator-(Lanes a, Lanes b) { return SHM_SIMD(sub)(a, b); }
inline Lanes operator*(Lanes a, Lanes b) { return SHM_SIMD(mul)(a, b); }
inline Lanes operator/(Lanes a, Lanes b) { return SHM_SIMD(div)(a, b); }
inline Lanes operator*(Lanes a, double b) { return a*Lanes(b); }
inline Lanes operator*(double a, Lanes b) { return Lanes(a)*b; }
inline Lanes larger(Lanes a, Lanes b) { return SHM_SIMD(max)(a, b); }
inline Lanes square_root(Lanes a) { return SHM_SIMD(sqrt)(a); }

typedef cmplx<Lanes> ComplexLanes;

// ---------------------------------------------------------------------------
// Memory and FFT plans, kept for the next call from the same thread
// ---------------------------------------------------------------------------

template<class T, int id = 0> T *workspace(size_t size)
{
    thread_local arr<T> memory;
    if (memory.size() < size) memory.resize(size);
    return memory.data();
}

// The factors exp(2j*pi*k/n) of the FFT of SciPy, if they are not the same as
// here. For Windows, SciPy is compiled with other functions for the sine and
// cosine than NumPy and this kernel, so the last digit of a few factors differs.
typedef std::vector<cmplx<double>> Factors;
std::map<size_t, Factors> scipy_factors;

void set_factors(cfftp<double> &plan, const Factors &factors)
{
    size_t l1 = 1;
    for (auto &pass : plan.fact) {
        const size_t ido = plan.length/(l1*pass.fct);
        for (size_t j = 1; j < pass.fct; ++j)
            for (size_t i = 1; i < ido; ++i)
                pass.tw[(j - 1)*(ido - 1) + i - 1] = factors[j*l1*i];
        l1 *= pass.fct;
    }
}

void set_factors(rfftp<double> &plan, const Factors &factors)
{
    size_t l1 = 1;
    for (auto &pass : plan.fact) {
        const size_t ido = plan.length/(l1*pass.fct);
        for (size_t j = 1; j < pass.fct; ++j)
            for (size_t i = 1; i <= (ido - 1)/2; ++i) {
                pass.tw[(j - 1)*(ido - 1) + 2*i - 2] = factors[j*l1*i].r;
                pass.tw[(j - 1)*(ido - 1) + 2*i - 1] = factors[j*l1*i].i;
            }
        l1 *= pass.fct;
    }
}

template<class Plan, bool as_scipy> std::map<size_t, std::unique_ptr<Plan>> &plans()
{
    thread_local std::map<size_t, std::unique_ptr<Plan>> plans_of_thread;
    return plans_of_thread;
}

template<class Plan, bool as_scipy = false> const Plan &get_plan(size_t n)
{
    auto &plan = plans<Plan, as_scipy>()[n];
    if (!plan) {
        std::unique_ptr<Plan> new_plan(new Plan(n));
        const auto factors = scipy_factors.find(n);
        if (as_scipy && factors != scipy_factors.end())
            set_factors(*new_plan, factors->second);
        plan = std::move(new_plan);
    }
    return *plan;
}

// Copies (up to) n_lanes signals into the lanes. Unused lanes repeat the first.
inline void load_lanes(const double *const *signals, size_t n, Lanes *out)
{
    for (size_t i = 0; i < n; ++i)
        for (size_t v = 0; v < n_lanes; ++v) out[i][v] = signals[v][i];
}

// ---------------------------------------------------------------------------
// Complex FFT, in parts
// ---------------------------------------------------------------------------

typedef cfftp<double> ComplexPlan;

inline bool is_power_of_two(size_t n) { return n > 0 && (n & (n - 1)) == 0; }

template<bool forward>
void fft_pass(const ComplexPlan &plan, size_t i_pass, size_t ido, size_t l1,
              const ComplexLanes *in, ComplexLanes *out)
{
    const auto &factor = plan.fact[i_pass];
    if (factor.fct == 8) plan.pass8<forward>(ido, l1, in, out, factor.tw);
    else if (factor.fct == 4) plan.pass4<forward>(ido, l1, in, out, factor.tw);
    else plan.pass2<forward>(ido, l1, in, out, factor.tw);
}

// The first pass of a transform with factor f leaves f independent transforms,
// for the outputs k = 0, f, 2f..., k = 1, f + 1, 2f + 1... and so on. PocketFFT
// calculates each pass for all of them. Here, they are completed one after the
// other, until they fit in the cache, and only if they are needed.
//
// in[0:n] is the input of the transform for the outputs k_first + k_step*i.
// needed(k_first, k_step) tells whether any of them is used, and
// use(out, n, k_first, k_step) takes the results.
template<bool forward, class Needed, class Use>
void fft_depth_first(const ComplexPlan &plan, size_t i_pass, size_t n,
                     ComplexLanes *in, ComplexLanes *work,
                     size_t k_first, size_t k_step,
                     const Needed &needed, Use &use)
{
    const size_t n_pass = plan.fact.size();
    if (n <= 512 || i_pass + 1 == n_pass) {
        for (size_t l1 = 1; i_pass < n_pass; ++i_pass) {
            const size_t factor = plan.fact[i_pass].fct;
            fft_pass<forward>(plan, i_pass, n/(l1*factor), l1, in, work);
            std::swap(in, work);
            l1 *= factor;
        }
        use(in, n, k_first, k_step);
        return;
    }
    const size_t factor = plan.fact[i_pass].fct;
    const size_t n_part = n/factor;
    fft_pass<forward>(plan, i_pass, n_part, 1, in, work);
    for (size_t j = 0; j < factor; ++j)
        if (needed(k_first + j*k_step, factor*k_step))
            fft_depth_first<forward>(plan, i_pass + 1, n_part,
                                     work + j*n_part, in + j*n_part,
                                     k_first + j*k_step, factor*k_step,
                                     needed, use);
}

// ---------------------------------------------------------------------------
// Largest values of spectra
// ---------------------------------------------------------------------------

// Collects the bins of a spectrum in which the magnitude can be the maximum, or
// can be equal to it after rounding to 8 decimal places
struct SpectrumPeaks {
    struct Bin { double power, re, im; size_t k; };
    std::vector<Bin> bins[n_lanes];
    double max_power[n_lanes];
    double limit[n_lanes];

    void start(size_t n_used)
    {
        for (size_t v = 0; v < n_lanes; ++v) {
            bins[v].clear();
            max_power[v] = 0;
            limit[v] = v < n_used ? 0 : HUGE_VAL;
        }
    }

    // (much wider than needed for the rounding errors)
    static double limit_for(double power)
    {
        return power*(1 - 1e-7) - 2e-7*std::sqrt(power) - 1e-14;
    }

    void operator()(const ComplexLanes *spectrum, size_t n, size_t k_first,
                    size_t k_step)
    {
        constexpr size_t n_group = 32;
        Lanes power[n_group];
        for (size_t i_start = 0; i_start < n; i_start += n_group) {
            const ComplexLanes *group = spectrum + i_start;
            const size_t n_bins = std::min(n_group, n - i_start);
            Lanes group_max = Lanes{};
            for (size_t i = 0; i < n_bins; ++i) {
                power[i] = group[i].r*group[i].r + group[i].i*group[i].i;
                group_max = larger(power[i], group_max);
            }
            for (size_t v = 0; v < n_lanes; ++v) {
                if (!(group_max[v] >= limit[v])) continue;
                if (group_max[v] > max_power[v]) {
                    max_power[v] = group_max[v];
                    limit[v] = limit_for(max_power[v]);
                }
                for (size_t i = 0; i < n_bins; ++i)
                    if (power[i][v] >= limit[v])
                        bins[v].push_back({power[i][v], group[i].r[v],
                                           group[i].i[v],
                                           k_first + k_step*(i_start + i)});
            }
        }
    }

    // whether there is a peak in the bins j, j + factor, j + 2*factor...
    bool found_in(size_t j, size_t factor) const
    {
        for (size_t v = 0; v < n_lanes; ++v)
            for (const Bin &bin : bins[v])
                if (bin.k % factor == j && bin.power >= limit[v]) return true;
        return false;
    }
};

bool spectrum_peaks(const double *signals, size_t signal_step,
                    const int64_t *i_signals, size_t n_signals,
                    size_t n_zeros, size_t n_samples, size_t n_fft,
                    size_t max_peaks, int64_t *n_peaks, int64_t *k_peaks,
                    double *peaks)
{
    if (!is_power_of_two(n_fft) || n_fft < 64 || n_zeros + n_samples > n_fft)
        return false;

    const ComplexPlan &plan = get_plan<ComplexPlan>(n_fft);
    const size_t factor = plan.fact[0].fct;
    const size_t n_part = n_fft/factor;
    // whether only the first input of each butterfly in the first pass is used
    const bool short_signals = n_zeros + n_samples <= n_part;

    Lanes *signal = workspace<Lanes, 0>(n_samples);
    ComplexLanes *in = workspace<ComplexLanes, 0>(n_fft);
    ComplexLanes *work = workspace<ComplexLanes, 1>(n_fft);
    const auto all = [](size_t, size_t) { return true; };
    thread_local SpectrumPeaks found;

    for (size_t s = 0; s < n_signals; s += n_lanes) {
        const size_t n_used = std::min(n_lanes, n_signals - s);
        const double *source[n_lanes];
        for (size_t v = 0; v < n_lanes; ++v)
            source[v] = signals + i_signals[s + (v < n_used ? v : 0)]*signal_step;
        load_lanes(source, n_samples, signal);
        found.start(n_used);

        if (!short_signals) {
            std::fill_n(in, n_fft, ComplexLanes(Lanes{}, Lanes{}));
            for (size_t i = 0; i < n_samples; ++i) in[n_zeros + i].r = signal[i];
            fft_pass<true>(plan, 0, n_part, 1, in, work);
        }

        // Calculates the bins j, j + factor, j + 2*factor...
        const auto transform_part = [&](size_t j) {
            ComplexLanes *part_in = work + j*n_part, *part_work = in + j*n_part;
            if (short_signals) {
                part_in = in;
                part_work = work;
                std::fill_n(in, n_part, ComplexLanes(Lanes{}, Lanes{}));
                for (size_t i = 0; i < n_samples; ++i) {
                    const size_t i_in = n_zeros + i;
                    if (j == 0 || i_in == 0) {
                        in[i_in].r = signal[i];
                    } else {
                        const auto &twiddle =
                            plan.fact[0].tw[(j - 1)*(n_part - 1) + i_in - 1];
                        in[i_in].r = signal[i]*twiddle.r;
                        in[i_in].i = -(signal[i]*twiddle.i);
                    }
                }
            }
            fft_depth_first<true>(plan, 1, n_part, part_in, part_work, j, factor,
                                  all, found);
        };

        // The spectrum of a real signal is symmetric, except for the last
        // digits: the bins in part factor - j have the same peaks as those in
        // part j, and are only needed if there are any.
        for (size_t j = 0; j <= factor/2; ++j) transform_part(j);
        for (size_t j = 1; j < factor - factor/2; ++j)
            if (found.found_in(j, factor)) transform_part(factor - j);

        for (size_t v = 0; v < n_used; ++v) {
            int64_t *k_out = k_peaks + (s + v)*max_peaks;
            double *out = peaks + 2*(s + v)*max_peaks;
            size_t n = 0;
            for (const auto &bin : found.bins[v]) {
                if (!(bin.power >= found.limit[v])) continue;
                if (n < max_peaks) {
                    k_out[n] = int64_t(bin.k);
                    out[2*n] = bin.re;
                    out[2*n + 1] = bin.im;
                }
                ++n;
            }
            n_peaks[s + v] = n <= max_peaks ? int64_t(n) : 0;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Analytic signal (Hilbert transform)
// ---------------------------------------------------------------------------

// Takes the samples that are retained, for each lane
struct RetainedSamples {
    double *out;
    size_t n_out, step, n_used;
    double scale;

    void operator()(const ComplexLanes *samples, size_t n, size_t k_first,
                    size_t k_step)
    {
        for (size_t i = 0; i < n; ++i) {
            const size_t k = k_first + k_step*i;
            if (k % step != 0) continue;
            const Lanes re = samples[i].r*scale, im = samples[i].i*scale;
            for (size_t v = 0; v < n_used; ++v) {
                out[2*(v*n_out + k/step)] = re[v];
                out[2*(v*n_out + k/step) + 1] = im[v];
            }
        }
    }
};

bool analytic_blocks(const double *signal, const int64_t *i_blocks,
                     size_t n_blocks, size_t block_size, size_t step, double *out)
{
    if (!is_power_of_two(block_size) || !is_power_of_two(step)
            || block_size < 64 || step > block_size)
        return false;

    const ComplexPlan &plan = get_plan<ComplexPlan, true>(block_size);
    const auto &real_plan = get_plan<rfftp<double>, true>(block_size);
    const size_t n_out = block_size/step;
    const size_t half = block_size/2;
    // (k_first, k_first + k_step... includes a multiple of step)
    const auto needed = [step](size_t k_first, size_t k_step) {
        return k_first % std::min(k_step, step) == 0;
    };

    Lanes *spectrum = workspace<Lanes, 0>(block_size);
    ComplexLanes *part = workspace<ComplexLanes, 0>(half);
    ComplexLanes *work = workspace<ComplexLanes, 1>(half);

    for (size_t b = 0; b < n_blocks; b += n_lanes) {
        const size_t n_used = std::min(n_lanes, n_blocks - b);
        const double *source[n_lanes];
        for (size_t v = 0; v < n_lanes; ++v)
            source[v] = signal + i_blocks[b + (v < n_used ? v : 0)];
        load_lanes(source, block_size, spectrum);
        real_plan.exec(spectrum, 1.0, true);

        // Spectrum of the analytic signal: twice the values for the positive
        // frequencies, and zero for the negative frequencies
        const auto analytic = [&](size_t k) {
            if (k == 0) return ComplexLanes(spectrum[0], Lanes{});
            return ComplexLanes(spectrum[2*k - 1]*2.0, spectrum[2*k]*2.0);
        };
        const ComplexLanes nyquist(spectrum[block_size - 1], Lanes{});

        // In the first pass, only the first output of each butterfly is needed,
        // and the second half of the inputs is zero (except for one value)
        const size_t factor = plan.fact[0].fct;
        const size_t n_first = block_size/factor;
        for (size_t i = 0; i < n_first; ++i) {
            const ComplexLanes x0 = i == 0 ? analytic(0) + nyquist : analytic(i);
            if (factor == 8)
                part[i] = ((x0 + analytic(i + 2*n_first))
                           + (analytic(i + n_first) + analytic(i + 3*n_first)));
            else if (factor == 4)
                part[i] = x0 + analytic(i + n_first);
            else
                part[i] = x0;
        }

        // The same in the next passes, as long as step is a multiple
        size_t i_pass = 1, n = n_first, k_step = factor;
        while (i_pass + 1 < plan.fact.size() && plan.fact[i_pass].fct == 8
               && step % (8*k_step) == 0) {
            n /= 8;
            for (size_t i = 0; i < n; ++i) {
                const ComplexLanes *x = part + i;
                part[i] = (((x[0] + x[4*n]) + (x[2*n] + x[6*n]))
                           + ((x[n] + x[5*n]) + (x[3*n] + x[7*n])));
            }
            k_step *= 8;
            ++i_pass;
        }

        RetainedSamples retained{out + 2*b*n_out, n_out, step, n_used,
                                 1.0/double(block_size)};
        fft_depth_first<false>(plan, i_pass, n, part, work, 0, k_step, needed,
                               retained);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Autocorrelation function
// ---------------------------------------------------------------------------

void block_spectra(const double *signal, const int64_t *i_blocks, size_t n_blocks,
                   size_t block_size, double *out)
{
    const size_t n_fft = 2*block_size;
    const auto &plan = get_plan<rfftp<double>>(n_fft);
    Lanes *data = workspace<Lanes, 0>(n_fft);

    for (size_t b = 0; b < n_blocks; b += n_lanes) {
        const size_t n_used = std::min(n_lanes, n_blocks - b);
        const double *source[n_lanes];
        for (size_t v = 0; v < n_lanes; ++v)
            source[v] = signal + i_blocks[b + (v < n_used ? v : 0)];
        load_lanes(source, block_size, data);
        std::fill_n(data + block_size, block_size, Lanes{});
        plan.exec(data, 1.0, true);

        for (size_t v = 0; v < n_used; ++v) {
            double *spectrum = out + 2*(b + v)*(block_size + 1);
            spectrum[0] = data[0][v];
            spectrum[1] = 0;
            for (size_t i = 1; i < n_fft; ++i) spectrum[i + 1] = data[i][v];
            spectrum[n_fft + 1] = 0;
        }
    }
}

void normalised_acf(const double *power_spectra, const double *signal,
                    const int64_t *i_blocks, const double *scale,
                    size_t n_blocks, size_t block_size, size_t n_lags,
                    double epsilon, const int64_t *i_out, size_t out_step,
                    double *out)
{
    const size_t n_fft = 2*block_size;
    const size_t n_all = block_size - n_lags + 1;  // samples used for all lags
    const auto &plan = get_plan<rfftp<double>>(n_fft);
    Lanes *acf = workspace<Lanes, 0>(n_fft);
    Lanes *samples = workspace<Lanes, 1>(block_size);
    Lanes *first_sum = workspace<Lanes, 2>(n_lags);

    for (size_t b = 0; b < n_blocks; b += n_lanes) {
        const size_t n_used = std::min(n_lanes, n_blocks - b);
        const double *source[n_lanes], *power[n_lanes];
        Lanes block_scale;
        for (size_t v = 0; v < n_lanes; ++v) {
            const size_t i = b + (v < n_used ? v : 0);
            source[v] = signal + i_blocks[i];
            power[v] = power_spectra + 2*i*(block_size + 1);
            block_scale[v] = scale[i];
        }

        for (size_t v = 0; v < n_lanes; ++v) acf[0][v] = power[v][0];
        for (size_t i = 1; i < n_fft; ++i)
            for (size_t v = 0; v < n_lanes; ++v) acf[i][v] = power[v][i + 1];
        plan.exec(acf, 1.0/double(n_fft), false);

        // sums of the squares of the first and of the last block_size - lag
        // samples
        load_lanes(source, block_size, samples);
        Lanes sum = Lanes{};
        for (size_t i = 0; i < block_size; ++i) {
            sum += samples[i]*samples[i];
            if (i + 1 >= n_all) first_sum[block_size - 1 - i] = sum;
        }
        sum = Lanes{};
        for (size_t i = 0; i < n_all - 1; ++i) {
            const Lanes sample = samples[block_size - 1 - i];
            sum += sample*sample;
        }
        for (size_t lag = n_lags; lag-- > 0;) {
            const Lanes sample = samples[lag];
            sum += sample*sample;
            const Lanes norm = square_root(sum*first_sum[lag]) + (Lanes{} + epsilon);
            acf[lag] = acf[lag]/norm*block_scale;
        }

        for (size_t v = 0; v < n_used; ++v) {
            double *block_out = out + i_out[b + v]*out_step;
            for (size_t lag = 0; lag < n_lags; ++lag) block_out[lag] = acf[lag][v];
        }
    }
}

// ---------------------------------------------------------------------------
// Filter bank, and energy of the blocks
// ---------------------------------------------------------------------------

// Direct form II transposed, with complex coefficients and a real input
void filter_bands(const double *b, const double *a, size_t n_bands, size_t order,
                  const double *signal, size_t n_samples, double *out)
{
    constexpr size_t max_order = 8, n_group = 1024;
    const size_t n_coeffs = order + 1;
    Lanes *group = workspace<Lanes, 0>(n_group);

    for (size_t z = 0; z < n_bands; z += n_lanes) {
        const size_t n_used = std::min(n_lanes, n_bands - z);
        Lanes b_re[max_order + 1], b_im[max_order + 1];
        Lanes a_re[max_order + 1], a_im[max_order + 1];
        Lanes z_re[max_order + 1], z_im[max_order + 1];
        for (size_t j = 0; j < n_coeffs; ++j) {
            z_re[j] = z_im[j] = Lanes{};
            for (size_t v = 0; v < n_lanes; ++v) {
                const size_t i = 2*((z + (v < n_used ? v : 0))*n_coeffs + j);
                b_re[j][v] = b[i];
                b_im[j][v] = b[i + 1];
                a_re[j][v] = a[i];
                a_im[j][v] = a[i + 1];
            }
        }

        for (size_t i_start = 0; i_start < n_samples; i_start += n_group) {
            const size_t n = std::min(n_group, n_samples - i_start);
            for (size_t i = 0; i < n; ++i) {
                const double x_re = signal[i_start + i], x_im = 0;
                const Lanes y_re = z_re[0] + (b_re[0]*x_re - b_im[0]*x_im);
                const Lanes y_im = z_im[0] + (b_re[0]*x_im + b_im[0]*x_re);
                for (size_t j = 1; j < order; ++j) {
                    z_re[j - 1] = (z_re[j] + (b_re[j]*x_re - b_im[j]*x_im)
                                   - (a_re[j]*y_re - a_im[j]*y_im));
                    z_im[j - 1] = (z_im[j] + (b_re[j]*x_im + b_im[j]*x_re)
                                   - (a_re[j]*y_im + a_im[j]*y_re));
                }
                z_re[order - 1] = ((b_re[order]*x_re - b_im[order]*x_im)
                                   - (a_re[order]*y_re - a_im[order]*y_im));
                z_im[order - 1] = ((b_re[order]*x_im + b_im[order]*x_re)
                                   - (a_re[order]*y_im + a_im[order]*y_re));
                group[i] = y_re*2.0;
            }
            for (size_t v = 0; v < n_used; ++v) {
                double *band = out + (z + v)*n_samples + i_start;
                for (size_t i = 0; i < n; ++i) band[i] = group[i][v];
            }
        }
    }
}

// Sums of the squares of the positive samples, added one after the other
void rectified_energy(const double *signal, const int64_t *i_blocks,
                      size_t n_blocks, size_t block_size, double *out)
{
    for (size_t b = 0; b < n_blocks; b += n_lanes) {
        const size_t n_used = std::min(n_lanes, n_blocks - b);
        const double *source[n_lanes];
        for (size_t v = 0; v < n_lanes; ++v)
            source[v] = signal + i_blocks[b + (v < n_used ? v : 0)];
        Lanes sum = Lanes{};
        for (size_t i = 0; i < block_size; ++i) {
            Lanes sample;
            for (size_t v = 0; v < n_lanes; ++v) sample[v] = source[v][i];
            sample = larger(sample, Lanes{});
            sum += sample*sample;
        }
        for (size_t v = 0; v < n_used; ++v) out[b + v] = sum[v];
    }
}

// Returns 0 if f was successful, 1 if it does not support the sizes, and 2 after
// an error (no memory)
template<class F> int status_of(F f)
{
    try {
        return f() ? 0 : 1;
    } catch (...) {
        return 2;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Interface for Python (see sottek_hearing_model_kernel/__init__.py). All
// arrays are contiguous, and complex values are pairs of doubles.
// ---------------------------------------------------------------------------

#if defined(_WIN32)
#define SHM_API extern "C" __declspec(dllexport)
#else
#define SHM_API extern "C" __attribute__((visibility("default")))
#endif

SHM_API int shm_cpu_has_avx2()
{
#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return 0;
    __cpuid(info, 1);
    const int avx = 3 << 27;  // the processor has AVX, and the system uses it
    if ((info[2] & avx) != avx || (_xgetbv(0) & 6) != 6) return 0;
    __cpuidex(info, 7, 0);
    return (info[1] >> 5) & 1;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#endif
}

SHM_API int shm_lanes() { return int(n_lanes); }

SHM_API int shm_spectrum_peaks(const double *signals, int64_t signal_step,
                               const int64_t *i_signals, int64_t n_signals,
                               int64_t n_zeros, int64_t n_samples, int64_t n_fft,
                               int64_t max_peaks, int64_t *n_peaks,
                               int64_t *k_peaks, double *peaks)
{
    return status_of([=] {
        return spectrum_peaks(signals, signal_step, i_signals, n_signals, n_zeros,
                              n_samples, n_fft, max_peaks, n_peaks, k_peaks, peaks);
    });
}

// To be called before the first use in other threads
SHM_API int shm_set_scipy_factors(const double *factors, int64_t n)
{
    return status_of([=] {
        const auto *first = reinterpret_cast<const cmplx<double> *>(factors);
        scipy_factors[n] = Factors(first, first + n);
        plans<ComplexPlan, true>().erase(n);
        plans<rfftp<double>, true>().erase(n);
        return true;
    });
}

SHM_API int shm_analytic_blocks(const double *signal, const int64_t *i_blocks,
                                int64_t n_blocks, int64_t block_size,
                                int64_t step, double *out)
{
    return status_of([=] {
        return analytic_blocks(signal, i_blocks, n_blocks, block_size, step, out);
    });
}

SHM_API int shm_block_spectra(const double *signal, const int64_t *i_blocks,
                              int64_t n_blocks, int64_t block_size, double *out)
{
    return status_of([=] {
        block_spectra(signal, i_blocks, n_blocks, block_size, out);
        return true;
    });
}

SHM_API int shm_normalised_acf(const double *power_spectra, const double *signal,
                               const int64_t *i_blocks, const double *scale,
                               int64_t n_blocks, int64_t block_size,
                               int64_t n_lags, double epsilon,
                               const int64_t *i_out, int64_t out_step, double *out)
{
    return status_of([=] {
        normalised_acf(power_spectra, signal, i_blocks, scale, n_blocks,
                       block_size, n_lags, epsilon, i_out, out_step, out);
        return true;
    });
}

SHM_API int shm_filter_bands(const double *b, const double *a, int64_t n_bands,
                             int64_t order, const double *signal,
                             int64_t n_samples, double *out)
{
    return status_of([=] {
        if (order < 2 || order > 8) return false;
        filter_bands(b, a, n_bands, order, signal, n_samples, out);
        return true;
    });
}

SHM_API int shm_rectified_energy(const double *signal, const int64_t *i_blocks,
                                 int64_t n_blocks, int64_t block_size, double *out)
{
    return status_of([=] {
        rectified_energy(signal, i_blocks, n_blocks, block_size, out);
        return true;
    });
}
