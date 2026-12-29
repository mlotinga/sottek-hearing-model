# -*- coding: utf-8 -*-
# %% Preamble
"""
shm_tonality_ecma.py
------------------

Returns tonality values and frequencies according to ECMA-418-2:2025
(using the Sottek Hearing Model) for an input calibrated single mono
or single stereo audio (sound pressure) time-series signal, p.

Requirements
------------
numpy
scipy
matplotlib
tqdm
bottleneck

Functions
---------

shm_tonality_ecma : This is the main tonality function, which implements sections
                    5 and 6 of ECMA-418-2:2025, and returns a dict containing
                    the tonality results as numpy arrays. This function is also
                    called by shm_loudness_ecma() to obtain Sottek Hearing Model
                    psychoacoustic loudness.

shm_band_auto_correlation : Subfunction called by shm_tonality_ecma(), which
                            returns the unbiased, normalised estimate of the
                            autocorrelation function for a critical band.

shm_band_loud_components : Subfunction called by shm_tonality_ecma(),
                           which returns the tonal loudness and noise
                           loudness components in each critical band, as
                           well as the band tonality frequencies.

shm_noise_red_lowpass : Subfunction called by shm_band_loud_components(), which
                        applies a low-pass filter to the tonal and noise
                        loudness components of the signal.

Ownership and Quality Assurance
-------------------------------
Author: Mike JB Lotinga (m.j.lotinga@edu.salford.ac.uk)
Institution: University of Salford

Date created: 25/05/2023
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

Parts of this code were developed from an original MATLAB file
'SottekTonality.m' authored by Matt Torjussen (14/02/2022), based on
implementing ECMA-418-2:2020. The original code has been reused and translated
here with permission.

"""

# %% Import block
import numpy as np
from scipy.signal import lfilter
from scipy.special import comb
import matplotlib as mpl
from matplotlib import pyplot as plt
from sottek_hearing_model.shm_subs import (shm_kernel,
                                           shm_resample, shm_pre_proc,
                                           shm_outmid_ear_filter,
                                           shm_auditory_filtbank,
                                           shm_signal_blocks,
                                           shm_block_chunks,
                                           shm_basis_loudness_rms,
                                           shm_rms, shm_round,
                                           shm_in_check)
from tqdm import tqdm
from sottek_hearing_model.filters import weight_A_t
from sottek_hearing_model.plotting_tools import create_figure, show_plot
import bottleneck as bn
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
import itertools

# %% Module settings
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = 'Arial'
mpl.rcParams['mathtext.fontset'] = 'stixsans'

plt.rc('font', size=16)  # controls default text sizes
plt.rc('axes', titlesize=22,
       labelsize=22)  # fontsize of the axes title and x and y labels
plt.rc('xtick', labelsize=16)  # fontsize of the tick labels
plt.rc('ytick', labelsize=20)  # fontsize of the tick labels
plt.rc('legend', fontsize=16)  # legend fontsize
plt.rc('figure', titlesize=24)  # fontsize of the figure title

# parallel processing cpu cores
num_cores = max(1, multiprocessing.cpu_count() - 1)  # leave one free core

# %% shm_tonality_ecma
def shm_tonality_ecma(p, samp_rate_in, axis=0, soundfield='free_frontal',
                      wait_bar=True, out_plot=False,
                      parallel_cores=None, annoy_weight=False):
    """shm_tonality_ecma(p, samp_rate_in, axis=0, soundfield='free_frontal',
                         wait_bar=True, out_plot=False,
                         parallel_cores=None, annoy_weight=False)

    Returns tonality values and frequencies according to ECMA-418-2:2025
    for input audio signal.

    Parameters
    ----------
    p : 1D or 2D array
        Input signal as single mono or stereo audio (sound pressure)
        signals.

    samp_rate_in : integer
        Sample rate (frequency) of the input signal(s).

    axis : integer (0 or 1, default: 0)
        Time axis along which to calculate the tonality.

    soundfield : keyword string (default: 'free_frontal')
        Determines whether the 'free_frontal' or 'diffuse' field stages
        are applied in the outer-middle ear filter, or 'no_outer' uses
        only the middle ear stage, or 'no_ear' omits ear filtering.
        Note: these last two options are beyond the scope of the
        standard, but may be useful if recordings made using
        artificial outer/middle ear are to be processed using the
        specific recorded responses.

    wait_bar : keyword string (default: True)
        Determines whether a progress bar displays during processing
        (set wait_bar to false for doing multi-file parallel calculations).

    out_plot : Boolean (default: False)
        Flag indicating whether to generate a figure from the output
        (set out_plot to false for doing multi-file parallel calculations).

    parallel_cores : integer or None (default: None)
        Number of parallel cores to use for processing
        (if None, the number of cores is automatically determined based
        on the number of available CPU cores; for multicore systems,
        1 core is always left free, to avoid system freeze.
        If 1, parallel processing is not applied).

    annoy_weight : Boolean (default: false)
        Flag indicating whether to include tonal annoyance-weighted results in
        the output. This weighting is not currently included in the ECMA-418-2
        standard, but was initially proposed by Sottek & Becker (2019).

    Returns
    -------
    tonality : dict
        Contains the output.

    tonality contains the following outputs:

    spec_tonality : 2D or 3D array
        Time-dependent specific tonality for each critical band
        arranged as [time, bands(, channels)].

    spec_tonality_freqs : 2D or 3D array
        Time-dependent frequencies of the dominant tonal
        components corresponding with each of the
        time-dependent specific tonality values in each
        (half) critical band arranged as [time, bands(, channels)].

    spec_tonality_avg : 1D or 2D array
        Time-averaged specific tonality for each critical band
        arranged as [bands(, channels)].

    spec_tonality_avg_freqs : 1D or 2D array
        Frequencies of the dominant tonal components
        corresponding with each of the
        time-averaged specific tonality values in each
        (half) critical band arranged as [bands(, channels)].

    spec_tonal_loudness : 2D or 3D array
        Time-dependent specific tonal loudness for each
        critical band arranged as [time, bands(, channels)].

    spec_noise_loudness : 2D or 3D array
        Time-dependent specific noise loudness for each
        critical band arranged as [time, bands(, channels)].

    tonality_t : 1D or 2D array
        Time-dependent overall tonality
        arranged as [time(, channels)].

    tonality_t_freqs : 1D or 2D array
        Time-dependent frequencies of the dominant tonal
        components corresponding with the time-dependent
        overall tonality values arranged as [time(, channels)].

    tonality_avg : 1D array
        Time-averaged overall tonality
        arranged as [tonality(, channels)].

    band_centre_freqs : 1D array
        Centre frequencies corresponding with each critical
        band rate.

    time_out : 1D array
        Time (seconds) corresponding with time-dependent outputs.

    soundfield : string
        Identifies the soundfield type applied (== input argument
        soundfield).

    If out_plot=True, a set of plots is returned illustrating the energy
    time-averaged A-weighted sound level, the time-dependent specific and
    overall tonality, with the latter also indicating the time-aggregated
    value. A set of plots is returned for each input channel.
        
    If annoy_weight=True, additional outputs are included in tonality:

    spec_tonality_annoy : 2D or 3D array
        Tonal annoyance-weighted, time-dependent specific tonality for each
        critical band arranged as [time, bands(, channels)].

    spec_tonality_avg_annoy : 1D or 2D array
        Tonal annoyance-weighted, time-averaged specific tonality for each
        critical band arranged as [bands(, channels)].

    tonality_t_dep_annoy : 1D or 2D array
        Tonal annoyance-weighted, time-dependent overall tonality
        arranged as [time(, channels)].

    tonality_avg_annoy : 1D array
        Tonal annoyance-weighted, time-averaged overall tonality.

    Assumptions
    -----------
    The input signal is calibrated to units of acoustic pressure in Pascals
    (Pa).

    References
    ----------
    Sottek, R & Becker, J (2019). Tonal annoyance vs. tonal loudness and
    tonality. In: Proceedings of Inter-noise 2019, Madrid, Spain, 13-16 June
    2019.

    """
    # %% Input checks
    p, chans_in, chans = shm_in_check(p, samp_rate_in, axis, soundfield,
                                      wait_bar, out_plot, binaural=None,
                                      parallel_cores=parallel_cores,
                                      annoy_weight=annoy_weight)

    # %% Define constants

    # Signal sample rate prescribed to be 48kHz (to be used for resampling),
    # Section 5.1.1 ECMA-418-2:2025 [r_s]
    samp_rate48k = 48e3
    # defined in Section 5.1.4.1 ECMA-418-2:2025 [deltaf(f=0)]
    delta_freq0 = 81.9289
    # Half-overlapping Bark band centre-frequency denominator constant defined
    # in Section 5.1.4.1 ECMA-418-2:2025
    c = 0.1618

    dz = 0.5  # critical band overlap
    # half-overlapping critical band rate scale [z]
    half_bark = np.arange(0.5, 27, dz)
    n_bands = len(half_bark)  # number of critical bands

    # Section 5.1.4.1 Equation 9 ECMA-418-2:2025 [F(z)]
    band_centre_freqs = (delta_freq0/c)*np.sinh(c*half_bark)
    # Section 5.1.4.1 Equation 10 ECMA-418-2:2025 [deltaf(z)]
    dfz = np.sqrt(delta_freq0**2 + (c*band_centre_freqs)**2)

    # Block and hop sizes Section 6.2.2 Table 4 ECMA-418-2:2025
    overlap = 0.75  # block overlap proportion
    # block sizes [s_b(z)]
    block_size = np.hstack((8192*np.ones([3,]), 4096*np.ones([13,]),
                            2048*np.ones([9,]),
                            1024*np.ones([28,]))).astype(int)
    max_block_size = np.max(block_size)

    # hop sizes (section 5.1.2 footnote 3 ECMA 418-2:2022) [s_h(z)]
    hop_size = ((1 - overlap)*block_size).astype(int)

    # Output sample rate based on hop sizes - Resampling to common time basis
    # Section 6.2.6 ECMA-418-2:2025 [r_sd]
    samp_rate1875 = samp_rate48k/np.min(hop_size)

    # Number of bands that need averaging. Section 6.2.3 Table 5
    # ECMA-418-2:2025 [NB]
    # num_bands_avg = np.vstack((np.hstack((np.zeros([1, 1]), np.ones([1, 1]),
#                                          2*np.ones([1, 14]), np.ones([1, 9]),
    #                                      np.zeros([1, 28]))),
    #                            np.hstack((np.ones([1, 1]), np.ones([1, 1]),
    #                                       2*np.ones([1, 14]), np.ones([1, 9]),
    #                                      np.zeros([1, 28]))))).astype(int)

    # Noise reduction constants from Section 6.2.7 Table 7 ECMA-418-2:2025
    alpha = 20
    beta = 0.07

    # Scaling factor constants from Section 6.2.8 Table 9 ECMA-418-2:2025
    A = 35
    B = 0.003

    # calibration factor in Section 6.2.8 Equation 51 ECMA-418-2:2025 [c_T]
    cal_T = 2.8758615
    # Adjustment to calibration factor (Footnote 22 ECMA-418-2:2025)
    cal_Tx = 1/0.9999043734252

    # Footnote 14 (/0 epsilon)
    epsilon = 1e-12

    # Duplicate Banded Data for ACF
    # ACF averaging occurs over neighbouring bands, to do this the segmentation
    # needs to be duplicated for neigbouring bands. 'Dupe' has been added
    # to variables to indicate that the vectors/matrices have been modified
    # for duplicated neigbouring bands.
    block_size_dupe = (np.hstack((8192*np.ones([5,]), 4096*np.ones([17,]),
                                  2048*np.ones([11,]),
                                  1024*np.ones([28,])))).astype(int)

    band_centre_freqs_dupe = np.hstack((band_centre_freqs[0:5],
                                        band_centre_freqs[1:18],
                                        band_centre_freqs[15:26],
                                        band_centre_freqs[25:53]))

    # (duplicated) indices corresponding with the NB bands around each z band
    i_num_bands_avg_dupe = np.vstack((np.hstack(([0, 0, 0], np.arange(5, 18),
                                                 np.arange(22, 31),
                                                 np.arange(33, 61))),
                                      np.hstack(([2, 3, 5], np.arange(10, 23),
                                                 np.arange(25, 34),
                                                 np.arange(34, 62)))))

    # ACF lag window Section 6.2.4 ECMA-418-2:2025
    tauz_start = np.maximum(0.5/dfz, 2e-3)  # Equation 31 ECMA-418-2:2025 [tau_start(z)]
    tauz_end = np.maximum(4/dfz, tauz_start + 1e-3)  # Equation 32 ECMA-418-2:2025 [tau_end(z)]
    # Equations 33 & 34 ECMA-418-2:2025
    mz_start = np.ceil(tauz_start*samp_rate48k).astype(int) - 1  # Starting lag window index [m_start(z)]
    mz_end = np.floor(tauz_end*samp_rate48k).astype(int) - 1  # Ending lag window index [m_end(z)]

    # Number of ACF lags needed in each (duplicated) band: up to the end of the
    # lag window of all bands that are averaged from it
    n_lags_dupe = np.zeros(61, dtype=int)
    for z_band in range(n_bands):
        i_dupe = slice(*i_num_bands_avg_dupe[:, z_band])
        n_lags_dupe[i_dupe] = np.maximum(n_lags_dupe[i_dupe], mz_end[z_band] + 1)

    # Determine number of cores to use
    if parallel_cores is None:
        # number of cores to use in parallel processing
        n_cores = max(1, min(n_bands, num_cores))

    elif parallel_cores > 1:
        n_cores = max(1, min(n_bands, num_cores, parallel_cores))

    else:
        n_cores = 1  # no parallel processing


    # %% Signal processing

    # Input pre-processing
    # --------------------
    if samp_rate_in != samp_rate48k:  # Resample signal
        p_re, _ = shm_resample(p, samp_rate_in)
    else:  # don't resample
        p_re = p
    # end of if branch for resampling

    # Section 5.1.2 ECMA-418-2:2025 Fade in weighting and zero-padding
    pn = shm_pre_proc(p_re, max_block_size, np.max(hop_size))

    # Apply outer & middle ear filter
    # -------------------------------
    #
    # Section 5.1.3.2 ECMA-418-2:2025 Outer and middle/inner ear signal filtering
    pn_om = shm_outmid_ear_filter(pn, soundfield)

    # Loop through channels in file
    # -----------------------------
    if wait_bar:
        chan_iter = tqdm(range(chans_in), desc="Channels")
    else:
        chan_iter = range(chans_in)

    # Equation 40 ECMA-418-2:2025 [l_end]
    end_block = int(np.ceil(p_re.shape[0]/samp_rate48k*samp_rate1875))
    # pre-allocate results arrays
    # spec_snr = np.zeros([end_block + 1, n_bands, chans_in])  # dev only
    # spec_loudness = np.zeros([end_block + 1, n_bands, chans_in])  # dev only
    spec_tonal_loudness = np.zeros([end_block + 1, n_bands, chans_in], order='F')
    spec_noise_loudness = np.zeros([end_block + 1, n_bands, chans_in], order='F')
    spec_tonality_freqs = np.zeros([end_block + 1, n_bands, chans_in], order='F')
    spec_tonality_avg = np.zeros([n_bands, chans_in], order='F')
    spec_tonality_avg_freqs = np.zeros([n_bands, chans_in], order='F')
    tonality_t = np.zeros([end_block + 1, chans_in], order='F')
    tonality_t_freqs = np.zeros([end_block + 1, chans_in], order='F')
    tonality_avg = np.zeros([chans_in])

    if annoy_weight:
        spec_tonality_annoy = np.zeros([end_block + 1, n_bands, chans_in], order='F')
        spec_tonality_avg_annoy = np.zeros([n_bands, chans_in], order='F')
        tonality_t_dep_annoy = np.zeros([end_block + 1, chans_in], order='F')
        tonality_avg_annoy = np.zeros([chans_in])

    for chan in chan_iter:
        # Apply auditory filter bank
        # --------------------------
        # Filter equalised signal using 53 1/2Bark ERB filters according to
        # Section 5.1.4.2 ECMA-418-2:2025
        pn_omz = shm_auditory_filtbank(pn_om[:, chan], n_cores=n_cores)

        # Autocorrelation function analysis
        # ---------------------------------
        # Duplicate Banded Data for ACF
        # Averaging occurs over neighbouring bands, to do this the segmentation
        # needs to be duplicated for neigbouring bands. 'Dupe' has been added
        # to variables to indicate that the vectors/matrices have been modified
        # for duplicated neigbouring bands.

        # (list of views of the signals in each band, without copies)
        pn_omz_dupe = [*pn_omz[:, 0:5].T, *pn_omz[:, 1:18].T,
                       *pn_omz[:, 15:26].T, *pn_omz[:, 25:53].T]

        if wait_bar:
            band_acf_iter = tqdm(range(61), desc="Critical band autocorrelation")
        else:
            band_acf_iter = range(61)

        # pre-allocate list
        unbiased_norm_acf_dupe = [None]*61

        if n_cores > 1:
            with ThreadPoolExecutor(max_workers=n_cores) as executor:
                results = executor.map(shm_band_auto_correlation,
                                       band_acf_iter,
                                       itertools.repeat(band_centre_freqs_dupe),
                                       itertools.repeat(block_size_dupe),
                                       itertools.repeat(overlap),
                                       itertools.repeat(pn_omz_dupe),
                                       n_lags_dupe)

            for z_band, result in results:
                unbiased_norm_acf_dupe[z_band] = result

        else:  # no parallel processing: run in loop to save memory
            for z_band in band_acf_iter:
                (z_band,
                 unbiased_norm_acf_dupe_band) = shm_band_auto_correlation(z_band,
                                                                          band_centre_freqs_dupe,
                                                                          block_size_dupe,
                                                                          overlap,
                                                                          pn_omz_dupe,
                                                                          n_lags_dupe[z_band])

                unbiased_norm_acf_dupe[z_band] = unbiased_norm_acf_dupe_band

        # Average the ACF over nB bands - Section 6.2.3 ECMA-418-2:2025
        # (from the last band to the first: the last bands have the most time
        # blocks, and the cores are all in use until the end if the bands that
        # take the longest are processed first)
        band_acf_avg_iter = range(n_bands)[::-1]
        if wait_bar:
            band_acf_avg_iter = tqdm(band_acf_avg_iter,
                                     desc="Component loudness estimation")

        if n_cores > 1:
            with ThreadPoolExecutor(max_workers=n_cores) as executor:
                results = executor.map(shm_band_loud_components,
                                       band_acf_avg_iter,
                                       itertools.repeat(band_centre_freqs),
                                       itertools.repeat(block_size),
                                       itertools.repeat(end_block),
                                       itertools.repeat(mz_start),
                                       itertools.repeat(mz_end),
                                       itertools.repeat(unbiased_norm_acf_dupe),
                                       itertools.repeat(i_num_bands_avg_dupe))

            for (z_band, band_tonal_loudness,
                band_noise_loudness, band_tonal_freqs) in results:

                spec_tonal_loudness[:, z_band, chan] = band_tonal_loudness
                spec_noise_loudness[:, z_band, chan] = band_noise_loudness
                spec_tonality_freqs[:, z_band, chan] = band_tonal_freqs

        
        else:  # no parallel processing: run in loop to save memory
            for z_band in band_acf_avg_iter:
                (z_band, band_tonal_loudness,
                 band_noise_loudness,
                 band_tonal_freqs) = shm_band_loud_components(z_band,
                                                              band_centre_freqs,
                                                              block_size,
                                                              end_block,
                                                              mz_start, mz_end,
                                                              unbiased_norm_acf_dupe,
                                                              i_num_bands_avg_dupe)
                
                spec_tonal_loudness[:, z_band, chan] = band_tonal_loudness
                spec_noise_loudness[:, z_band, chan] = band_noise_loudness
                spec_tonality_freqs[:, z_band, chan] = band_tonal_freqs

        # end of ACF averaging over bands
        
        # Ensure any tiny negative values are set to zero
        spec_tonal_loudness[spec_tonal_loudness < 0] = 0
        spec_noise_loudness[spec_noise_loudness < 0] = 0

        # Calculation of specific tonality
        # --------------------------------
        # Section 6.2.8 Equation 49 ECMA-418-2:2025 [SNR(l)]
        # loudness signal-noise-ratio
        overall_snr = (np.max(spec_tonal_loudness, axis=1)
                       / (np.sum(spec_noise_loudness, axis=1) + epsilon))

        # Section 6.2.8 Equation 50 ECMA-418-2:2025 [q(l)]
        crit = np.exp(-A*(overall_snr - B))
        ql = 1 - crit  # sigmoidal scaling factor
        ql[crit >= 1] = 0

        # Section 6.2.8 Equation 51 ECMA-418-2:2025 [T'(l,z)]
        # time-dependent specific tonality
        spec_tonality = cal_T*cal_Tx*np.swapaxes(np.tile(ql,
                                                        [53, 1, 1]),
                                                 0, 1)*spec_tonal_loudness

        # Calculation of time-averaged specific tonality Section 6.2.9
        # ECMA-418-2:2025 [T'(z)]
        for z_band in range(n_bands):
            # criterion Section 6.2.9 point 2
            mask = spec_tonality[:, z_band, chan] > 0.02
            mask[0:57] = False  # criterion Section 6.2.9 point 1

            # Section 6.2.9 Equation 53 ECMA-418-2:2025
            spec_tonality_avg[z_band,
                              chan] = np.sum(spec_tonality[mask,
                                                           z_band,
                                                           chan],
                                             0)/(np.count_nonzero(mask)
                                                 + epsilon)
            spec_tonality_avg_freqs[z_band,
                                    chan] = np.sum(spec_tonality_freqs[mask,
                                                                       z_band,
                                                                        chan],
                                                   0)/(np.count_nonzero(mask)
                                                       + epsilon)
        # end of specific tonality for loop over bands

        # Calculation of total (non-specific) tonality Section 6.2.10
        # -----------------------------------------------------------
        # Further update can add the user input frequency range to determine
        # total tonality - not yet incorporated

        # Section 6.2.8 Equation 52 ECMA-418-2:2025
        # time (s) corresponding with results output [t]
        time_out = np.arange(0, spec_tonality.shape[0])/samp_rate1875

        # Section 6.2.10 Equation 61 ECMA-418-2:2025
        # Time-dependent total tonality [T(l)]
        tonality_t[:, chan] = np.max(spec_tonality[:, :, chan], axis=1)
        zmax = np.argmax(spec_tonality[:, :, chan], axis=1)

        for ll in range(end_block + 1):
            tonality_t_freqs[ll, chan] = spec_tonality_freqs[ll, zmax[ll], chan]
        # end of total tonality for loop over blocks

        # Calculation of representative values Section 6.2.11 ECMA-418-2:2025
        # Time-averaged total tonality
        mask = tonality_t[:, chan] > 0.02  # criterion Section 6.2.9 point 2
        mask[0:57] = False    # criterion Section 6.2.9 point 1

        # Section 6.2.11 Equation 63 ECMA-418-2:2025
        # Time-averaged total tonality [T]
        tonality_avg[chan] = np.sum(tonality_t[mask, chan],
                                    axis=0)/(np.count_nonzero(mask) + epsilon)
    
        # Calculation of annoyance-weighted tonality (not currently in ECMA-418-2:2025)
        # The implementation follows the method as it has been implemented in ArtemiS, but
        # this may change in the future: the masking is currently applied to the
        # annoyance-weighted values, but it is arguably more appropriate to mask
        # based on the unweighted values, and then apply the annoyance weighting to the
        # masked values.
        if annoy_weight:
            annoy_weight_x = np.ones(band_centre_freqs.size)
            annoy_weight_x[band_centre_freqs
                           >= 1e3] = 2.3*(np.log10(band_centre_freqs[band_centre_freqs
                                                                     >= 1e3])
                                                                     - 3) + 1
        
            spec_tonality_annoy[:, :, chan] = spec_tonality[:, :, chan]*annoy_weight_x

            for z_band in range(n_bands):
                mask = spec_tonality_annoy[:, z_band, chan] > 0.02
                mask[0:57] = False

                spec_tonality_avg_annoy[z_band,
                                        chan] = np.sum(spec_tonality_annoy[mask,
                                                                           z_band,
                                                                           chan],
                                                       0)/(np.count_nonzero(mask)
                                                           + epsilon)

            tonality_t_dep_annoy[:, chan] = np.max(spec_tonality_annoy[:, :, chan], axis=1)
            mask = tonality_t_dep_annoy[:, chan] > 0.02
            mask[0:57] = False
            tonality_avg_annoy[chan] = np.sum(tonality_t_dep_annoy[mask, chan],
                                              axis=0)/(np.count_nonzero(mask) + epsilon)


        # %% Output plotting

        # Plot figures
        # ------------
        if out_plot:
            # Plot results
            cmap_plasma = mpl.colormaps['plasma']
            chan_lab = chans[chan]
            fig, axs = create_figure(nrows=2, ncols=1, figsize=[10.5, 7.5],
                                     layout='constrained')

            ax1 = axs[0]
            pmesh = ax1.pcolormesh(time_out, band_centre_freqs,
                                   np.swapaxes(spec_tonality[:, :, chan], 0, 1),
                                   cmap=cmap_plasma,
                                   vmin=0,
                                   vmax=np.ceil(np.max(tonality_t[:, chan])*10)/10,
                                   shading='gouraud')
            ax1.set(xlim=[time_out[1],
                          time_out[-1] + (time_out[1] - time_out[0])],
                    xlabel="Time, s",
                    ylim=[band_centre_freqs[0], band_centre_freqs[-1]],
                    yscale='log',
                    yticks=[63, 125, 250, 500, 1e3, 2e3, 4e3, 8e3, 16e3],
                    yticklabels=["63", "125", "250", "500", "1k", "2k", "4k",
                                 "8k", "16k"],
                    ylabel="Frequency, Hz")
            ax1.minorticks_off()
            cbax = ax1.inset_axes([1.05, 0, 0.05, 1])
            fig.colorbar(pmesh, ax=ax1,
                         label=(r"Specific Tonality,"
                                "\n"
                                r"$\mathregular{tu_{SHM}}/\mathregular{Bark_{SHM}}$"),
                         aspect=10, cax=cbax)

            ax2 = axs[1]
            ax2.plot(time_out, tonality_avg[chan]*np.ones(time_out.size),
                     color=cmap_plasma(33/255), linewidth=1, linestyle='dotted',
                     label=("Time-" + "\n" + "average"))
            ax2.plot(time_out, tonality_t[:, chan],
                     color=cmap_plasma(165/255),
                     linewidth=0.75, label=("Time-" + "\n" + "dependent"))
            ax2.set(xlim=[time_out[0], time_out[-1] + time_out[1] - time_out[0]],
                    xlabel="Time, s",
                    ylim=[0, 1.1*np.ceil(np.max(tonality_t[:, chan])*10)/10],
                    ylabel=(r"Tonality, $\mathregular{tu_{SHM}}$"))
            ax2.grid(alpha=0.075, linestyle='--')
            ax2.legend(bbox_to_anchor=(1.025, 0.8), loc='upper left', title="Overall")

            # Filter signal to determine A-weighted time-averaged level
            pA = weight_A_t(p_re[:, chan], fs=samp_rate48k)
            level_Aeq = 20*np.log10(shm_rms(pA)/2e-5)
            fig.suptitle(t=(chan_lab + " signal sound pressure level = " +
                            str(shm_round(level_Aeq, 1)) +
                            r" dB $\mathregular{\mathit{L}_{Aeq}}$"))
            show_plot(fig)

            if annoy_weight:
                fig, axs = create_figure(nrows=2, ncols=1, figsize=[10.5, 7.5],
                                         layout='constrained')

                ax1 = axs[0]
                pmesh = ax1.pcolormesh(time_out, band_centre_freqs,
                                       np.swapaxes(spec_tonality_annoy[:, :, chan], 0, 1),
                                       cmap=cmap_plasma,
                                       vmin=0,
                                       vmax=np.ceil(np.max(tonality_t_dep_annoy[:, chan])*10)/10,
                                       shading='gouraud')
                ax1.set(xlim=[time_out[1],
                              time_out[-1] + (time_out[1] - time_out[0])],
                        xlabel="Time, s",
                        ylim=[band_centre_freqs[0], band_centre_freqs[-1]],
                        yscale='log',
                        yticks=[63, 125, 250, 500, 1e3, 2e3, 4e3, 8e3, 16e3],
                        yticklabels=["63", "125", "250", "500", "1k", "2k", "4k",
                                     "8k", "16k"],
                        ylabel="Frequency, Hz")
                ax1.minorticks_off()
                cbax = ax1.inset_axes([1.05, 0, 0.05, 1])
                fig.colorbar(pmesh, ax=ax1,
                             label=(r"Specific tonality,"
                                    "\n"
                                    r"(tonal annoyance-weighted)"
                                    "\n"
                                    r"$\mathregular{tu_{SHMa}}/\mathregular{Bark_{SHM}}$"),
                             aspect=10, cax=cbax)

                ax2 = axs[1]
                ax2.plot(time_out, tonality_avg_annoy[chan]*np.ones(time_out.size),
                         color=cmap_plasma(33/255), linewidth=1, linestyle='dotted',
                         label=("Time-" + "\n" + "average"))
                ax2.plot(time_out, tonality_t_dep_annoy[:, chan],
                         color=cmap_plasma(165/255),
                         linewidth=0.75, label=("Time-" + "\n" + "dependent"))
                ax2.set(xlim=[time_out[0], time_out[-1] + time_out[1] - time_out[0]],
                        xlabel="Time, s",
                        ylim=[0, 1.1*np.ceil(np.max(tonality_t_dep_annoy[:, chan])*10)/10],
                        ylabel=(r"Tonality (tonal "
                                "\n"
                                r"annoyance-weighted),"
                                "\n"
                                r"$\mathregular{tu_{SHMa}}$"))
                ax2.grid(alpha=0.075, linestyle='--')
                ax2.legend(bbox_to_anchor=(1.025, 0.8), loc='upper left', title="Overall")
                fig.suptitle(t=(chan_lab + " signal sound pressure level = " +
                                str(shm_round(level_Aeq, 1)) +
                                r" dB $\mathregular{\mathit{L}_{Aeq}}$"))
                show_plot(fig)

        # end of if branch for plotting
    # end of for loop over channels

    # %% Output assignment

    # Discard singleton dimensions
    if chans_in == 1:
        spec_tonality = np.squeeze(spec_tonality)
        spec_tonality_avg = np.squeeze(spec_tonality_avg)
        spec_tonality_freqs = np.squeeze(spec_tonality_freqs)
        spec_tonality_avg_freqs = np.squeeze(spec_tonality_avg_freqs)
        tonality_t = np.squeeze(tonality_t)
        tonality_t_freqs = np.squeeze(tonality_t_freqs)

        if annoy_weight:
            spec_tonality_annoy = np.squeeze(spec_tonality_annoy)
            spec_tonality_avg_annoy = np.squeeze(spec_tonality_avg_annoy)
            tonality_t_dep_annoy = np.squeeze(tonality_t_dep_annoy)
            tonality_avg_annoy = np.squeeze(tonality_avg_annoy)
    # end of if branch for singleton dimensions

    # Assign outputs to structure
    tonality = {}
    tonality.update({'spec_tonality': spec_tonality})
    tonality.update({'spec_tonality_avg': spec_tonality_avg})
    tonality.update({'spec_tonality_freqs': spec_tonality_freqs})
    tonality.update({'spec_tonality_avg_freqs': spec_tonality_avg_freqs})
    tonality.update({'spec_tonal_loudness': spec_tonal_loudness})
    tonality.update({'spec_noise_loudness': spec_noise_loudness})
    tonality.update({'tonality_t': tonality_t})
    tonality.update({'tonality_avg': tonality_avg})
    tonality.update({'tonality_t_freqs': tonality_t_freqs})
    tonality.update({'band_centre_freqs': band_centre_freqs})
    tonality.update({'time_out': time_out})
    tonality.update({'soundfield': soundfield})

    if annoy_weight:
        tonality.update({'spec_tonality_annoy': spec_tonality_annoy})
        tonality.update({'spec_tonality_avg_annoy': spec_tonality_avg_annoy})
        tonality.update({'tonality_t_dep_annoy': tonality_t_dep_annoy})
        tonality.update({'tonality_avg_annoy': tonality_avg_annoy})

    return tonality
# end of shm_tonality_ecma function


# %% shm_band_auto_correlation
def shm_band_auto_correlation(z_band, band_centre_freqs, block_size_bands,
                              overlap, signal_bands, n_lags):
    """shm_band_auto_correlation(z_band, band_centre_freqs, block_size_bands,
                                 overlap, signal_bands, n_lags)

    Returns the critical band autocorrelation estimate.

    Inputs
    ------
    z_band : integer
        Input critical band index.

    band_centre_freqs : array of floats
        Centre frequencies of the critical bands.

    block_size_bands : array of integers
        Block size in samples for each critical band.

    overlap : float
        Proportion of overlap.

    signal_bands : list of 1D arrays
        Input critical bandpass-filtered signals.

    n_lags : integer
        Number of lags to return, starting from lag 0, at most the block size
        (the other lags are not needed, and would take a lot of memory).

    Returns
    -------
    z_band : integer
        Input critical band index as output.

    unbiased_norm_band_acf : 2D array
        Unbiased and normalised estimate of the autocorrelation
        function in the corresponding critical band, arranged as
        [lags, blocks].

    """

    # %% Define constants
    epsilon = 1e-12  # Footnote 14 (/0 epsilon)
    
    # %% Signal processing

    block_size = block_size_bands[z_band]
    i_start = block_size_bands[0] - block_size

    # Half Wave Rectification
    # -----------------------
    # Section 5.1.6 Equation 21 ECMA-418-2:2025
    signal_rect = np.where(signal_bands[z_band] <= 0, 0, signal_bands[z_band])

    # Segmentation into blocks
    # ------------------------
    # Section 5.1.5 ECMA-418-2:2025
    signal_blocks, i_blocks = shm_signal_blocks(signal_rect,
                                                block_size=block_size,
                                                overlap=overlap,
                                                i_start=i_start)
    signal_sq_blocks, _ = shm_signal_blocks(signal_rect**2,
                                            block_size=block_size,
                                            overlap=overlap,
                                            i_start=i_start)

    # note that only the lags needed by the remaining code are calculated here -
    # lags beyond 0.75*s_b are assigned zeros
    n_lags_calc = min(n_lags, int(0.75*block_size))
    n_blocks = i_blocks.size

    block_spectra = shm_kernel("block_spectra", signal_rect)
    normalised_acf = shm_kernel("normalised_acf")
    if block_spectra is not None and n_blocks > 1:
        # the same steps as below, but the loudness is calculated first, because
        # the ACF is not needed for the blocks in which it is zero
        chunk_size = 65536//block_size
        block_sum_sq = np.empty(n_blocks)
        for chunk in shm_block_chunks(n_blocks, chunk_size):
            block_sum_sq[chunk] = np.sum(signal_sq_blocks[i_blocks[chunk]], axis=1)
        block_rms = np.sqrt((2/block_size)*block_sum_sq)
        band_basis_loudness = shm_basis_loudness_rms(block_rms,
                                                     band_centre_freqs[z_band])

        unbiased_norm_acf = np.zeros((n_lags, n_blocks), order='F')
        l_loud = np.flatnonzero(band_basis_loudness)
        if l_loud.size == 0:
            return z_band, unbiased_norm_acf
        if l_loud.size < chunk_size:
            # (no smaller chunks: NumPy multiplies small arrays in another
            # order, and the last digits would be different)
            l_loud = np.union1d(l_loud, np.arange(min(chunk_size, n_blocks)))

        for chunk in shm_block_chunks(l_loud.size, chunk_size):
            l_blocks = l_loud[chunk]
            i_signal = i_start + i_blocks[l_blocks]
            fft_vals = block_spectra(signal_rect, i_signal, block_size)
            power = fft_vals*np.conj(fft_vals)
            normalised_acf(power, signal_rect, i_signal,
                           band_basis_loudness[l_blocks], epsilon, n_lags_calc,
                           unbiased_norm_acf, l_blocks)

        return z_band, unbiased_norm_acf

    unscaled_acf = np.empty((n_lags_calc, n_blocks), order='F')
    # the sums in Equation 29 for lag m are over the first and the last s_b - m
    # squared samples of the block: for the lags calculated, they are the last
    # values of the cumulative sums, which start with the sum of the samples
    # included for all of these lags (arranged from the last lag to the first)
    n_samp_all = block_size - n_lags_calc + 1
    forward_cumsum = np.empty((n_lags_calc, n_blocks), order='F')
    reverse_cumsum = np.empty((n_lags_calc, n_blocks), order='F')
    block_sum_sq = np.empty(n_blocks)

    # (in chunks of 8 to 64 blocks)
    for chunk in shm_block_chunks(n_blocks, chunk_size=65536//block_size):
        # ACF implementation using DFT
        # Section 6.2.2 Equations 27 & 28 ECMA-418-2:2025
        # [phi_unscaled,l,z(m)]
        fft_vals = np.fft.rfft(signal_blocks[i_blocks[chunk]],
                               n=2*block_size, axis=1)
        power = fft_vals*np.conj(fft_vals)
        unscaled_acf[:, chunk] = np.fft.irfft(power, n=2*block_size,
                                              axis=1)[:, 0:n_lags_calc].T

        block_sq = signal_sq_blocks[i_blocks[chunk]]
        block_sum_sq[chunk] = np.sum(block_sq, axis=1)
        block_sq = block_sq.T.copy()
        for cumsum, samp_sq in ((forward_cumsum, block_sq),
                                (reverse_cumsum, block_sq[::-1])):
            cumsum[0, chunk] = np.sum(samp_sq[0:n_samp_all], axis=0)
            cumsum[1:, chunk] = samp_sq[n_samp_all:]
    # end of for loop over chunks of blocks

    # Section 6.2.2 Equation 29 ECMA-418-2:2025 [phi_l,z(m)]
    np.cumsum(forward_cumsum, axis=0, out=forward_cumsum)
    np.cumsum(reverse_cumsum, axis=0, out=reverse_cumsum)
    denom = np.sqrt(reverse_cumsum*forward_cumsum)[::-1] + epsilon

    unbiased_norm_acf = np.zeros((n_lags, n_blocks), order='F')
    unbiased_norm_acf[0:n_lags_calc] = unscaled_acf/denom

    # Transformation into Loudness
    # ----------------------------
    # Sections 5.1.7 to 5.1.9 ECMA-418-2:2025 [N'_basis(z)]
    block_rms = np.sqrt((2/block_size)*block_sum_sq)
    band_basis_loudness = shm_basis_loudness_rms(block_rms,
                                                 band_centre_freqs[z_band])

    unbiased_norm_acf *= band_basis_loudness

    return z_band, unbiased_norm_acf
# end of shm_band_auto_correlation function


# %% shm_band_loud_components
def shm_band_loud_components(z_band, band_centre_freqs, block_size_bands,
                             last_block, mz_start, mz_end, unbiased_norm_acf,
                             i_num_bands_avg):
    """shm_band_loud_components(z_band, band_centre_freqs, block_size_bands,
                                last_block, mz_start, mz_end, unbiased_norm_acf,
                                i_num_bands_avg)

    Returns the tonal loudness, noise loudness and tonality frequencies for the critical band.

    Parameters
    ----------
    z_band : integer
        Input critical band index.

    band_centre_freqs : array of floats
        Centre frequencies of the critical bands.

    block_size_bands : array of integers
        Block size in samples for each critical band.

    last_block : integer
        Index of the last block.

    mz_start : 1D array of integers
        First index of the ACF lag window for each critical band [m_start(z)].

    mz_end : 1D array of integers
        Last index of the ACF lag window for each critical band [m_end(z)].

    unbiased_norm_acf : list of 2D arrays
        Unbiased and normalised estimate of the autocorrelation
        function in each (duplicated) critical band, arranged as
        [lags, blocks].

    i_num_bands_avg : 2D array of integers
        Indices for averaging adjacent critical bands.

    Returns
    -------
    z_band : integer
        Input critical band index as output

    band_tonal_loudness : 2D array
        Specific loudness of the tonal component in the critical band.

    band_noise_loudness : 2D array
        Specific loudness of the noise component in the critical band.

    band_tonal_freqs : 2D array
        Time-dependent frequencies of the tonal components in the critical band.

    """

    # %% Define constants
    epsilon = 1e-12

    # Noise reduction constants from Section 6.2.7 Table 7 ECMA-418-2:2025
    alpha = 20
    beta = 0.07

    # sample rates
    samp_rate1875 = 187.5
    samp_rate48k = 48e3

    # largest block size
    max_block_size = np.max(block_size_bands)

    # Critical band interpolation factors from Section 6.2.6 Table 6
    # ECMA-418-2:2025 [i]
    i_interp = block_size_bands/np.min(block_size_bands)

    # Sigmoid function factor parameters Section 6.2.7 Table 8 ECMA-418-2:2025
    # [c(s_b(z))]
    csz_b = np.hstack((18.21*np.ones([3,]), 12.14*np.ones([13,]),
                       417.54*np.ones([9,]), 962.68*np.ones([28,])))
    # [d(s_b(z))]
    dsz_b = np.hstack((0.36*np.ones([3,]), 0.36*np.ones([13,]),
                       0.71*np.ones([9,]), 0.69*np.ones([28,])))


    # %% Signal processing
    # ACF lag window for the critical band
    mz_start = mz_start[z_band]
    mz_end = mz_end[z_band]

    # Averaging of frequency bands (up to the end of the lag window)
    mean_scaled_acf = np.mean([band_acf[0:mz_end + 1, :] for band_acf
                               in unbiased_norm_acf[i_num_bands_avg[0, z_band]
                                                    :i_num_bands_avg[1, z_band]]],
                              axis=0)

    # Average the ACF over adjacent time blocks [phibar_z'(m)]
    if z_band < 16:
        mean_scaled_acf = np.asfortranarray(np.roll(np.nan_to_num(bn.move_mean(mean_scaled_acf,
                                                                               window=3,
                                                                               min_count=3,
                                                                               axis=1),
                                                                  copy=False),
                                                    shift=-1, axis=1))
    # end of if branch for moving mean over time blocks

    # Application of ACF lag window Section 6.2.4 ECMA-418-2:2025
    num_win_samp = mz_end - mz_start + 1  # number of samples in lag window [M]
    # Equation 35 ECMA-418-2:2025
    # lag-windowed, detrended ACF [phi'_z,tau(m)] (zero outside of the window)
    lag_win_acf = (mean_scaled_acf[mz_start:mz_end + 1, :]
                   - np.mean(mean_scaled_acf[mz_start:mz_end + 1, :], axis=0))

    # Estimation of tonal loudness
    # ----------------------------
    # Section 6.2.5 Equation 36 ECMA-418-2:2025
    # ACF spectrum in the lag window [Phi'_z,tau(k)]
    # (in chunks of 16 to 31 blocks, because only the maximum of each spectrum
    # is needed. The arrays for the ACF and the spectra are reused, and the ACF
    # is complex, as required by the FFT)
    n_blocks = mean_scaled_acf.shape[1]
    max_mag = np.zeros(n_blocks)
    kz_max = np.zeros(n_blocks, dtype=int)
    lag_win_acf_pad = np.zeros((31, mz_end + 1), dtype=complex)
    fft_lag_win_acf = np.empty((31, 2*max_block_size), dtype=complex)
    # (if the ACF is zero, the spectrum is zero too)
    remaining = np.any(lag_win_acf, axis=0)

    spectrum_peaks = shm_kernel("spectrum_peaks", lag_win_acf)
    if spectrum_peaks is not None:
        # only for the frequencies at which the spectra can have their maximum
        l_near, k_near, fft_near = spectrum_peaks(lag_win_acf, mz_start,
                                                  2*max_block_size)
        max_mag, kz_max = shm_first_max(max_mag, l_near, k_near, np.abs(fft_near),
                                        epsilon)
        remaining[l_near] = False

    for chunk in shm_block_chunks(n_blocks, chunk_size=16):
        if not np.any(remaining[chunk]):
            continue

        n_chunk = chunk.stop - chunk.start
        lag_win_acf_pad.real[0:n_chunk, mz_start:] = lag_win_acf[:, chunk].T
        np.fft.fft(lag_win_acf_pad[0:n_chunk], n=2*max_block_size, axis=1,
                   out=fft_lag_win_acf[0:n_chunk])

        # Section 6.2.5 Equation 38 & 39 ECMA-418-2:2025
        # [k_max(z)]
        (max_mag[chunk],
         kz_max[chunk]) = shm_spectrum_max(fft_lag_win_acf[0:n_chunk], epsilon)
    # end of for loop over chunks of blocks

    # Section 6.2.5 Equation 37 ECMA-418-2:2025 [Nhat'_tonal(z)]
    # first estimation of specific loudness of tonal component in critical band
    band_tonal_loudness = mean_scaled_acf[0, :].copy()
    mask = 2*max_mag/(num_win_samp/2) <= mean_scaled_acf[0, :]
    band_tonal_loudness[mask] = 2*max_mag[mask]/(num_win_samp/2)

    # frequency of maximum tonal component in critical band [f_ton(z)]
    band_tonal_freqs = kz_max*(samp_rate48k/(2*max_block_size))

    # Section 6.2.7 Equation 41 ECMA-418-2:2025 [N'_signal(l,z)]
    # specific loudness of complete band-pass signal in critical band
    band_loudness = mean_scaled_acf[0, :].copy()

    # Resampling to common time basis Section 6.2.6 ECMA-418-2:2025
    if i_interp[z_band] > 1:
        # Note: use of interpolation function avoids rippling caused by
        # resample function, which otherwise affects specific loudness
        # calculation for tonal and noise components
        l_n = mean_scaled_acf.shape[1]
        xp = np.linspace(0, l_n - 1, l_n)
        x = np.linspace(0, l_n - 1, int(i_interp[z_band]*(l_n - 1) + 1))

        band_tonal_loudness = np.interp(x, xp, band_tonal_loudness)
        band_loudness = np.interp(x, xp, band_loudness)
        band_tonal_freqs = np.interp(x, xp, band_tonal_freqs)

    # end of if branch for interpolation

    # Remove end zero-padded samples Section 6.2.6 ECMA-418-2:2025
    band_tonal_loudness = band_tonal_loudness[0:last_block + 1]
    band_loudness = band_loudness[0:last_block + 1]
    band_tonal_freqs = band_tonal_freqs[0:last_block + 1]

    # Noise reduction Section 6.2.7 ECMA-418-2:2020
    # ---------------------------------------------
    # Equation 42 ECMA-418-2:2025 signal-noise-ratio first approximation
    # (ratio of tonal component loudness to non-tonal component
    # loudness in critical band)
    # [SNRhat(l,z)]
    snr_lz1 = band_tonal_loudness/((band_loudness - band_tonal_loudness)
                                   + epsilon)

    # Equation 43 ECMA-418-2:2025 low pass filtered specific loudness
    # of non-tonal component in critical band [Ntilde'_tonal(l,z)]
    band_tonal_loudness = shm_noise_red_lowpass(band_tonal_loudness,
                                                samp_rate1875)

    # Equation 44 ECMA-418-2:2025 lowpass filtered SNR (improved
    # estimation)
    # [SNRtilde(l,z)]
    snr_lz = shm_noise_red_lowpass(snr_lz1, samp_rate1875)

    # Equation 46 ECMA-418-2:2025 [g(z)]
    gz = csz_b[z_band]/(band_centre_freqs[z_band]**dsz_b[z_band])

    # Equation 45 ECMA-418-2:2025 [nr(l,z)]
    crit = np.exp(-alpha*((snr_lz/gz) - beta))
    nrlz = 1 - crit  # sigmoidal weighting function
    nrlz[crit >= 1] = 0

    # Equation 47 ECMA-418-2:2025 [N'_tonal(l,z)]
    band_tonal_loudness = nrlz*band_tonal_loudness

    # Section 6.2.8 Equation 48 ECMA-418-2:2025 [N'_noise(l,z)]
    # specific loudness of non-tonal component in critical band
    band_noise_loudness = (shm_noise_red_lowpass(band_loudness,
                                                 samp_rate1875)
                           - band_tonal_loudness)

    return (z_band,
            band_tonal_loudness,
            band_noise_loudness,
            band_tonal_freqs)
# end of shm_band_loud_components function


# %% shm_spectrum_max
def shm_spectrum_max(spectra, epsilon):
    """shm_spectrum_max(spectra, epsilon)

    Returns the maximum magnitude of the spectra of real signals, and the index
    at which it first occurs after rounding to 8 decimal places. The results are
    identical to those of

        mag = np.abs(spectra)
        mag[np.isnan(mag)] = 0.0
        mag[mag <= epsilon] = 0.0
        max_mag = np.max(mag, axis=1)
        k_max = np.argmax(np.round(mag, 8), axis=1)

    but most of the values are neither calculated twice nor rounded.

    Parameters
    ----------
    spectra : 2D complex array
        Spectra of real signals for all positive and negative frequencies,
        arranged as [blocks, bins].

    epsilon : float
        Magnitudes up to this value are taken as zero, to avoid spurious tiny
        results affecting tonal frequency identification (less than 5e-9).

    Returns
    -------
    max_mag : 1D array
        Maximum magnitude of each spectrum.

    k_max : 1D array of integers
        Index of the first maximum of each rounded magnitude spectrum.

    """

    # %% Signal processing

    n_bins = spectra.shape[1]
    n_half = n_bins//2 + 1  # number of bins without the negative frequencies

    mag = np.abs(spectra[:, 0:n_half])
    max_mag = np.max(mag, axis=1)

    if not np.all(np.isfinite(max_mag*1e8)):
        # special values: all steps for all bins
        mag = np.abs(spectra)
        mag[np.isnan(mag)] = 0.0
        mag[mag <= epsilon] = 0.0

        return np.max(mag, axis=1), np.argmax(np.round(mag, 8), axis=1)

    # bins at which the magnitude can be the maximum, or can be rounded to the
    # same value, for positive frequencies...
    limit = max_mag*(1 - 1e-9) - 4e-8
    i_near = np.flatnonzero(mag >= limit[:, np.newaxis])
    l_near, k_near = np.divmod(i_near, n_half)
    # ... and the corresponding negative frequencies (the spectrum of a real
    # signal is symmetric, except for the last digits)
    l_near = np.tile(l_near, 2)
    k_near = np.concatenate((k_near, -k_near % n_bins))
    mag_near = np.abs(spectra[l_near, k_near])

    return shm_first_max(max_mag, l_near, k_near, mag_near, epsilon)
# end of shm_spectrum_max function


# %% shm_first_max
def shm_first_max(max_mag, l_near, k_near, mag_near, epsilon):
    """shm_first_max(max_mag, l_near, k_near, mag_near, epsilon)

    Returns the maximum magnitude of spectra, and the index at which it first
    occurs after rounding to 8 decimal places, from the bins with the largest
    magnitudes.

    Parameters
    ----------
    max_mag : 1D array
        Smallest possible value of the maximum magnitude of each spectrum.

    l_near, k_near : 1D arrays of integers
        Index of the spectrum, and index of the bin, for each of the bins.

    mag_near : 1D array
        Magnitude for each of the bins.

    epsilon : float
        Magnitudes up to this value are taken as zero.

    Returns
    -------
    max_mag : 1D array
        Maximum magnitude of each spectrum.

    k_max : 1D array of integers
        Index of the first maximum of each rounded magnitude spectrum (zero for
        spectra without any bins in l_near).

    """

    # %% Signal processing

    np.maximum.at(max_mag, l_near, mag_near)
    max_mag[max_mag <= epsilon] = 0.0

    # NOTE: round is used to resolve discrepancies due to tiny floating point values at spectral line pairs
    is_max = np.round(mag_near, 8) == np.round(max_mag, 8)[l_near]
    k_max = np.full(max_mag.size, np.iinfo(int).max)
    np.minimum.at(k_max, l_near[is_max], k_near[is_max])
    k_max[k_max == np.iinfo(int).max] = 0

    return max_mag, k_max
# end of shm_first_max function


# %% shm_noise_red_lowpass
def shm_noise_red_lowpass(signal, samp_rate_in):
    """signal_filtered = shm_noise_red_lowpass(signal, samp_rate_in)

    Returns signal low pass filtered for noise reduction according to
    ECMA-418-2:2025 (the Sottek Hearing Model) for an input signal.

    Parameters
    ----------
    signal : 1D or 2D matrix
        Input signal as single mono or stereo audio (sound
        pressure) signals.

    samp_rate_in : double
        Sample rate (frequency) of the input signal(s).

    Returns
    -------
    signal_filtered : 1D or 2D matrix
        Filtered signal/s.

    Assumptions
    -----------
    The input signal is oriented with time on axis 0 (and channel # on axis 1),
    ie, the filtering operation is applied along axis 0.

    Checked by:
    Date last checked:
    """
    k = 3  # Footnote 21 ECMA-418-2:2025
    e_i = [0, 1, 1]  # Footnote 21 ECMA-418-2:2025

    # Footnote 20 ECMA-418-2:2025
    tau = 1/32*6/7

    d = np.exp(-1/(samp_rate_in*tau))  # Section 5.1.4.2 ECMA-418-2:2025

    # Feed-backward coefficients, Equation 14 ECMA-418-2:2025
    m_a = range(1, k + 1)
    a = np.append(1, ((-d)**m_a)*comb(k, m_a))

    # Feed-forward coefficients, Equation 15 ECMA-418-2:2025
    m_b = range(k)
    i = range(1, k)
    b = (((1 - d)**k)/sum(e_i[1:]*(d**i)))*(d**m_b)*e_i

    # Recursive filter Equation 13 ECMA-418-2:2025
    signal_filtered = lfilter(b, a, signal, axis=0)

    return signal_filtered
# end of shm_noise_red_lowpass function
