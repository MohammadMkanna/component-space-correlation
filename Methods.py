"""
Methods.py — Component Space Correlation (CSC) & Sensor Space Correlation (SSC)
============================================================================

This script provides the `Process_Epochs` class, which implements two
EEG epoch-selection methods based on normalized cross-correlation (NCC):

    1. Component Space Correlation (CSC)
       Applies Independent Component Analysis (ICA) to decompose EEG epochs
       into Independent Components (ICs). NCC is then computed between each
       epoch and the trial-average within the region of interest (ROI), in
       component space. An ERP-relevant IC is selected either automatically
       via Inter-Trial Phase Coherence (ITPC) or manually by the user.

    2. Sensor Space Correlation (SSC)
       Applies NCC directly on raw EEG channel data (no ICA decomposition),
       comparing each epoch to the channel-wise evoked average within the ROI.

Both methods return epochs selected indices and correlation matrices
that can be used for further downstream analysis.

------------------------------------------------------------------------------
Typical usage example:
------------------------------------------------------------------------------

    # Apply ICA and compute CSC metrics for the N1 component
    processor = Process_Epochs(
        epochs_to_study=epochs_to_study.copy(),
        tmin=tmin,
        tmax=tmax,
        rand_state=70
    )

    # Access results
    csc_results  = processor.CSC_method_info   # dict with NCC matrices, selected epochs, etc.
    ssc_results  = processor.SSC_method_info   # dict with sensor-space NCC matrices

NOTE: The epochs passed in should correspond to a single event/stimulus type.
"""

# imports
import numpy as np
from mne.preprocessing import ICA
import matplotlib.pyplot as plt


# ============================================================================
# Process_Epochs
# ============================================================================

class Process_Epochs():
    """
    Processes EEG epochs using ICA-based Component Space Correlation (CSC)
    and optionally Sensor Space Correlation (SSC).

    Parameters
    ----------
    epochs_to_study : mne.Epochs
        The EEG epochs to analyse (should correspond to one stimulus/event type).
    tmin : float
        Start time (in seconds) of the region of interest (ROI) relative to
        the epoch onset. Default 0.1 s.
    tmax : float
        End time (in seconds) of the ROI relative to the epoch onset.
    max_lag_time : float, optional. Default 0.2 s.
        Maximum allowable lag (in seconds) when computing the NCC. Default 0.01 s.
    use_ITC : bool, optional
        If True, the ERP-relevant IC is selected automatically using the
        Inter-Trial Phase Coherence (ITPC) criterion.
        If False, the IC sources are plotted and the user is prompted to
        choose a component manually. Default True.
    number_of_ICs : int or float, optional
        Number of Independent Components to extract.
        - If int  → exact number of ICs.
        - If float in (0, 1] → number of ICs that explain that fraction of
          variance (passed directly to MNE's ICA). Default 0.95.
    rand_state : int, optional
        Random seed for ICA reproducibility. Default 70.
    plot_ICA_sources_obtained : bool, optional
        If True, plots the IC source time-series after fitting ICA.
        Default False.
    apply_SSC_method : bool, optional
        If True, also runs the Sensor Space Correlation method and stores the
        result in "self.SSC_method_info". Default True.
    """

    def __init__(
        self,
        epochs_to_study,
        tmin = 0.1,
        tmax = 0.2,
        max_lag_time=0.01,
        use_ITC=True,
        number_of_ICs=0.95,
        rand_state=70,
        plot_ICA_sources_obtained=False,
        apply_SSC_method=True,
    ):
        # Store parameters 
        self.plot_ICA_sources_obtained = plot_ICA_sources_obtained
        self.number_of_ICs = number_of_ICs
        self.rand_state = rand_state
        self.use_ITC = use_ITC
        self.max_lag_time = max_lag_time

        # Drop the ECG channel if present to avoid it being treated as EEG
        # when converting to a numpy array later.
        if "ECG" in epochs_to_study.info["ch_names"]:
            self.epochs_to_study = epochs_to_study.copy().drop_channels(["ECG"])
        else:
            self.epochs_to_study = epochs_to_study.copy()

        # Basic signal properties 
        self.all_channel_names  = self.epochs_to_study.ch_names
        self.number_of_channels = len(self.all_channel_names)
        self.sfreq              = self.epochs_to_study.info["sfreq"]    # EEG sampling rate (Hz)
        self.times              = self.epochs_to_study.times          # time axis (s)

        # Region of Interest (ROI) 
        # Convert tmin/tmax to a slice of sample indices within the epoch.
        self.roi = self._extract_ROI(
            self.times, tmin_roi=tmin, tmax_roi=tmax, full_time=len(self.times)
        )

        # ICA decomposition
        # Fit ICA on the epochs and extract the IC source time-series.
        self.ICA_applied = self.apply_ICA_on_epochs(
            self.epochs_to_study.copy(),
            number_IC=self.number_of_ICs,
            rand_state=rand_state,
        )
        self.sources      = self.ICA_applied.get_sources(self.epochs_to_study.copy())
        self.sources_data = self.sources.get_data(copy=True)  # shape: (epochs, ICs, samples)

        # Unpack dimensions for convenience
        self.num_epochs, self.num_of_sources, self.num_samples = self.sources_data.shape

        # Manual IC selection (only when ITC is not used) 
        if not use_ITC:
            print(
                "The sources will be plotted. Right-click on each source time-series "
                "to inspect its properties. After reviewing the components and closing "
                "the figure, enter the selected component index below.\n"
                "NOTE: Do NOT remove components by left-clicking on them."
            )
            self.ICA_applied.plot_sources(self.epochs_to_study.copy(), block=True)
            plt.draw()
            plt.pause(0.1)
            self.selected_component = int(
                input("Enter the component index that best resembles ERP activity in the ROI: ")
            )

        # Run CSC method
        self.CSC_method_info = self.Component_Space_Correlation(max_lag_time = self.max_lag_time)

        # Plot ICs after Component Selection if necassery.
        if self.plot_ICA_sources_obtained:
            self.ICA_applied.plot_sources(self.epochs_to_study.copy(), block=True)
            plt.draw()
            plt.pause(0.1)

        # Optionally run SSC method
        if apply_SSC_method:
            self.SSC_method_info = self.Sensor_Space_Correlation()

    # =========================================================================
    # Component Space Correlation (CSC)
    # =========================================================================

    def Component_Space_Correlation(self, max_lag_time = 0):
        """
        Compute Normalized Cross-Correlation (NCC) between each epoch and the
        trial-average in component space (i.e., after ICA decomposition).

        For every IC source and every epoch, the NCC between that epoch's
        source waveform and the mean source waveform (over all epochs) is
        computed within the ROI. The IC that best captures the ERP of interest
        is selected either via ITPC (if "self.use_ITC" is True) or via the
        index stored in "self.selected_component" (manual selection).

        Returns
        -------
        dict with keys:
            - max_lag_index_NCC           : int — max lag in samples
            - NCC_Matrix                  : ndarray (epochs × ICs) — peak NCC per epoch/IC
            - NCC_lag_Matrix              : ndarray (epochs × ICs) — lag at peak NCC
            - ITC info                    : dict or None — ITPC results (None if manual)
            - selected comp correlation values: ndarray (epochs,) — NCC scores for chosen IC
            - selected epochs indices     : bool ndarray (epochs,) — mask for NCC ≥ 0
            - sorted epochs indices       : int ndarray (epochs,) — descending NCC order
            - selected epochs             : mne.Epochs — epochs with NCC ≥ 0 (IMPORTANT)
            - sorted epochs               : mne.Epochs — all epochs, best-first
        """
        # Slice source data to the ROI — shape: (epochs, ICs, roi_samples)
        sources_data_roi = self.sources_data[:, :, self.roi]

        # Convert the max-lag time to a sample count
        max_lag_index_NCC = int(self.sfreq * max_lag_time)

        # Allocate result matrices
        NCC_Matrix     = np.zeros((self.num_epochs, self.num_of_sources))  # peak NCC values
        NCC_lag_Matrix = np.zeros((self.num_epochs, self.num_of_sources))  # lag at peak NCC

        # Compute NCC for every IC × epoch pair
        for source_i in range(self.num_of_sources):
            # Extract this IC's waveform for all epochs in the ROI
            source_epochs_roi = sources_data_roi[:, source_i, :]           # (epochs, roi_samples)
            avg_epochs_roi    = np.mean(source_epochs_roi, axis=0)         # (roi_samples,)

            for epoc_i in range(self.num_epochs):
                epoch_to_correlate_roi = source_epochs_roi[epoc_i, :]

                lags_epoc_i, NCC_epoc_i = self._normalized_cross_correlation(
                    epoch_to_correlate_roi,
                    avg_epochs_roi,
                    max_lag=max_lag_index_NCC,
                )

                # Store the peak NCC value and the index at which it occurred
                NCC_lag_Matrix[epoc_i, source_i] = np.argmax(NCC_epoc_i)
                NCC_Matrix[epoc_i, source_i]     = np.max(NCC_epoc_i)

        # Select the ERP-relevant IC
        if self.use_ITC:
            # Automatic selection: choose the IC with the highest mean ITPC in the ROI
            itc_dict = self.study_itc(self.sources, self.roi)
            self.selected_component = np.argmax(itc_dict["Mean ITC in ROI for each component"])
            
        else:
            # Manual selection: component index already stored in self.selected_component
            itc_dict = None
        print(f"Selected IC is {self.selected_component}")
        # Build epoch selection based on the chosen IC
        # NCC scores for every epoch from the selected IC
        selected_comp_correlation_values = NCC_Matrix[:, self.selected_component]

        # Boolean mask: keep epochs whose NCC with the average is non-negative
        mask = selected_comp_correlation_values >= 0

        # Integer indices that sort epochs from highest to lowest NCC
        sorted_mask = np.argsort(selected_comp_correlation_values)[::-1]

        selected_epochs = self.epochs_to_study.copy()[mask]         # epochs passing the threshold
        sorted_epochs   = self.epochs_to_study.copy()[sorted_mask]  # all epochs, ranked by NCC

        return {
            "max_lag_index_NCC"              : max_lag_index_NCC,
            "NCC_Matrix"                     : NCC_Matrix,          # (epochs × ICs) peak NCC
            "NCC_lag_Matrix"                 : NCC_lag_Matrix,       # (epochs × ICs) lag at peak
            "ITC info"                       : itc_dict,
            "selected comp correlation values": selected_comp_correlation_values,
            "selected epochs indices"        : mask,
            "sorted epochs indices"          : sorted_mask,
            "selected epochs"                : selected_epochs,
            "sorted epochs"                  : sorted_epochs,
        }

    # =========================================================================
    # Sensor Space Correlation (SSC)
    # =========================================================================

    def Sensor_Space_Correlation(self, max_lag_time = 0):
        """
        Compute Normalized Cross-Correlation (NCC) between each epoch and the
        channel-wise evoked average in sensor space (SSC).

        For each EEG channel, the NCC between every individual epoch and the
        baseline-corrected evoked response is computed within the ROI. The
        per-epoch score is then averaged across channels to rank epochs.

        Returns
        -------
        dict with keys:
            - max_lag_index_NCC           : int — max lag in samples
            - NCC_Matrix                  : ndarray (epochs × channels) — peak NCC
            - NCC_lag_Matrix              : ndarray (epochs × channels) — lag at peak NCC
            - NCC(t)                      : ndarray (epochs × channels × lags) — full NCC
            - sorted NCC epochs           : mne.Epochs — all epochs, best-first
            - sorted NCC indx             : int ndarray — descending NCC order (by mean)
            - epochs selected with pos corr"": mne.Epochs — epochs with mean NCC > 0
            - pos_corr_epochs_indx        : int ndarray — indices of epochs with NCC > 0
        """
        # Raw EEG data — shape: (epochs, channels, samples)
        epochs_data = self.epochs_to_study.get_data(copy=True)
        self.all_channel_names = self.epochs_to_study.ch_names

        # Convert the max-lag time to a sample count
        max_lag_index = int(max_lag_time * self.sfreq)

        # Extract ROI data
        # Shape: (epochs, channels, roi_samples)
        data_for_metric_calculation = epochs_data[:, :, self.roi]

        # Compute the reference (evoked) signal
        # Baseline-correct with a (-0.2, 0) s window, then average across epochs.
        average_of_epochs = self.epochs_to_study.copy().apply_baseline((-0.2, 0)).average()
        # Shape: (channels, roi_samples)
        all_channels_average_metric_data = average_of_epochs.get_data()[:, self.roi]

        # Allocate result matrices
        NCC_matrix   = np.zeros((self.num_epochs, self.number_of_channels), dtype=float)
        NCC_matrix_t = np.zeros(
            (self.num_epochs, self.number_of_channels, 2 * max_lag_index + 1), dtype=float
        )
        NCC_lags = np.zeros((self.num_epochs, self.number_of_channels), dtype=float)

        # Compute NCC for every channel × epoch pair
        for c in range(self.number_of_channels):
            # Reference waveform for this channel (evoked ROI)
            reference_signal = all_channels_average_metric_data[c, :]  # (roi_samples,)

            for n in range(self.num_epochs):
                epoch_signal = data_for_metric_calculation[n, c, :]    # (roi_samples,)

                lag_indices_NCC, NCC_output_t = self._normalized_cross_correlation(
                    epoch_signal, reference_signal, max_lag=max_lag_index
                )

                # Find the lag that yields the maximum NCC
                max_NCC_idx_in_valid = np.argmax(NCC_output_t)

                # Store results
                NCC_matrix_t[n, c, :] = NCC_output_t
                NCC_matrix[n, c]      = NCC_output_t[max_NCC_idx_in_valid]
                NCC_lags[n, c]        = lag_indices_NCC[max_NCC_idx_in_valid]

        # Rank epochs by their mean NCC across channels
        # Per-epoch score: average NCC across all channels
        Epochs_NCC_mean    = np.mean(NCC_matrix, axis=1)                # (epochs,)
        sorted_NCC_indxs   = np.argsort(Epochs_NCC_mean)[::-1]          # best → worst
        sorted_NCC_epochs  = self.epochs_to_study.copy()[sorted_NCC_indxs]

        # Select only epochs whose mean NCC is positive (above-chance correlation)
        pos_corr_epochs_indx          = np.where(Epochs_NCC_mean > 0)[0]
        selected_epochs_with_pos_corr = self.epochs_to_study.copy()[pos_corr_epochs_indx]

        return {
            "max_lag_index_NCC"             : max_lag_index,
            "NCC_Matrix"                    : NCC_matrix,
            "NCC_lag_Matrix"                : NCC_lags,
            "sorted NCC epochs"             : sorted_NCC_epochs,
            "sorted NCC indx"               : sorted_NCC_indxs,
            "NCC(t)"                        : NCC_matrix_t,
            "epochs selected with pos corr" : selected_epochs_with_pos_corr,
            "pos_corr_epochs_indx"          : pos_corr_epochs_indx,
        }

    # =========================================================================
    # Private helper function: Normalized Cross-Correlation
    # =========================================================================

    def _normalized_cross_correlation(self, x, y, max_lag=None):
        """
        Compute the normalized cross-correlation (NCC) between two 1-D signals.

        Parameters
        ----------
        x : np.ndarray
            First 1-D input signal.
        y : np.ndarray
            Second 1-D input signal. Must have the same length as "x".
        max_lag : int or None, optional
            Maximum absolute lag (in samples) to evaluate.
            If None, the full range [-(N-1), N-1] is used.

        Returns
        -------
        lags : np.ndarray
            Array of lag values evaluated (integers).
        rho_xy : np.ndarray
            NCC values corresponding to each lag in "lags".

        """
        # Input validation
        if not isinstance(x, np.ndarray):
            raise ValueError("Inputs should be numpy arrays")
        if not isinstance(y, np.ndarray):
            raise ValueError("Inputs should be numpy arrays")
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("Input signals must be 1D arrays.")
        if len(x) != len(y):
            raise ValueError("Input signals x and y must have the same length")

        N = len(x)  # Common length of both signals

        # Determine lag range
        # Full range: -(N-1) to (N-1). With max_lag, restrict to ±max_lag.
        if max_lag is None:
            lags = np.arange(-(N - 1), N)
        else:
            effective_max_lag = min(max_lag, N - 1)
            lags = np.arange(-effective_max_lag, effective_max_lag + 1)

        rho_xy = np.zeros_like(lags, dtype=float)  # NCC result vector (one value per lag)

        # Store overlapping segments for optional visualisation
        x_segments = []
        y_segments = []

        # Main NCC loop over lags
        for i, tau in enumerate(lags):
            # For lag τ we need pairs (x[t], y[t+τ]) for valid indices t.
            # Valid t range: t ≥ 0 and t+τ ≥ 0  →  t ≥ max(0, -τ)
            #                t < N and t+τ < N   →  t < min(N, N-τ)
            start_t_for_x = max(0, -tau)
            end_t_for_x   = min(N, N - tau)

            # Slice the overlapping portions from each signal
            x_segment = x[start_t_for_x : end_t_for_x]
            y_segment = y[start_t_for_x + tau : end_t_for_x + tau]

            x_segments.append(x_segment)
            y_segments.append(y_segment)

            num_overlap_points = len(x_segment)

            if num_overlap_points == 0:
                # No overlap at this lag → correlation is undefined; set to 0
                rho_xy[i] = 0.0
                continue

            # Local statistics of the overlapping segments
            x_mean = np.mean(x_segment)
            y_mean = np.mean(y_segment)
            x_std  = np.std(x_segment)
            y_std  = np.std(y_segment)

            # Numerator: covariance sum over the overlapping window
            numerator   = np.sum((x_segment - x_mean) * (y_segment - y_mean))
            # Denominator: product of stds × number of overlapping samples
            denominator = x_std * y_std * len(x_segment)

            if denominator == 0:
                # Constant segment → correlation is undefined; set to 0
                rho_xy[i] = 0.0
            else:
                rho_xy[i] = numerator / denominator

        return lags, rho_xy

    # =========================================================================
    # Inter-Trial Phase Coherence (ITPC) helper
    # =========================================================================

    def study_itc(self, sources_to_study, roi):
        """
        Compute Inter-Trial Phase Coherence (ITPC / ITC) for each IC source
        using a Morlet wavelet TFR, then return the mean ITPC within the ROI.

        The frequency range 2–20 Hz is sampled at 8 logarithmically-spaced
        points. Cycle count scales with frequency (freqs × 0.2).

        Parameters
        ----------
        sources_to_study : mne.Epochs
            IC source epochs (output of "ICA.get_sources()").
        roi : slice or array-like
            Sample indices defining the region of interest.

        Returns
        -------
        dict with keys:
            - Components ITC            : list of ITC AverageTFR objects, one per IC
            - Mean ITC in ROI for each component: list of float — mean ITPC in ROI
            - Max Component ITC         : int — index of IC with highest mean ITPC
            - power                     : list of power AverageTFR objects, one per IC
        """
        number_of_sources = len(sources_to_study.info["ch_names"])

        # Frequency axis: 8 points log-spaced between 2 and 20 Hz
        freqs    = np.logspace(*np.log10([2, 20]), num=8)
        n_cycles = freqs * 0.2  # Shorter cycles at low freqs, longer at high freqs

        comp_itc   = []
        comp_power = []

        # Compute TFR (Morlet) separately for each IC
        for i in range(number_of_sources):
            power, itc = sources_to_study.compute_tfr(
                method="morlet",
                freqs=freqs,
                n_cycles=n_cycles,
                average=True,
                return_itc=True,
                decim=1,
                picks=i,
            )
            comp_itc.append(itc)
            comp_power.append(power)

        # Summarise ITPC within the ROI for each IC
        # For each IC, average the ITPC values across all frequencies and ROI samples.
        mean_itcs_roi = [
            np.mean(comp_itc[i].data[0][:, roi].flatten())
            for i in range(number_of_sources)
        ]

        return {
            "Components ITC"                    : comp_itc,
            "Mean ITC in ROI for each component": mean_itcs_roi,
            "Max Component ITC"                 : np.argmax(mean_itcs_roi),
            "power"                             : comp_power,
        }

    # =========================================================================
    # ICA fitting helper
    # =========================================================================

    def apply_ICA_on_epochs(self, epochs_to_study, number_IC, rand_state):
        """
        Fit an MNE ICA object on the provided epochs.

        Parameters
        ----------
        epochs_to_study : mne.Epochs
            Epochs on which ICA will be fitted.
        number_IC : int or float
            Number of ICs (int) or explained-variance fraction (float 0–1).
        rand_state : int
            Random seed for reproducibility.

        Returns
        -------
        ica_on_epochs : mne.preprocessing.ICA
            The fitted ICA object (use ".get_sources()" to extract IC time-series).
        """
        epochs_copy = epochs_to_study.copy()

        ica_on_epochs = ICA(
            n_components=number_IC,
            max_iter="auto",
            random_state=rand_state,
        )
        ica_on_epochs.fit(epochs_copy)

        return ica_on_epochs
    
    # =========================================================================
    # Extracting ROI Slice helper
    # =========================================================================

    def _extract_ROI(self, epochs_time_axis, tmin_roi, tmax_roi, full_time):
        if tmin_roi == np.nan:
            tmin_roi = 0.1
            print(f"tmin_roi is set to 0.1 because the input was nan,  this is only valid in case of extracting roi automatically!")
        if tmax_roi == np.nan:
            tmax_roi = 0.2
            print(f"tmax_roi is set to 0.2 because the input was nan,  this is only valid in case of extracting roi automatically!")
        
        # Convert ROI times (seconds) to sample indices relative to `times_for_analysis`
        roi_start_idx = np.where(epochs_time_axis >= tmin_roi)[0]
        if len(roi_start_idx) == 0 or roi_start_idx[0] >= full_time:
            raise ValueError(f"tmin_roi ({tmin_roi}s) is outside or at the very end "
                                f"of the epoch time range ({epochs_time_axis.min()}s - {epochs_time_axis.max()}s).")
        roi_start_idx = roi_start_idx[0] # Take index of the first sample in the range

        roi_end_idx = np.where(epochs_time_axis <= tmax_roi)[0]
        if len(roi_end_idx) == 0 or roi_end_idx[-1] < 0:
            raise ValueError(f"tmax_roi ({tmax_roi}s) is outside or at the very beginning "
                                f"of the epoch time range ({epochs_time_axis.min()}s - {epochs_time_axis.max()}s).")
        roi_end_idx = roi_end_idx[-1] # Take index of the last sample in the range

        if roi_start_idx >= roi_end_idx:
            raise ValueError(f"ROI start time ({tmin_roi}s) results in an index ({roi_start_idx}) "
                                f"that is not strictly before the ROI end time ({tmax_roi}s) "
                                f"index ({roi_end_idx}). Adjust ROI boundaries.")

        data_slice_for_metric = slice(roi_start_idx, roi_end_idx + 1) # +1 to include the end sample
        print(f"Metric calculation will use ROI from {tmin_roi * 1000:.0f}ms to {tmax_roi * 1000:.0f}ms "
                f"(samples {roi_start_idx} to {roi_end_idx}).")

        return data_slice_for_metric