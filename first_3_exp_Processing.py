''' 
The code here is used to process the first three experiments in this study for TP1, TP2, TP3 as they are recorded in different way compared 
to other experiments, The "On Pulse" parameter in Synapse was not used while recording these data which was then used to track each stimulus played.
The TDT data here only contains the onsets of the Stimuli trains not the stimulus inside the trains so the code works on getting each stimulus onset
and classify them in to different events each correpsonding to the there properties of SOA, frequency and amplitude.

The idea is to define the orded of the stimuli trains which is already documented for each participant to create event_id dictionary that represents
the id of each stimulus which will be used in creating the mne objects


'''
import tdt
import numpy as np
import matplotlib
matplotlib.use("TkAgg") 
import matplotlib.pyplot as plt
import mne
from autoreject import get_rejection_threshold
import os
from scipy.signal import correlate
import math
import tkinter as tk
from tkinter import filedialog, messagebox
# Trains original Table properties

def process_function(tp, save_dir=None):
    print(f"Processing {tp}...")
    
    def build_config(tp, events_id):
        return {
            'TP': tp,
            'stimulus_duration': 0.1,
            'events_id': events_id,
            'apply_ICA': True,
            'num_components': 15,
            'lfreq': 1.0,
            'hfreq': 20.0,
            'tmin': -0.2,
            'tmax': 0.5,
            'reject_epocs': True,
            'common_average': True,
            'use_TDT_blocks_onset': True
        }

    if tp.startswith("TP1"):
        print("In TP1 two directories will be processed...")

        # TP1
        events_id1, file_path1 = get_info("TP1")
        config1 = build_config("TP1", events_id1)
        processing_object1 = TDT_file_analysis_corr_exp(file_path=file_path1, **config1)

        # TP1_2nd
        events_id2, file_path2 = get_info("TP1_2nd")
        config2 = build_config("TP1_2nd", events_id2)
        processing_object2 = TDT_file_analysis_corr_exp(file_path=file_path2, **config2)

        # Combine epochs
        conc_epoch = mne.concatenate_epochs([processing_object1.epochs_clean, processing_object2.epochs_clean])

        if save_dir:
            conc_epoch.save(f"{save_dir}/clean-epo.fif", overwrite=True)
            processing_object1.ica_obtained.save(f"{save_dir}/-ica1.fif", overwrite=True)
            processing_object2.ica_obtained.save(f"{save_dir}/-ica2.fif", overwrite=True)

    else:
        events_id, file_path = get_info(tp)
        config = build_config(tp, events_id)
        processing_object = TDT_file_analysis_corr_exp(file_path=file_path, **config)

        if save_dir:
            processing_object.save_object(save_dir)


def choose_directory(tp):
    directory = filedialog.askdirectory(title=f"Select Save Directory for {tp}")
    if directory:
        save_dirs[tp].set(directory)

def run_processing():
    selected_tps = [tp for tp, var in tp_vars.items() if var.get()]
    if not selected_tps:
        messagebox.showwarning("No Selection", "Please select at least one TP to process.")
        return

    for tp in selected_tps:
        save_dir = save_dirs[tp].get() or None
        process_function(tp, save_dir)
        

events_prop = {
    1:'1000SOA_125Hz_silent',
    2:'1000SOA_500Hz_20dBHL',
    3:'1000SOA_500Hz_30dBHL',
    4:'1000SOA_500Hz_60phon',
    5:'1000SOA_125Hz_20dBHL',
    6:'1000SOA_125Hz_30dBHL',
    7:'1000SOA_125Hz_60phon',
    8:'500SOA_500Hz_20dBHL',
    9:'500SOA_500Hz_30dBHL',
    10:'500SOA_500Hz_60phon',
    11:'500SOA_125Hz_20dBHL',
    12:'500SOA_125Hz_30dBHL',
    13:'500SOA_125Hz_60phon'
}

main_path = r"C:\Users\mkanna02\Documents\Component Space Correlation\Recorded EEG data and Processed Data"


def get_info(TP):
    """Function that reutrn the events_id dictionary and file_path that is the input to the function"""
    # TP should be a string variable one of the following: TP1, TP2 or TP3
    if TP == 'TP1':
        # Two file are recorded so we need to process each alone.
        order = [1,4,2,3,7,5,10,13,11,12,8,9]
        directory = r"Main Dataset\TP1\TP1_Main"
        file_path = os.path.join(main_path, directory)
        events_id = {events_prop[i]: o+1 for o, i in enumerate(order)}
    elif TP == 'TP1_2nd':
        directory = r"Main Dataset\TP1\TP1_Second_Rec_1000SOA_125Hz_30dBHL"
        file_path = os.path.join(main_path, directory)
        events_id = {'1000SOA_125Hz_30dBHL': 13}
    elif TP == 'TP2':
        order = [1,10,3,7,12,4,2,8,11,6,13,9,5]
        directory = r"Main Dataset\TP2"
        file_path = os.path.join(main_path, directory)
        events_id = {events_prop[i]: o+1 for o, i in enumerate(order)}
    elif TP == 'TP3':
        order = [1,10,3,7,12,4,2,8,11,6,13,9,5]
        directory = r"Main Dataset\TP3"
        file_path = os.path.join(main_path, directory)
        events_id = {events_prop[i]: o+1 for o, i in enumerate(order)}
    else:
        raise ValueError("You should enter of the following inputs as str: 'TP1, TP1_2nd, TP2, TP3'.")
    return events_id, file_path


class TDT_file_analysis_corr_exp:
    """ Class to Process Tucker Davis Recorded Data to mne Objects"""
    def __init__(self, file_path, TP, stimulus_duration, events_id, use_TDT_blocks_onset = True, tmin = -0.2, tmax = 1.5, lfreq = 1.0, hfreq = 6.0, apply_ICA = True, num_components = None, load_data = False, reject_epocs = False, common_average = True, include_ECG = True):
        if load_data:
            data_directories = {
                'raw': os.path.join(file_path, r'-raw.fif'),
                'epochs_clean': os.path.join(file_path, r'clean-epo.fif'),
                'ica_obtained': os.path.join(file_path, r'-ica.fif')
            }
            if os.path.exists(data_directories['raw']):
                self.raw = mne.io.read_raw(data_directories['raw'])
            else:
                print("No raw data found to load") 

            if os.path.exists(data_directories['epochs_clean']):
                self.epochs_clean = mne.read_epochs(data_directories['epochs_clean'])
            else:
                print("No clean epochs data found to load")

            if os.path.exists(data_directories['evoked_clean']):
                self.evoked_clean = mne.read_evokeds(data_directories['evoked_clean'])
            else:
                print("No clean evoked data found to load")
            
            if os.path.exists(data_directories['ica_obtained']):
                self.ica_obtained = mne.preprocessing.read_ica(data_directories['ica_obtained'])
            else:
                print("No ICA data found to load")
        else:
            
            TDT_data = tdt.read_block(file_path)
            self.stimulus_duration = stimulus_duration
            self.event_id = events_id
            self.stim_train = TDT_data.streams.aS2r.data #Stimulus train played by source that can be plotted
            self.stim_train_sampling_rate = TDT_data.streams.aS2r.fs # Stimulus Train sampling Rate
            self.EEG_sampling_rate = TDT_data.streams.Wav1.fs # EEG Sampling Rate
            # I am taking the onset of stim trains as I recorded the data without "on Pulse" parameter ON, so the  
            # onset of the stim trains is only stored in the .epocs variable 
            self.events_block_onsets = TDT_data.epocs.W2fr.onset * self.EEG_sampling_rate 
            self.use_TDT_blocks_onset = use_TDT_blocks_onset
            
            onsets_samples = self.find_stimulus_onsets(data_array = self.stim_train,  stim_train_sampling_rate=self.stim_train_sampling_rate, stim_duration=self.stimulus_duration, min_preceding_zeros=50)
            # Plot the Stimulus Train and corresponding onsets
            num_samples = len(self.stim_train)
            duration = num_samples / self.stim_train_sampling_rate
            sampling_period = 1 / self.stim_train_sampling_rate
            time_axis = np.arange(0, duration, sampling_period)

            plt.plot(time_axis, self.stim_train)
            for indxs, onse in enumerate(onsets_samples[0,:]):
                rr = (onse / self.EEG_sampling_rate)
                plt.vlines(rr, ymin=-1*onsets_samples[1,indxs], ymax=onsets_samples[1,indxs], color = 'r')
            plt.show()
            if TP == "TP1" or "TP1_2nd":
                self.events = self.create_event_for_TP1(onsets_samples, tolerance = 1e-4)
            else:
                self.events = self.create_event(onsets_samples, tolerance = 1e-4)
            ##################
            #print the start of each event
            events_order = self.events[:,2]
            unique_events = np.unique(events_order)
            print(f"Unique events: {unique_events}")
            found_e = []
            for e in range(self.events.shape[0]):
                event_s = self.events[e,2]
                if event_s not in found_e:
                    found_e.append(event_s)
                    for key, value in self.event_id.items():
                        if value == event_s:
                            print(f"{key} block starts at {self.events[e,0]/self.EEG_sampling_rate}s.")
                            break  # Stop the loop once the key is found
                    
            ##################
            channel_data = TDT_data.streams.Wav1.data
            num_channels = channel_data.shape[0]
            self.reject_epocs = reject_epocs
            self.CA = common_average
            self.include_ECG = include_ECG
            # Handling the name of channels
            if num_channels == 32:
                if include_ECG:
                    self.ch_names = [
                        'Fp1', 'Fp2', 'AF3', 'AF4', 'F7', 'F8', 'F3', 'F4', 'FC5', 'FC6', 
                        'FC1', 'FC2', 'T7', 'T8', 'C3', 'C4', 'CP5', 'CP6', 'CP1', 'CP2', 
                        'P7', 'P8', 'P3', 'P4', 'PO3', 'PO4', 'O1', 'O2', 'Fz', 'Pz', 'Oz', 'ECG'
                    ]
                else:
                    self.ch_names = [
                        'Fp1', 'Fp2', 'AF3', 'AF4', 'F7', 'F8', 'F3', 'F4', 'FC5', 'FC6', 
                        'FC1', 'FC2', 'T7', 'T8', 'C3', 'C4', 'CP5', 'CP6', 'CP1', 'CP2', 
                        'P7', 'P8', 'P3', 'P4', 'PO3', 'PO4', 'O1', 'O2', 'Fz', 'Pz', 'Oz', 'A2'
                    ]
            elif num_channels == 8:
                self.ch_names = ['Fp1','Fp2','Cz','C3','C4','O1','O2','Pz']
            else:
                raise ValueError('Invalid Input. Number of channels not supported (you must have 8 or 32 channel).')


            # Convert extracted numpy data to mne objects for better processing
            self._convert_data_to_mne_objects(data_collected = channel_data, num_channels_used = num_channels, tmin = tmin, tmax = tmax, lfreq = lfreq, hfreq = hfreq)

            # Apply ICA if requested
            if apply_ICA:
                
                self.ica_obtained = self._apply_ICA(num_components = num_components)
                if include_ECG:
                    ecg_epochs = mne.preprocessing.create_ecg_epochs(self.raw_filtered, tmin=-.5, tmax=.5)#, reject=reject)
                    ecg_inds, scores_ecg = self.ica_obtained.find_bads_ecg(ecg_epochs, method='ctps')
                    self.ica_obtained.plot_scores(scores_ecg, exclude=ecg_inds)

                #self.ica_obtained.exclude.extend(ecg_inds)
                self.plot_ica_components()
                self.plot_ica_sources()

                self.epochs_clean = self.ica_obtained.apply(self.epochs_no_baseline.copy().load_data())      
                epochs_clean_copy = self.epochs_clean.copy()
                self.evoked_clean = epochs_clean_copy.apply_baseline(baseline = (tmin, 0)).average(by_event_type=True)
                

    def plot_ica_components(self):
        self.ica_obtained.plot_components(show=True)
        plt.draw()
        plt.pause(0.1)

    def plot_ica_sources(self):
        self.ica_obtained.plot_sources(self.epochs_no_baseline, block = True)
        plt.draw()
        plt.pause(0.1)

    def _convert_data_to_mne_objects(self, data_collected, num_channels_used, tmin, tmax, lfreq, hfreq):
        montage = mne.channels.make_standard_montage("standard_1020")
        if num_channels_used == 32:
            if self.include_ECG:
                ch_types = ['eeg'] * 31 + ['ecg']
            else:
                ch_types = ['eeg'] * 32
        else:
             ch_types = ['eeg'] * num_channels_used
        info = mne.create_info(ch_names= self.ch_names, sfreq= self.EEG_sampling_rate, ch_types=ch_types)

        self.raw = mne.io.RawArray(data_collected, info)
        self.raw.plot(block = True) # Mark bad channel before or after common average? , after analysing both, there was no big difference but marking bad channel is better before
        self.raw = mne.add_reference_channels(self.raw,'Cz')  
        self.raw.set_montage(montage)
        if self.CA:
            self.raw_orig = self.raw.copy()
            self.raw.set_eeg_reference(ref_channels='average',projection=True) # Check the projection parameter effect
            self.raw.plot(block = True)
        else:
            self.raw.plot(block = True)
        self.raw_filtered = self.raw.copy()
        
        self.picks_eeg = mne.pick_types(self.raw.info,eeg=True) # For applying ICA on good channels only
        #self.raw_filtered.notch_filter(freqs=[50], picks='all')
        self.raw_filtered.filter(l_freq=lfreq, h_freq=hfreq, method='iir', iir_params=None)

        self.epochs_no_baseline = mne.Epochs(self.raw_filtered, self.events, self.event_id, tmin= tmin, tmax=tmax, baseline = None, reject = None)

        if self.reject_epocs:
            reject = get_rejection_threshold(self.epochs_no_baseline, decim=2)
            self.epochs_no_baseline.drop_bad(reject = reject) # Reject Epochs using autoreject library
        epochs_no_baseline_copy = self.epochs_no_baseline.copy()

        # calculate EP after applying baseline for epoch data without cleaning 
        self.evoked = epochs_no_baseline_copy.apply_baseline((tmin,None)).average(by_event_type=True)

    def _apply_ICA(self, num_components = None):
        if num_components is None:
            num_components = int(input('Enter the number of ICA components: '))
        #self.epochs_no_baseline.load_data().filter(l_freq=1, h_freq = None, fir_design="firwin")
        EPOCHS_1 = self.epochs_no_baseline.copy() #.load_data().filter(l_freq = 1.0, h_freq = None)
        ica_on_epochs = mne.preprocessing.ICA(n_components=num_components, random_state=97, max_iter='auto', method='picard', fit_params=dict(extended=True))
        ica_on_epochs.fit(EPOCHS_1, picks=self.picks_eeg)
        return ica_on_epochs
    
    def find_stimulus_onsets(self, data_array,  stim_train_sampling_rate, stim_duration, min_preceding_zeros=50):
        """
        Finds the sample numbers of stimulus onsets in a numpy array,
        where a stimulus onset is defined as a transition from zero to a non-zero value,
        preceded by at least 'min_preceding_zeros' consecutive zeros.

        Args:
            data_array (np.array): The input numpy array containing stimuli and zeros.
            stim_train_sampling_rate (float): The stimuli sampling rate 
            min_preceding_zeros (int): The minimum number of consecutive zeros
                                        required immediately before an onset.
            stim_duration (float): Stimulus duration used to define unique amplitudes for each stimulus to be able to 
                                    to seperate them.
        Returns:
            list: A list of sample numbers (indices) where stimuli onsets occur and its corresponding maximum amplitude on the seconds
            index to define the stimulus amplitude.
        """
        onsets = []
        maximums = []
        # Pad the array with zeros at the beginning to handle onsets at the very start
        # if they meet the zero-preceding criteria
        padded_array = np.pad(data_array, (min_preceding_zeros, 0), 'constant', constant_values=0)

        # I am starting from min_preceding_zeros as I already padded zeros before first original sample.
        for i in range(min_preceding_zeros, len(padded_array)):
            # Check if the current element is non-zero
            if padded_array[i] != 0:
                # Check if the previous element was zero
                if padded_array[i-1] == 0:
                    # Check if there are 'min_preceding_zeros' zeros before the current non-zero value
                    has_enough_zeros = True
                    for j in range(1, min_preceding_zeros + 1):
                        if padded_array[i - j] != 0:
                            has_enough_zeros = False
                            break
                    if has_enough_zeros:
                        # Append the original index (after accounting for padding)
                        current_onset_index = i - min_preceding_zeros
                        onsets.append(current_onset_index)
                        # Take the peak value in the current stimulus to define its unique value
                        # I added 4577 sample depedning on the sampling rate of the Stimulus Train.
                        # The stimulus is 100ms => (0.1 * TDT_data.streams.aS2r.fs)/2
                        # Take the maximum value after the onset between the onset and 187.5 ms
                        search_interval = int((stim_duration * stim_train_sampling_rate) / 2)
                        max_amp_current_stim = np.max(data_array[current_onset_index:current_onset_index + search_interval]) 
                        maximums.append(max_amp_current_stim)
        onsets_n = (onsets / stim_train_sampling_rate) * self.EEG_sampling_rate
        final_result = [onsets_n, maximums]
        return np.array(final_result)

    def create_event(self, stim_data, tolerance = 1e-4):
        """ Create events with onsets and its corresponding id which will be fed to mne library to read epochs """
        sorted_events = np.sort(np.array(list(self.event_id.values())))
        number_of_events = len(sorted_events)
        indx = 0
        event_id_c = sorted_events[indx]
        events_list = []
        for x in range(stim_data.shape[1]):
            if x == 0: # The first onset is always added as first event happened
                events_list.append([int(stim_data[0][x]), 0, event_id_c])
            else:
                if math.isclose(stim_data[1][x], stim_data[1][x - 1], rel_tol = tolerance): # check if the current stimulus have same amp as previouse one 
                    if indx == number_of_events-1: # don't check the onset of the block if we arrive at the last block
                        events_list.append([int(stim_data[0][x]), 0, event_id_c])
                    else:
                        if self.use_TDT_blocks_onset:
                            # check if current onset stimulus same as onset of the next event block to check if we switch to the next frequency block
                            if not (np.abs(self.events_block_onsets[indx+1] - int(stim_data[0][x])) < 1): 
                                events_list.append([int(stim_data[0][x]), 0, event_id_c])
                            else:
                            
                                indx += 1
                                event_id_c = sorted_events[indx]
                                events_list.append([int(stim_data[0][x]), 0, event_id_c])
                        else:
                            events_list.append([int(stim_data[0][x]), 0, event_id_c])
                else:
                    indx += 1
                    event_id_c = sorted_events[indx]
                    events_list.append([int(stim_data[0][x]), 0, event_id_c])
        event_id=np.array([np.array(event_c) for event_c in events_list])
        print(f"event_id shape is {event_id.shape}")
        return event_id
    
    def create_event_for_TP1(self, stim_data, tolerance = 1e-4):
        """ Create events with onsets and its corresponding id which will be fed to mne library to read epochs """
        sorted_events = np.sort(np.array(list(self.event_id.values())))
        number_of_events = len(sorted_events)
        indx = 0
        event_id_c = sorted_events[indx]
        events_list = []
        skip_stimulus = 16
        x = 0
        exception_flag = True
        while x < stim_data.shape[1]:
            if indx == 6 and exception_flag:
                x += skip_stimulus   # skip 16 onsets (epochs) when reaching index 6 (7th train)
                current_onset = stim_data[0][x]
                exception_flag = False
            else:
                current_onset = stim_data[0][x]

            if x == 0: # The first onset is always added as first event happened
                events_list.append([int(current_onset), 0, event_id_c])
                x+=1
            else:
                if math.isclose(stim_data[1][x], stim_data[1][x - 1], rel_tol = tolerance): # check if the current stimulus have same amp as previouse one 
                    if indx == number_of_events-1: # don't check the onset of the block if we arrive at the last block
                        events_list.append([int(current_onset), 0, event_id_c])
                        x+=1
                    else:
                        if self.use_TDT_blocks_onset:
                            # check if current onset stimulus same as onset of the next event block to check if we switch to the next frequency block
                            if not (np.abs(self.events_block_onsets[indx+1] - int(current_onset)) < 1):
                                events_list.append([int(current_onset), 0, event_id_c])
                                x+=1
                            else:               
                                indx += 1
                                event_id_c = sorted_events[indx]
                                events_list.append([int(current_onset), 0, event_id_c])
                                x+=1
                        else:
                            events_list.append([int(current_onset), 0, event_id_c])
                            x+=1
                else:
                    indx += 1
                    event_id_c = sorted_events[indx]
                    events_list.append([int(current_onset), 0, event_id_c])
                    x+=1
        event_id=np.array([np.array(event_c) for event_c in events_list])
        print(f"event_id shape is {event_id.shape}")
        return event_id
    

    def save_object(self, file_name, create_report = True):
        ''' save mne object in .fif format'''
        self.epochs_clean.save(f"{file_name}/clean-epo.fif", overwrite=True)
        self.ica_obtained.save(f"{file_name}/-ica.fif", overwrite = True)

        if create_report:
            report = mne.Report(title="Report")
            report.add_epochs(epochs=self.epochs_clean, title = 'Epochs')
            report.save(f"{file_name}/-report.html", overwrite=True, open_browser=False) 

if __name__ == "__main__":
    # GUI
    root = tk.Tk()
    root.title("TP Processing")

    # TP options
    tp_options = ["TP1", "TP2", "TP3"]
    tp_vars = {tp: tk.BooleanVar() for tp in tp_options}
    save_dirs = {tp: tk.StringVar() for tp in tp_options}

    tk.Label(root, text="Select Datasets to Process and Save Directories:").pack(anchor="w", padx=10, pady=5)

    for tp in tp_options:
        frame = tk.Frame(root)
        frame.pack(anchor="w", padx=10, pady=2, fill="x")

        tk.Checkbutton(frame, text=tp, variable=tp_vars[tp]).pack(side="left")

        tk.Entry(frame, textvariable=save_dirs[tp], width=40).pack(side="left", padx=5)
        tk.Button(frame, text="Browse", command=lambda tp=tp: choose_directory(tp)).pack(side="left")

    # Run button
    tk.Button(root, text="Run Processing", command=run_processing).pack(pady=10)

    root.mainloop()