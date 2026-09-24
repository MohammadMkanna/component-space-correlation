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

# The dictionries provided here corresponds to the dBV value provided to the Tucker Davis System and saved in the Data
# They are used to track the loudness level as they related to measured dBSPL at the threshold for each participant
main_path = r"C:\Users\mkanna02\Documents\Component Space Correlation\Recorded EEG data and Processed Data"

TP_Info_Table = {
    "TP4": {
        "stimuli_500Hz_dBV": {
            int(-29.8): "60phon",
            int(-52.4): "30dBHL",
            int(-62.4): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-23.4): "60phon",
            int(-41): "30dBHL",
            int(-51): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP4")
    },
    "TP5": {
        "stimuli_500Hz_dBV": {
            int(-38.8): "60phon",
            int(-61.4): "30dBHL",
            int(-71.4): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-25.4): "60phon",
            int(-43): "30dBHL",
            int(-53): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP5")
    },
    "TP6": {
        "stimuli_500Hz_dBV": {
            int(-33.8): "60phon",
            int(-56.4): "30dBHL",
            int(-66.4): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-27.4): "60phon",
            int(-45): "30dBHL",
            int(-55): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP6")
    },
    "TP7": {
        "stimuli_500Hz_dBV": {
            int(-32.2): "60phon",
            int(-54.8): "30dBHL",
            int(-64.8): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-23.4): "60phon",
            int(-41): "30dBHL",
            int(-51): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP7")
    },
    "TP8": {
        "stimuli_500Hz_dBV": {
            int(-40.5): "60phon",
            int(-63.1): "30dBHL",
            int(-73.1): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-23.8): "60phon",
            int(-41.4): "30dBHL",
            int(-51.4): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP8")
    },
    "TP9": {
        "stimuli_500Hz_dBV": {
            int(-36.2): "60phon",
            int(-58.8): "30dBHL",
            int(-68.8): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-26.8): "60phon",
            int(-44.4): "30dBHL",
            int(-54.4): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP9")
    },
    "TP10": {
        "stimuli_500Hz_dBV": {
            int(-33.8): "60phon",
            int(-56.4): "30dBHL",
            int(-66.4): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-26.4): "60phon",
            int(-44): "30dBHL",
            int(-54): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP10")
    },
    "TP11": {
        "stimuli_500Hz_dBV": {
            int(-39.2): "60phon",
            int(-61.8): "30dBHL",
            int(-71.8): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-24.1): "60phon",
            int(-41.7): "30dBHL",
            int(-51.7): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP11")
    },
    "TP12": {
        "stimuli_500Hz_dBV": {
            int(-33.8): "60phon",
            int(-56.4): "30dBHL",
            int(-66.4): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-26.4): "60phon",
            int(-44): "30dBHL",
            int(-54): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP12")
    },
    "TP13": {
        "stimuli_500Hz_dBV": {
            int(-33.8): "60phon",
            int(-56.4): "30dBHL",
            int(-66.4): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-26.4): "60phon",
            int(-44): "30dBHL",
            int(-54): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP13")
    },
    "TP14": {
        "stimuli_500Hz_dBV": {
            int(-33.8): "60phon",
            int(-56.4): "30dBHL",
            int(-66.4): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-26.4): "60phon",
            int(-44): "30dBHL",
            int(-54): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP14")
    },
    "TP15": {
        "stimuli_500Hz_dBV": {
            int(-33.8): "60phon",
            int(-56.4): "30dBHL",
            int(-66.4): "20dBHL",
        },
        "stimuli_125Hz_dBV": {
            -120: "silent",
            int(-26.4): "60phon",
            int(-44): "30dBHL",
            int(-54): "20dBHL",
        },
        "file_name": os.path.join(main_path, r"Main Dataset\TP15")
    },

}


def choose_directory(tp):
    directory = filedialog.askdirectory(title=f"Select Save Directory for {tp}")
    if directory:
        save_dirs[tp].set(directory)


class TDT_file_analysis_corr_exp:
    def __init__(self, file_path, stimuli_500Hz_dBV, stimuli_125Hz_dBV, load_data = False, tmin = -0.2, tmax = 1.5, lfreq = 1.0, hfreq = 20.0, apply_ICA = True, num_components = None, reject_epocs = False, common_average = True, include_ECG = True):
        """ 
        Processing correlation experiments.
        file_path: the TDT file path recorded.
        stimuli_500Hz_dBV: dict containing the dBV value for each level at 500Hz (60phon, 30dBHL, 20dBHL)
        stimuli_125Hz_dBV: dict containing the dBV value for each level at 125Hz (60phon, 30dBHL, 20dBHL)
        load_data: False, Process the data, if True ignore the processing and load the available data in file_path.
        tmin:
        tmax:
        lfreq = 1.0, 
        hfreq = 20.0, 
        apply_ICA = True, 
        num_components = None, 
        reject_epocs = False, 
        common_average = True, 
        include_ECG = True
        """
        
        if load_data:
            data_directories = {
                'raw': file_path + '-raw.fif',
                'epochs_clean': file_path + 'clean-epo.fif',
                'evoked_clean': file_path + 'clean-ave.fif',
                'ica_obtained': file_path + '-ica.fif'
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
            self.TDT_data = tdt.read_block(file_path) # Read TDT data
            self.stim_train = self.TDT_data.streams.aS2r.data #Stimulus Strain played by source
            self.stim_train_sampling_rate = self.TDT_data.streams.aS2r.fs # Stimulus Train sampling Rate
            self.EEG_sampling_rate = self.TDT_data.streams.Wav1.fs # EEG Sampling Rate
            self.stimuli_500Hz_dBV = stimuli_500Hz_dBV
            self.stimuli_125Hz_dBV = stimuli_125Hz_dBV

            channel_data = self.TDT_data.streams.Wav1.data
            num_channels = channel_data.shape[0]
            self.reject_epocs = reject_epocs
            self.CA = common_average
            self.include_ECG = include_ECG
            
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
            
            self.create_events_and_events_id()

            # Convert extracted numpy data to mne objects for better processing
            self._convert_data_to_mne_objects(data_collected = channel_data, num_channels_used = num_channels, tmin = tmin, tmax = tmax, lfreq = lfreq, hfreq = hfreq)

            # Apply ICA if requested
            if apply_ICA:
                
                self.ica_obtained = self._apply_ICA(num_components = num_components)
                if include_ECG:
                    if 'ECG' not in self.raw.info['bads']:
                        ecg_epochs = mne.preprocessing.create_ecg_epochs(self.raw_filtered, tmin=-.5, tmax=.5)#, reject=reject)
                        ecg_inds, scores_ecg = self.ica_obtained.find_bads_ecg(ecg_epochs, method='ctps')
                        self.ica_obtained.plot_scores(scores_ecg, exclude=ecg_inds)
                    else:
                        print(f"Skipping ECG processing for — channel is marked bad")
 

                #self.ica_obtained.exclude.extend(ecg_inds)
                self.plot_ica_components()
                self.plot_ica_sources()

                self.epochs_clean = self.ica_obtained.apply(self.epochs_no_baseline.copy().load_data()) 

                if self.reject_epocs: # New adjustment (reject epochs after ICA)
                    reject = get_rejection_threshold(self.epochs_clean, decim=2)
                    self.epochs_clean.drop_bad(reject = reject) # Reject Epochs using autoreject library 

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

        self.epochs_no_baseline = mne.Epochs(self.raw_filtered, self.events, self.events_id, tmin= tmin, tmax=tmax, baseline = None, reject = None)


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
    
    def create_events_and_events_id(self):
        number_of_stimuli = len(self.TDT_data.epocs.Pper.data)
        # list that will be appended with the events detected to be changed to a numpy array 
        # forming the events matrix for epochs formation
        events_lists = []
        # events properties obtained e.g: 1000SOA_500Hz_60phon, 1000SOA_500Hz_20dBHL, ...etc with its corresponding id.
        # forming the event_id dictionray for epochs formation
        obtained_events_prop = {}
        # counter for changing the events id when it is detected
        events_found = 0
        for stimulus_indx in range(number_of_stimuli):
            stimulus_pulse_period = int(self.TDT_data.epocs.Pper.data[stimulus_indx])
            stimulus_freq = int(self.TDT_data.epocs.W2fr.data[stimulus_indx])
            stimulus_amp = int(self.TDT_data.epocs.W2ap.data[stimulus_indx])
            stimulus_EEG_onset_sample = int(self.TDT_data.epocs.W2ap.onset[stimulus_indx] * self.TDT_data.streams.Wav1.fs)

            if stimulus_freq == 500:
                stimulus_amp_prop = self.stimuli_500Hz_dBV[stimulus_amp]
            elif stimulus_freq == 125:
                stimulus_amp_prop = self.stimuli_125Hz_dBV[stimulus_amp]
            else:
                raise ValueError(f"{stimulus_freq} is not available!")
            
            stimulus_prop = f"{stimulus_pulse_period}SOA_{stimulus_freq}Hz_{stimulus_amp_prop}"
            if stimulus_prop not in obtained_events_prop: # if new event occur add it to the dict with new id
                events_found += 1
                obtained_events_prop[stimulus_prop] = events_found
                events_lists.append([stimulus_EEG_onset_sample, 0, obtained_events_prop[stimulus_prop]])
            else:
                events_lists.append([stimulus_EEG_onset_sample, 0, obtained_events_prop[stimulus_prop]])
            
        self.events = np.array([np.array(event_c) for event_c in events_lists])
        self.events_id = obtained_events_prop    

    def save_object(self, file_name, create_report = True):
        ''' save mne object in .fif format'''
        self.epochs_clean.save(f"{file_name}/clean-epo.fif", overwrite=True)
        self.ica_obtained.save(f"{file_name}/-ica.fif", overwrite = True)

        if create_report:
            report = mne.Report(title="Report")
            report.add_epochs(epochs=self.epochs_clean, title = 'Epochs')
            report.save(f"{file_name}/-report.html", overwrite=True, open_browser=False) 


def build_config(stimuli_500Hz_dBV_dict, stimuli_125Hz_dBV_dict):
    return {
        'stimuli_500Hz_dBV': stimuli_500Hz_dBV_dict,
        'stimuli_125Hz_dBV': stimuli_125Hz_dBV_dict,
        'apply_ICA': True,
        'num_components': 0.95,
        'lfreq': 1.0,
        'hfreq': 20.0,
        'tmin': -0.2,
        'tmax': 0.5,
        'reject_epocs': True,
        'common_average': True,
    }

def process_function(tp, save_dir=None):
    # Dummy processing function (replace with yours)
    print(f"Processing {tp}...")
    stimuli_500Hz_dBV_dict = TP_Info_Table[tp]["stimuli_500Hz_dBV"]
    stimuli_125Hz_dBV_dict = TP_Info_Table[tp]["stimuli_125Hz_dBV"]
    file_path = TP_Info_Table[tp]["file_name"]
    config = build_config(stimuli_500Hz_dBV_dict, stimuli_125Hz_dBV_dict)
    processed_object = TDT_file_analysis_corr_exp(file_path = file_path, **config)
    if save_dir:
        print(f"Saving {tp} to {save_dir}")
        processed_object.save_object(save_dir)
    return processed_object

def run_processing():
    selected_tps = [tp for tp, var in tp_vars.items() if var.get()]
    if not selected_tps:
        messagebox.showwarning("No Selection", "Please select at least one TP to process.")
        return

    for tp in selected_tps:
        save_dir = save_dirs[tp].get() or None
        processed_TDT_object = process_function(tp, save_dir)

if __name__ == '__main__':
    

    # GUI
    root = tk.Tk()
    root.title("TP Processing")

    # TP options
    tp_options = ["TP4", "TP5", "TP6", "TP7", "TP8", "TP9", "TP10", "TP11", "TP12", "TP13", "TP14", "TP15"]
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
