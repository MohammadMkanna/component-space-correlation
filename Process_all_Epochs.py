import mne 
import os
from Methods import Process_Epochs
import pickle

# This script was used to save the Processed_results.pkl file which contains the information 
# for all participants and there corresponding set of epochs after processing, so the file will contain
# Process_Epochs Objects that can be accessed for data anylsis and used in the notebook "Data_Analysis_on_Single_Set_of_Epochs.ipynb"
# As mentioned in the paper the ROI (tmin = 0.1 and tmax = 0.2) is the expected time of the ERP activity and that's where both methods are applied.

SAVING_DIR = r"C:\Users\mkanna02\Documents\Component Space Correlation\Recorded EEG data and Processed Data" # Path to save selected epochs and there corresponding data.
MAIN_EPOCH_PATH = r"C:\Users\mkanna02\Documents\Component Space Correlation\Recorded EEG data and Processed Data\Processed objects" # path for clean epochs

# Reading Processed Epochs
all_TP_exp = os.listdir(MAIN_EPOCH_PATH)
all_TP_exp_epochs = {}
for TP_t in all_TP_exp:
    TP_clean_epoch_path = os.path.join(MAIN_EPOCH_PATH, f"{TP_t}\\clean-epo.fif")
    TP_epochs = mne.read_epochs(TP_clean_epoch_path)
    all_TP_exp_epochs[TP_t] = TP_epochs

# List of events names
exp_names = list(all_TP_exp_epochs.keys())
list_of_all_events = list(all_TP_exp_epochs["TP14"].event_id.keys())
list_of_events_to_study = []
for event in list_of_all_events:
    if event.startswith("1"):
        list_of_events_to_study.append(event)

# Process Epochs
Processed_ICAs = {}
for exp in exp_names:
    Processed_ICAs[exp] = {}
    for event_id in list_of_events_to_study: 
        epochs_under_study = all_TP_exp_epochs[exp][event_id]
        Processed_ICAs[exp][event_id] = Process_Epochs(epochs_under_study, tmin = 0.1, tmax=0.2, rand_state=70, max_lag_time=0.01)

with open(os.path.join(SAVING_DIR,"Processed_results.pkl"), 'wb') as handle:
    pickle.dump(Processed_ICAs, handle, protocol=pickle.HIGHEST_PROTOCOL)