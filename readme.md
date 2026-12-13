# Component Space Correlation (CSC) for Epoch Selection

This repository contains the official Python implementation for the paper:  
**"Toward Trustable Enhancement of Event-Related Potentials in Multi-Channel EEG Recordings by Means of Epoch Selection"**
** DOI **

## Overview
The aim of this repository is to provide an organized, easy to use codebase for the **Component Space Correlation (CSC)** method. CSC is an epoch selection technique designed to enhance the averaging and estimation of Event-Related Potentials (ERPs) in multi-channel EEG processing.

This repository serves two primary purposes:
1. **Out of the box usage:** A simple, object oriented implementation (`CSC.py`) that users can easily apply to their own MNE-Python loaded epochs (`.fif` format).
2. **Reproducibility:** Scripts and notebooks to replicate the processing pipelines and results presented in the paper.

---

## Data Availability
To replicate the results of the study, you will need the original dataset.  
The dataset can be found here: `...`

*Note: Please download the dataset and place it in the appropriate directory (e.g., `./Recorded EEG data and Processed Data/`) before running the replication scripts.*

---

## Quick Start: Using CSC on Your Own Data
If you want to apply the CSC method to your own recorded EEG epochs, you only need the `CSC.py` script.

The method is implemented as a Python class that accepts epochs loaded via `mne-python` (saved in `.fif` format).

```python
import mne
from CSC import Process_Epochs

# Apply CSC
processor = Process_Epochs(
    epochs_to_study=epochs_to_study.copy(),
    tmin=tmin,
    tmax=tmax,
)

# Access results
csc_results = processor.CSC_method_info  # Dictionary with NCC matrices, selected epochs, etc.
csc_selected_epochs = processor.CSC_method_info["selected epochs"]  # Selected epochs with ERP properties

# NOTE: The epochs passed in should correspond to a single event/stimulus type.
```

## ⚠️ Directory Setup Before Running

The scripts currently reference absolute file paths on the original development machine (e.g., `C:\Users\mkanna02\Documents\...`). To ensure the scripts run successfully on your local machine, you must update these path variables to point to your local dataset directory before executing them.

Please check and update the path variables in the following files:

1. **`first_3_exp_Processing.py`** & **`exps_processing.py`**
2. **`Process_all_Epochs.py`**
3. **`Data_Analysis_on_all_Participants.ipynb`**

> **Change:**  
> Change:  
> `"C:\Users\mkanna02\Documents\Component Space Correlation\..."`  
> To:  
> `"C:\path\to\your\local\dataset\directory"`

---

## Replicating the Paper Results

To directly reproduce the analysis and figures from the paper, you can skip straight to **Step 3** using the pre-computed `Processed_results.pkl` file. Steps 1 and 2 outline the complete preprocessing pipeline used to generate this `.pkl` file from raw data.

### 1. Data Processing (Raw to Epochs)
The raw EEG data was recorded using a Tucker Davis system. Depending on the participant, run the appropriate processing script:
* **`first_3_exp_Processing.py`**: Processes raw data for the first 3 participants (who had a slightly different recording setup).
* **`exps_processing.py`**: Processes the raw data for all remaining participants based on their specific thresholds.

*Output:* These scripts will generate processed epoch objects saved to the `Processed objects` directory.

### 2. Epoch Selection (Applying CSC and SSC)
Once the raw data is processed into epochs, run the selection script:
* **`Process_all_Epochs.py`**: This script loops through all participant data and applies both the proposed **Component Space Correlation (CSC)** method and the baseline **Sensor Space Correlation (SSC)** method (both implemented in `Methods.py`).
* *Output:* It saves the selected "clean" epochs and associated metrics to a single serialized file: `Processed_results.pkl`.

### 3. Result Analysis and Plotting
To save time and computational resources, the final analysis is conducted on the pre-computed `Processed_results.pkl` file.

* **`Data_Analysis_on_all_Participants.ipynb`**: Open and run this Jupyter Notebook. It loads the `.pkl` file containing the epochs selected by both methods, runs the final comparative analysis, and generates the figures seen in the paper.
* **`cluster_stat.ipynb`**: Performs the global spatiotemporal cluster-based statistical analysis comparing CSC and DirectAV and generates the corresponding figures presented in the paper.
* **`ROI_stat.ipynb`**: Performs the additional ROI analysis, including the investigation of ROI placement and duration presented in the Supplementary Materials.

---

## Repository Structure

```text
├── CSC.py                                  # Class for the CSC method
├── Methods.py                              # Implementation of both CSC and SSC methods
├── first_3_exp_Processing.py               # Preprocessing script for participants 1-3
├── exps_processing.py                      # Preprocessing script for remaining participants
├── Process_all_Epochs.py                   # Script to apply methods and generate the .pkl result file
├── Data_Analysis_on_all_Participants.ipynb # Notebook to plot and analyze final results
├── cluster_stat.ipynb                      # Global spatiotemporal cluster analysis and plotting
├── ROI_stat.ipynb                           # ROI analysis presented in the Supplementary Materials
└── README.md                               # Repository documentation
```

---

## Citation
If you use this code or method in your research, please cite our paper:
```bibtex
...
```

## License
`...`