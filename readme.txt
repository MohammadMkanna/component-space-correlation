Data and pyhton scripts for the paper: "Toward Trustable Enhancement of Event-Related Potentials in Multi-Channel EEG Recordings by Means of Epoch Selection"
Test branch
(information about Dataset can be found on .....)

In readme file we explain the code only
# first thing talk about CSC.py script which contain the CSC method that can be used..
  The proposed method that can take the epochs understudy is in the file CSC.py. passing epochs understudy read in .fif format the class Process_Epochs() with the intended ROI one cas select epochs in a trustable way. check the paper.

# To replicate the resutls used the jupytor notebook...





############################################

THe aim of this repository is to provide an organized and explaining and easy to use code for the proposed method. The proposed method is in the Methods.py script it is defined as a class that the user gives the input for this class as the 
input epochs and the method will do the selection process there is an option for the user to use the SSC method explained in the paper but this is used for comparison in the paper 
along with this main class object the way of processing the recorded data

Dataset + explanation nor for readme file
# Epochs that were used to evaluate the method can be found in 

the epochs that were used for evaluating the method are founc in .... obtained after processing the TDT data....

To replicate the results (shown in the paper figures) check Data_Analysis_omn_all_Participants.ipynb notebook also for other classifcations

Download the data from "…" the data is organized in to Folders the fist one is the raw EEG data recorded without processing and can be prosseced using the exp_processing.py which will not probably use, this will not be used probblay becasue we offfer the cleaned epochs in the next Folder.

the second one is the stored epochs for Analysis which is the stored epochs for selection.

(processing TP1,TP2,TP3)
Reading TDT data for the first 3 particpants is different compared to the other participants due to different recording (did not befit from one of the variables in TDT)
but the processing work


Processing of Main recorded data which are recorded using Tucker Davis are stored in the following path for each participant: "C:\Users\mkanna02\Documents\Recorded EEG data and Processed Data\Main Dataset"
Method.py is the main script that defines the class to process the epochs and do the selectiong
first_3_exp.py
exp_processing.py
Data Anaylsis.ipynb

Don't Forget that in one of the experimetns you have to reject the ECG ... (TP5)