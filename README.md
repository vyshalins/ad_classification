# Alzheimer's disease classifier (CN / MCI / AD)

Sorts a person into cognitively normal (CN), mild cognitive impairment (MCI) or Alzheimer's
disease (AD) from a brain MRI, APOE genotype and clinical data.

This is a research demonstration, not a diagnostic tool.

## Start it

1. Install 64-bit **Python 3.11 to 3.14** from https://www.python.org/downloads/ if you don't
   have it. On Windows, tick "Add python.exe to PATH" during installation.
2. Extract the whole zip file. Don't run it from inside the zip.
3. Start the app:
   - **Windows:** double-click `start_windows.bat`
   - **Mac:** open Terminal, type `python3 ` (with a space), drag `run.py` into the window and
     press Return. Double-clicking `start_mac.command` also works if macOS allows it.
   - **Linux:** run `python3 run.py` in this folder

The first start installs the packages it needs, so it needs an internet connection. The page
then opens in your browser. Later starts work offline.

To stop it, press Ctrl+C in the window or close it.

## What you can do

- **Classify:** enter a person's values, or fill the form with typical values and change them.
  You can also add a brain MRI: one picture (PNG, JPG or DICOM) or a whole T1-weighted scan
  (NIfTI, or a zip of DICOM files). It stays on your computer.
  "Open an example with MRI" shows profiles that include MRI measurements.
- **Performance:** test results on 188 ADNI participants.
- **About:** how it works and its limits.

`Project_Report.docx` explains the whole project. It describes the original version, so it
mentions test participants, MRI slices and files that aren't in this copy. It was written before
MRI images could be uploaded.

## What is not included

ADNI participant data can't be passed on, so this copy has no scans, participant records or
individual predictions. That means:

- The examples are averages of groups of participants, not real people.
- There are no sample MRI images. To try the upload, use a T1-weighted brain MRI of your own.
- `src` and `notebooks` are for reading. Running them needs the original data, which can be
  requested at https://adni.loni.usc.edu. Notebooks 01 to 05 have had their outputs removed.
- Two support vector machines were replaced by tables of their answers, because they store
  training records.

The models were trained on ADNI data. Check ADNI's data use agreement before passing this copy
on or putting it online.

## Problems

| Problem | What to do |
|---|---|
| "This needs 64-bit Python..." | Install Python 3.13 and start again |
| Packages could not be installed | Check the internet connection and start again |
| The page doesn't open | Go to the address shown in the window |
| Anything else after a failed first start | Delete the `.venv` folder and start again |
