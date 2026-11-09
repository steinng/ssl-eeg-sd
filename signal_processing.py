import torch
import mne

def clamp(x, vmin=-2000, vmax=2000):
    # Clamp EEG signal to [vmin,vmax] (microvolts)
    return torch.clamp(x, min=vmin, max=vmax)

def filter_and_resample(eeg, sampling_rate, target_sfreq, high_pass, low_pass, notch=None):
    # High-pass and low-pass filtering
    assert (high_pass <= low_pass)
    eeg_filtered = mne.filter.filter_data(eeg, sampling_rate, high_pass, low_pass, verbose=False)

    # Notch filtering
    if notch:
        eeg_filtered = mne.filter.notch_filter(eeg_filtered, sampling_rate, notch, verbose=False)
    
    # Downsample
    eeg_processed = mne.filter.resample(eeg_filtered, 1, sampling_rate / target_sfreq, verbose=False)

    return eeg_processed
