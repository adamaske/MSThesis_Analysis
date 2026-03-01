import re
from pathlib import Path
from scipy.signal import butter, filtfilt, correlate
from neuropipeline import fNIRS
import neuropipeline.fnirs.visualizer as nplv

nplv.set_spectrogram_limits(0, 3)
nplv.set_spectrogram_method("STFT")


def inspect_fnirs(filepath:str):
    
    fnirs = fNIRS(filepath)
    fnirs.trim_from_features(5, 10)
    
    # TODO : Implement a more robust method for identifying bad channels, such as using a combination of signal quality metrics (e.g., signal-to-noise ratio, coefficient of variation) and visual inspection. This could involve setting thresholds for these metrics to automatically flag channels that are likely to be noisy or have poor signal quality.
    
    fnirs.preprocess(optical_density=False,
                 hemoglobin_concentration=False,
                 motion_correction=True,
                 temporal_filtering=False,
                 detrending=False,
                 normalization=False # Only use normalization if necessary
                 )
    
    fnirs.write_snirf(filepath.replace(".snirf", "_preprocessed.snirf"))
    
    return

    hbo, ch_names, hbr, _ = fnirs.split()
    
    # --- Scalp Coupling Index (SCI) ---
    # Band-pass filter to cardiac band, normalize to unit std, then take zero-lag cross-correlation.
    SCI_THRESHOLD = 0.70
    CARDIAC_BAND  = (0.5, 2.5)  # Hz

    b, a = butter(4, [f / (fnirs.sampling_frequency / 2) for f in CARDIAC_BAND], btype="band")

    sci_values = []
    for ch in range(hbo.shape[0]):
        s1 = filtfilt(b, a, hbo[ch])
        s2 = filtfilt(b, a, hbr[ch])
        s1 = s1 / s1.std()
        s2 = s2 / s2.std()
        xcorr = correlate(s1, s2, mode='full', method='auto')
        sci_values.append(float(xcorr[len(s1) - 1] / len(s1)))
        

    bad_channels = [ch_names[i] for i, sci in enumerate(sci_values) if sci < SCI_THRESHOLD]
    #print(f"  SCI per channel: {[f'{s:.3f}' for s in sci_values]}")
    pct_bad = 100 * len(bad_channels) / len(ch_names)
    print(f"  Bad channels (SCI < {SCI_THRESHOLD}): {len(bad_channels)}/{len(ch_names)} ({pct_bad:.1f}%)")

    #
    #
    #
    #
    #
    #
    #

    # WARNING: Be cautious not to overwrite any data you want to keep.
    #f#nirs.write_snirf("path/to/your/new_processed_data.snirf") 

    #nplv.open(fnirs)
    
    return pct_bad




dataset_folder = Path("data/raw")

# Filename convention: sub-{XX}_trial-{XX}_{S|P}.snirf
# S = Supination / Sural  (trials 1, 3, 5)
# P = Pronation  / Tibial (trials 2, 4, 6)

# S is marked by marker 4
# P is marked by marker 5
# We do not care about any other markers

all_pct_bad = []

for subject_dir in sorted(dataset_folder.iterdir()):
    if not subject_dir.is_dir():
        continue
    for snirf_file in sorted(subject_dir.glob("*.snirf")):
        match = re.match(r"(sub-\d+)_trial-(\d+)_([SP])\.snirf", snirf_file.name)
        if not match:
            continue
        subject, trial, stimulus = match.groups()
        stim_label = "Supination/Sural" if stimulus == "S" else "Pronation/Tibial"
        print(f"[{subject}] Trial {trial} — {stim_label}")
        pct_bad = inspect_fnirs(str(snirf_file))
        all_pct_bad.append(pct_bad)

print("\n--- Dataset Summary ---")
print(f"  Trials processed       : {len(all_pct_bad)}")
print(f"  Mean bad channels      : {sum(all_pct_bad) / len(all_pct_bad):.1f}%")
print(f"  Worst trial            : {max(all_pct_bad):.1f}%")
print(f"  Best trial             : {min(all_pct_bad):.1f}%")
print(f"  Trials > 20% bad ch.  : {sum(p > 20 for p in all_pct_bad)}/{len(all_pct_bad)}")

# Noise identified:
#  data\raw\sub-03\sub-03_trial-01_S.snirf : At 80 seconds a movement artifact. 
# data\raw\sub-03\sub-03_trial-03_S.snirf : at 55-60 ish seconds a movement artifact
#  data\raw\sub-03\sub-03_trial-04_P.snirf : at 54 seconds a movement artifact.
#
#

