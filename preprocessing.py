import re
from pathlib import Path
from neuropipeline import fNIRS

INPUT_FOLDER  = Path("data/raw")
OUTPUT_FOLDER = Path("data/preprocessed")

# Filename convention: sub-{XX}_trial-{XX}_{S|P}.snirf
# S = Supination / Sural  (trials 1, 3, 5)
# P = Pronation  / Tibial (trials 2, 4, 6)

for subject_dir in sorted(INPUT_FOLDER.iterdir()):
    if not subject_dir.is_dir():
        continue
    for snirf_file in sorted(subject_dir.glob("*.snirf")):
        if not re.match(r"sub-\d+_trial-\d+_[SP]\.snirf", snirf_file.name):
            continue

        out_path = OUTPUT_FOLDER / subject_dir.name / snirf_file.name
        out_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Processing {snirf_file} -> {out_path}")

        fnirs = fNIRS(str(snirf_file))
        #fnirs.trim_from_features(5, 10)
        fnirs.preprocess(
            optical_density=True,
            hemoglobin_concentration=True,
            motion_correction=True,
            temporal_filtering=True,
            detrending=True,
            normalization=False,
        )
        fnirs.write_snirf(str(out_path))

print("\nDone.")
