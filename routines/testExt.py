import os
from os.path import join as ospj
import sys

# General settings
output_folder = sys.argv[1]
algorithm = sys.argv[2]
plot_title = sys.argv[3]

# Test
os.system(f'python3 adspt.py predict {ospj(output_folder, f"trained_{algorithm}.bin")} {ospj(output_folder, "train_features.csv")} {ospj(output_folder, "trained_scaler.bin")} {output_folder}') 
# Plot
os.system(f'python3 adspt.py plot {output_folder} {algorithm} train --out {plot_title}')
