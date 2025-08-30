import os
from os.path import join as ospj
import sys

# General settings
output_folder = sys.argv[1]
algorithm = sys.argv[2]
hparam = sys.argv[3]
#hparam = False
plot_title = sys.argv[4]

if hparam:
    hparam = f"--hppath {hparam}"
else:
    hparam = f""

# Train
os.system(f'python3 adspt.py train {algorithm} {ospj(output_folder, "train_features.csv")} {ospj(output_folder, "train_property.csv")} {output_folder} {hparam} --scaledata')
# Test
os.system(f'python3 adspt.py predict {ospj(output_folder, f"trained_{algorithm}.bin")} {ospj(output_folder, "test_features.csv")} {ospj(output_folder, "trained_scaler.bin")} {output_folder}') 
# Plot
os.system(f'python3 adspt.py plot {output_folder} {algorithm} test --out {plot_title}')
