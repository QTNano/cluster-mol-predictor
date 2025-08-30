import os
from os.path import join as ospj
import sys

# General settings
output_folder = sys.argv[1]
algorithm = sys.argv[2]
hparam = sys.argv[3]

os.system(f'python3 adspt.py train {algorithm} {ospj(output_folder, "pca_train_features.csv")} {ospj(output_folder, "train_property.csv")} {output_folder} --hppath {hparam}') 
os.system(f'python3 adspt.py predict {ospj(output_folder, f"trained_{algorithm}.bin")} {ospj(output_folder, "pca_test_features.csv")} {ospj(output_folder, "trained_scaler.bin")} {output_folder}') 

# Get metrics
os.system(f'python3 3_Get_errors.py {output_folder} {algorithm} PCA')
os.system(f'python3 3_Get_Results.py {output_folder} {algorithm} concatScPCA')
