import os
from os.path import join as ospj
import sys

# General settings
algorithm = sys.argv[1]
hparam = sys.argv[2]
output_folder = sys.argv[3]


modes = [
	    #'build',
#        'train',
        'predict'
         ]

# Execution
for mode in modes:
    if mode=='train':
        os.system(f'python3 adspt.py train {algorithm} {ospj(output_folder, "train_sparse.npz")} {ospj(output_folder, "train_property.csv")} {output_folder} --hppath {hparam}') 
    
    if mode=='predict':
        os.system(f'python3 adspt.py predict {ospj(output_folder, f"trained_{algorithm}.bin")} {ospj(output_folder, "test_sparse.npz")} {ospj(output_folder, "trained_scaler.bin")} {output_folder}') 

# Get metrics
os.system(f'python3 3_Get_errors.py {output_folder} {algorithm}')
