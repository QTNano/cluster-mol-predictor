import os
from os.path import join as ospj
import sys

# General settings
descriptor = 'mindists'

dft_path = 'Validation'
output_folder = 'Validation_Built/mindists'

os.system(f'python3 adspt.py build_dataset fhi-aims mindists {dft_path} {output_folder} --no_save --dspath settings/cutcm/i9.json')
#os.system(f'python3 adspt.py predict {algorithm_path} {ospj(output_folder, "train_features.csv")} {scaler_path} {output_folder}') 
    

