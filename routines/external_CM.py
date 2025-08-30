import os
from os.path import join as ospj
import sys

# General settings
descriptor = sys.argv[1]
ds_path = sys.argv[2]
ds_model = sys.argv[3]
algorithm_path = sys.argv[4]
algorithm = sys.argv[5]
scaler_path = sys.argv[6]

dft_path = 'Validation'
output_folder = 'Validation_Built/CM'


os.system(f'python3 adspt.py build_dataset fhi-aims {descriptor} {dft_path} {output_folder} --dspath {ds_path} --ds_model {ds_model} --no_save')

os.system(f'python3 adspt.py predict {algorithm_path} {ospj(output_folder, "train_features.csv")} {scaler_path} {output_folder}') 
    

