import os
from os.path import join as ospj
import sys

# General settings
descriptor ='cutcm'
batch = sys.argv[1]
i_start = int(sys.argv[2])
i_stop = int(sys.argv[3])

base_output_folder = ospj(descriptor, batch)
base_settings_folder = ospj('settings', descriptor) #, batch)

# Getting tests ids from args
keys = []
for x in range(i_start,i_stop):
    keys.append(f'i{x}')


algorithm = 'linear'


modes = [
#	    'build',
#        'train',
#        'predict'
         ]

# Execution
for key in keys:
    for mode in modes:
        if mode=='build':
            os.system(f'python3 adspt.py build_dataset fhi-aims {descriptor} Data {ospj(base_output_folder, key)} --dspath {ospj(base_settings_folder, key)}.json --testpct 10 --delpospes --skip')
        
        if mode=='train':
            os.system(f'python3 adspt.py train {algorithm} {ospj(base_output_folder, key, "train_features.csv")} {ospj(base_output_folder, key, "train_property.csv")} {ospj(base_output_folder, key)} --scaledata') #--hppath $HP
        
        if mode=='predict':
            os.system(f'python3 adspt.py predict {ospj(base_output_folder, key, f"trained_{algorithm}.bin")} {ospj(base_output_folder, key, "test_features.csv")} {ospj(base_output_folder, key, "trained_scaler.bin")} {ospj(base_output_folder, key)}') 
    
    # Plot
    os.system(f'python3 3_Get_Results.py {ospj(base_output_folder, key)} {algorithm} {key}')
