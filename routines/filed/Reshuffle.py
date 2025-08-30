import pandas as pd
import sys
import os
from os.path import join as ospj
from pathlib import Path
from sklearn.model_selection import train_test_split

output_folder = sys.argv[1]
destination_folder = sys.argv[2]
pca = sys.argv[3]

if pca == 'True':
    idstr = 'pca_'
else:
    idstr = ''

# Load train and test data for each file
train_features = pd.read_csv(ospj(output_folder, f'{idstr}train_features.csv'))
test_features = pd.read_csv(ospj(output_folder, f'{idstr}test_features.csv'))

train_chem = pd.read_csv(ospj(output_folder, 'train_chem.csv'))
test_chem = pd.read_csv(ospj(output_folder, 'test_chem.csv'))

train_paths = pd.read_csv(ospj(output_folder, 'train_paths.csv'))
test_paths = pd.read_csv(ospj(output_folder, 'test_paths.csv'))

train_property = pd.read_csv(ospj(output_folder, 'train_property.csv'))
test_property = pd.read_csv(ospj(output_folder, 'test_property.csv'))

# Concatenate train and test data for each file
features = pd.concat([train_features, test_features], axis=0).reset_index(drop=True)
chem_sym = pd.concat([train_chem, test_chem], axis=0).reset_index(drop=True)
paths = pd.concat([train_paths, test_paths], axis=0).reset_index(drop=True)
property = pd.concat([train_property, test_property], axis=0).reset_index(drop=True)

# Setup new splits
split_percents = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # Different percentages for splits
seeds = [42, 70, 123]  # Different seeds

for split_percent in split_percents:
    for seed in seeds:
        # Try to create output_folder
        outf = ospj(destination_folder, f'split{split_percent}', f'seed{seed}')
        try:
            Path(outf).mkdir(parents=True, exist_ok=True)
        except Exception:
            print(f"\t- [ERROR] Could not create output folder for split {split_percent}, seed {seed}")

        # Perform splitting for features
        train_features, test_features = train_test_split(features, train_size=split_percent, random_state=seed)
        train_chem, test_chem = train_test_split(chem_sym, train_size=split_percent, random_state=seed)
        train_paths, test_paths = train_test_split(paths, train_size=split_percent, random_state=seed)
        train_property, test_property = train_test_split(property, train_size=split_percent, random_state=seed)
        
        # Save the new files with identifiers for split percentage and seed
        train_features.to_csv(ospj(outf, f'train_features.csv'), index=False)
        test_features.to_csv(ospj(outf, f'test_features.csv'), index=False)
        
        train_chem.to_csv(ospj(outf, f'train_chem.csv'), index=False)
        test_chem.to_csv(ospj(outf, f'test_chem.csv'), index=False)

        train_paths.to_csv(ospj(outf, f'train_paths.csv'), index=False)
        test_paths.to_csv(ospj(outf, f'test_paths.csv'), index=False)
        
        train_property.to_csv(ospj(outf, f'train_property.csv'), index=False)
        test_property.to_csv(ospj(outf, f'test_property.csv'), index=False)

        os.system(f'python3 0_train_test.py rfr settings/rfr.json {outf}')
