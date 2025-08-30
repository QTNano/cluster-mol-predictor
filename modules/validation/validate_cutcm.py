import pandas as pd
import numpy as np
import pickle
import joblib
import os
from os.path import join as ospj
import sys
import ase
import ase.io
import dscribe
from sklearn.preprocessing import StandardScaler
from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
)

xyz_folder = sys.argv[1]
mol_str = sys.argv[2]
mol_size = int(sys.argv[3])
set_str = sys.argv[4]

output_folder = 'cutcmVal/t0'

descriptor_path = ospj(output_folder, 'cutcm.pickle')
site_size = 8
scaler_path = ospj(output_folder, 'trained_scaler.bin')
algorithm_path = ospj(output_folder, 'trained_rfr.bin')

files = os.listdir(xyz_folder)


print('\tLoading descriptor object...')
with open(descriptor_path, 'rb') as rb:
    descriptor = pickle.load(rb)

print('\tLoading scaler object...')
scaler = joblib.load(scaler_path)

print('\tLoading model object...')
algorithm = joblib.load(algorithm_path)

features = []
filenames = []
for file in files:
    full_xyz = ase.io.read(ospj(xyz_folder, file))
    mol_xyz = full_xyz[:mol_size]
    clus_xyz = full_xyz[mol_size:] 
    
    site_atoms = find_closest_atoms_to_mol(mol_xyz, clus_xyz, site_size)
    
    mol_and_site = mol_xyz + site_atoms       

    feats = descriptor.create(mol_and_site)
    features.append(feats)
    filenames.append(file[:-4])

features = np.array(features)

# Scale features on fitted StandardScaler
features = scaler.transform(features)

# Save features to file
print(f"\t- Saving SCALED features to featuresVal.csv")
columns = [f"feat_{i}" for i in range(features.shape[1])]
df_feat = pd.DataFrame(features, columns=columns)
df_feat.to_csv(f'{set_str}_{mol_str}_featuresVal_cutcm.csv', index=False)

# Save filenames to file
print(f"\t- Saving filenames to filenames.csv")
columns = ['filename']
df_files = pd.DataFrame(filenames, columns=columns)
df_files.to_csv(f'{set_str}_{mol_str}_filenamesVal_cutcm.csv', index=False)

# Using scikit-learn regressor
preds = []
for entry in features:
    preds.append(algorithm.predict(entry.reshape(1, -1))[0])

print(f"Saving predictions to predictions_val.csv")
df = pd.DataFrame({"d_etot_pred": preds})
df.to_csv(f'{set_str}_{mol_str}_predictionsVal_cutcm.csv', index=False)







