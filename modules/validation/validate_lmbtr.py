import pandas as pd
import numpy as np
import json
import pickle
import joblib
import os
from os.path import join as ospj
import sys
import ase
import ase.io
import dscribe

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler



from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
)

xyz_folder = sys.argv[1]
mol_str = sys.argv[2]
mol_size = int(sys.argv[3])
set_str = sys.argv[4]

k2_path = 'lmbtrVal/k2/lmbtr.pickle'
k2_settings_path = 'lmbtrVal/k2/ds_settings.json'
k3_path = 'lmbtrVal/k3/lmbtr.pickle'
k3_settings_path = 'lmbtrVal/k3/ds_settings.json'

scaler_path = 'lmbtrVal/concat/trained_scaler.bin'
pca_path = 'lmbtrVal/concat/pca_model.joblib'
algorithm_path = 'lmbtrVal/concat/trained_rfr.bin'


site_size = 4

files = os.listdir(xyz_folder)


print('\tLoading k2 descriptor object...')
with open(k2_path, 'rb') as rb:
    k2 = pickle.load(rb)

print('\tLoading k3 descriptor object...')
with open(k3_path, 'rb') as rb:
    k3 = pickle.load(rb)

print('\tRead and process descriptor settings...')
with open(k2_settings_path, 'r') as r:
    k2_settings = json.load(r)

with open(k3_settings_path, 'r') as r:
    k3_settings = json.load(r)

k2_centers = k2_settings.pop("points")
k3_centers = k3_settings.pop("points")

print('\tLoading scaler object...')
scaler = joblib.load(scaler_path)

print('\tLoading PCA object...')
pca = joblib.load(pca_path)

print('\tLoading model object...')
algorithm = joblib.load(algorithm_path)

# Extract features from xyz files
features = []
filenames = []
for file in files:
    # Get system delimitation
    full_xyz = ase.io.read(ospj(xyz_folder, file))
    mol_xyz = full_xyz[:mol_size]
    clus_xyz = full_xyz[mol_size:] 
    
    # Configure cut system from site_atoms
    site_atoms = find_closest_atoms_to_mol(mol_xyz, clus_xyz, site_size)
    mol_and_site = mol_xyz + site_atoms       

      # Get positions
    site_atoms_center = site_atoms.get_positions().mean(axis=0)
    clus_center = clus_xyz.get_positions().mean(axis=0)  
    mol_center = mol_xyz.get_positions().mean(axis=0)
    interface = (site_atoms_center + mol_center)/2
    molA = mol_xyz.get_positions()
    siteA = site_atoms.get_positions()

    # Append system and center information to points
    points = {
            "siteC": site_atoms_center,
            "clusC": clus_center,
            "molC": mol_center,
            "inter": interface,
            "molA": molA,
            "siteA": siteA,
        }
    
    # Get center coords per system
    k2_coords = []
    for p_str in k2_centers:
        if points[p_str].ndim == 2:  # Check if the array is nested (2D array for atom groups)
            for coord in points[p_str]:  # Iterate over atom coords in atom  group
                k2_coords.append(coord) 
        else:
            k2_coords.append(points[p_str])  # Single point (atom), directly append coords
        
    k3_coords = []
    for p_str in k3_centers:
        if points[p_str].ndim == 2:  # Check if the array is nested (2D array for atom groups)
            for coord in points[p_str]:  # Iterate over atom coords in atom  group
                k3_coords.append(coord) 
        else:
            k3_coords.append(points[p_str])  # Single point (atom), directly append coords
    
    # Get features
    feats_k2 = k2.create(mol_and_site, centers=k2_coords)
    feats_k3 = k3.create(mol_and_site, centers=k3_coords)
    print('k2 shape', feats_k2.shape)
    print('k3 shape', feats_k3.shape)

    # Concat flattened feature arrays
    feats = np.append(feats_k2.flatten(), feats_k3.flatten())
    print('feats', feats.shape)

    features.append(feats)
    filenames.append(file[:-4])

features = np.array(features)

#  Scale Features
features = scaler.transform(features)
# Transform features with PCA
features = pca.transform(features)

# Save features to file
print(f"\t- Saving features to featuresVal.csv")
columns = [f"feat_{i}" for i in range(features.shape[1])]
df_feat = pd.DataFrame(features, columns=columns)
df_feat.to_csv(f'{set_str}_{mol_str}_featuresVal_lmbtr.csv', index=False)

# Save filenames to file
print(f"\t- Saving features to filenames.csv")
columns = ['filename']
df_files = pd.DataFrame(filenames, columns=columns)
df_files.to_csv(f'{set_str}_{mol_str}_filenamesVal_lmbtr.csv', index=False)

# Using scikit-learn regressor
preds = []
for entry in features:
    preds.append(algorithm.predict(entry.reshape(1, -1))[0])

print(f"Saving predictions to predictions_val.csv")
df = pd.DataFrame({"d_etot_pred": preds})
df.to_csv(f'{set_str}_{mol_str}_predictionsVal_lmbtr.csv', index=False)







