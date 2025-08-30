# LMBTR descriptor functions

# Imports
import json
import glob
import pickle
import numpy as np
import pandas as pd
import numpy.typing as npt
import ase
import ase.io
import dscribe.descriptors

import joblib
from os.path import join as ospj

from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_LMBTR_SETTINGS,
)

from modules.tools.error import display_traceback

from modules.tools.types_abbrv import DESCRIPTOR

from modules.tools.strings import xyz2formula

from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
)

def LoadLMBTR(path):
    # Load descriptor
    print("------")
    print("Load LMBTR descriptor")
    try:
        # desc = joblib.load(descriptor_path)
        with open(path, "rb") as descfile:
            desc = pickle.load(descfile)
        name = desc["name"]
        lmbtr = desc["descriptor"]
        site_size = desc["site_size"]
        print(f"\t- Name: {name}")
        print(f"\t- Descriptor: {lmbtr}")
        print(f"\t- Site Size: {site_size}")
    except Exception:
        print("\t- [ERROR] Could not load the descriptor algorithm")
        display_traceback()
        print("\t- Terminating execution.")
        exit()
    
    return lmbtr

def LMBTRPoints(points, fs):
    # Get center coords per system
    point_coords = []
    for p_str in points:
        if fs[p_str].ndim == 2:  # Check if the array is nested (2D array for atom groups)
            for coord in fs[p_str]:  # Iterate over atom coords in atom  group
                point_coords.append(coord) 
        else:
            point_coords.append(fs[p_str])  # Single point (atom), directly append coords
    return point_coords

def lmbtr_concat(
    system_folders: str, 
    ds_path: str | None,
    output_folder:str,
    ds_model: str | None,
) -> tuple[list[str], npt.NDArray[float], DESCRIPTOR, int]:
    """Generate LMBTR features

    Params
    ------
    system_folders: Folder containing the systems used in the training
    ds_path: Descritptor settings path (default if None)
    ds_model: Path to concatenated folder containing ConcatOrigin.txt

    Returns
    -------
    list[str]: list of chemical symbols for each row
    npt.NDArray[float]: lmbtr features

    """

    print("\t- Starting Concatenated LMBTR descriptor process")

    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        with open(ds_path) as json_file:
            settings = json.load(json_file)

    else:
        print("\t- [WARNING] Using default descriptor settings")
        print(f"\t\t- {DEFAULT_LMBTR_SETTINGS}")
        settings = DEFAULT_LMBTR_SETTINGS
    
    k2_model = LoadLMBTR(ospj(settings['k2_model'], 'descriptor.bin'))
    k3_model = LoadLMBTR(ospj(settings['k3_model'], 'descriptor.bin'))
    
    with open(ospj(settings['k2_model'], 'ds_settings.json'), 'r') as r:
        k2_settings = json.load(r)
    with open(ospj(settings['k3_model'], 'ds_settings.json'), 'r') as r:
        k3_settings = json.load(r)
    
    prePCA_scaler = joblib.load(settings['prePCA_scaler'])
    PCA_model = joblib.load(settings['PCA_model'])

    # Create lists of molecules and clusters XYZ files
    mol_path = []
    clus_path = []

    # Load files into the lists
    for system_folder in system_folders:
        mol_path.extend(
            sorted(
                glob.glob(
                    f"{system_folder}/geometries/*_molecule.xyz",
                    recursive=True
                )
            ) # has to be sorted
        )
        clus_path.extend(
            sorted(
                glob.glob(
                    f"{system_folder}/geometries/*_cluster.xyz",
                    recursive=True
                )
            ) # has to be sorted
        )

    # Process settings
    k2_settings["periodic"] = k2_settings["periodic"] == "true"
    k2_included_atoms = k2_settings.pop("included_atoms")
    k2_site_size = k2_settings.pop("site_size")
    k2_points = k2_settings.pop("points")

    k3_settings["periodic"] = k3_settings["periodic"] == "true"
    k3_included_atoms = k3_settings.pop("included_atoms")
    k3_site_size = k3_settings.pop("site_size")
    k3_points = k3_settings.pop("points")
    
    # Collect all unique atom types for LMBTR
    full_systems = []
    all_unique_atoms_list = []
    row_symbols = []  # Chemical symbols for each row (for reference)

    for m, c in zip(mol_path, clus_path):
        # Load XYZ
        molecule = ase.io.read(m)
        cluster = ase.io.read(c)

        # Convert XYZ file to formula string
        mol_formula = xyz2formula(m)
        clus_formula = xyz2formula(c)

        # Fill symbols array
        row_symbols.append(mol_formula + " " + clus_formula)

        # Get site atoms
        site_atoms = find_closest_atoms_to_mol(molecule, cluster, k2_site_size)
        
        # Get centers positions
        site_atoms_center = site_atoms.get_positions().mean(axis=0)
        clus_center = cluster.get_positions().mean(axis=0)  
        mol_center = molecule.get_positions().mean(axis=0)
        interface = (site_atoms_center + mol_center)/2
        molA = molecule.get_positions()
        siteA = site_atoms.get_positions()

        full_system = molecule + site_atoms

        # Append system and center information to full_systems
        full_systems.append(
            {
                "system": full_system,
                "siteC": site_atoms_center,
                "clusC": clus_center,
                "molC": mol_center,
                "inter": interface,
                "molA": molA,
                "siteA": siteA,
            }
        )

        all_unique_atoms_list.extend(full_system.get_chemical_symbols())
        
    # Calculate LMBTR features
    
    features_raw = []
    for fs in full_systems:

        k2_point_coords = LMBTRPoints(k2_points, fs)
        k3_point_coords = LMBTRPoints(k3_points, fs)
        
        # Build LMBTR features for system
        k2_feats = k2_model.create(
            fs["system"],
            centers = k2_point_coords)
        k3_feats = k3_model.create(
            fs["system"],
            centers = k3_point_coords)
        
        # Flatten features to 1D
        k2_features_raw = k2_feats.flatten()
        k3_features_raw = k3_feats.flatten()

        combined_features = np.concatenate([k2_features_raw, k3_features_raw])

        print('concat', len(combined_features))

        features_raw.append(combined_features )

    # Convert to numpy array
    features_raw = np.array(features_raw)
    # Create dataframe to be used with features names (same as fitted for StandardScaler and PCA)
    columns = [f"feat_{i}" for i in range(features_raw.shape[1])]
    features_raw = pd.DataFrame(features_raw, columns=columns)

    print(features_raw.columns)
    print(len(features_raw), type(features_raw))

    # Scale prePCA
    features_raw = prePCA_scaler.transform(features_raw)

    # Convert to numpy array to remove features names    
    features_raw = np.array(features_raw)

    # Exec PCA
    #features_raw = PCA_model.transform(features_raw)
    #print(features_raw.shape)

    # Success - Return features dataset
    print("\t- [OK] LMBTR calculated")
    return row_symbols,  np.array(features_raw, dtype=np.float32), k2_model, k2_site_size
