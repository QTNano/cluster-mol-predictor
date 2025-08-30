# Imports
import json
import glob
import collections
import itertools
import pickle 
import numpy as np
import numpy.typing as npt
import ase
import ase.io

import os
from os.path import join as ospj
from shutil import copyfile
from pathlib import Path

from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_CUTCM_SETTINGS,
)

from modules.tools.strings import xyz2formula

from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
    #find_mol_min_distances,
)


def GetEqual(file_path, search_string, index=-1):
    """
    Get data from format f"{search_strings} = DATA" in file
    Default is to get last index (-1) from spaces splitted string
    """
    # Open file and read lines
    with open(file_path, 'r') as r:
        linhas = r.readlines()

    # Iterate over lines and find search_string
    for linha in linhas:
        if search_string in linha:
            clean = linha.split()            
            break
    
    return clean[index].strip("\n")


def CleanTemp():
    """
    Remove all files in temp directory
    """
    for item in os.listdir('temp'):
        os.remove(ospj('temp', item))
    
    return


def GenStructuralData(dir_temp, atoms_obj):
    """
    Write xyz and necessary esf.xyz files to the temp directory
    and run scripts for generating structural data
    """
    # Set path to structural scripts
    structural_path = 'modules/build_data/fhi_aims/descriptors/structural/_main/'

    # Write xyz to temp directory
    ase.io.write(ospj( dir_temp, 'vesta.xyz'), atoms_obj)
    
    # Copy esf file to tempo directory
    copyfile(ospj(structural_path, 'esf.xyz'), ospj(dir_temp, 'esf.xyz'))
    
    # Change to temp dir and save current work dir
    cwd = os.getcwd()
    os.chdir(dir_temp) 

    # Exec structural scripts
    os.system(ospj('..', structural_path, 'vesta_ecn_3.x'))
    os.system(ospj('..', structural_path, 'vesta_radius_cluster_3.x'))
    os.system(ospj('..', structural_path, 'xyz2density.x') + '> table_convergence.dat')
    
    # Return to working directory
    os.chdir(cwd)

    return


def Bonds(
    system_folders: list[str],
    ds_path: str | None,    
    ) -> tuple[list[str], npt.NDArray[float], None, None]:
    """Calculate structural properties for the nanocluster
    Params
    ------
    system_folders: List containing paths for the systems
    output_folder: Output folder for features file

    Returns
    -------
    list[str]: list of chemical symbols for each row
    npt.NDArray[float]: eigenvalues of the coulomb matrices
    """
    print("\t- Starting structural properties process")

    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        print("\t", ds_path)
        with open(ds_path) as json_file:
            settings = json.load(json_file)
    else:
        print("\t- [WARNING] Using default descriptor (site_size=55)")
        settings = {"site_size": 55}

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

    features_raw = [] # features before post-processing
    row_symbols = []  # chemical symbols for each system    

    # Create temp folder for feature extraction from scripts
    dirtemp = 'temp'
    try:
    	Path(dirtemp).mkdir(parents=True, exist_ok=True)
    except:
        print("\t- [ERROR] Could not create output folder")
        print("\t- Terminating execution.")
        exit()

    # Process settings
    site_size = settings.pop("site_size")

    # Define structural properties

    molecules = []
    header = (
        'size',
        'ECNav', 
        'Dav', 
        'Nb', 
        'sigma',
        'Rav',
        'volume',
        'density',
    )          

    # Iterate over xyz paths for molecule and cluster
    for m, c in zip(mol_path, clus_path):
        
        # Open XYZ - read ase.Atoms 
        mol_xyz = ase.io.read(m)
        clus_xyz = ase.io.read(c)

        # Get site atoms
        site_atoms = find_closest_atoms_to_mol(mol_xyz, clus_xyz, site_size)

        # Clean temp dir and generate structural data output files (ECNOUPUT, RADIOUSOUT)
        CleanTemp()               
        GenStructuralData(dirtemp, site_atoms)

        # Extract properties
        size = len(clus_xyz)
        ECNav = GetEqual(ospj(dirtemp, 'ECNOUTPUT'), 'AVERAGE ECN')
        Dav = GetEqual(ospj(dirtemp, 'ECNOUTPUT'), 'AVERAGE d_av')
        Nb = GetEqual(ospj(dirtemp, 'ECNOUTPUT'), 'TOTAL NUMBER OF BONDS')       
        sigma = GetEqual(ospj(dirtemp, 'ECNOUTPUT'), 'SIGMA')
        Rav = GetEqual(ospj(dirtemp, 'RADIUSOUT'), 'AVERAGE RADIUS', -2)
        volume = GetEqual(ospj(dirtemp, 'density.dat'), 'Volume', 2)
        volume = volume[:-3]
        density = GetEqual(ospj(dirtemp, 'density.dat'), 'Densidade', 2)
        
        cluster_structural_features = [
            int(size),
            float(ECNav), 
            float(Dav), 
            int(Nb), 
            float(sigma), 
            float(Rav), 
            float(volume), 
            float(density),
        ]
        #print(cluster_structural_features)
        #input(' --- ---  ---  --- Next ---  ---  ---')

        # Convert XYZ file to formula string
        mol_formula = xyz2formula(m)
        clus_formula = xyz2formula(c)
        row_symbols.append(mol_formula + " " + clus_formula)

        # Separate molecule from path string
        molecule = m.split('/')[-3].split('_')[1]   
        molecules.append(molecule) 

        features_raw.append(cluster_structural_features)

    # Set full data features
    features_raw = np.array(features_raw)  # Ensure it's a numpy array
    #features_raw = features_raw.reshape(-1, 1)  # Convert to 2D with one column

    # Clean and remove temp directory
    CleanTemp()
    os.rmdir('temp')

    # Convert to list and save as JSON
    '''molecules = set(molecules)
    with open('molecules.json', 'w') as f:
        json.dump(list(molecules), f, indent=2)'''

    return row_symbols, features_raw, None, site_size
