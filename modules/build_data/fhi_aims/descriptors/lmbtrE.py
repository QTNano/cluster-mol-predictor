'''# LMBTR descriptor functions

# Imports
import json
import glob
import pickle
import numpy as np
import numpy.typing as npt
import ase
import ase.io
import dscribe.descriptors
from mendeleev import element

from itertools import product

from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_LMBTR_SETTINGS,
)

from modules.tools.error import display_traceback

from modules.tools.types_abbrv import DESCRIPTOR

from modules.tools.strings import xyz2formula

from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
)

def lmbtrE(
    system_folders: str, 
    ds_path: str | None,
    output_folder:str,
    ds_model: str | None,
    ds_model2: str | None,
) -> tuple[list[str], npt.NDArray[float], DESCRIPTOR, int]:
    """Generate LMBTR features

    Params
    ------
    system_folders: Folder containing the systems used in the training
    ds_path: Descritptor settings path (default if None)

    Returns
    -------
    list[str]: list of chemical symbols for each row
    npt.NDArray[float]: lmbtr features
    """

    print("\t- Starting LMBTR Pauling descriptor process")

    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        with open(ds_path) as json_file:
            settings = json.load(json_file)
    else:
        print("\t- [WARNING] No setting files found, ABORTING")
        print("\t\t- Trying to execute nevertheless...")
        pass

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
    def LoadSettings(path):
        with open(path, 'r') as r:
            settings = json.load(r)         

        config = {
                'included_atoms': settings.pop("included_atoms"),
                'points': settings.pop("points"),
                'site_size': settings.pop("site_size"),
                }
        
        for k in settings:
            config[k] = settings[k]

        return config  
    
    with open(ds_path, 'r') as r:
        settings = json.load(r)  
    
    k2Config = LoadSettings(settings['k2_path'])
    k3Config = LoadSettings(settings['k3_path'])
    k2_site_size = k2Config.pop('site_size')
    k3_site_size = k3Config.pop('site_size')
    k2_points = k2Config.pop('points')
    k3_points = k3Config.pop('points')
    g = k2Config.pop('included_atoms')
    g = k3Config.pop('included_atoms')
    k2Config['periodic'] = False
    k3Config['periodic'] = False
    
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

        # Define full_system
        #if included_atoms == "full":
            #full_system = molecule + cluster
        #elif included_atoms == "local":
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

    species_set = set(all_unique_atoms_list)

    # Setup DScribe descriptor 
    if ds_model:
        # Load descriptor
        print("------")
        print("Load k2")
        with open(ds_model, "rb") as descfile:
            desc = pickle.load(descfile)
        k2_lmbtr = desc["descriptor"]
        
        species_set = list(desc["descriptor"]._species)

    else:
        # Start descriptor with settings
        k2_lmbtr = dscribe.descriptors.LMBTR(**k2Config, species=species_set, dtype="float32")
    
    k3_lmbtr = dscribe.descriptors.LMBTR(**k3Config, species=species_set, dtype="float32")
      
    # Setup elemental features
    # k2 elements and pauling dict
    Zs = k2_lmbtr._atomic_numbers
    Zs = list(Zs)
    Zs = [int(i) for i in Zs]
    Epaul = {}
    for i in Zs:
        if i==0:
            Epaul[i] = 0
        else:
            specie = element(i)
            Epaul[i] = specie.electronegativity(scale="pauling")

    # Get all possible combinations with X for k3
    species_set = list(species_set)
    k3_classes = list(product(Zs, repeat=3))
    k3_classes_clean = []
    # Clean all classes
    for combination in k3_classes:
        if 0 not in combination: # Remove combinations with 0
            continue
        else:
            k3_classes_clean.append(combination)

    # Calculate LMBTR features
    features_raw = []
    for fs in full_systems:
        # Get center coords per system
        point_coords = []
        for p_str in k2_points:
            if fs[p_str].ndim == 2:  # Check if the array is nested (2D array for atom groups)
                for coord in fs[p_str]:  # Iterate over atom coords in atom  group
                    point_coords.append(coord) 
            else:
                point_coords.append(fs[p_str])  # Single point (atom), directly append coords
        
        # Build LMBTR features for system
        feats_k2 = k2_lmbtr.create(
            fs["system"],
            centers = point_coords)
        feats_k3 = k3_lmbtr.create(
            fs["system"],
            centers = point_coords)
        
        n2_setting = k2Config['grid']['n']
        n3_setting = k2Config['grid']['n']
        
        feats_new2 = np.zeros((2, n2_setting)) # NO DINAMICALLY CREATED NUMBER OF CENTERS (POINTS ARG)
        feats_new3 = np.zeros((2, n3_setting)) 

        # k2 Pauling procedure
        for i in Zs:
            loc = k2_lmbtr.get_location((0, i)) 
            feats_new2 += feats_k2[:, loc] * Epaul[i]
        
        # k3 Pauling procedure
        for combination in k3_classes_clean:
            loc = k3_lmbtr.get_location(combination) 
            indices = [i for i in combination if i != 0]
            for i in indices:
                feats_new3 += feats_k3[:, loc] * Epaul[i]
        
        # Flatten features to 1D & concat k2 and k3
        concat = np.concatenate((feats_new2.flatten(), feats_new3.flatten()))
        features_raw.append(concat)

    del full_systems
           
    # Save systems, centers information
    #with open('full_systems.pickle', 'wb') as handle:
        #pickle.dump(full_systems, handle, protocol=pickle.HIGHEST_PROTOCOL)


    # Success - Return features dataset
    print("\t- [OK] LMBTR calculated")
    return row_symbols,  np.array(features_raw, dtype=np.float32), k2_lmbtr, k2_site_size
'''