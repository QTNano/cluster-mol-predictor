# LMBTR descriptor functions

# Imports
import json
import glob
import pickle
import numpy as np
import numpy.typing as npt
import ase
import ase.io
import dscribe.descriptors

from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_LMBTR_SETTINGS,
)

from modules.tools.error import display_traceback

from modules.tools.types_abbrv import DESCRIPTOR

from modules.tools.strings import xyz2formula

from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
)

def lmbtr(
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

    Returns
    -------
    list[str]: list of chemical symbols for each row
    npt.NDArray[float]: lmbtr features

    """

    print("\t- Starting LMBTR descriptor process")

    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        with open(ds_path) as json_file:
            settings = json.load(json_file)

    else:
        print("\t- [WARNING] Using default descriptor settings")
        print(f"\t\t- {DEFAULT_LMBTR_SETTINGS}")
        settings = DEFAULT_LMBTR_SETTINGS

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
    settings["periodic"] = settings["periodic"] == "true"
    included_atoms = settings.pop("included_atoms")
    site_size = settings.pop("site_size")
    points = settings.pop("points")
    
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
        site_atoms = find_closest_atoms_to_mol(molecule, cluster, site_size)
        
        # Get centers positions
        site_atoms_center = site_atoms.get_positions().mean(axis=0)
        clus_center = cluster.get_positions().mean(axis=0)  
        mol_center = molecule.get_positions().mean(axis=0)
        interface = (site_atoms_center + mol_center)/2
        molA = molecule.get_positions()
        siteA = site_atoms.get_positions()

        # Define full_system
        if included_atoms == "full":
            full_system = molecule + cluster
        elif included_atoms == "local":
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

    # Start descriptor
    if ds_model:
          # Load descriptor
        print("------")
        print("Load descriptor")
        try:
            # desc = joblib.load(descriptor_path)
            with open(ds_model, "rb") as descfile:
                desc = pickle.load(descfile)
            name = desc["name"]
            lmbtr = desc["descriptor"]
            site_size = desc["site_size"]
            to_drop = desc["correlation"]
            print(f"\t- Name: {name}")
            print(f"\t- Descriptor: {lmbtr}")
            print(f"\t- Site Size: {site_size}")
#            print(f"\t- Drop: {len(to_drop)} columns")
        except Exception:
            print("\t- [ERROR] Could not load the descriptor algorithm")
            display_traceback()
            print("\t- Terminating execution.")
            exit()
    else:
        lmbtr = dscribe.descriptors.LMBTR(**settings, species=species_set, dtype="float32")

    # Calculate LMBTR features
    features_raw = []
    for fs in full_systems:
        # Get center coords per system
        point_coords = []
        for p_str in points:
            if fs[p_str].ndim == 2:  # Check if the array is nested (2D array for atom groups)
                for coord in fs[p_str]:  # Iterate over atom coords in atom  group
                    point_coords.append(coord) 
            else:
                point_coords.append(fs[p_str])  # Single point (atom), directly append coords
        
        # Build LMBTR features for system
        feats = lmbtr.create(
            fs["system"],
            centers = point_coords)
        
        # Flatten features to 1D
        features_raw.append(feats.flatten())

    del full_systems
           
    # Save systems, centers information
    #with open('full_systems.pickle', 'wb') as handle:
        #pickle.dump(full_systems, handle, protocol=pickle.HIGHEST_PROTOCOL)


    # Success - Return features dataset
    print("\t- [OK] LMBTR calculated")
    return row_symbols,  np.array(features_raw, dtype=np.float32), lmbtr, site_size
