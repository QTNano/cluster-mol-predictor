# MBTR descriptor functions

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
    DEFAULT_MBTR_SETTINGS,
)

from modules.tools.types_abbrv import DESCRIPTOR


from modules.tools.strings import xyz2formula

from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
)


def mbtr(
    system_folders: str, 
    ds_path: str | None,
    output_folder: str
) -> tuple[list[str], npt.NDArray[float], DESCRIPTOR, int]:
    """Generate MBTR features

    Params
    ------
    system_folders: Folder containing the systems used in the training
    ds_path: Descritptor settings path (default if None)

    Returns
    -------
    list[str]: list of chemical symbols for each row
    npt.NDArray[float]: mbtr features

    """

    print("\t- Starting MBTR descriptor process")

    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        with open(ds_path) as json_file:
            settings = json.load(json_file)

    else:
        print("\t- [WARNING] Using default descriptor settings")
        print(f"\t\t- {DEFAULT_MBTR_SETTINGS}")
        settings = DEFAULT_MBTR_SETTINGS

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

    # Collect all unique atom types for MBTR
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
        
        # Get siteatoms
        site_atoms = find_closest_atoms_to_mol(molecule, cluster, site_size)


        # Define full_system
        if included_atoms == "full":
            full_system = molecule + cluster
        elif included_atoms == "local":
            full_system = molecule + site_atoms

        # Append system to full_systems
        full_systems.append(full_system)

        all_unique_atoms_list.extend(full_system.get_chemical_symbols())

    species_set = set(all_unique_atoms_list)

    # Start descriptor
    mbtr = dscribe.descriptors.MBTR(**settings, species=species_set, dtype="float32")

    # Calculate MBTR features
    features_raw = []
    for fs in full_systems:
        feats = mbtr.create(fs)

        # MBTR features are already 1D
        features_raw.append(feats) 
    
    del full_systems
    
    # Success - Return features dataset
    print("\t- [OK] MBTR calculated")
    return row_symbols, np.array(features_raw, dtype=np.float32), mbtr, site_size
