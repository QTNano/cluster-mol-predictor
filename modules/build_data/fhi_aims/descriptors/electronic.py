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


from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_LMBTR_SETTINGS,
)

from modules.tools.error import display_traceback

from modules.tools.types_abbrv import DESCRIPTOR

from modules.tools.strings import xyz2formula

from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
)

def electronic(
    system_folders: str, 
    ds_path: str | None,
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

    print("\t- Starting electronic descriptor process")

    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        with open(ds_path) as json_file:
            settings = json.load(json_file)
    else:
        print("\t- [WARNING] Using default descriptor settings")
        #print(f"\t\t- {DEFAULT_LMBTR_SETTINGS}")
        #settings = DEFAULT_LMBTR_SETTINGS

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
    #settings["periodic"] = settings["periodic"] == "true"
    #included_atoms = settings.pop("included_atoms")
    #site_size = settings.pop("site_size")
    #points = settings.pop("points")
    
    row_symbols = []  # Chemical symbols for each row (for reference)
    # Load free electrons json
    with open("UnpairedElectrons.json", "r") as file:
        unpaired = json.load(file)

    features_raw = []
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
        #site_atoms = find_closest_atoms_to_mol(molecule, cluster, site_size)

        molecule = m.split('/')[-3].split('_')[1]   
                 
        features_raw.append(unpaired[molecule])
          
    # Save systems, centers information
    #with open('full_systems.pickle', 'wb') as handle:
        #pickle.dump(full_systems, handle, protocol=pickle.HIGHEST_PROTOCOL)


    # Success - Return features dataset
    print("\t- [OK] Electronic calculated")
    return row_symbols,  np.array(features_raw).reshape(-1, 1), None, None
'''