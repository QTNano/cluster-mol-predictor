# Coulomb matrix descriptor functions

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

from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_CUTCM_SETTINGS,
)

from modules.tools.strings import xyz2formula


from modules.tools.system_cutoff import (
    find_mol_min_distances,
)

def mindists(
    system_folders: list[str], 
    ds_path: str | None,
    output_folder:str,
) -> tuple[list[str], npt.NDArray[float], None, None]:
    """Generate eigenvalues of the coulomb matrices

    Params
    ------
    system_folders: List containing paths for the systems
    ds_path: Descritptor settings path (default if None)

    Returns
    -------
    list[str]: list of chemical symbols for each row
    npt.NDArray[float]: eigenvalues of the coulomb matrices

    """

    print("\t- Starting minimum distances descriptor process")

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

    for m, c in zip(mol_path, clus_path):
        # Open XYZ
        mol_xyz = ase.io.read(m)
        clus_xyz = ase.io.read(c)

        # Convert XYZ file to formula string
        mol_formula = xyz2formula(m)
        clus_formula = xyz2formula(c)
        
        row_symbols.append(mol_formula + " " + clus_formula)

        molmins = find_mol_min_distances(mol_xyz, clus_xyz)

        features_raw.append(molmins)

    features_raw = np.array(features_raw)  # Ensure it's a numpy array
    features_raw = features_raw.reshape(-1, 1)  # Convert to 2D with one column

    return row_symbols, features_raw, None, None
