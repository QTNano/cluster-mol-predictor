# Coulomb matrix descriptor functions

# Imports
import json
import glob
import collections

import numpy as np
import numpy.typing as npt
import ase
import ase.io
import dscribe.descriptors

from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_CM_SETTINGS,
)

from modules.tools.types_abbrv import DESCRIPTOR


from modules.tools.strings import xyz2formula

def cm(
    system_folders: list[str], ds_path: str | None
) -> tuple[list[str], npt.NDArray[float], DESCRIPTOR, None]:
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

    print("\t- Starting Coulomb Matrix descriptor process")


    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        with open(ds_path) as json_file:
            settings = json.load(json_file)

    else:
        print("\t- [WARNING] Using default descriptor settings")
        print(f"\t\t- {DEFAULT_CM_SETTINGS}")
        settings = DEFAULT_CM_SETTINGS

    # Compute descriptor for each system
    features_raw = [] # features before post-processing
    row_symbols = [] # chemical symbols for each system
    max_size = 0 # maximum size of Eigenvalues array
    for system_folder in system_folders:

        # Get molecule XYZ
        mol_path = sorted(
            glob.glob(
                f"{system_folder}/geometries/*_molecule.xyz"
            )
        )

        # Get cluster XYZ
        clus_path = sorted(
            glob.glob(
                f"{system_folder}/geometries/*_cluster.xyz"
            )
        )

        # For each system (molecule + cluster)
        for m, c in zip(mol_path, clus_path):

            # Get molecule + site (whole cluster in this case) formula
            mol_and_site = ase.io.read(m) + ase.io.read(c)

            # Get chemical symbols
            row_symbols.append(xyz2formula(m) + " " + xyz2formula(c))

            # Set up the CM descriptor
            cm = dscribe.descriptors.CoulombMatrix(
                n_atoms_max=len(mol_and_site), permutation="eigenspectrum"
            )

            # Eigenvalues of the Coulomb Matrix
            ev = cm.create(mol_and_site)

            # Add eigenvalues of the Coulomb Matrix to the dataset
            features_raw.append(ev)

            # store new max_size if it's bigger than before
            max_size = max(len(ev), max_size)

    # Add extra columns for smaller systems, to make the table uniform
    features = []
    for f in features_raw:
        if len(f) < max_size:
            features.append(np.append(f, [0] * (max_size - len(f))))
        else:
            features.append(f)

    # Success - Return features dataset
    print("\t- [OK] Eigenvalues of the Coulomb Matrix calculated")
    return row_symbols, np.array(features), cm, None
