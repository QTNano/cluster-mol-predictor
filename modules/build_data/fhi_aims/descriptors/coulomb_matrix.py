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

from modules.tools.strings import xyz2formula


from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
    find_atoms_in_site_radius,
    get_site_size_given_radius
)

def coulomb_matrix(
    systems_folder: str, ds_path: str | None
) -> tuple[list[str], npt.NDArray[float]]:
    """Generate eigenvalues of the coulomb matrices

    Params
    ------
    systems_folder: Folder containing the systems used in the training
    descriptor: Descriptor set to generate features based on XYZ files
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

    # Load molecule.xyz file path for each system
    mol_xyz_path = sorted(
        glob.glob(
            f"{systems_folder}/**/*_molecule.xyz", recursive=True
        )
    )  # has to be sorted

    # Load cluster.xyz file path for each system
    clus_xyz_path = sorted(
        glob.glob(
            f"{systems_folder}/**/*_cluster.xyz", recursive=True
        )
    )  # has to be sorted

    # Calculate site_size for a given site_radius, if site_radius is selected
    if settings["site_metric"] == "site_radius":
        print("\t- Using site radius as metric")
        site_size = get_site_size_given_radius(
            mol_xyz_path, clus_xyz_path, settings["metric_value"]
        )
    else:
        print("\t- Using site size as metric")
        site_size = settings["metric_value"]

    # Generate eigenvalues of the coulomb matrix for each geometry
    features_raw = []
    row_symbols = []  # Chemical symbols for each row (for reference)
    max_mol_size = 0
    for m, c in zip(mol_xyz_path, clus_xyz_path):
        # Open XYZ
        mol_xyz = ase.io.read(m)
        clus_xyz = ase.io.read(c)

        # Convert XYZ file to formula string
        mol_formula = xyz2formula(m)
        clus_formula = xyz2formula(c)

        # If the cluster is smaller than the biggest one, it will need zeros
        complete_zeros = site_size - len(clus_xyz)

        row_symbols.append(mol_formula + " " + clus_formula)

        max_mol_size = max(max_mol_size, len(mol_xyz))

        # Get site atoms and create mol and site variable
        site_atoms = find_closest_atoms_to_mol(mol_xyz, clus_xyz, site_size)
        mol_and_site = mol_xyz + site_atoms

        # Setting up the CM descriptor
        cm = dscribe.descriptors.CoulombMatrix(
            n_atoms_max=len(mol_and_site), permutation="eigenspectrum"
        )

        # Create eigenvalues
        ev = cm.create(mol_and_site)

        # Complete with zeros, if needed
        if complete_zeros > 0:
            ev = np.append(ev, [0] * complete_zeros)

        # Add eigenvalues of the Coulomb Matrix to the dataset
        features_raw.append(ev)

    # Add extra columns for smaller molecules, to make the table uniform
    max_size = max_mol_size + site_size
    features = []
    for f in features_raw:
        if len(f) < max_size:
            features.append(
                np.insert(f, -site_size, [0] * (max_size - len(f)))
            )
        else:
            features.append(f)

    # Success - Return features dataset
    print("\t- [OK] Eigenvalues of the Coulomb Matrix calculated")
    return row_symbols, np.array(features)
