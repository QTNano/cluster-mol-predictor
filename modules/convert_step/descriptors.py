import numpy as np
import numpy.typing as npt
import ase
from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol, find_closest_pair_of_atoms
)

"""
Parameters for all descriptors:
-------------------------------
descriptor: descriptor binary data
site_size: site size parameter
mol_path: path to molecules xyz files
clus_path: path to clusters/substrates xyz files

Returns
-------
npt.NDArray[np.float64]: features
"""

def process_cutsoap(
    descriptor, site_size, mol_path, clus_path
) -> npt.NDArray[np.float64]:
    """Run steps necessary to process cutsoap"""

    full_systems = []

    for m, c in zip(mol_path, clus_path):
        # Load XYZ
        molecule = ase.io.read(m, format="xyz")
        cluster = ase.io.read(c, format="xyz")

        # Get site atoms
        site_atoms = find_closest_atoms_to_mol(molecule, cluster, site_size)

        # "Cut SOAP"
        full_system = molecule + site_atoms

        # Get all atomic species
        full_systems.append(
            {
                "system": full_system,
                "clus_center": site_atoms.get_positions().mean(axis=0),
                "mol_center": molecule.get_positions().mean(axis=0),
            }
        )

    # Calculate features
    features_raw = []
    for fs in full_systems:
        feats = descriptor.create(
            fs["system"], centers=[fs["mol_center"], fs["clus_center"]], n_jobs=-1
        )
        features_raw.append(feats.flatten())

    return np.array(features_raw)


def process_aasoap(
    descriptor, site_size, mol_path, clus_path
) -> npt.NDArray[np.float64]:
    """Run steps necessary to process aasoap"""

    full_systems = []

    for m, c in zip(mol_path, clus_path):
        # Load XYZ
        molecule = ase.io.read(m, format="xyz")
        cluster = ase.io.read(c, format="xyz")

        # Get site atoms
        site_atoms = find_closest_atoms_to_mol(molecule, cluster, site_size)

        # "Cut SOAP"
        full_system = molecule + site_atoms

        # Get all atomic species
        full_systems.append(
            {
                "system": full_system,
            }
        )

    # Calculate features
    features_raw = []
    for fs in full_systems:
        feats = descriptor.create(fs["system"], n_jobs=-1)
        features_raw.append(feats.flatten())

    # Find the length of the longest sub-array
    max_len = max(len(sub_list) for sub_list in features_raw)

    padded_features = [
        np.pad(arr, (0, max_len - len(arr)), "constant") for arr in features_raw
    ]

    return np.array(padded_features)


def process_cutcm(
    descriptor, site_size, mol_path, clus_path
) -> npt.NDArray[np.float64]:
    """Run steps necessary to process cutcm"""

    features_raw = []
    full_systems = []

    for m, c in zip(mol_path, clus_path):
        # Load XYZ
        molecule = ase.io.read(m, format="xyz")
        cluster = ase.io.read(c, format="xyz")

        # If the cluster is smaller than the biggest one, it will need zeroes
        complete_zeroes = site_size - len(cluster)

        # Get site atoms
        site_atoms = find_closest_atoms_to_mol(molecule, cluster, site_size)

        mol_and_site = molecule + site_atoms

        # Create eigenvalues
        feats = descriptor.create(mol_and_site, n_jobs=-1)

        # Complete with zeroes, if needed
        if complete_zeroes > 0:
            feats = np.append(feats, [0] * complete_zeroes)

        # Add eigenvalues of the Coulomb Matrix to the dataset
        features_raw.append(feats)

    # Add extra columns for smaller molecules, to make the table uniform
    max_size = descriptor.n_atoms_max
    features = []
    for f in features_raw:
        if len(f) < max_size:
            features.append(np.insert(f, -site_size, [0] * (max_size - len(f))))
        else:
            features.append(f)

    return np.array(features)

def process_lmbtr_concat(
    descriptor, site_size, mol_path, clus_path
) -> npt.NDArray[np.float64]:
    """Run steps necessary to process cutcm"""

    features_raw = []
    full_systems = []

    for m, c in zip(mol_path, clus_path):
        # Load XYZ
        molecule = ase.io.read(m, format="xyz")
        cluster = ase.io.read(c, format="xyz")

        # If the cluster is smaller than the biggest one, it will need zeroes
        complete_zeroes = site_size - len(cluster)

        # Get site atoms
        site_atoms = find_closest_atoms_to_mol(molecule, cluster, site_size)

        mol_and_site = molecule + site_atoms

        # Create eigenvalues
        feats = descriptor.create(mol_and_site, n_jobs=-1)

        # Complete with zeroes, if needed
        if complete_zeroes > 0:
            feats = np.append(feats, [0] * complete_zeroes)

        # Add eigenvalues of the Coulomb Matrix to the dataset
        features_raw.append(feats)

    # Add extra columns for smaller molecules, to make the table uniform
    max_size = descriptor.n_atoms_max
    features = []
    for f in features_raw:
        if len(f) < max_size:
            features.append(np.insert(f, -site_size, [0] * (max_size - len(f))))
        else:
            features.append(f)

    return np.array(features)


def process_soap(
    descriptor, site_size, mol_path, clus_path
) -> npt.NDArray[np.float64]:
    """Run steps necessary to process soap"""

    full_systems = []

    for m, c in zip(mol_path, clus_path):
        # Load XYZ
        molecule = ase.io.read(m, format="xyz")
        cluster = ase.io.read(c, format="xyz")

        full_system = molecule + cluster

        # Get all atomic species
        full_systems.append(
            {
                "system": full_system,
                "clus_center": cluster.get_positions().mean(axis=0),
                "mol_center": molecule.get_positions().mean(axis=0),
            }
        )

    # Calculate features
    features_raw = []
    for fs in full_systems:
        feats = descriptor.create(
            fs["system"], centers=[fs["mol_center"], fs["clus_center"]], n_jobs=-1
        )
        features_raw.append(feats.flatten())

    return np.array(features_raw)


def process_spsoap(
    descriptor, site_size, mol_path, clus_path
) -> npt.NDArray[np.float64]:
    """Run steps necessary to process spsoap"""

    full_systems = []

    for m, c in zip(mol_path, clus_path):
        # Load XYZ
        molecule = ase.io.read(m, format="xyz")
        cluster = ase.io.read(c, format="xyz")

        # Get closest pair of atoms between molecule and cluster
        pair = find_closest_pair_of_atoms(molecule, cluster)

        # Entire system
        full_system = molecule + cluster

        # Get all atomic species
        full_systems.append(
            {
                "system": full_system,
                "center": (pair[0].position + pair[1].position) / 2,
            }
        )

    # Calculate features
    features_raw = []
    for fs in full_systems:
        feats = descriptor.create(fs["system"], centers=[fs["center"]], n_jobs=-1)
        features_raw.append(feats.flatten())

    return np.array(features_raw)
