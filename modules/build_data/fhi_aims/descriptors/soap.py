# SOAP descriptor functions

# Imports
import json
import glob

import numpy as np
import numpy.typing as npt
import ase
import ase.io
import dscribe.descriptors

from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_SOAP_SETTINGS,
)

from modules.tools.strings import xyz2formula

from modules.tools.types_abbrv import DESCRIPTOR


def soap(
    system_folders: list[str], ds_path: str | None
) -> tuple[list[str], npt.NDArray[float], DESCRIPTOR, None]:
    """Generate SOAP features

    Params
    ------
    systems_folder: Folder containing the systems used in the training
    ds_path: Descritptor settings path (default if None)

    Returns
    -------
    list[str]: list of chemical symbols for each row
    npt.NDArray[float]: soap features

    """

    print("\t- Starting SOAP descriptor process")

    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        with open(ds_path) as json_file:
            settings = json.load(json_file)

    else:
        print("\t- [WARNING] Using default descriptor settings")
        print(f"\t\t- {DEFAULT_SOAP_SETTINGS}")
        settings = DEFAULT_SOAP_SETTINGS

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

    # process settings
    settings["periodic"] = settings["periodic"] == "true"

    # collect all unique atom types for SOAP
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

        full_system = molecule + cluster

        row_symbols.append(mol_formula + " " + clus_formula)

        full_systems.append(
            {
                "system": full_system,
                "clus_center": cluster.get_positions().mean(axis=0),
                "mol_center": molecule.get_positions().mean(axis=0),
            }
        )

        all_unique_atoms_list.extend(full_system.get_chemical_symbols())

    species_set = set(all_unique_atoms_list)

    # Start descriptor
    soap = dscribe.descriptors.SOAP(**settings, species=species_set)

    # Calculate SOAP features
    features_raw = []
    for fs in full_systems:
        feats = soap.create(
            fs["system"],
            centers=[fs["mol_center"], fs["clus_center"]]
        )
        features_raw.append(feats.flatten())

    # Success - Return features dataset
    print("\t- [OK] SOAP calculated")
    return row_symbols, np.array(features_raw), soap, None
