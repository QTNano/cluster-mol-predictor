# CUTSOAP descriptor functions

# Imports
import json
import glob

import numpy as np
import numpy.typing as npt
import ase
import ase.io
import dscribe.descriptors

from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_CUTSOAP_SETTINGS,
)

from modules.tools.strings import xyz2formula

from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
    find_atoms_in_site_radius,
    get_site_size_given_radius
)


def cutsoap(
    system_folders: str, ds_path: str | None
) -> tuple[list[str], npt.NDArray[float]]:
    """Generate SOAP features

    Params
    ------
    system_folders: Folder containing the systems used in the training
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
        print(f"\t\t- {DEFAULT_CUTSOAP_SETTINGS}")
        settings = DEFAULT_CUTSOAP_SETTINGS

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
    points = settings.pop("points")

    # Calculate site_size for a given site_radius, if site_radius is selected
    if settings["site_metric"] == "site_radius":
        print("\t- Using site radius as metric")
        site_size = get_site_size_given_radius(
            mol_path, clus_path, settings["metric_value"]
        )
    else:
        print("\t- Using site size as metric")
        site_size = settings["metric_value"]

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
        
        # "Repositioned SOAP"
        # full_system = molecule + cluster

        # "Cut SOAP"
        full_system = molecule + site_atoms

        # Get all atomic species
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

    # Remove unecessary settings for this step
    settings.pop("site_metric")
    settings.pop("metric_value")

    # Start descriptor
    soap = dscribe.descriptors.SOAP(**settings, species=species_set)

    # Calculate SOAP features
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
        
        # Build SOAP features for system
        feats = soap.create(
            fs["system"],
            centers=point_coords
        )

        # Flatten features to 1D
        features_raw.append(feats.flatten())

    # Success - Return features dataset
    print("\t- [OK] SOAP calculated")
    return row_symbols, np.array(features_raw), site_size
