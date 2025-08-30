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
import dscribe.descriptors

from modules.tools.error import display_traceback


from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_CUTCM_SETTINGS,
)

from modules.tools.types_abbrv import DESCRIPTOR


from modules.tools.strings import xyz2formula


from modules.tools.system_cutoff import (
    find_closest_atoms_to_mol,
    find_atoms_in_site_radius,
    get_site_size_given_radius
)

def cutcm(
    system_folders: list[str], 
    ds_path: str | None,
    output_folder:str,
    ds_model,
) -> tuple[list[str], npt.NDArray[float], DESCRIPTOR, int]:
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

    print("\t- Starting Cut Coulomb Matrix descriptor process")


    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        with open(ds_path) as json_file:
            settings = json.load(json_file)

    else:
        print("\t- [WARNING] Using default descriptor settings")
        print(f"\t\t- {DEFAULT_CUTCM_SETTINGS}")
        settings = DEFAULT_CUTCM_SETTINGS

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

    # Calculate site_size for a given site_radius, if site_radius is selected
    if settings["site_metric"] == "site_radius":
        print("\t- Using site radius as metric")
        site_size = get_site_size_given_radius(
            mol_path, clus_path, settings["metric_value"]
        )
    else:
        print("\t- Using site size as metric")
        site_size = settings["metric_value"]

    # Generate eigenvalues of the coulomb matrix for each geometry
    features_raw = [] # features before post-processing
    row_symbols = []  # chemical symbols for each system
    max_mol_size = 0 # maximum size for a molecule in the dataset
    for m in mol_path:
        mol_xyz = ase.io.read(m)
        max_mol_size = max(max_mol_size, len(mol_xyz)) + 3
    
    # Setting up the CM descriptor
     
    if ds_model:
          # Load descriptor
        print("------")
        print("Load descriptor")
        try:
            # desc = joblib.load(descriptor_path)
            with open(ds_model, "rb") as descfile:
                desc = pickle.load(descfile)
            name = desc["name"]
            cm = desc["descriptor"]
            site_size = desc["site_size"]
            to_drop = desc["correlation"]
            print(f"\t- Name: {name}")
            print(f"\t- Descriptor: {cm}")
            print(f"\t- Site Size: {site_size}")
#            print(f"\t- Drop: {len(to_drop)} columns")
        except Exception:
            print("\t- [ERROR] Could not load the descriptor algorithm")
            display_traceback()
            print("\t- Terminating execution.")
            exit()
    else:
        cm = dscribe.descriptors.CoulombMatrix(
        n_atoms_max=max_mol_size + site_size, permutation="eigenspectrum"
    )

    for m, c in zip(mol_path, clus_path):
        # Open XYZ
        mol_xyz = ase.io.read(m)
        clus_xyz = ase.io.read(c)

        # Convert XYZ file to formula string
        mol_formula = xyz2formula(m)
        clus_formula = xyz2formula(c)
        
        row_symbols.append(mol_formula + " " + clus_formula)

        site_atoms = find_closest_atoms_to_mol(mol_xyz, clus_xyz, site_size)

        mol_and_site = mol_xyz + site_atoms       

        # Create eigenvalues
        ev = cm.create(mol_and_site)

        # Add eigenvalues of the Coulomb Matrix to the dataset
        features_raw.append(ev)

    # Success - Return features dataset
    print("\t- [OK] Eigenvalues of the Coulomb Matrix calculated")
    return row_symbols, np.array(features_raw), cm, site_size
