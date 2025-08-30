# Imports
import glob
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

import ase.io
import joblib
import pickle

from modules.build_data.fhi_aims.crosscheck_names import crosscheck_parts_with_xyz
from modules.tools.system_cutoff import find_closest_atoms_to_mol
from modules.tools.strings import get_clus_and_mol, get_atoms_and_amount
from modules.tools.error import display_traceback
from modules.tools.xyz_tools import convert_vesta_to_xyz, generate_xyz
from modules.convert_step.descriptors import *


def crosscheck_xyz(systems_folder):
    """Crosscheck folder names with geometry.in contents

    Params
    ------
    systems_folder: Folder containing the systems to crosscheck

    """

    geo_files = glob.glob(f"{systems_folder}/**/*.xyz", recursive=True)

    defective_folders = []  # all defective folders will go in here

    for file in geo_files:
        # XYZ save path
        xyz_path = "/".join(file.split("/")[:-1])
        xyz_name = file.split("/")[-1].split(".")[0]

        try:
            clus, mol = get_clus_and_mol(file)  # Split into cluster and mol
        except Exception:
            print(f"\t- [ERROR] {file} is inside a folder with improper name")
            display_traceback()
            print("\t- Terminating execution.")
            exit()

        clus_desc = get_atoms_and_amount(clus)  # Atoms and amts for cluster
        mol_desc = get_atoms_and_amount(mol)  # Atoms and amts for molecule

        xyz = convert_vesta_to_xyz(file)  # Convert geometry.in to XYZ

        # Crosscheck if cluster and molecules match XYZ file
        result = crosscheck_parts_with_xyz(clus_desc, mol_desc, xyz)

        if result is None:
            defective_folders.append(xyz_path)
            continue

        generate_xyz(result[0], f"{xyz_path}/{xyz_name}_cluster.xyzs")
        generate_xyz(result[1], f"{xyz_path}/{xyz_name}_molecule.xyzs")

    # There is one or more defective folders
    if len(defective_folders) > 0:
        print("\t- [ERROR] Mismatching geometry xyz in folder(s):")
        for folder in defective_folders:
            print(f"\t\t- {folder}")
        print("\t- XYZ files cannot be generated for the folder(s) above.")
        print("\t- Terminating execution.")
        exit()

    print("\t- [OK] All folders match their geometry.xyz")
    print("\t- XYZ files for clusters and molecules have been generated.")


def run_descriptor(
    systems_folder: str,
    descriptor_path: str,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.object_]]:
    """Run steps necessary for FHI-Aims systems

    Params:
    -------
    systems_folder: Folder containing the systems to convert
    descriptor_path: Path to the descriptor used in the conversion

    Returns
    -------
    npt.NDArray[np.float64]: features
    npt.NDArray[np.object_]: paths
    """

    print("\nStep 1")
    print("------")
    print("Crosscheck names and perform molecule-cluster split")
    crosscheck_xyz(systems_folder)

    # Load descriptor
    print("\nStep 2")
    print("------")
    print("Load descriptor")
    try:
        # desc = joblib.load(descriptor_path)
        with open(descriptor_path, "rb") as descfile:
            desc = pickle.load(descfile)
        name = desc["name"]
        descriptor = desc["descriptor"]
        site_size = desc["site_size"]
        to_drop = desc["correlation"]
        print(f"\t- Name: {name}")
        print(f"\t- Descriptor: {descriptor}")
        print(f"\t- Site Size: {site_size}")
        print(f"\t- Drop: {len(to_drop)} columns")
    except Exception:
        print("\t- [ERROR] Could not load the descriptor algorithm")
        display_traceback()
        print("\t- Terminating execution.")
        exit()

    print("\nStep 3")
    print("------")
    print("Load XYZ data")

    # Create lists of molecules and clusters XYZ files
    mol_path = []
    clus_path = []

    # Load files into the lists
    try:
        mol_path.extend(
            sorted(
                glob.glob(f"{systems_folder}/**/*_molecule.xyzs", recursive=True)
            )  # has to be sorted
        )
        clus_path.extend(
            sorted(
                glob.glob(f"{systems_folder}/**/*_cluster.xyzs", recursive=True)
            )  # has to be sorted
        )

        paths = []
        for p in mol_path:
            paths.append("_".join(p.split("_")[:-1]))
        paths = np.array(["path"] + paths)

        print(f"\t- Loaded {len(mol_path)} molecules and {len(clus_path)} substrates")
    except Exception:
        print(f"\t- [ERROR] Failed to load XYZ files")
        display_traceback()
        print("\t- Terminating execution.")
        exit()

    print("\nStep 4")
    print("------")
    print("Run descriptor")

    if name == "cutsoap":
        features = process_cutsoap(descriptor, site_size, mol_path, clus_path)
        print(f"\t- Descriptor {name} ran successfully")
    elif name == "aasoap":
        features = process_aasoap(descriptor, site_size, mol_path, clus_path)
        print(f"\t- Descriptor {name} ran successfully")
    elif name == "cutcm":
        features = process_cutcm(descriptor, site_size, mol_path, clus_path)
        print(f"\t- Descriptor {name} ran successfully")
    elif name == "soap":
        features = process_soap(descriptor, site_size, mol_path, clus_path)
        print(f"\t- Descriptor {name} ran successfully")
    elif name == "spsoap":
        features = process_spsoap(descriptor, site_size, mol_path, clus_path)
        print(f"\t- Descriptor {name} ran successfully")
    else:
        print(f"\t- [ERROR] Descriptor {name} not implemented yet.")
        display_traceback()
        print("\t- Terminating execution.")
        exit()

    print("\nStep 5")
    print("------")
    print("Run correlation analysis")

    try:
        if to_drop is not None:
            features = np.delete(features, to_drop, axis=1)
            print(f"\t- Dropped {len(to_drop)} features")
        else:
            print("\t- Dropped 0 features")
    except Exception:
        print("\t- [ERROR] Correlation analysis failed")
        display_traceback()
        print("\t- Terminating execution.")
        exit()

    return features, paths


def run_all(
    systems_folder: str,
    output_folder: str,
    descriptor_path: str,
):
    """Run every step to apply a previously used descriptor to a new dataset

    Params:
    -------
    input_format: Type of input to be transformed into a CSV dataset
    systems_folder: Folder containing the systems to convert
    output_folder: Path to the folder to output files
    descriptor_path: Path to the descriptor used in the conversion

    """

    # Print arguments
    print(f"Systems folder: {systems_folder}")
    print(f"Output path: {output_folder}")
    print(f"Descriptor path: {descriptor_path}")

    # Create output folder
    print("\nStep 0")
    print("------")
    print("Creating output folder")
    try:
        Path(output_folder).mkdir(parents=True, exist_ok=True)
    except Exception:
        print("\t- [ERROR] Could not create output folder")
        display_traceback()
        print("\t- Terminating execution.")
        exit()

    features, paths = run_descriptor(systems_folder, descriptor_path)

    print("\nStep 6")
    print("------")
    print("Run correlation analysis")
    # Save features to file
    print(f"\t- Saving features to {output_folder}/convert_features.csv")
    columns = [f"feat_{i}" for i in range(features.shape[1])]
    df_feat = pd.DataFrame(features, columns=columns)
    df_feat.to_csv(f"{output_folder}/convert_features.csv", index=False)
    print(f"\t- Saving paths to {output_folder}/convert_paths.csv")
    np.savetxt(f"{output_folder}/convert_paths.csv", paths, delimiter=",", fmt="%s")

    print("\nDataset converted successfully")
    print("------------------------------")
