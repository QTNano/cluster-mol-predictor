# Calculate energies

import glob

import numpy as np
import numpy.typing as npt

from modules.tools.strings import get_clus_and_mol
from modules.tools.error import display_traceback


def get_total_energy_from_relaxation(file: str) -> float:
    """Return the total energy from a relaxation.info file

    Params
    ------
    file: relaxation.info file

    Returns
    -------
    float: Total energy

    """

    with open(file) as f:
        try:
            lines = f.readlines()
            return float(lines[-1].split()[1])
        except:
            print(f"\t- [ERROR] Relaxation format error: '{file}'")
            display_traceback()
            print("\t- Terminating execution.")
            exit()


def convert_relaxation_to_array(file: str) -> npt.NDArray[float]:
    """Convert relaxation.info file to numpy array

    Params
    ------
    file: relaxation.info file

    Returns
    -------
    npt.NDArray[float]: relaxation.info in array format (no headers/line nums)

    """
    splitted = []
    with open(file) as f:
        lines = f.readlines()

    default_col_number = None
    for line in lines[:-1]:
        lsplit = line.split()
        if len(lsplit) > 0 and line[0] != "#":
            if default_col_number is None:
                default_col_number = len(lsplit)
            splitted.append(lsplit[1:default_col_number])
    splitted.append(lines[-1].split()[1:-1])  # line has "converged" written

    try:
        return np.array(splitted, dtype=float)
    except Exception:
        for s in splitted:
            print(len(s), "---", s)
            exit()


def calculate_energies(
    sys_dict: dict,
) -> tuple[list[int, str, str, str], npt.NDArray[float]]:
    """Calculate ΔEtot for all geometries

    Params
    ------
    sys_dict: Dictionary containing systems, molecules and clusters

    Returns
    -------
    tuple[list[int, str, str, str], npt.NDArray[float]]: indices, sys, mols and
        clus folders, as well as the geometry index and d_etots

    """

    print("Calculate ΔEtot for all geometries.")

    folders_list = []
    d_etots_list = []
    for k in sys_dict:
        sys_folders = sys_dict[k]["sys"]
        clus_folder = sys_dict[k]["clus"]
        mol_folder = sys_dict[k]["mol"]

        # Get cluster total energy
        clus_etot = get_total_energy_from_relaxation(
            f"{clus_folder}/relaxation.info"
        )

        # Get molecule total energy
        mol_etot = get_total_energy_from_relaxation(
            f"{mol_folder}/relaxation.info"
        )

        # Analyze each system folder individually
        for sys_folder in sys_folders:

            # Get all etots from relaxation
            sys_etots = convert_relaxation_to_array(
                f"{sys_folder}/relaxation.info"
            )[:, 0]

            # Calculate all ΔEtots
            d_etots = sys_etots - clus_etot - mol_etot

            # Store folder names and energy in a list
            for idx, d_etot in enumerate(d_etots):
                folders_list.append(
                    [idx + 1, sys_folder, mol_folder, clus_folder]
                )

                d_etots_list.append(d_etot)

    print("\t- [OK] ΔEtot calculated for all geometries.")

    # Return the list
    return folders_list, np.array(d_etots_list)
