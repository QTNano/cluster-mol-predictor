# Tools to deal with specific kinds of strings (like paths)

import collections

import numpy as np


def get_clus_and_mol(path: str) -> tuple[str, str]:
    """Get the cluster and molecule from a geometry.in path.

    Params
    ------
    path: geometry.in file path

    Returns
    -------
    tuple[str, str]: tuple containing the cluster and molecule names

    """

    clus_mol_tuple = tuple(path.split("/")[-2].split("_")[:2])

    # Avoid problems with geometries folder
    if clus_mol_tuple[0] == "geometries":
        clus_mol_tuple = tuple(path.split("/")[-3].split("_")[:2])

    return clus_mol_tuple


def compress_name(path: str, before: int = 30, after: int = 30) -> str:
    """Generate an abbreviated version of the path for showcase only.

    Params
    ------
    path: Path to have its string compressed
    before: How many characters before '...'
    after: How many characters after '...'

    Returns
    -------
    str: Compressed version of the path

    """

    if len(path) > before + after:
        return f"{path[:before]}...{path[-after:]}"
    else:
        return path

def xyz2formula(xyz_file) -> str:
    """Format xyz file as string formula

    Params
    ------
    xyz_file: path to xyz file

    Returns
    -------
    str: formula in string format
    """

    # Load XYZ Data
    with open(xyz_file) as f:
        lines = f.readlines()
        splitted_arr = np.array([l.split() for l in lines[2:]])

    # Sort according to symbol names
    splitted_arr = splitted_arr[np.argsort(splitted_arr[:,0])]

    # Count elements of each type
    counter = collections.Counter(splitted_arr[:,0])

    formula = ""
    for e in counter:
        if counter[e] > 1:
            formula += f"{e}{counter[e]}"
        else:
            formula += f"{e}"

    return formula
