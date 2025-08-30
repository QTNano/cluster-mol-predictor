# System cutoff techniques for local analyses

# Imports
import ase
import ase.io
import numpy as np

def find_atom_order_to_interface(
    mol_xyz: ase.atoms.Atoms, clus_xyz: ase.atoms.Atoms, site_size: int
) -> ase.atoms.Atoms:
    """From the molecule and cluster xyz files, returns two lists which 
    are the molecule and site atoms ordered from the smallest to biggest 
    distance to the each of the closest atoms molecule and cluster atoms.

    Params
    ------
    mol_xyz: molecule XYZ converted to ASE Atoms
    clus_xyz: cluster XYZ converted to ASE Atoms
    site_size: How many atoms compose the adsorption site

    Returns
    -------
    ???
    """

    # Get position information
    mol_xyz_pos = mol_xyz.get_positions()
    clus_xyz_pos = clus_xyz.get_positions()

    # Create list of tuples (mol_atom_index, clus_atom_index, distance)
    distances = []
    for i, m in enumerate(mol_xyz_pos):
        for j, c in enumerate(clus_xyz_pos):
            distances.append((i, j, np.linalg.norm(m - c)))

    # Sort by shortest distances
    distances = np.array(sorted(distances, key=lambda x: x[2]))


    cluster_atoms = np.array([[-1, -1, -1]])
    mol_atoms = np.array([[-1, -1, -1]])

    for d in distances:
        if d[0] not in mol_atoms[:, 0]:
            mol_atoms = np.vstack([mol_atoms, d])
        
        if d[1] not in cluster_atoms[:, 1]:
            cluster_atoms = np.vstack([cluster_atoms, d])
        if len(cluster_atoms) == site_size + 1:
            break  # stop early if N atoms have already been found
        

    return mol_xyz[mol_atoms[1:, 0].astype(int)], clus_xyz[cluster_atoms[1:, 1].astype(int)]

def find_mol_min_distances(
    mol_xyz: ase.atoms.Atoms, clus_xyz: ase.atoms.Atoms,
) -> ase.atoms.Atoms:
    """From the molecule and cluster xyz files, returns one dictionary with 
    the form {'species': min_dist_to_cluster} 
    
    Params
    ------
    mol_xyz: molecule XYZ converted to ASE Atoms
    clus_xyz: cluster XYZ converted to ASE Atoms
    
    Returns
    -------
    mol_minDist = dict
    """

    # Get position information
    mol_xyz_pos = mol_xyz.get_positions()
    clus_xyz_pos = clus_xyz.get_positions()

    mol_xyz_chem = mol_xyz.get_chemical_symbols()

    # Create dict of mol atom distances {'atom': min_distance_to_cluster} (, clus_atom_index, distance)
    distances = {}
    counter = {}
    for i, m in enumerate(mol_xyz_pos):
        mol_atom_to_cluster = []
    
        for j, c in enumerate(clus_xyz_pos):
            mol_atom_to_cluster.append(np.linalg.norm(m - c))
        
        if mol_xyz_chem[i] in list(distances.keys()):
            counter[mol_xyz_chem[i]] += 1
            res = mol_xyz_chem[i] + str(counter[mol_xyz_chem[i]])
        else:
            counter[mol_xyz_chem[i]] = 0
            res = mol_xyz_chem[i] 

        distances[res] = min(mol_atom_to_cluster)

    return distances



def find_closest_atoms_to_mol(
    mol_xyz: ase.atoms.Atoms, clus_xyz: ase.atoms.Atoms, site_size: int
) -> ase.atoms.Atoms:
    """This function finds the N closest atoms in the cluster to the molecule
    and returns their XYZ data. These atoms compose a hypothesized adsp site

    Params
    ------
    mol_path: molecule XYZ converted to ASE Atoms
    clus_path: cluster XYZ converted to ASE Atoms
    site_size: How many atoms compose the adsorption site

    Returns
    -------
    ase.atom.Atoms: Atomic data of the closest cluster atoms to the mol

    """

    # Get position information
    mol_xyz_pos = mol_xyz.get_positions()
    clus_xyz_pos = clus_xyz.get_positions()

    # Create list of tuples (mol_atom_index, clus_atom_index, distance)
    distances = []
    for i, m in enumerate(mol_xyz_pos):
        for j, c in enumerate(clus_xyz_pos):
            distances.append((i, j, np.linalg.norm(m - c)))

    # Sort by shortest distances
    distances = np.array(sorted(distances, key=lambda x: x[2]))

    # Get N unique cluster atoms that have not already been processed so that
    # only the best (smallest) values of distance for each are kept
    best_atoms = np.array([[-1, -1, -1]])
    for d in distances:
        if d[1] not in best_atoms[:, 1]:
            best_atoms = np.vstack([best_atoms, d])
        if len(best_atoms) == site_size + 1:
            break  # stop early if N atoms have already been found

    return clus_xyz[best_atoms[1:, 1].astype(int)]


def find_atoms_in_site_radius(
    mol_xyz: ase.atoms.Atoms, clus_xyz: ase.atoms.Atoms, site_radius: float
) -> int:
    """This function finds the count of atoms inside the site radius. These
    atoms compose a hypothesized adsorption site

    Params
    ------
    mol_path: Molecule XYZ converted to ASE Atoms
    clus_path: Cluster XYZ converted to ASE Atoms
    site_radius: Radius to look for atoms in the adsorption site

    Returns
    -------
    int: Amount of atoms within the site radius

    """

    # find the closest cluster atom to the molecule
    closest_atom = find_closest_atoms_to_mol(mol_xyz, clus_xyz, 1)

    # Get position information
    closest_atom_pos = closest_atom.get_positions()
    clus_xyz_pos = clus_xyz.get_positions()

    # calc dists between the closest clus atom to the mol and other clus atoms
    distances = [np.linalg.norm(closest_atom_pos - c) for c in clus_xyz_pos]

    # return the count of atoms within the specified radius
    return np.sum(np.array(distances) < site_radius)


def get_site_size_given_radius(
    mol_xyz_path: str, clus_xyz_path: str, site_radius: float
) -> int:
    """Given a site radius, calculate how many atoms are in the radius for each
    system, then take the mean. This mean is the general site size.

    Params
    ------
    mol_xyz_path: Molecule XYZ path
    clus_xyz_path: Cluster XYZ path
    site_radius: Radius from the molecule to look for atoms in the cluster

    Returns
    -------
    int: the general site size

    """

    # Save all the atom counts
    site_size_list = []

    for m, c in zip(mol_xyz_path, clus_xyz_path):
        # Read XYZ
        mol_xyz = ase.io.read(m)
        clus_xyz = ase.io.read(c)

        # Get the number of atoms within the radius
        site_size_list.append(
            find_atoms_in_site_radius(mol_xyz, clus_xyz, site_radius)
        )

    # return the mean
    return np.ceil(np.mean(site_size_list)).astype(int)

