# Build dataset (join features and property)

# Imports
import numpy as np
import numpy.typing as npt
import pandas as pd

# Shorthand for npt.NDArray[float]
F_ARR = npt.NDArray[float]

def remove_positive_energy_rows(
    prop_file: str,
    feat_file: str,
    csym_file: str,
    path_file: str,
    parsed_file: str
):
    """Remove rows from the dataset where PES > 0

    prop_file: property CSV file
    feat_file: features CSV file
    csym_file: chemical symbols CSV file
    path_file: paths CSV file

    """
    # Read CSV files into DataFrame
    df_a = pd.read_csv(prop_file)
    df_b = pd.read_csv(feat_file)
    df_c = pd.read_csv(csym_file)
    df_d = pd.read_csv(path_file)
    df_f = pd.read_csv(parsed_file)

    # Filter rows with positive energy values
    mask = df_a['d_etot'] <= 0
    
    # Saving positive values with index for future reference
    #positives = df_a[df_a['d_etot'] > 0]
    #positives.to_csv('Positive_Eads_index.csv', index=True)
    
    df_a_filtered = df_a[mask]
    df_b_filtered = df_b[mask]
    df_c_filtered = df_c[mask]
    df_d_filtered = df_d[mask]
    df_f_filtered = df_f[mask]

    # Write filtered DataFrames back to CSV files
    df_a_filtered.to_csv(prop_file, index=False)
    df_b_filtered.to_csv(feat_file, index=False)
    df_c_filtered.to_csv(csym_file, index=False)
    df_d_filtered.to_csv(path_file, index=False)
    df_f_filtered.to_csv(parsed_file, index=False)

    print("\t- Rows with positive energy removed successfully.")


def separate_for_testing(
    output_folder: str,
    chem_sym: list[str],
    features: npt.NDArray[float],
    energy: npt.NDArray[float],
    folders: list[list[int, str, str, str]],
    test_pct: float,
    seed: int | bool,
) -> tuple[F_ARR, F_ARR, F_ARR, F_ARR, F_ARR, F_ARR]:
    """Separate some random datapoints for testing

    Params
    ------
    output_folder: Folder to save the datapoints
    chem_sym: Chemical symbols for each row
    features: Features array
    energy: Property array
    folders: indices, systems, molecules and clusters folders
    test_pct: Percentage of the dataset to be separated for testing

    """

    # Converting chem_sym into an array
    chem_sym = np.array(chem_sym)

    # Converting folders into an array
    folders = np.array(folders, dtype=object)

    # Getting test and training indices

    test_len = round(len(features) * test_pct / 100)

    if seed:
        np.random.seed(int(seed))
        indices = np.random.permutation(len(features))
    else:
        indices = np.random.permutation(len(features))
    
    test_idx, train_idx = indices[:test_len], indices[test_len:]

    # Splitting chem_sym, features and energy
    chem_sym_test = chem_sym[test_idx]
    chem_sym_train = chem_sym[train_idx]
    del chem_sym
    energy_test = energy[test_idx]
    energy_train = energy[train_idx]
    del energy
    folders_test = folders[test_idx]
    folders_train = folders[train_idx]
    del folders
    features_test = features[test_idx, :]    
    features_train = features[train_idx, :]
    del features
    

    # Return everything
    return (
        chem_sym_train,
        features_train,
        energy_train,
        folders_train,
        chem_sym_test,
        features_test,
        energy_test,
        folders_test,
    )


def merge_columns(
    output_folder: str,
    chem_sym: list[str],
    features: F_ARR,
    energy: F_ARR,
    folders: list[list[int, str, str, str]],
    prefix: str,
    del_pos_pes: bool
):
    """Join the features and the property (energy) and save as a file

    Params
    ------
    systems_folder: Folder containing the systems used in the training
    chem_sym: Chemical symbols for each row
    features: Features array
    energy: Property array
    folders: indices, systems, molecules and clusters folders
    prefix: Prefix to append to file names

    """

    print(f"Building and saving the full dataset with prefix '{prefix}'.")

    prop_file = f"{output_folder}/{prefix}_property.csv"
    feat_file = f"{output_folder}/{prefix}_features.csv"
    csym_file = f"{output_folder}/{prefix}_chem.csv"
    path_file = f"{output_folder}/{prefix}_paths.csv"
    parsed_file = f"{output_folder}/{prefix}_parsed.csv"

    # Save chemical symbols to file
    print(f"\t- Saving chemical symbols to {csym_file}")
    with open(csym_file, "w") as f:
        f.write("chem_sym\n")
        for cs in chem_sym:
            f.write(f"{cs}\n")

    # Save folders to file
    print(f"\t- Saving file paths to {path_file}")
    with open(path_file, "w") as f:
        f.write("idx,system,molecule,cluster\n")
        for fo in folders:
            f.write(f"{fo[0]},{fo[1]},{fo[2]},{fo[3]}\n")

    # Save parsed to file
    print(f"\t- Saving file paths to {path_file}")
    with open(parsed_file, "w") as f:
        f.write("molecule,cluster\n")
        for fo in folders:
            splitted_path = fo[1].split('/')
            tag = splitted_path[-1]
            splitted_tag = tag.split('_')
            clus_str, mol_str = splitted_tag[:2]

            f.write(f"{mol_str},{clus_str}\n")
            


    # Save features to file
    print(f"\t- Saving features to {feat_file}")
    columns = [f"feat_{i}" for i in range(features.shape[1])]
    df_feat = pd.DataFrame(features, columns=columns)
    df_feat.to_csv(feat_file, index=False)

    # Save property to file
    print(f"\t- Saving property to {prop_file}")
    with open(prop_file, "w") as f:
        f.write("d_etot\n")
        for e in energy:
            f.write(f"{e}\n")

    if del_pos_pes:
        remove_positive_energy_rows(
            prop_file, feat_file, csym_file, path_file, parsed_file
        )

    # Success
    print("\t- [OK] Saved successfully")
