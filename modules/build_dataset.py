# Build training data module

# Imports
import numpy as np
import pandas as pd
import pickle
import numpy.typing as npt
from pathlib import Path
import shutil

# FHI-Aims conversion
from modules.build_data.fhi_aims.run_qcalc import run_qcalc
from modules.build_data.fhi_aims.crosscheck_names import crosscheck_names
from modules.build_data.fhi_aims.crosscheck_names import validate_references
from modules.build_data.fhi_aims.calculate_energies import calculate_energies
from modules.build_data.fhi_aims.extract_features import extract_features

# General modules
from modules.build_data.merge_columns import merge_columns
from modules.build_data.merge_columns import separate_for_testing
from modules.build_data.dataset_insights import dataset_insights

# Tool modules
from modules.tools.types_abbrv import SCALER_TYPE, DESCRIPTOR


def run_all_fhi_aims(
    descriptor: str,
    systems_folder: str,
    ds_path: str | None,
    skip: bool,
    output_folder: str,
    no_save: str,
    ds_model: str,
    ds_model2: str,
) -> tuple[
    list[str],
    npt.NDArray[float],
    npt.NDArray[float],
    list[tuple[str, str, str]],
    DESCRIPTOR,
    int | None,
]:
    """Run steps considering FHI-Aims type input

    Params
    ------
    descriptor: Feature set to be used in the training
    systems_folder: Folder containing the systems used in the training
    ds_path: Descriptor settings file (if None, use default settings)

    Returns
    -------
    list[str]: chemical symbols
    npt.NDArray[float]: features
    npt.NDArray[float]: delta energy totals
    list[list[int, str, str, str]]: indices, sys, mols and clus folders

    """
    if not skip:
        print("\nSTEP 1")
        print("------")
        run_qcalc(systems_folder)
        print()

        print("\nSTEP 2")
        print("------")
        crosscheck_names(systems_folder)

        print("\nSTEP 3")
        print("------")
        sys_dict = validate_references(systems_folder)

        print("\nSTEP 4")
        print("------")
        folders, delta_etots = calculate_energies(sys_dict)

        if no_save:
            pass
        else:
            with open(f'folders.pickle', 'wb') as handle:
                pickle.dump(folders, handle, protocol=pickle.HIGHEST_PROTOCOL)
            with open(f'delta_etots.pickle', 'wb') as handle:
                pickle.dump(delta_etots, handle, protocol=pickle.HIGHEST_PROTOCOL)

        print("\nSTEP 5")
        print("------")
        chem_sym, features, desc_algo, site_size = extract_features(folders, descriptor, ds_path, output_folder, ds_model, ds_model2)

    elif skip:
        with open('folders.pickle', 'rb') as handle:
            folders = pickle.load(handle)
        with open('delta_etots.pickle', 'rb') as handle:
            delta_etots = pickle.load(handle)
        
        print("\nSKIPPING STEPS 1 - 4 BY READING PICKLE FILES")
        print("------")

        print("\nSTEP 5")
        print("------")
        chem_sym, features, desc_algo, site_size = extract_features(folders, descriptor, ds_path, output_folder, ds_model, ds_model2)

    return chem_sym, features, delta_etots, folders, desc_algo, site_size


def run_all(
    input_format: str,
    descriptor: str,
    systems_folder: str,
    output_folder: str,
    ds_path: str | None,
    test_pct: str | None,
    rm_corr: float | None,
    del_pos_pes: bool,
    skip: bool,
    seed: int | bool,
    no_save: bool,
    ds_model: str,
    ds_model2: str,
):
    """Run every step to build the training dataset

    Params:
    -------
    input_format: Type of input to be transformed into a CSV dataset
    descriptor: Feature set to be used in the training
    systems_folder: Folder containing the systems used in the training
    output_folder: Folder to output the dataset files
    ds_path: Descriptor settings file (if None, use default settings)
    test_pct: Percentage of the dataset to be separated for testing
    rm_corr: Remove columns with correlation above this percentage
    del_pos_pes: Delete positive Eads/PES energies

    """

    # Option arguments default message
    ds_path_d = "No path specified. Using default settings."
    test_pct_d = "No testpct specified. Generating only training set."
    rm_corr_d = "No rmcorr specified. Using all generated features."

    # Print arguments
    print("\nInput arguments:")
    print(f"\t- Input format: {input_format}")
    print(f"\t- Descriptor: {descriptor}")
    print(f"\t- Systems folder: {systems_folder}")
    print(f"\t- Output folder: {output_folder}")
    print(f"\t- Descriptor settings path: {ds_path if ds_path else ds_path_d}")
    print(f"\t- Test split percentage: {test_pct if test_pct else test_pct_d}")
    print(f"\t- Remove corr percentage: {rm_corr if rm_corr else rm_corr_d}")
    print(f"\t- Delete positive PES: {del_pos_pes}")
    print(f"\t- Skip build dataset: {skip}")
    print(f"\t- Train-test split seed: {seed}")

    desc_binary = {"descriptor": None, "site_size": None, "correlation": None}

    # Create output folder
    print("\nStep 0")
    print("------")
    print("Creating output folder")
    try:
        Path(output_folder).mkdir(parents=True, exist_ok=True)
    except Exception:
        print("\t- [ERROR] Could not create output folder")
        print("\t- Terminating execution.")
        exit()

    # Copy descriptor settings to output folder
    try:
        shutil.copyfile(f'{ds_path}', f'{output_folder}/ds_settings.json')
    except:
        pass
    

    if input_format == "fhi-aims":
        chem_sym, features, delta_etots, folders, desc_algo, site_size = run_all_fhi_aims(
            descriptor,
            systems_folder,
            ds_path,
            skip,
            output_folder,
            no_save,
            ds_model,
            ds_model2
        )
        # Edit descriptor binary attributes
        desc_binary["name"] = descriptor
        desc_binary["descriptor"] = desc_algo
        desc_binary["site_size"] = site_size

    # Remove columns with correlation above rm_corr
    if rm_corr:
        df = pd.DataFrame(features)

        print(f"\t- Initial features count: {len(df.columns)}")

        # Create correlation matrix
        corrm = df.corr().abs()
        # Select upper triangle of correlation matrix
        up = corrm.where(np.triu(np.ones(corrm.shape), k=1).astype(bool))
        # Find features with correlation greater than rm_corr/100
        to_drop = [c for c in up.columns if any(up[c] > float(rm_corr)/100)]
        desc_binary["correlation"] = to_drop
        # Drop features
        df.drop(to_drop, axis=1, inplace=True)

        print(f"\t- Final features count: {len(df.columns)}")

        features = df.to_numpy()
    
    # Save descriptor binary
    with open(f"{output_folder}/descriptor.bin", "wb") as descfile:
        pickle.dump(desc_binary, descfile)
    # joblib.dump(desc_binary, f"{output_folder}/descriptor.bin")
    print(f"\t- Saved descriptor to {output_folder}/descriptor.bin")

    # Separate train and test data
    if test_pct:
        print("\nSTEP 6")
        print("------")
        all_data = separate_for_testing(
            output_folder,
            chem_sym,
            features,
            delta_etots,
            folders,
            float(test_pct),
            seed
        )

        print("\nSTEP 7")
        print("------")
        merge_columns(
            output_folder,
            all_data[0],
            all_data[1],
            all_data[2],
            all_data[3],
            "train",
            del_pos_pes
        )
        merge_columns(
            output_folder,
            all_data[4],
            all_data[5],
            all_data[6],
            all_data[7],
            "test",
            del_pos_pes
        )

        print("\nSTEP 8")
        print("------")
        print("\t- Dataset insights disabled for train")
        # dataset_insights(output_folder, "train")

        print()

        print("\t- Dataset insights disabled for test")
        # dataset_insights(output_folder, "test")
    else:
        print("\nSKIP STEP 6")
        print("-----------")

        print("\nSTEP 7")
        print("------")
        merge_columns(
            output_folder,
            chem_sym,
            features,
            delta_etots,
            folders,
            "train",
            del_pos_pes
        )

        print("\nSTEP 8")
        print("------")
        print("\t- Dataset insights disabled for train")
        # dataset_insights(output_folder, "train")

    print("\nDataset built successfully")
    print("--------------------------")
