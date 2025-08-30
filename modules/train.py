# Training module

# Imports
import json
from pathlib import Path

from os.path import join as ospj
import pandas as pd

import joblib

from modules.train_steps.train_model import train_model


def run_all(
    ml_algorithm: str,
    features_path: str,
    property_path: str,
    output_folder: str,
    hp_path: str | None,
    scale_data: bool,
    tag: str,
):
    """Run every step to train the selected algorithm, sequentially

    Params:
    -------
    ml_algorithm: Machine Learning algorithm to be trained
    features_path: Path to features dataset (CSV)
    property_path: Path to property dataset (CSV)
    output_folder: Folder to save the trained model and scaler
    hp_path: Path to the manually specified hyperparameters file
    scale_data: Scale the training dataset and save the scale parameters?

    """

    # Option arguments default message
    hp_path_d = "No path specified. Using default hyperparameters."

    # Print arguments
    print("\nInput arguments:")
    print(f"\t- ML algorithm: {ml_algorithm}")
    print(f"\t- Features path: {features_path}")
    print(f"\t- Property path: {property_path}")
    print(
        f"\t- Algorithm Hyperparams path: {hp_path if hp_path else hp_path_d}"
    )
    print(f"\t- Scale data: {scale_data}")

    # Create output folder
    print("\t- Creating output folder (if needed)")
    try:
        # Remove extra slash
        if output_folder[-1] == "/":
            output_folder = output_folder[:-1]

        # Create necessary folders
        Path(output_folder).mkdir(parents=True, exist_ok=True)
    except Exception:
        print("\t- [ERROR] Could not create output folder")
        print("\t- Terminating execution.")
        exit()

    model, scaler, info, pred_train = train_model(
        ml_algorithm,
        features_path,
        property_path,
        hp_path,
        scale_data,
    )

    # Save the model
    print(f"\t- Saving model to {output_folder}/trained_{ml_algorithm}{tag}.bin")
    joblib.dump(model, f"{output_folder}/trained_{ml_algorithm}{tag}.bin")

    # Save the training information
    print(f"\t- Saving training info to {output_folder}/trained_info{tag}.json")
    json_out = json.dumps(info, indent=4)
    with open(f"{output_folder}/trained_info{tag}.json", "w") as f:
        f.write(json_out)

    # Save the scaler, if any
    if scaler:
        print(f"\t- Saving scaler to {output_folder}/trained_scaler{tag}.bin")
        joblib.dump(scaler, f"{output_folder}/trained_scaler{tag}.bin")

    # Save train-set predictions
    print(f"Saving TRAIN set predictions to {output_folder}/{ml_algorithm}_predictions_TRAIN{tag}.csv")
    
    df = pd.DataFrame({"d_etot_pred": pred_train})
    df.to_csv(ospj(output_folder, f'{ml_algorithm}_predictions_TRAIN{tag}.csv'), index=False)

    print("\nPredictions saved successfully")

    # Success
    print("\t- [OK] Saved successfully")

    # Finish
    print("\nTraining steps completed successfully")
    print("-------------------------------------")
