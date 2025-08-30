# Predictor module

# Imports
from pathlib import Path

import joblib
from os.path import join as ospj
#import torch
import numpy as np
import pandas as pd
from scipy import sparse

from modules.tools.types_abbrv import LINEAR_REG_TYPE
from modules.tools.types_abbrv import RIDGE_REG_TYPE
from modules.tools.types_abbrv import RANDOM_FOREST_REG_TYPE
from modules.tools.types_abbrv import MLP_REG_TYPE

def run_all(
    trained_model_file: str,
    features_file: str,
    scaler_path: str,
    output_folder: str,
    tag: str,
):
    """Run every step to predict values for a test set with a trained model

    Params
    ------
    trained_model_file: file containing the trained predictor
    features_file: file containing the features to use in the predictions
    output_file: file containing the output information

    """

    print("Predicting property values for the selected dataset")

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

    print("\nStep 1")
    print("------")
    print("Loading model")
    model = joblib.load(trained_model_file)

    print("\nStep 2")
    print("------")
    print("Loading features")

    if features_file.endswith('npz'):
        features = sparse.load_npz(features_file)
    else:
        features = np.loadtxt(features_file, delimiter=",", skiprows=1)

    print("\nStep 3")
    print("------")
    print("Loading scaler")
    try:
        scaler = joblib.load(scaler_path)

        print("\nStep 4")
        print("------")
        print("Scaling features")
        scaled_features = scaler.transform(features)
    except:
        print("\nSCALER NOT FOUND, USING RAW FEATURES")
        scaled_features = features

    print("\nStep 5")
    print("------")
    print("Making the predictions for each row in the dataset")

    # Using PyTorch MLP
    if type(model) == MLP_REG_TYPE:
        pass
        #scaled_features = torch.tensor(scaled_features, dtype=torch.float32)
        #preds = model(scaled_features).detach().cpu().numpy().reshape(1, -1)[0]

    # Using scikit-learn regressor
    else:
        preds = []
        for entry in scaled_features:
            preds.append(model.predict(entry.reshape(1, -1))[0])

    print("\nStep 6")
    print("------")
    if type(model) == LINEAR_REG_TYPE:
        model_str = 'linear'
    elif type(model) == RIDGE_REG_TYPE:
        model_str = 'ridge'
    elif type(model) == RANDOM_FOREST_REG_TYPE:
        model_str = 'rfr'
    elif type(model) == MLP_REG_TYPE:
        model_str = 'mlp'

    print(f"Saving predictions to {output_folder}/{model_str}_predictions{tag}.csv")
    
    df = pd.DataFrame({"d_etot_pred": preds})
    df.to_csv(ospj(output_folder, f'{model_str}_predictions{tag}.csv'), index=False)

    print("\nPredictions saved successfully")
    print("------------------------------")
