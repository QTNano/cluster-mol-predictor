# Train the Machine Learning model

# Imports
import json

import numpy as np
from scipy import sparse
#import torch
from sklearn.preprocessing import StandardScaler

import modules.train_steps.predictors.linear_regression as lr
import modules.train_steps.predictors.ridge_regression as rr
import modules.train_steps.predictors.random_forest_regression as rfr
import modules.train_steps.predictors.kernel_ridge_regression as krr
import modules.train_steps.predictors.mlp_regression as mlp

from modules.tools.types_abbrv import LINEAR_REG_TYPE
from modules.tools.types_abbrv import RIDGE_REG_TYPE
from modules.tools.types_abbrv import RANDOM_FOREST_REG_TYPE
from modules.tools.types_abbrv import KERNEL_RIDGE_REG_TYPE
from modules.tools.types_abbrv import MLP_REG_TYPE
from modules.tools.types_abbrv import SCALER_TYPE
from modules.tools.error import display_traceback

from modules.train_steps.predictors.default_settings import (
    DEFAULT_RFR_SETTINGS, DEFAULT_KRR_SETTINGS, DEFAULT_MLP_SETTINGS,
)

def train_model(
    ml_algorithm: str,
    features_path: str,
    property_path: str,
    hp_path: str | None,
    scale_data: bool,
) -> tuple[
    LINEAR_REG_TYPE | RIDGE_REG_TYPE | RANDOM_FOREST_REG_TYPE | KERNEL_RIDGE_REG_TYPE,
    SCALER_TYPE | None,
    dict
]:
    """Train a Machine Learning model

    Params
    ------
    ml_algorithm: which ML algorithm will be used to build the model
    features_path: path for the features dataset
    property_path: path for the properties dataset
    hp_path: path for the algorithm's hyperparameters
    scale_data: Scale the training dataset and save the scale parameters?

    Returns
    -------
    LINEAR_REG_TYPE | KERNEL_RIDGE_REG_TYPE | MLP_REG_TYPE: trained regressor
    SCALER_TYPE | None: trained scaler or nothing, if scaling is disabled
    dict: dictionary with training information
    """

    print("Train selected ML model")

    # Load datasets
    print("\t- Loading datasets")
   
    try:
        if features_path.endswith('npz'):
            X = sparse.load_npz(features_path)
        else:
            X = np.loadtxt(features_path, delimiter=",", skiprows=1)

        y = np.loadtxt(property_path, delimiter=",", skiprows=1)
    except Exception:
        print("\t- [ERROR] One or more input files missing or inaccessible.")
        display_traceback()
        print("\t- Terminating execution.")
        exit()

    # Scale the features
    scaler = None
    if scale_data:
        print("\t- Scaling the features")
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    # Load model settings
    if hp_path:
        print("\t- Loading specified model settings file")
        with open(hp_path) as json_file:
            settings = json.load(json_file)

    # Train linear regression model
    print("\t- Training model")
    if ml_algorithm == "linear":
        model, info = lr.train(X, y)
    
    # Train ridge regression model
    print("\t- Training model")
    if ml_algorithm == "ridge":
        model, info = rr.train(X, y)
    
    # Train Random Forest Regressor model
    print("\t- Training model")
    if ml_algorithm == "rfr":
        if hp_path is None:
            print("\t\t- [WARNING] Using default model settings")
            print(f"\t\t- {json.dumps(DEFAULT_RFR_SETTINGS, indent=4)}")
            settings = DEFAULT_RFR_SETTINGS
        model, info = rfr.train(X, y, settings)

    # Train kernel ridge regression model
    elif ml_algorithm == "krr":
        if hp_path is None:
            print("\t\t- [WARNING] Using default model settings")
            print(f"\t\t- {json.dumps(DEFAULT_KRR_SETTINGS, indent=4)}")
            settings = DEFAULT_KRR_SETTINGS
        model, info = krr.train(X, y, settings)

    # Train mlp regression model
    elif ml_algorithm == "mlp":
        # Get hyperparameters
        if hp_path is None:
            print("\t\t- [WARNING] Using default model settings")
            print("="*35 + " Settings " + "="*35)
            print(json.dumps(DEFAULT_MLP_SETTINGS, indent=4))
            print("="*80)
            settings = DEFAULT_MLP_SETTINGS

        # Train the model
        model, info = mlp.train(X, y, settings)
    
    # Return train-set predictions
    # Using PyTorch MLP
    #if type(model) == MLP_REG_TYPE:
        #pass
        #scaled_features = torch.tensor(X, dtype=torch.float32)
        #pred_train = model(scaled_features).detach().cpu().numpy().reshape(1, -1)[0]
    # Using scikit-learn regressor
    if True:
        pred_train = []
        for entry in X:
            pred_train.append(model.predict(entry.reshape(1, -1))[0])


    # Return model, scaler, train-set predictions
    return model, scaler, info, pred_train
