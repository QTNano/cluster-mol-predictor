# Optimize module

# Imports
import json
import joblib
import optuna

import numpy as np
from scipy import sparse

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

import modules.train_steps.predictors.linear_regression as lr
import modules.train_steps.predictors.kernel_ridge_regression as krr
import modules.train_steps.predictors.mlp_regression as mlp
import modules.train_steps.predictors.random_forest_regression as rfr

from modules.tools.types_abbrv import LINEAR_REG_TYPE
from modules.tools.types_abbrv import RANDOM_FOREST_REG_TYPE
from modules.tools.types_abbrv import KERNEL_RIDGE_REG_TYPE
from modules.tools.types_abbrv import MLP_REG_TYPE
from modules.tools.types_abbrv import SCALER_TYPE
from modules.tools.error import display_traceback

from modules.train_steps.predictors.default_settings import (
    DEFAULT_KRR_SETTINGS, DEFAULT_MLP_SETTINGS, DEFAULT_RFR_SETTINGS
)

def optimize_model(
    ml_algorithm: str,
    opt_path: str,
    features_path: str,
    property_path: str,
    scale_data: bool,
):
    """Optimize a Machine Learning model with Optuna

    Params
    ------
    ml_algorithm: which ML algorithm will be used to build the model
    features_path: path for the features dataset
    property_path: path for the properties dataset
    hp_path: path for the algorithm's hyperparameters ranges for optimization
    scale_data: Scale the training dataset and save the scale parameters?

    Returns
    -------
    LINEAR_REG_TYPE | KERNEL_RIDGE_REG_TYPE | MLP_REG_TYPE: trained regressor
    SCALER_TYPE | None: trained scaler or nothing, if scaling is disabled
    dict: dictionary with training information
    """

    print("Optimize selected ML model")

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

    # Load optimization settings
    print("\t- Loading optimization ranges from settings file")
    with open(opt_path) as json_file:
        settings = json.load(json_file)

    # Generate train-test division
    X_train, X_val, y_train, y_val = train_test_split(
    X, y, train_size=settings['train_size'], shuffle=True, 
    )

    def objective(trial):
        '''
        Optuna objective function that trains and validates
        a ML algorithm.
        '''

        # Dictionary for storing algorithm hyper parameter ranges
        opt_args = {}

        for param_name, config in settings.items():

            print(param_name, config)
            
            if param_name in ('train_size', 'trials'):
                continue
    
            # If fixed argument for parameter is not null, get the fixed value for parameter
            elif config.get("fixed", False):
                opt_args[param_name] = config.get("fixed")
                continue
    
            # Parse other parameters based on type
            elif config.get("type", False) == "int":
                opt_args[param_name] = trial.suggest_int(param_name, config.get("start"), config.get("stop")) #, config.get("step"))
            
            elif config.get("type", False) == "float":
                opt_args[param_name] = trial.suggest_float(param_name, config.get("start"), config.get("stop")) #, config.get("step"))

        reg = RANDOM_FOREST_REG_TYPE(**opt_args)
        reg.fit(X_train, y_train)
        y_pred = reg.predict(X_val)
        mae = mean_absolute_error(y_val, y_pred)

        return mae

    print("\t\t- Starting Optuna Study")    

    study = optuna.create_study(direction="minimize", storage="sqlite:///optuna_study.db")
    study.optimize(objective, n_trials=settings['trials'])

    print("\t\t- Optuna Study Finished")
        
    # Return study and scaler
    return study, scaler


def run_all(
    ml_algorithm: str,
    opt_path: str,
    features_path: str,
    property_path: str,
    scale_data: bool,
):
    """Run every step to train the selected algorithm, sequentially

    Params:
    -------
    ml_algorithm: Machine Learning algorithm to be optimized
    features_path: Path to features dataset (CSV)
    property_path: Path to property dataset (CSV)
    output_folder: Folder to save the trained model and scaler
    hp_path: Path to the manually specified hyperparameters ranges
    scale_data: Scale the training dataset and save the scale parameters?

    """

    # Print arguments
    print("\nInput arguments:")
    print(f"\t- ML algorithm: {ml_algorithm}")
    print(f"\t- Optimization settings: {opt_path}")
    print(f"\t- Features path: {features_path}")
    print(f"\t- Property path: {property_path}")
    print(f"\t- Scale data: {scale_data}")


    study, scaler = optimize_model(
        ml_algorithm,
        opt_path,
        features_path,
        property_path,
        scale_data,
    )

    # Save the study
    #print(f"\t- Saving study to optuna_study_{ml_algorithm}.bin")
    #joblib.dump(study, f"optuna_study_{ml_algorithm}.bin")
    
    # Success
    print("\t- [OK] Saved successfully")

    # Finish
    print("\nTraining steps completed successfully")
    print("-------------------------------------")
