# Train a Random Forest

# Imports
import numpy.typing as npt
import optuna

from sklearn.model_selection import train_test_split

from modules.tools.types_abbrv import RANDOM_FOREST_REG_TYPE

def train(
    X: npt.NDArray[float], y: npt.NDArray[float], cfg: dict
) -> tuple[RANDOM_FOREST_REG_TYPE, dict]:
    """Train a random forest regression predictor

    Params
    ------
    X: features array
    y: property array
    cfg: settings dictionary

    Returns
    -------
    RANDOM_FOREST_REG_TYPE: trained random forest regression model
    dict: dictionary with training information
    """
     
    print("\t\t- Random Forest Regression model selected")

    model = RANDOM_FOREST_REG_TYPE(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        max_features=cfg["max_features"]
    ).fit(X, y)

    # Compute R2 score
    score = model.score(X, y)

    print("\t\t- Random Forest Regression training finished")
    print(f"\t\t- R2_score(X, y): {score}")
    

    return model, {"R2_score(X, y)": score}
    

