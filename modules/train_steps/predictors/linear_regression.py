# Train a Linear Regressor

# Imports
import numpy.typing as npt

from sklearn.linear_model import LinearRegression

from modules.tools.types_abbrv import LINEAR_REG_TYPE


def train(
    X: npt.NDArray[float], y: npt.NDArray[float]
) -> tuple[LINEAR_REG_TYPE, dict]:
    """Train a linear regression predictor

    Params
    ------
    X: features array
    y: property array

    Returns
    -------
    LINEAR_REG_TYPE: trained linear regression model
    dict: dictionary with training information
    """

    print("\t\t- Linear Regression model selected")

    model = LinearRegression().fit(X, y)

    # Compute R2 score
    score = model.score(X, y)

    print("\t\t- Linear Regression training finished")
    print(f"\t\t- R2_score(X, y): {score}")

    return model, {"R2_score(X, y)": score}
