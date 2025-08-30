# Train a Linear Regressor

# Imports
import numpy.typing as npt

from sklearn.kernel_ridge import KernelRidge

from modules.tools.types_abbrv import KERNEL_RIDGE_REG_TYPE


def train(
    X: npt.NDArray[float], y: npt.NDArray[float], cfg: dict
) -> tuple[KERNEL_RIDGE_REG_TYPE, dict]:
    """Train a kernel ridge regression predictor

    Params
    ------
    X: features array
    y: property array
    cfg: settings dictionary

    Returns
    -------
    KERNEL_RIDGE_REG_TYPE: trained kernel ridge regression model
    dict: dictionary with training information
    """

    print("\t\t- Kernel Ridge Regression model selected")

    model = KernelRidge(
        alpha=cfg["alpha"],
        kernel=cfg["kernel"],
        gamma=cfg["gamma"] if cfg["gamma"] else None,
        degree=cfg["degree"],
        coef0=cfg["coef0"]
    ).fit(X, y)

    # Compute R2 score
    score = model.score(X, y)

    print("\t\t- Kernel Ridge Regression training finished")
    print(f"\t\t- R2_score(X, y): {score}")

    return model, {"R2_score(X, y)": score}
