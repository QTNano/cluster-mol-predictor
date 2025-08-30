'''# Train a Linear Regressor

# Imports

import copy

import numpy as np
import numpy.typing as npt

from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim

from modules.tools.types_abbrv import MLP_REG_TYPE


def train(
    X: npt.NDArray[float], y: npt.NDArray[float], cfg: dict
) -> tuple[MLP_REG_TYPE, dict]:
    """Train a kernel ridge regression predictor

    Params
    ------
    X: features array
    y: property array
    cfg: settings dictionary

    Returns
    -------
    MLP_REG_TYPE: trained multilayer perceptron regression model
    dict: dictionary with training information
    """

    print("\t\t- Multilayer Perceptron Regression model selected")

    # Dataset configuration ===================================================

    # Attribute each configuration segment to a variable
    cfgnet = cfg["network"]
    cfgopt = cfg["optimization"]
    cfgtrain = cfg["training"]

    print("\t\t- Splitting the dataset and converting to tensors")
    # Split X and y into train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, train_size=cfgtrain["train_size"], shuffle=True
    )

    # Transform arrays into torch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

    # Model building ==========================================================

    print("\t\t- Building the model")

    print("\t\t- Processing activation function")
    if cfgnet["activation_fn"] == "ReLU":
        actfn = nn.ReLU
    elif cfgnet["activation_fn"] == "Tanh":
        actfn = nn.Tanh
    else:
        print("\t\t\t- Option invalid. Use 'ReLU' or 'Tanh'")
        print("\t\t\t- Terminating execution")
        exit()

    print("\t\t- Building network layer structure")
    layers = []
    lsizes = cfgnet["hidden_layers"]

    # Input layer
    layers.append(nn.Linear(X_train.shape[1], lsizes[0]))
    layers.append(actfn())

    # Hidden layers
    for i in range(len(lsizes)-1):
        layers.append(nn.Linear(lsizes[i], lsizes[i+1]))
        layers.append(actfn())

    # Output layer
    layers.append(nn.Linear(lsizes[-1], 1))

    # Complete model
    model = nn.Sequential(*layers)

    print("="*34 + " NN topology " + "=" * 33)
    print(model)
    print("="*80)

    # Optimizer ===============================================================

    print("\t\t- Processing optimizer")

    if cfgopt["optimizer"] == "Adam":
        opt_fn = optim.Adam
    elif cfgopt["optimizer"] == "SGD":
        opt_fn = optim.SGD
    elif cfgopt["optimizer"] == "RMSprop":
        opt_fn = optim.RMSprop
    elif cfgopt["optimizer"] == "LBFGS":
        opt_fn = optim.LBFGS
    else:
        print("\t\t\t- Option invalid. Use 'Adam', 'SGD', 'RMSprop', 'LBFGS'")
        print("\t\t\t- Terminating execution")
        exit()

    optimizer = opt_fn(model.parameters(), **cfgopt["optim_params"])

    print("=" * 35 + " Optimizer " + "=" * 34)
    print(optimizer)
    print("=" * 80)

    # Training ================================================================

    # Training settings
    n_epochs = cfgtrain["epochs"]
    batch_size = cfgtrain["batch_size"]
    batch_start = torch.arange(0, len(X_train), batch_size)
    loss_fn = nn.MSELoss()  # Mean Square Error

    # Variables to store history and the best model
    best_loss = np.inf
    best_weights = None
    train_history = []
    val_history = []

    for epoch in range(n_epochs):

        # Train
        model.train()

        # Batch train losses for this epoch
        batch_train_losses = []

        for start in batch_start:
            # take a batch
            X_batch = X_train[start:start+batch_size]
            y_batch = y_train[start:start+batch_size]

            # forward pass
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)  # Can't convert to float yet

            # backward pass
            optimizer.zero_grad()
            loss.backward()

            # update weights
            optimizer.step()

            # record batch progress
            batch_train_losses.append(float(loss))

        # record epoch training progress
        train_history.append(np.mean(batch_train_losses))

        # Evaluate
        model.eval()
        y_pred = model(X_val)
        loss = float(loss_fn(y_pred, y_val))

        # Record progress
        val_history.append(loss)

        # Remember the best model
        if loss < best_loss:
            best_loss = loss
            best_weights = copy.deepcopy(model.state_dict())

    # Return model ============================================================

    # Restore the best model and print accuracy
    model.load_state_dict(best_weights)
    print("\t\t- MLP Regression training finished")
    print("\t\t- MSE: %.2f" % best_loss)
    print("\t\t- RMSE: %.2f" % np.sqrt(best_loss))

    # Build information dictionary
    info_dict = {
        "MSE": best_loss,
        "RMSE": np.sqrt(best_loss),
        "train_history": train_history,
        "val_history": val_history
    }

    # Return model and information dict
    return model, info_dict
'''