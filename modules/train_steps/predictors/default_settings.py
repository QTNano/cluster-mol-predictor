# Default predictor settings

DEFAULT_KRR_SETTINGS = {
    "alpha": 1.0,
    "kernel": "linear",
    "gamma": "",
    "degree": 3,
    "coef0": 1.0,
}

DEFAULT_MLP_SETTINGS = {
    "network": {
        "hidden_layers": [24, 12, 6],
        "activation_fn": "ReLU",
    },
    "optimization": {
        "optimizer": "Adam",
        "optim_params": {
            "lr": 0.001
        }
    },
    "training": {
        "train_size": 0.8,
        "epochs": 500,
        "batch_size": 10000,
    }
}

DEFAULT_RFR_SETTINGS = {
    
}