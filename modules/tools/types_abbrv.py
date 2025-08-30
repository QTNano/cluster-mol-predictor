# Type abbreviations

import sklearn.ensemble
import sklearn.preprocessing
import sklearn.linear_model
import sklearn.kernel_ridge
#import torch
from dscribe.descriptors import CoulombMatrix, SOAP, ACSF, MBTR, LMBTR

# Abbreviation for StandardScaler type
SCALER_TYPE = sklearn.preprocessing._data.StandardScaler

# Abbreviation for LinearRegression type
LINEAR_REG_TYPE = sklearn.linear_model._base.LinearRegression

# Abbreviation for Ridge type
RIDGE_REG_TYPE = sklearn.linear_model.Ridge

# Abbreviation for Random Forest Regressor type
RANDOM_FOREST_REG_TYPE = sklearn.ensemble.RandomForestRegressor

# Abbreviation for KernelRidge type
KERNEL_RIDGE_REG_TYPE = sklearn.kernel_ridge.KernelRidge

# Abbreviation for Multilayer Perceptron type
MLP_REG_TYPE = "AAA" #torch.nn.modules.container.Sequential


# Abbreviation for different descriptors
DESCRIPTOR = CoulombMatrix | SOAP | ACSF | MBTR | LMBTR