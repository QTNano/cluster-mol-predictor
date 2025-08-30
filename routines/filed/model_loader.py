import pickle

from sklearn.ensemble import RandomForestRegressor

import joblib

import sys

model_path = sys.argv[1]


#with open(model_path, 'rb') as file:

    #model = pickle.load(file)

model = joblib.load(model_path)


n_trees = len(model.estimators_)
print("Number of Trees in the Forest:", n_trees)

n_features_in_ = model.n_features_in_
print("Features seen in fit", n_features_in_)


depths = [tree.tree_.max_depth for tree in model.estimators_]
print("Depths of Individual Trees:", depths)
print("Min Depth:", min(depths))
print("Max Depth:", max(depths))

params = model.get_params()
print("Model Parameters:", params)


