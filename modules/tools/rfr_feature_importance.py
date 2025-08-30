import joblib
import sys
from os.path import join as ospj

import pandas as pd
import numpy as  np
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

def run_all(
    output_folder: str,
):

	test_features = pd.read_csv(ospj(output_folder, 'test_features.csv'))
	test_property = pd.read_csv(ospj(output_folder, 'test_property.csv'))

	scaler = joblib.load(ospj(output_folder, 'trained_scaler.bin'))
	test_features = scaler.transform(test_features)

	forest =  joblib.load(ospj(output_folder, 'trained_rfr.bin'))

	importances = forest.feature_importances_
	std = np.std([tree.feature_importances_ for tree in forest.estimators_], axis=0)

	feature_names = [f"feature {i}" for i in range(test_features.shape[1])]

	forest_importances = pd.Series(importances, index=feature_names)

	fig, ax = plt.subplots()
	forest_importances.plot.bar(yerr=std, ax=ax)
	ax.set_title("Feature Importances from Mean Decrease in Impurity")
	ax.set_ylabel("Mean decrease in impurity")
	fig.tight_layout()
	plt.savefig(f'feature_importances_impurity.pdf')


	result = permutation_importance(
			forest, test_features, test_property, n_repeats=100, n_jobs=2
	)

	forest_importances = pd.Series(result.importances_mean, index=feature_names)

	fig, ax = plt.subplots()
	forest_importances.plot.bar(yerr=result.importances_std, ax=ax)
	ax.set_title("Feature importances using permutation on full model")
	ax.set_ylabel("Mean accuracy decrease")
	fig.tight_layout()
	plt.savefig(f'feature_importances_accuracy.pdf')
	return




