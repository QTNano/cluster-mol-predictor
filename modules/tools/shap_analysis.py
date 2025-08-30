import joblib
import sys
from os.path import join as ospj

import pandas as pd
import numpy as  np
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
import shap

def run_all(
    output_folder: str,
	folders: list,
):
    print("\tLoading model object...")
    forest =  joblib.load(ospj(output_folder, 'trained_rfr.bin'))
    print("\tLoading scaler object...")
    scaler = joblib.load(ospj(output_folder, 'trained_scaler.bin'))

    train_features = scaler.transform(pd.read_csv(ospj(output_folder, 'train_features.csv')))
    #train_property = pd.read_csv(ospj(output_folder, 'train_property.csv'))

    tests = []
    #properties = []
    for folder in folders:
        tests.append(scaler.transform(pd.read_csv(ospj(folder, 'test_features.csv'))))
        #properties.append(pd.read_csv(ospj(folder, 'test_property.csv')))   
  
    explainer = shap.Explainer(forest, train_features)
    
    shaps = []
    for n, test in enumerate(tests):
        shaps.append(explainer(test))
        print(shaps)
        print('Saving to output folder...')
        with open(output_folder, 'shap_n.txt', 'w') as w:
            w.writelines(shaps)
    
    return




