import pandas as pd
import numpy as np
import joblib

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import sys
import os
from os.path import join as ospj

from pathlib import Path


def Analysis(
    output_folder,
    scale_data,
):       
    # Create analysis output folder for pca features
    try:
        Path(ospj(output_folder, 'pca_analysis')).mkdir(parents=True, exist_ok=True)
    except Exception:
        print("\t- [ERROR] Could not create output folder")
        print("\t- Terminating execution.")
        exit()
    
    for x in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]:
        
        train_df = pd.read_csv(ospj(output_folder, 'train_features.csv'))
        test_df = pd.read_csv(ospj(output_folder, 'test_features.csv'))
        
        # Scale data prior to processing    
        scaler = None
        if scale_data:
            print("\t- Scaling the features")
            scaler = StandardScaler()
            train_df = scaler.fit_transform(train_df)
            test_df = scaler.transform(test_df)
        # Save the scaler, if any
        if scaler:
            print(f"\t- Saving scaler to {output_folder}/pca_analysis/trained_prePCA_scaler_{x}.bin")
            joblib.dump(scaler, ospj(output_folder, 'pca_analysis', f'trained_prePCA_scaler_{x}.bin'))
        
        
        pca = PCA(n_components=x)
        train_transformed = pca.fit_transform(train_df)
        test_transformed = pca.transform(test_df)

        columns_train = [f"feat_{i}" for i in range(train_transformed.shape[1])]       
        df_feat_train = pd.DataFrame(train_transformed, columns=columns_train)
        df_feat_train.to_csv(ospj(output_folder, 'pca_analysis', f"train_pca_{x}_features.csv"), index=False)

        columns_test = [f"feat_{i}" for i in range(test_transformed.shape[1])]
        df_feat_test = pd.DataFrame(train_transformed, columns=columns_test)
        df_feat_test.to_csv(ospj(output_folder, 'pca_analysis', f"test_pca_{x}_features.csv"), index=False)

        joblib.dump(pca, ospj(output_folder, 'pca_analysis', f'pca_model_{x}.joblib'))


def FitTransform(output_folder, scale_data, pca_components):
    
    train_df = pd.read_csv(ospj(output_folder, 'train_features.csv'))
    test_df = pd.read_csv(ospj(output_folder, 'test_features.csv'))
    
    scaler = None
    if scale_data:
        print("\t- Scaling the features")
        scaler = StandardScaler()
        train_df = scaler.fit_transform(train_df)
        test_df = scaler.transform(test_df)
    # Save the scaler, if any
    if scaler:
        print(f"\t- Saving scaler to {output_folder}/trained_prePCA_scaler.bin")
        joblib.dump(scaler, ospj(output_folder, f'trained_prePCA_scaler.bin'))   
    
    pca = PCA(n_components=0.99)
    train_df = pca.fit_transform(train_df)
    test_df = pca.transform(test_df)
    
    joblib.dump(pca, ospj(output_folder, 'pca_model.joblib'))
        
    columns = [f"feat_{i}" for i in range(train_df.shape[1])]
    df_feat = pd.DataFrame(train_df, columns=columns)
    df_feat.to_csv(ospj(output_folder, f"pca_train_features.csv"), index=False)

    columns = [f"feat_{i}" for i in range(test_df.shape[1])]
    df_feat = pd.DataFrame(test_df, columns=columns)
    df_feat.to_csv(ospj(output_folder, f"pca_test_features.csv"), index=False)


