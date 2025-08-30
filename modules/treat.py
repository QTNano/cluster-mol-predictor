# Optimize module

# Imports
import json

import joblib

from modules.tools import pca, concat_feats, rfr_feature_importance, shap_analysis


def run_all(
    treatment: str,
    output_folder: str,
    folders: list,
    scale_data: bool,
    fit_test: bool,
    pca_components:float,
):
    """Feature treatment

    Params:
    -------
    treatment: Machine Learning algorithm to be optimized
    output_folder: Folder with built data
    folders: optional argument for concat_feats with list of folders for concatenation (in order)
    scale_data: Scale the training dataset and save the scale parameters?
    fit_test: wether to fit pca in test set
    """

    # Print arguments
    print("\nInput arguments:")
    print(f"\t- Treatment: {treatment}")
    print(f"\t- Output folder: {output_folder}")
    print(f"\t- Folder list for concatenation: {folders}")
    print(f"\t- Scale data: {scale_data}")
    print(f"\t- Fit test set: {fit_test}")

    if treatment=='concat':
        output_folder = concat_feats.ConcatenateFeatures(output_folder, folders, 'Concatenated')

    elif treatment=='pca_transform':
        pca.FitTransform(output_folder, scale_data, pca_components)
        
    elif treatment=='pca_analysis':
        pca.Analysis(output_folder, scale_data)

    elif treatment=='rfr_importance':
        rfr_feature_importance.run_all(output_folder)
    
    elif treatment=='shap':
        shap_analysis.run_all(output_folder, folders)


    # Finish
    print("\nFeature treatment completed successfully")
    print("-------------------------------------")
