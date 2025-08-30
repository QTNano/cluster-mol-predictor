# Important:

# For ALGO, FP, SCALER and OF: make sure the file exists

# You may use relative path from the place of execution, but the safest option
# is to use the absolute path.

# Mode
MODE=predict

# ML Algorithm
ALGO=output/trained_linear.bin

# Features path
#FP=output/test_dataset_features.csv

# Scaler
SCALER=output/trained_scaler.bin

# Output file
OF=output/test_predictions.csv

python3 adspt.py predict mbtr/default_k3/trained_linear.bin mbtr/default_k3/test_features.csv  mbtr/default_k3/trained_scaler.bin mbtr/default_k3
#python3 adspt.py predict output/cm/12/trained_linear.bin output/cm/12/test_features.csv  output/cm/12/trained_scaler.bin output/cm/12/linear_predictions.csv
#python3 adspt.py predict output/cm/18/trained_linear.bin output/cm/18/test_features.csv  output/cm/18/trained_scaler.bin output/cm/18/linear_predictions.csv
