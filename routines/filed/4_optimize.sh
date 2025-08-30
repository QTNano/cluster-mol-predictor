# Important:

# For FP and PP: make sure the file exists

# For OF: make sure the folder exists

# You may use relative path from the place of execution, but the safest option
# is to use the absolute path.

# Mode
MODE=optimize

# ML Algorithm
ALGO=rfr

# Features path
FP=dataset/train_dataset_features.csv

# Property path
PP=dataset/train_dataset_property.csv

# Output path
OF=output

# Hyperparameters path
HP=settings/opt_rfr.json

python3 adspt.py $MODE $ALGO $FP $PP $OF $HP #--scaledata
