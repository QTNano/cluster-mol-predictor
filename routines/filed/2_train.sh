

# Important:

# For FP and PP: make sure the file exists

# For OF: make sure the folder exists

# You may use relative path from the place of execution, but the safest option
# is to use the absolute path.

# Mode
MODE=train

# ML Algorithm
ALGO=linear

# Features path
#FP=output/train_dataset_features.csv

# Property path
#PP=output/train_dataset_property.csv

# Output path
OF=output

# Hyperparameters path
#HP=settings/mlp.json

# Descriptor
DS=cutcm



python3 adspt.py train linear mbtr/default_k3/train_features.csv mbtr/default_k3/train_property.csv mbtr/default_k3 --scaledata #--hppath $HP
#python3 adspt.py train linear output/cm/12/train_features.csv output/cm/12/train_property.csv output/cm/12/ --scaledata #--hppath $HP
#python3 adspt.py train linear output/cm/18/train_features.csv output/cm/18/train_property.csv output/cm/18/ --scaledata #--hppath $HP
