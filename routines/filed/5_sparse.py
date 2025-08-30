import sys
import pandas as pd
from os.path import join as ospj
from scipy import sparse


output_folder = sys.argv[1]

train_df = pd.read_csv(ospj(output_folder, 'train_features.csv'))
test_df = pd.read_csv(ospj(output_folder, 'test_features.csv'))

train_sparse = sparse.csr_matrix(train_df.values)
test_sparse = sparse.csr_matrix(test_df.values)

sparse.save_npz(ospj(output_folder, 'train_sparse.npz'), train_sparse)
sparse.save_npz(ospj(output_folder, 'test_sparse.npz'), test_sparse)


