import pandas as pd
import matplotlib.pyplot as plt
import os
from os.path import join as ospj
import sys

output_folder = sys.argv[1]

ram = pd.read_csv(ospj(output_folder, 'uss_build.csv'))

ram /= 1000000000


fig, axs = plt.subplots(1,1, figsize=(8,8))


axs.plot(ram)
plt.show()