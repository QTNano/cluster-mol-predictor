import pandas as pd
import os
from os.path import join as ospj
import sys


set_cu13 =  {
            'H2O': 3,
            'CO': 2,
            'CH3': 4,
            'CH3a': 4,
            'CH4': 5,
            'CH3OH': 6,
            }
set_cuzn =  {
            'O': 1,
            'OH': 2,
            'H2O': 3,
            'CHCOH': 5,   
            'CH3CH2O': 8,
            }

base_mol_folder = 'Selected/Cu13'
for mol in set_cu13:
    #os.system(f'python3 DistOrientation-Generated.py {base_mol_folder}/{mol}_selected {molecules[mol]} {mol}')
    os.system(f'python3 Validate_cutcm.py {base_mol_folder}/{mol}_selected {mol} {set_cu13[mol]} Cu13')
    os.system(f'python3 Validate_lmbtr.py {base_mol_folder}/{mol}_selected {mol} {set_cu13[mol]} Cu13')

base_mol_folder = 'Selected/Cu42Zn13'
for mol in set_cuzn:
    #os.system(f'python3 DistOrientation-Generated.py {base_mol_folder}/{mol}_selected {molecules[mol]} {mol}')
    os.system(f'python3 Validate_cutcm.py {base_mol_folder}/{mol}_selected {mol} {set_cuzn[mol]} CuZn')
    os.system(f'python3 Validate_lmbtr.py {base_mol_folder}/{mol}_selected {mol} {set_cuzn[mol]} CuZn')

