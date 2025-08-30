import os
from os.path import join as ospj
import sys

# Data settings
skip = True
no_save = True
delpospes = True

# Set settings
testpct = 10
seed = 5

# Descriptor and output
output_folder = sys.argv[1]
descriptor = sys.argv[2]
dspath = sys.argv[3]

# Parse args
# skip fhi-aims extraction
if skip:
    skip = "--skip"
else:
    skip = ""
# save data
if no_save:
    no_save = "--no_save"
else:
    no_save = ""
# delpospes
if delpospes:
    delpospes = "--delpospes"
else:
    delpospes = ""

# testpct
if testpct:
    testpct = f"--testpct {testpct}"
else:
    testpct = ""
# seed
if seed:
    seed = f"--seed {seed}"
else:
    seed = ""
# dspath
if dspath != "X":
    dspath = f"--dspath {dspath}"  
else:
    dspath = ""

# Run
os.system(f'python3 adspt.py build_dataset fhi-aims {descriptor} Data {output_folder} {dspath} {testpct} {delpospes} {skip} {no_save} {seed}')
