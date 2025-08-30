import os
from os.path import join as ospj
import sys

# Data settings
skip = False
no_save = True
delpospes = False

# Set settings
testpct = False
seed = False

# Descriptor and output
output_folder = sys.argv[1]
descriptor = sys.argv[2]
dspath = sys.argv[3]
dsmodel = sys.argv[4]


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
#dsmodel
if dsmodel != 'X':
    dsmodel = f"--dsmodel {dsmodel}"
else:
    dsmodel = ""

# Run
os.system(f'python3 adspt.py build_dataset fhi-aims {descriptor} External {output_folder} {dsmodel} --dspath {dspath} {testpct} {delpospes} {skip} {no_save} {seed}')
