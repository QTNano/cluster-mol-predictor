import glob
from os.path import join as ospj

def RenameStr(path, old_str, new_str):

    with open(path, 'r') as r:
        lines = r.readlines()
    for n, line in enumerate(lines):
        if old_str in line:
            lines[n] = line.replace(old_str, new_str)

    with open(path, 'w') as w:
        w.writelines(lines)


paths = glob.glob('settings/lmbtr/angleL/*.json', recursive=True)


old_new = {
    'mol_C': 'molC',
}

for path in paths:
    print(path)
    for key in old_new:
        RenameStr(path, key, old_new[key])
