import shutil
from os.path import join as ospj

from pathlib import Path


def ConcatenateFeatures(
        output_folder_1, 
        folders, 
        new_test
    ):
    '''
    From two descriptors output folders, create a new folder with
    concatenation of out_folder1 with out_folder2 in a new_test directory.

    Other seed-based files are copied, such as train/test property, paths, chems
    '''
    
    # Create output folder
    try:
        Path(new_test).mkdir(parents=True, exist_ok=True)
    except Exception:
        print("\t- [ERROR] Could not create output folder")
        print("\t- Terminating execution.")
        exit()

    # Copy seed-based non concatenated files
    copy_files = [
        'train_property.csv',
        'test_property.csv',        
        'train_paths.csv',
        'test_paths.csv',
        'train_chem.csv',
        'test_chem.csv',
    ]
    for file in copy_files:
        # Exception for missing files in directory (Ex: just train files)
        try:
            # Copy files to new directory
            shutil.copy(ospj(output_folder_1, file), ospj(new_test, file))
        except:
            continue       

    # Concat features files
    concat_files = [
        'train_features.csv',
        'test_features.csv',
    ]
    for file in concat_files:
        # Exception for missing files in directory (Ex: just train files)
        try:
            # Read features
            with open(ospj(output_folder_1, file), 'r') as r:
                lines1 = r.readlines()
        except: 
            continue

        # Count features:
        feat_array1 = lines1[0].split(',')
        count1 = len(feat_array1)

        for n, line in enumerate(lines1):
            lines1[n] = line.strip('\n') # Strip paragraph for first file


        # Iterate over folders
        linesF = {} # store lines (features)
        countsF = {}
        for f, folder in enumerate(folders):
            with open(ospj(folder, file), 'r') as r:
                linesF[f] = r.readlines()

            # Count features:
            feat_arrayF = linesF[f][0].split(',')
            countsF[f] = len(feat_arrayF)

            for n, line in enumerate(linesF[f]):
                linesF[f][n] = line.strip('\n') # Strip paragraph for first file

        # Create resulting lines (concatenated features)
        res_lines = []
        for n, l in enumerate(lines1):
            line = l  # Start with the base line

            for f in linesF.keys():
                line += f", {linesF[f][n]}"  # Concatenate from each file

            line += " \n"  # Add paragraph break
            res_lines.append(line)
        
        # Header for new file
        columns_test = [f"feat_{i}" for i in range(count1 + sum(countsF.values()))]
        head = ','.join(columns_test) 
        head += '\n'
        
        # Write result file
        with open(ospj(new_test, file), 'w') as w:
            for n, line in enumerate(res_lines):
                if n==0:
                    w.write(head)
                else:
                    w.write(line)
       
    
    # Save output folder origins into file
    with open(ospj(new_test, 'ConcatOrigin.txt'), 'w') as w:
        w.write(output_folder_1)
        w.write('\n')
        w.write(', '.join(folders))

    # Success
    print("\t- [OK] Concatenated features successfully")
    print("-------------------------------------")
