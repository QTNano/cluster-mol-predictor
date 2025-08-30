import json
import os

included_atoms = 'local' # full, local

geometry = 'cosine'
site_sizes = [2,4,6,8,10] 
#grid_max = [5, 10, 15, 20]
ns = [10]
sigmas = [0.1, 0.15]
points = [['molC', 'siteC'], ['molC', 'inter'], ['molC', 'siteC', 'inter']]

#weight = 'exp'
#scales = [0.3, 0.2, 0.1]
#thresholds = [1e-2, 1e-3, 1e-4]

# Create output directory
batch_name = f"k3finalL"

output_folder = f"settings/lmbtr/{batch_name}"
os.makedirs(output_folder, exist_ok=True)

# Iterate over combinations of parameters
file_counter = 0

for n in ns:
    for point in points:
        for site_size in site_sizes:
            for sigma in sigmas:
                # Create JSON data
                data = {
                    "included_atoms": included_atoms,
                    "points": point,
                    "site_size": site_size,
                    "geometry": {"function": geometry},
                    "grid": {"min": -1, "max": 1, "sigma": sigma, "n": n},
                    "weighting": {"function": "unity"}, 
                    "normalization": "l2",
                    "periodic": "false"
                }

                # Define filename
                filename = os.path.join(output_folder, f"i{file_counter}.json") 

                # Write JSON to file
                with open(filename, 'w') as f:
                    json.dump(data, f, indent=4)

                print(f"Written: {filename}")
                file_counter += 1
