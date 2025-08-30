import json
import os

included_atoms = 'full' # full, local
geometry = 'distance'

grid_max = [4, 8]
sigmas = [0.05, 0.02]
ns = [50,80,100,200]

site_sizes = [2, 4, 6, 8, 10]
points = [['molC', 'siteC'], ['molC', 'siteC', 'inter'], ['molC', 'siteA']]

weight = 'exp'
scales = [0.2]
thresholds = [1e-2]

# Create output directory
batch_name = f"k2final"


output_folder = f"settings/lmbtr/{batch_name}"
os.makedirs(output_folder, exist_ok=True)

# Iterate over combinations of parameters
file_counter = 0
for n in ns:
    for point in points:
        for site_size in site_sizes:
            for grid in grid_max:
                for sigma in sigmas:
                        for scale in scales:
                            for threshold in thresholds:
                                # Create JSON data
                                data = {
                                    "included_atoms": included_atoms,
                                    "points": point,
                                    "site_size": site_size,
                                    "geometry": {"function": geometry},
                                    "grid": {"min": 0, "max": grid, "sigma": sigma, "n": n},
                                    "weighting": {"function": weight, "scale": scale,"threshold": threshold}, 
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
