import json
import os

r_cuts = [3.5, 6]

ns = [1, 3, 6, 8]
ls = [0, 2, 4, 6]
sigmas = [0.01, 0.1, 1, 3]

site_sizes = [2, 4, 6, 8, 10]
points = [
        ['molC'], 
        ['siteC'], 
        ['inter'], 
        ['molC', 'siteC'], 
        ['molC', 'siteC', 'inter'], 
        ]

# Create output directory
batch_name = f"init"

output_folder = f"settings/cutsoap/{batch_name}"
os.makedirs(output_folder, exist_ok=True)

# Iterate over combinations of parameters
file_counter = 0

for site_size in site_sizes:
    for point in points:
        for n in ns:
            for l in ns:
                for sigma in sigmas:
                    for r in r_cuts:
                        # Create JSON data
                        data = {
                            "site_metric": 'site_size',
                            "metric_value": site_size,
                            'n_max': n,
                            'l_max': l,
                            'sigma': sigma,
                            'r_cut': r,
                            "points": point,                            
                            "periodic": False,
                        }

                        # Define filename

                        filename = os.path.join(output_folder, f"i{file_counter}.json") 

                        # Write JSON to file
                        with open(filename, 'w') as f:
                            json.dump(data, f, indent=4)

                        print(f"Written: {filename}")
                        file_counter += 1
