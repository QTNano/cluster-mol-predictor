# Default descriptor settings

# Consult https://singroup.github.io/dscribe/latest/tutorials/tutorials.html
# for details on how to fill the settings

DEFAULT_CM_SETTINGS = {}

DEFAULT_CUTCM_SETTINGS = {
    "site_metric": "site_size",
    "metric_value": 4
}

DEFAULT_SOAP_SETTINGS = {
    "r_cut": 3.5,
    "n_max": 2,
    "l_max": 1,
    "sigma": 1.0,
    "periodic": "false"
}

DEFAULT_CUTSOAP_SETTINGS = {
    "site_metric": "site_size",
    "metric_value": 4,
    "r_cut": 3.5,
    "n_max": 2,
    "l_max": 1,
    "sigma": 1.0,
    "periodic": "false"
}

DEFAULT_MBTR_SETTINGS = {
    "geometry": {"function": "distance"},
    "grid": {"min": 0, "max": 8, "sigma": 0.001, "n": 120},
    "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-2},
    "normalization": "l2",
    "periodic": "false"
}

DEFAULT_LMBTR_SETTINGS = {
    "points": {"clus_center"}, # Not DScribe - {clus_center, mol_center, interface} - more than one can be used
    "site_size": 4, # Not DScribe setting - site size in closest cluster atoms to molecule
    "included_atoms": "local", # Not DScribe - options ("full", "local")
    "geometry": {"function": "inverse_distance"},
    "grid": {"min": 0, "max": 1.4, "sigma": 0.1, "n": 100},
    "weighting": "unity",
    "normalization": "l2",
    "periodic": "false"
}

DEFAULT_ACSF_SETTINGS = {
    "r_cut": 6.0,
    "g2_params": [[1, 1], [1, 2], [1, 3]],
    "g4_params": [[1, 1, 1], [1, 2, 1], [1, 1, -1], [1, 2, -1]],
    "periodic": "false"
}
