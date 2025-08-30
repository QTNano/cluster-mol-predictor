# Run QCALC for each folder with an aims.out file

# Imports
from glob import glob
import subprocess

from modules.tools.strings import compress_name
from modules.tools.error import display_traceback


def generate_relaxation_info(folder: str):
    """Create a dummy relaxation.info (with only the energy)

    Params:
    -------
    folder: folder containing aims.out file

    """
    with open(folder + "/aims.out") as f:
        energy = None
        for l_no, line in enumerate(f):
            if "s.c.f. calculation      :" in line:
                energy = line.split()[-2]
        if energy is None:
            print(f"\t- [ERROR] {folder}/aims.out does not have s.c.f. calc")
            print("\t- Terminating execution.")
            exit()

    with open(folder + "/relaxation.info", "w") as f:
        f.write("\n# Dummy relaxation.info file with only the energy\n\n")
        f.write(f"\t1\t{round(float(energy), 8)}\t0\t0\t0\t0 converged.\n")


def run_qcalc(folder: str):
    """Run QCALC for each folder with an aims.out file

    Params
    ------
    folder: Folder containing aims.out files to perform the analysis

    """

    print(f"Verify if QCALC has been ran for folder {compress_name(folder)}")

    aims_out_list = glob(f"{folder}/**/aims.out", recursive=True)
    relax_list = glob(f"{folder}/**/relaxation.info", recursive=True)

    # If QCALC hasn't been run yet, run it
    if len(aims_out_list) == len(relax_list):
        print("\t- QCALC has been ran for the folder(s).")
    else:
        print("\t- QCALC has not been ran for the folder(s). Running...")

        # Try to run QCALC. If an error occurs, inform the user and then exit
        try:
            # QCALC with flags --ignore-ok, --skip and --no-pattern --job
            print("\n" + "=" * 34 + "QCALC stdout" + "=" * 34)
            subprocess.check_call(
                [
                    "qcalc",
                    "analysis",
                    folder,
                    "-oy",
                    "--no-pattern",
                    "--job",
                ]
            )
            print("=" * 80 + "\n")
        except Exception:
            # Exit the program with error
            print("\t- [ERROR] QCALC could not be run.")
            display_traceback()
            print("\t- Terminating execution.")
            exit()

        # Rebuild relax_list with new content
        relax_list = glob(f"{folder}/**/relaxation.info", recursive=True)

    # Deal with the case where QCALC fails to generate relaxation.info.
    # This happens when there is no geometric optimization step in aims.out
    # To fix the problem, relaxation.info must be manually generated
    aims_out_set = set("/".join(x.split("/")[:-1]) for x in aims_out_list)
    relax_set = set("/".join(x.split("/")[:-1]) for x in relax_list)
    diff = aims_out_set - relax_set
    if diff:
        for elem in diff:
            try:
                generate_relaxation_info(elem)
            except Exception:
                c_elem = compress_name(elem)
                print(f"\t- [ERROR] relaxation not generated for {elem}")
                display_traceback()
                print("\t- Terminating execution.")
                exit()

    print("\t- [OK] QCALC successfully ran for the folder(s).")
