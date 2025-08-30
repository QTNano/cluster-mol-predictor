#! /usr/bin/env python3

# Train ML models and predict ΔEtot

# Imports
import time
import threading
import os
import sys
import psutil
from pathlib import Path

import modules.console


def TrackMemory(pid, out_folder, mode):

    p = psutil.Process(pid) # psutil process object from adspt.py PID      

    while True:
        memory_full_info = p.memory_full_info()

        with open(f'{out_folder}/uss_{mode[:5]}.csv', 'a') as a:
            a.write(f'{memory_full_info.uss}\n')
        time.sleep(1)    


def main():

    start_time = time.time() # start time counter
    pid = os.getpid() # get process PID
    mode = sys.argv[1]

    # Create file for RAM tracking
#    with open(f'{out_folder}/uss_{mode[:5]}.csv', 'w') as w:
#        w.write(f'USS\n')

    # Setup daemon for RAM tracking
#    profiling_thread = threading.Thread(target=TrackMemory, args=(pid, out_folder, mode))
#    profiling_thread.daemon = True
#    profiling_thread.start()
    
    # Parse arguments and start program
    modules.console.parse_all_args()
    print(f"\nWall time to complete execution: {time.time() - start_time}")
    
    # Save walltime
#    with open(f'{out_folder}/walltime_{mode}.csv', 'w') as w:
#        w.write('walltime \n')
#        w.write(f'{time.time() - start_time}')

if __name__ == "__main__":
    main()
