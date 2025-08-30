import sys

def EditSub(queue, batch, name, start, stop):

    with open(f'job_{queue}.pbs', 'r') as r:
        lines = r.readlines()
    
    for n, line in enumerate(lines):
        if 'python3' in line:
            lines[n] = f'python3 Batch.py {batch} {start} {stop}\n'
        
    lines[1] = f'#PBS -N {name}\n'

    with open(f'job_{queue}.pbs', 'w') as w:
        w.writelines(lines)


queue_key_dict = {
    'work': [1,4],
    'local8': [4,10],
    'local16': [10, 13],
    #'local20': [74,80],

}

batch = 'pesoopt'

for queue in queue_key_dict:
    EditSub(queue, batch, f'{batch}_{queue}', queue_key_dict[queue][0], queue_key_dict[queue][1])