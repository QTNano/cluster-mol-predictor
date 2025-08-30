import glob
import os
from os.path import join as ospj
from os.path import isfile
import json

# Check status getting mbtr settings
def GetSettings(path):
    ds_settings = ospj(path)
    with open(ds_settings) as json_file:
        json_cfg = json.load(json_file)
       
    json_cfg.pop('normalization')
    json_cfg.pop('periodic')
    
    settings = {}

    for key in json_cfg:
        if key == 'points':
            settings[key] = json_cfg[key]
        elif key == 'site_size':
            settings[key] = int(json_cfg[key])
        elif key == 'included_atoms':
            settings[key] = json_cfg[key]
        elif key == 'geometry':
            settings[key] = json_cfg[key]['function']
        elif key == 'grid':
            if settings['geometry'] == 'inverse_distance':
                try:
                    settings['grid_max'] = 1/float(json_cfg[key]["min"])
                except:
                    settings['grid_max'] = 20
            elif settings['geometry'] == 'distance':
                settings['grid_max'] = float(json_cfg[key]["max"])
        
            settings['n'] = int(json_cfg[key]['n'])
            settings['sigma'] = float(json_cfg[key]['sigma'])
        
        elif key == 'weighting':
            settings[key] =json_cfg[key]['function']
            if settings[key] == 'unity':
                settings['scale'] = 'NaN'
                settings['threshold'] = 'NaN'
            else:
                settings['scale'] = float(json_cfg[key]['scale'])
                settings['threshold'] = float(json_cfg[key]['threshold'])

    return settings


settings_path = 'settings/mbtr'
output_base_folder = 'mbtr'

all_settings_path = glob.glob('settings/mbtr/**/*.json')

batch_dict = {}
for entry in all_settings_path:

    splited = entry.split('/')
    
    id = splited[-1]
    id = id[:-5]
    batch = splited[-2]

    if batch not in list(batch_dict.keys()):
        batch_dict[batch] = {}
    batch_dict[batch][id] = [isfile(ospj(output_base_folder, batch, id, 'Ridge()_predictions.csv')), isfile(ospj(output_base_folder, batch, id, 'errors.csv'))]

# Ordenar id's do tipo [i1, i2, i3, ...] como inteiros;
for batch in batch_dict:
    for id in batch_dict[batch]:
        if id[0] == 'i' :
            try:
                chaves_ordenadas = sorted(batch_dict[batch].keys(), key=lambda x: int(x[1:]))
                batch_dict[batch] = {chave: batch_dict[batch][chave] for chave in chaves_ordenadas}
            except:
                continue
            continue
        continue
    continue

with open('2_stat_mbtr.out', 'w') as w:
    for b in batch_dict.keys():
        qnt = len(batch_dict[b])
        ok_count = list(batch_dict[b].values())
        ok_count = ok_count.count([True, True])
    
        w.write(f'\n{b} {ok_count}/{qnt} ({int((ok_count/qnt)*100)}%)')
        for id in batch_dict[b]:

            if batch_dict[b][id] == [True, False] or batch_dict[b][id] == [True, True]:
                os.system(f'python3 3_Get_errors.py {ospj(output_base_folder, b, id)} ridge')

            w.write(f'\n    {id} = {batch_dict[b][id]} ---')
            settings = GetSettings(ospj('settings/mbtr', b, f'{id}.json'))
            for key in settings:
                w.write(f'  {settings[key]}')




    
