import re, collections, numpy as np
import nested_cv as nc

# pull the same paths the training job uses
sb = open('nested_cv.sbatch').read()
def arg(name):
    m = re.search(rf'--{name}\s+(\S+)', sb)
    return m.group(1) if m else None
labels_csv, patches_dir = arg('labels_csv'), arg('patches_dir')
print('labels_csv:', labels_csv, '| patches_dir:', patches_dir)

d = np.load('nested_groups.npz')
ids = sorted(int(x) for k in d.files for x in d[k])

patches, s2c = nc.prepare_case_index(labels_csv, patches_dir)
slices = nc._slices_for_cases(s2c, ids)
case_dict, label_map = nc.build_case_dict(slices, patches, s2c)

raw = collections.Counter()
for c, sm in case_dict.items():
    for k, v in sm.items():
        raw[k] += sum(len(s) for s in v)

cfg = {'h&e', 'melan', 'sox10'}
print('cases:', len(case_dict))
print('stain keys -> patches:', dict(raw))
print('keys the model will DROP:', {k: v for k, v in raw.items() if k.lower() not in cfg} or 'none')