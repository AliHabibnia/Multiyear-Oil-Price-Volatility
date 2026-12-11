"""Recover Table 3 and its 87-band profile from the original saved outputs.

python extract_search.py PATH/TO/extended-archive.zip OUTPUT_DIR
The input can instead be the extracted root containing results/ and results_v2/.
Required: Python, NumPy. No simulation or parameter re-estimation is required.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

def recover(path, output):
    path, output = Path(path), Path(output)
    def raw(suffix):
        if path.is_dir():
            return (path / suffix).read_bytes()
        with ZipFile(path) as archive:
            key, = [name for name in archive.namelist() if name == suffix or name.endswith('/' + suffix)]
            return archive.read(key)
    grid = list(csv.DictReader(io.StringIO(raw('results/search_specifications.csv').decode())))
    for q in grid:
        q['start'] = int(q['start'])
        for key in ('band_lo','band_hi','S','z'):
            q[key] = float(q[key])
    profiles = [q for q in grid if q['start'] == 2000 and q['treatment'] == 'mar_jun']
    assert len(grid)==2175 and len(profiles)==87
    focal, = [q for q in profiles if (q['band_lo'],q['band_hi']) == (3.,4.5)]
    band_best, full_best = max(profiles,key=lambda q:q['z']), max(grid,key=lambda q:q['z'])
    simulations = np.load(io.BytesIO(raw('results/search_null_statistics.npz')))
    def check(key, stat):
        arr = simulations[key]
        k = int((arr>=stat).sum())
        return dict(exceedances=k,n=len(arr),p=(k+1)/(len(arr)+1))
    values = {'focal':focal,'band_winner':band_best,'overall_winner':full_best,
              'fixed':check('fixed',focal['S']),
              'focal_adjusted_87':check('max_band',focal['z']),
              'focal_adjusted_2175':check('max_all',focal['z']),
              'global_87':check('max_band',band_best['z']),
              'global_2175':check('max_all',full_best['z'])}
    original=json.loads(raw('results_v2/search_clarification.json'))
    for key, source in [('fixed','fixed_common_generator'),('focal_adjusted_87','original_adjusted_band_family'),
                        ('focal_adjusted_2175','original_adjusted_full_family'),('global_87','global_band_search'),
                        ('global_2175','global_full_family')]:
        assert original[source]['exceedances']==values[key]['exceedances']
        assert original[source]['p']==values[key]['p']
    assert abs(original['global_band_search']['statistic'] - band_best['z']) < 1.e-12
    assert abs(original['global_full_family']['statistic'] - full_best['z']) < 1.e-12
    output.mkdir(parents=True,exist_ok=True)
    (output/'search_winners.json').write_text(json.dumps(values,indent=2)+'\n')
    with (output/'focal_band_profile.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(focal),lineterminator='\n')
        w.writeheader();w.writerows(profiles)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('archive');a.add_argument('output_dir')
    args=a.parse_args();recover(args.archive,args.output_dir)
