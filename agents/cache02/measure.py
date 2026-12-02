"""Paired cache comparison; reference only, identical queries, fresh temporary cache."""
import argparse
import json
import statistics
import tempfile
from pathlib import Path
from agents.cache01 import run as r


def measure(kind, repeats=3, trusted_test=False):
    if not 1<=repeats<=10: raise ValueError('repeats must be 1..10')
    j=r.load(r.HERE/f'demo_{kind}.json'); q=r.load(r.HERE/f'queries_{kind}.json')
    rows=[]
    for i in range(repeats):
        with tempfile.TemporaryDirectory(prefix='cache-pair-') as root:
            a=r.execute(j,q,Path(root),[],reference=True,trusted_test=trusted_test)
            b=r.execute(j,q,Path(root),[],reference=True,trusted_test=trusted_test)
            if (a['status']!='OK' or b['status']!='OK' or a['cache_hit'] or not b['cache_hit'] or
                a['key']!=b['key'] or a['rows']!=b['rows'] or b['training_attempts'] or b['generation_calls']):
                raise RuntimeError('paired comparison failed')
            rows.append(dict(trial=i+1,miss_seconds=a['wall_seconds'],hit_seconds=b['wall_seconds'],
                             identical_predictions=True,key=a['key'],hit_generation_calls=0,hit_training_attempts=0))
    miss=statistics.median(x['miss_seconds'] for x in rows); hit=statistics.median(x['hit_seconds'] for x in rows)
    return dict(kind=kind,mode='trusted_local_test' if trusted_test else 'isolated_reference',repeats=repeats,
                median_miss_seconds=miss,median_hit_seconds=hit,ratio_of_medians=miss/hit,trials=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--kind',choices=['text','encoded'],default='text'); p.add_argument('--repeats',type=int,default=3); a=p.parse_args()
    print(json.dumps(measure(a.kind,a.repeats),indent=2))
if __name__=='__main__': main()
