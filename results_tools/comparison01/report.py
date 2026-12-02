"""Read-only comparison of frozen01 results and paired reference-cache evidence."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

TASKS = [f'BF{i:03d}' for i in range(1, 5)]
SEEDS = list(range(31001, 31006))
PROTOCOL = 'frozen01_explicit_contract'
HASHES = {'protocol_sha256':'5cb977bb272b3d4be8ca56776e65880a04decd3c9a9d7f6e6e6816b59edd00a4',
          'evaluator_sha256':'7841cfb452e623dd66908d81ef030f8b00d8743763acab195d403146aa48d8ba',
          'worker_sha256':'e14cb8033f2c95ff707bd0930dae3459280e79cc5a1a362c8beba81b693fd925'}
RESERVE = '2cb47b195983f82798c4811de076c619902108f4e0b90af89faf0cb778a3d8fd'
OPTIONS = {'temperature':.7,'top_p':.9,'top_k':40,'num_ctx':2048,'num_predict':1536}
PROMPT_HASHES = {'BF001': 'c239aca2582bba089e6c69388732362604b861cc96c3272d462bdb6dd3d8496d', 'BF002': '405cff783b868ea1a4a21ecfd341130e25b8389f60c1654ab6439111e2d2d881', 'BF003': '0e861b11784543161b407ef3d23f9c4880b761b6e68ea0eac4d90b23e391a726', 'BF004': '2e8d664ec0e308565c4d4f05def53d17fd2a568e330503db0f5786cc35097e55'}
ROLES = ['Qwen original','DeepSeek original','Tune_Qwen','Tune_DeepSeek']


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    require(type(x) in (int,float) and math.isfinite(x) and x>=0,'invalid numeric metric')
    return x


def equal(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if type(a) in (float,int) and type(b) in (float,int):
        return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
    return type(a)==type(b) and a==b


def passk(c,k):
    return 1-math.comb(5-c,k)/math.comb(5,k) if 5-c>=k else 1.0


def aggregate(rows):
    per=[]
    for task in TASKS:
        subset=[r for r in rows if r['task']==task]
        require(len(subset)==5 and sorted(r['seed'] for r in subset)==SEEDS,'missing/duplicate seeds')
        c=sum(r['passed'] for r in subset)
        per.append(dict(task=task,n=5,c=c,**{f'pass@{k}':passk(c,k) for k in (1,2,3)}))
    return dict(complete=True,scored_samples=len(rows),per_task=per,
                pass_at_k={f'pass@{k}':statistics.mean(t[f'pass@{k}'] for t in per) for k in (1,2,3)},
                mean_generation_wall_seconds=statistics.mean(number(r['generation_wall_seconds']) for r in rows),
                mean_validation_seconds=statistics.mean(number(r['validation_seconds']) for r in rows),
                peak_system_ram_used_mib=max(number(r['generation_memory']['peak_system_ram_used_mib']) for r in rows),
                syntax_and_policy_pass=sum(r['static_ok'] for r in rows),
                truncated_generations=sum(r.get('done_reason')=='length' for r in rows),
                full_suite=True,protocol_id=PROTOCOL)


def validate_run(path,tag):
    m=read(path/'manifest.json'); s=read(path/'summary.json')
    require(m['model_tag']==tag and m['model'].get('digest'),'model identity missing')
    require(m['protocol_id']==PROTOCOL and m['task_ids']==TASKS and m['full_suite'] is True,'wrong protocol/suite')
    require(all(m.get(k)==v for k,v in HASHES.items()),'frozen protocol/evaluator hashes differ')
    require(m['reserve']['sha256']==RESERVE and m['reserve']['problems']==[],'invalid reserve')
    require(m['options']==OPTIONS and m['seeds']==SEEDS,'different generation settings')
    require(m['allowed_imports']==['collections','math','numpy','re'],'different import policy')
    require(m['sandbox_reference']['passed'] is True,'reference preflight failed')
    require(s['complete'] is True and s['full_suite'] is True and s['scored_samples']==20,'incomplete suite')
    paths=list(path.glob('*/*/result.json'))
    require(len(paths)==20,'wrong number of sample files')
    rows=[]
    for p in paths:
        r=read(p)
        require(r['task'] in TASKS and r['task']==p.parent.parent.name and str(r['seed'])==p.parent.name,'sample identity mismatch')
        require(r['status']=='scored' and type(r['passed']) is bool and type(r['static_ok']) is bool,'unscored sample')
        cases=r['cases']
        if r['static_ok']:
            require(len(cases)==2 and all(type(c['passed']) is bool for c in cases),'missing case results')
            require(r['passed']==all(c['passed'] for c in cases),'inconsistent case result')
        else:
            require(not r['passed'] and not cases,'invalid static rejection')
        req=read(p.with_name('request.json'))
        require(req['model']==tag and req['options']==dict(OPTIONS,seed=r['seed']) and req['keep_alive']==0 and req['stream'] is False,'request settings differ')
        require(hashlib.sha256(req['prompt'].encode()).hexdigest()==PROMPT_HASHES[r['task']], 'request prompt differs')
        rows.append(r)
    calc=aggregate(rows)
    require(equal(s,calc),'saved summary differs from individual samples')
    return dict(status='measured',model=tag,digest=m['model']['digest'],run=path.name,
                ollama=m['ollama'],summary=calc)


def find_run(root,tag,chosen=None):
    if chosen:
        require(Path(chosen).name==chosen and chosen not in ('.','..'),'use run directory name only')
        return validate_run(root/chosen,tag)
    complete=[]
    for p in sorted(root.glob('*/manifest.json')):
        m=read(p)
        if m.get('model_tag')!=tag: continue
        sp=p.with_name('summary.json')
        if not sp.exists(): continue
        s=read(sp)
        if s.get('complete') is True and s.get('full_suite') is True: complete.append(p.parent)
    require(len(complete)<=1,f'{tag}: multiple completed runs, select explicitly: {[p.name for p in complete]}')
    if not complete: return dict(status='pending',model=tag,summary=None)
    return validate_run(complete[0],tag)


def cache(path,kind):
    r=read(path)
    require(r['kind']==kind and r['mode']=='isolated_reference' and r['repeats']==3,'unexpected cache experiment')
    trials=r['trials']; require(len(trials)==3 and sorted(t['trial'] for t in trials)==[1,2,3],'invalid cache trials')
    require(len({t['key'] for t in trials})==1,'cache identity changed')
    require(all(t['identical_predictions'] is True and t['hit_generation_calls']==0 and t['hit_training_attempts']==0 for t in trials),'cache parity failed')
    miss=statistics.median(number(t['miss_seconds']) for t in trials)
    hit=statistics.median(number(t['hit_seconds']) for t in trials)
    require(hit>0 and miss>0,'nonpositive cache timing')
    require(equal(miss,r['median_miss_seconds']) and equal(hit,r['median_hit_seconds']) and equal(miss/hit,r['ratio_of_medians']),'cache summary mismatch')
    return dict(kind=kind,mode=r['mode'],repeats=3,miss_seconds=miss,hit_seconds=hit,speedup=miss/hit,reduction_percent=100*(1-hit/miss),source=str(path.name))


def build(root,tags,choices):
    require(len(set(tags))==4,'model tags must be distinct')
    runs=[dict(role=role,**find_run(root/'results/benchmark/frozen01',tag,choice)) for role,tag,choice in zip(ROLES,tags,choices)]
    require(all(r['status']=='measured' for r in runs[:2]),'original baseline missing')
    measured=[r for r in runs if r['status']=='measured']
    require(len({r['digest'] for r in measured})==len(measured),'duplicate model digests')
    warnings=[]
    if any(r['ollama']!=measured[0]['ollama'] for r in measured): warnings.append('Ollama version differs; disclose in comparison.')
    return dict(protocol=PROTOCOL,reserve_sha256=RESERVE,models=runs,
                cache=[cache(root/'evidence/57_agent_cache_text_benchmark.txt','text'),cache(root/'evidence/58_agent_cache_encoded_benchmark.txt','encoded')],
                warnings=warnings,limitations=['Four controlled tasks, five samples per task; no broad generalization claim.','Cache uses isolated reference code, not LLM-generated networks.','System RAM peak is not model-only RAM.','API cost, connectivity, privacy and architecture fidelity need separate evidence.','File consistency checks are not authentication or reruns.'])


def write_report(out,report):
    out.mkdir(parents=True,exist_ok=False)
    (out/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# Comparación experimental — punto 8','','Protocolo: `'+PROTOCOL+'`','','| Modelo | Estado | pass@1 | pass@2 | pass@3 | Sintaxis/política | Latencia (s) | RAM sistema (MiB) |','|---|---|---:|---:|---:|---:|---:|---:|']
    with (out/'models.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['role','tag','status','digest','run','pass@1','pass@2','pass@3','static_pass_fraction','latency_s','peak_ram_mib'])
        for r in report['models']:
            s=r['summary']; vals=[s['pass_at_k'][f'pass@{k}'] for k in (1,2,3)]+[s['syntax_and_policy_pass']/20,s['mean_generation_wall_seconds'],s['peak_system_ram_used_mib']] if s else [None]*6
            w.writerow([r['role'],r['model'],r['status'],r.get('digest'),r.get('run'),*vals])
            formatted=[f'{v:.2%}' if i<4 else f'{v:.2f}' for i,v in enumerate(vals)] if s else ['—']*6
            lines.append('| '+' | '.join([r['role'],'Medido' if s else 'Pendiente',*formatted])+' |')
    lines+=['','## Caché (referencias, consultas idénticas)','','| Tipo | Mediana miss (s) | Mediana hit (s) | Aceleración |','|---|---:|---:|---:|']
    for c in report['cache']: lines.append(f"| {c['kind']} | {c['miss_seconds']:.6f} | {c['hit_seconds']:.6f} | {c['speedup']:.2f}× |")
    lines+=['','## Límites y advertencias','']+['- '+s for s in report['limitations']+report['warnings']]
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--tune-qwen',default='tune_qwen:latest'); p.add_argument('--tune-deepseek',default='tune_deepseek:latest')
    for name in ('qwen','deepseek','tune-qwen','tune-deepseek'): p.add_argument('--'+name+'-run')
    a=p.parse_args(); root=a.root.resolve()
    try:
        report=build(root,['qwen2.5-coder:1.5b','deepseek-coder:1.3b',a.tune_qwen,a.tune_deepseek],[a.qwen_run,a.deepseek_run,a.tune_qwen_run,a.tune_deepseek_run])
        out=root/'results/comparison/comparison01'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        write_report(out,report)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        p.exit(1,f'REFUSED: {exc}\n')
    print((out/'report.md').read_text(encoding='utf-8'))
    print('OUTPUT',out)

if __name__=='__main__': main()
