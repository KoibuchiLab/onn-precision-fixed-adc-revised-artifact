#!/usr/bin/env python3
"""Run the declared full-test jobs with bounded CPU/memory concurrency."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

HERE=Path(__file__).resolve().parent
BUNDLE=HERE.parent
ORDER=['direct_q4','proposed_q4_s2','direct_q5','direct_q6','proposed_q4_s3',
       'direct_q3','proposed_q3_s2','proposed_q3_s3']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--python',type=Path,default=Path(sys.executable))
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--threads',type=int,default=1)
    args=p.parse_args()
    if not 1<=args.workers<=8 or args.threads!=1:
        raise ValueError('This recorded schedule uses at most eight one-thread workers')
    protocol=json.loads((HERE/'protocol.json').read_text())
    review=json.loads((HERE/'independent_source_review.json').read_text())
    assert review['status']=='passed_source_and_prefix_review' and not review['runtime_gate_remaining']
    assert json.loads((HERE/'materialized/validation_prefix.json').read_text())['status']=='passed'
    assert digest(args.data/'cifar-10-batches-py/test_batch')=='f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831'
    for model in ('resnet20','resnet56'):
        gate=json.loads((HERE/'native'/f'validation_{model}.json').read_text())
        assert gate.get('status')=='passed',gate
    jobs=[]
    # Mixed model/path order starts each primary comparison early. The error
    # draw, q, pass count and test ordering never depend on observed accuracy.
    for seed in protocol['error_model']['realization_seeds']:
        for sim,model in [('inhouse','resnet56'),('torchonn_compatible','resnet56'),
                          ('inhouse','resnet20'),('torchonn_compatible','resnet20')]:
            jobs.append(dict(simulator=sim,model=model,environment='mit_ntt',seed=seed,conditions=ORDER))
    for sim in protocol['simulators']:
        for model in protocol['models']:
            jobs.append(dict(simulator=sim,model=model,environment='clean',seed=0,
                             conditions=[c for c in ORDER if c in protocol['execution']['new_clean_condition_ids']]))
    out=HERE/'execution';out.mkdir(exist_ok=True)
    receipt=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=digest(HERE/'protocol.json'),data_path=str(args.data.resolve()),
        python=str(args.python.resolve()),workers=args.workers,threads_per_worker=args.threads,
        complete_job_count=0,total_job_count=len(jobs),declared_new_conditions=112,jobs=jobs)
    lock=threading.Lock()
    def run(job):
        label=f"{job['simulator']}_{job['model']}_{job['environment']}_{job['seed']}"
        native=job['simulator']=='inhouse'
        runner=HERE/('native/evaluate_native_noise.py' if native else 'materialized/evaluate.py')
        result_dir=HERE/'results'/job['simulator']/job['model']/job['environment']/f"seed_{job['seed']}"
        log=out/(label+'.log')
        command=[str(args.python),str(runner),'--model',job['model'],'--data',str(args.data.resolve()),
                 '--out',str(result_dir),'--environment',job['environment'],'--seed',str(job['seed']),
                 '--batch-size','8' if native else '64','--threads',str(args.threads),'--test-n','10000',
                 '--conditions',*job['conditions'],'--resume']
        environment=os.environ.copy()
        environment.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
        with lock:
            job.update(status='running',command=command,log_file=log.relative_to(HERE).as_posix(),
                       started_utc=datetime.now(timezone.utc).isoformat())
            write(out/'sweep_status.json',receipt)
            print('START '+label,flush=True)
        started=time.perf_counter()
        with log.open('a',buffering=1) as stream:
            process=subprocess.Popen(command,cwd=BUNDLE,stdout=stream,stderr=subprocess.STDOUT,env=environment)
            with lock:
                job['pid']=process.pid;write(out/'sweep_status.json',receipt)
            code=process.wait()
        with lock:
            job.update(status='complete' if code==0 else 'failed',exit_code=code,
                       finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-started)
            receipt['complete_job_count']=sum(j.get('status')=='complete' for j in jobs)
            write(out/'sweep_status.json',receipt)
            print(('COMPLETE ' if code==0 else 'FAILED ')+label,flush=True)
        return code
    write(out/'sweep_status.json',receipt)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        codes=[future.result() for future in as_completed([pool.submit(run,job) for job in jobs])]
    receipt['status']='complete' if all(code==0 for code in codes) else 'failed'
    receipt['finished_utc']=datetime.now(timezone.utc).isoformat()
    write(out/'sweep_status.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='jobs'},indent=2))
    if receipt['status']!='complete':raise SystemExit(1)

if __name__=='__main__':main()
