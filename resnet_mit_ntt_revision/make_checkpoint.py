#!/usr/bin/env python3
"""Snapshot completed conditions without treating an active sweep as final."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

HERE=Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    completed={}
    for path in sorted((HERE/'results').rglob('result_*.json')):
        result=json.loads(path.read_text())
        if result.get('full_test') is not True or result.get('test_n')!=10000:
            raise ValueError(f'Non-full result in production output: {path}')
        mode=result['condition']
        for name,key in ((f'predictions_{mode}.npz','predictions_sha256'),
                         (f'adc_stats_{mode}.json','adc_stats_sha256')):
            artifact=path.parent/name
            if sha(artifact.read_bytes())!=result[key]:
                raise ValueError(f'Incomplete or changed completed artifact: {artifact}')
        completed[path.parent.relative_to(HERE).as_posix()+'/'+mode]=result
    args.out.parent.mkdir(parents=True,exist_ok=True)
    temporary=args.out.with_suffix('.tmp.zip')
    manifest={}
    excluded={'__pycache__','build','deliverables','validation_cli','pilot_smoke','preview'}
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(HERE.rglob('*')):
            relative=path.relative_to(HERE)
            if not path.is_file() or set(relative.parts)&excluded or path.suffix in {'.pyc','.so','.tmp'}:
                continue
            if relative.parts[0]=='results':
                for prefix,suffix in (('predictions_','.npz'),('adc_stats_','.json'),('result_','.json')):
                    if path.name.startswith(prefix) and path.name.endswith(suffix):
                        mode=path.name[len(prefix):-len(suffix)]
                        if path.parent.relative_to(HERE).as_posix()+'/'+mode not in completed:
                            break
                else:
                    mode=None
                if mode is not None and path.parent.relative_to(HERE).as_posix()+'/'+mode not in completed:
                    continue
            contents=path.read_bytes()
            name='resnet_mit_ntt_revision/'+relative.as_posix()
            archive.writestr(name,contents)
            manifest[name]=sha(contents)
        status=dict(status='in_progress_checkpoint' if len(completed)<112 else 'full_runs_checkpoint_pending_final_review',
            created_utc=datetime.now(timezone.utc).isoformat(),completed_new_conditions=len(completed),
            declared_new_conditions=112,full_test_images_per_condition=10000,
            base_bundle_version=1,base_bundle_name='onn_precision_complete_revision_2026-11-29.zip',
            note='Overlay this directory on the retained base bundle; this is not a final manuscript or final results release.',
            completed_conditions={name:dict(correct=r['correct'],accuracy=r['accuracy']) for name,r in completed.items()},
            file_sha256=manifest)
        archive.writestr('CHECKPOINT_STATUS.json',json.dumps(status,indent=2)+'\n')
    temporary.replace(args.out)
    print(json.dumps(dict(status=status['status'],completed_new_conditions=len(completed),
                         output=str(args.out),bytes=args.out.stat().st_size,sha256=sha(args.out.read_bytes()))))


if __name__=='__main__':
    main()
