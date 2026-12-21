"""Run from project root after both training runs finish."""
import json,sys,subprocess,os,hashlib
from pathlib import Path
r=Path('runs/phase4')
os.environ['FABRIC_RUN']=str(r)
def run(script,*args):
    cmd=[sys.executable,'-u','scripts/'+script+'.py',*args]
    with (r/'checks.log').open('a') as f:
        f.write(' '.join(cmd)+'\n')
        f.flush()
        proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        proc.check_returncode()
    print('complete',script,args,flush=True)
for n in ['mobile','nano']:
    folder=r/n
    assert (folder/'log.txt').read_text().strip().endswith('finished '+n)
    assert json.loads((folder/'reloaded.json').read_text())
    run('box_scale_check' if n=='mobile' else 'nano_scale_check')
    run('phase4_transfer',n)
run('phase4_metrics','mobile','nano')
run('box_pilot_review','mobile','nano')
run('box_pilot_summary')
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=[x for x in r.rglob('*') if x.is_file() and x.suffix in {'.pt','.json','.jpg','.png'} and x.name!='checksums.json']
files+=list(Path('scripts').glob('phase4*.py'))
(r/'checksums.json').write_text(json.dumps({str(x):digest(x) for x in files},indent=2))
