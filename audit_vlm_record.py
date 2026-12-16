"""Read-only VLM experiment audit. Run on MedicineBow; writes only a new audit directory.
No model loading or GPU work. Explicitly reports unsupported schemas/check failures.
"""
import argparse
import hashlib
import itertools
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score, average_precision_score

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path(os.environ.get('CVGL_ROOT', '/gscratch/fsarwar/CVGL')))
parser.add_argument('--manifest-dir', type=Path, default=None)
args = parser.parse_args()
root = args.root
base = root / 'results/vlm'
manifest_dir = args.manifest_dir or base / 'manifests'
output = base / 'analysis/reproducibility_audit'
output.mkdir(parents=True, exist_ok=True)
checks, errors = [], []
metric_rows = []


def check(name, condition, detail=''):
    passed = bool(condition)
    checks.append({'check': name, 'status': 'PASS' if passed else 'FAIL', 'detail': str(detail)})
    if not passed:
        errors.append(name)
    print(f'[{checks[-1]["status"]}] {name}: {detail}')
    return passed


def section(name, fn):
    try:
        fn()
    except Exception as e:
        check(name, False, f'{type(e).__name__}: {e}')


def read(path):
    if path.suffix == '.jsonl':
        with path.open() as f:
            return pd.DataFrame([json.loads(line) for line in f if line.strip()])
    return pd.read_csv(path)


def key_path(p):
    # Resolve actual paths when possible; retain exact paths for alignment check.
    return str(Path(str(p)).resolve())


def load_index(path):
    f = read(path)
    if not f['example_id'].is_unique:
        raise ValueError(f'Duplicate example_id: {path}')
    return f.set_index('example_id')


counts = {'train': 2000, 'validation': 208, 'sydney_test': 457,
          'singapore_test': 500, 'captown_test': 500}
labels = {'train': (1000,1000), 'validation': (104,104), 'sydney_test': (229,228),
          'singapore_test': (250,250), 'captown_test': (250,250)}
neg_counts = {'train': (999,1001), 'validation': (100,108), 'sydney_test': (210,247),
              'singapore_test': (249,251), 'captown_test': (250,250)}
hashes = {
    'validation':'874eb7431c4e6ff7cb62f785fee58054a1e552ff724c0d9756c898dc16e83a85',
    'sydney_test':'129809446b697016a9de6497312032085c3f30bc1f97a013a2b8ec36c99c2b1f',
    'singapore_test':'272eaad19b675ac604de8df3f8e73a9eac9d8451398ae0cc8e05440919143755',
    'captown_test':'c7bc061c77f0ab0d0ffb63e1db724c85dd895de9cb831e1f8a2b3dff256d9b10'}
fields = ['label','city','ground','candidate_a','candidate_b']
configs = ['qwen_pretrained','qwen_finetuned','gemma_pretrained','gemma_finetuned']
expected_test = dict(zip(configs,[1319,1394,1151,1373]))
expected_val = dict(zip(configs,[187,204,165,197]))
frames, all_locations, all_images, coords = {}, {}, {}, {}
meta = {}


def metadata():
    for city in ['sydney','singapore','captown']:
        d = root/'datasets/CVCities'/city/city
        f = pd.read_csv(d/'img_info.csv',header=None,names=['id','lon','lat','city','sat','pano'],dtype={'id':str})
        assert f['id'].is_unique, f'duplicate metadata IDs {city}'
        for modality in ['sat','pano']:
            f[modality+'_name'] = f[modality].map(lambda x: Path(x).name)
            assert f[modality+'_name'].is_unique, f'duplicate filenames {city}/{modality}'
        meta[city] = (f.set_index('pano_name'),f.set_index('sat_name'))
        check(f'{city} metadata rows',len(f)=={'sydney':3940,'singapore':5564,'captown':10586}[city],len(f))


def xyz(lon,lat):
    lon,lat = np.radians([lon,lat])
    return np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])


def meters(a,b):
    return 2*6371000*np.arcsin(np.clip(np.linalg.norm(a-b,axis=-1)/2,0,1))


def manifests():
    for split,n in counts.items():
        path = manifest_dir/f'{split}.jsonl'
        f = load_index(path)
        frames[split] = f
        missing = set(fields+['negative_type','negative_distance_m'])-set(f.columns)
        if missing:
            raise ValueError(f'{split} manifest missing {missing}; actual columns: {list(f.columns)}')
        check(f'{split} size',len(f)==n,len(f))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        check(f'{split} hash',digest==hashes.get(split,digest),digest+(' (recorded now; no historic hash)' if split not in hashes else ''))
        check(f'{split} label counts',tuple(f['label'].value_counts().reindex(['A','B'],fill_value=0))==labels[split],f['label'].value_counts().to_dict())
        check(f'{split} negative counts',tuple(f['negative_type'].value_counts().reindex(['nearby','distant'],fill_value=0))==neg_counts[split],f['negative_type'].value_counts().to_dict())
        expected_city = split.split('_')[0] if split.endswith('_test') else 'sydney'
        check(f'{split} city',set(f['city'])=={expected_city},set(f['city']))
        locs,images,points,queries,negative_ids = set(),set(),{},[],[]
        bad_label,bad_distance,bad_category,missing_paths = [],[],[],[]
        delta = []
        for eid,row in f.iterrows():
            city = row['city']; pano,sat = meta[city]
            g = pano.loc[Path(row['ground']).name]
            a = sat.loc[Path(row['candidate_a']).name]
            b = sat.loc[Path(row['candidate_b']).name]
            pos,neg = (a,b) if row['label']=='A' else (b,a)
            if pos['id'] != g['id'] or neg['id'] == g['id'] or a['id']==b['id']:
                bad_label.append(eid)
            dist = float(meters(xyz(g.lon,g.lat),xyz(neg.lon,neg.lat)))
            delta.append(abs(dist-float(row['negative_distance_m'])))
            if dist < 500-1e-5 or abs(dist-float(row['negative_distance_m']))>1.0:
                bad_distance.append(eid)
            if (row['negative_type']=='nearby' and not 500-1e-5<=dist<2500+1e-5) or (row['negative_type']=='distant' and dist<2500-1e-5):
                bad_category.append(eid)
            for col in ['ground','candidate_a','candidate_b']:
                path = Path(row[col]); images.add(key_path(path))
                if not path.is_file(): missing_paths.append(str(path))
            for m in [g,a,b]:
                k = (city,str(m['id'])); locs.add(k); points[k]=xyz(m.lon,m.lat)
            queries.append((city,str(g['id'])))
            negative_ids.append((city,str(neg['id'])))
        check(f'{split} physical labels',not bad_label,bad_label[:5])
        check(f'{split} distance recomputation (1 m tolerance)',not bad_distance,{'max_abs_m':max(delta),'examples':bad_distance[:5]})
        check(f'{split} negative categories',not bad_category,bad_category[:5])
        check(f'{split} image files exist',not missing_paths,missing_paths[:5])
        check(f'{split} unique query locations',len(set(queries))==n,len(set(queries)))
        all_locations[split],all_images[split],coords[split]=locs,images,points
        print(f'[INFO] {split}: unique images={len(images)}, unique locations={len(locs)}, unique negative locations={len(set(negative_ids))}, max negative reuse={max(Counter(negative_ids).values())}')
    for a,b in itertools.combinations(counts,2):
        check(f'{a}/{b} ID disjointness',not set(frames[a].index)&set(frames[b].index))
        inter = all_locations[a]&all_locations[b]
        check(f'{a}/{b} physical location disjointness',not inter,{'overlap':len(inter),'examples':list(sorted(inter))[:5]})
        inter = all_images[a]&all_images[b]
        check(f'{a}/{b} exact path disjointness',not inter,len(inter))
        if a in ['train','validation','sydney_test'] and b in ['train','validation','sydney_test']:
            pa,pb = np.array(list(coords[a].values())),np.array(list(coords[b].values()))
            dist,_ = cKDTree(pa).query(pb,k=1)
            nearest = 2*6371000*np.arcsin(np.clip(dist.min()/2,0,1))
            print(f'[INFO] {a}/{b} nearest actual used physical locations: {nearest:.3f} m (report, not assumed exact buffer guarantee)')


def align(actual,reference,name,required=fields):
    if not check(name+' ID set',set(actual.index)==set(reference.index),f'{len(actual)}/{len(reference)}'):
        return None
    actual=actual.reindex(reference.index)
    missing=set(required)-set(actual.columns)
    if not check(name+' fields available',not missing,sorted(missing)):
        return None
    for col in required:
        if col in ['ground','candidate_a','candidate_b']:
            equal=actual[col].map(key_path).eq(reference[col].map(key_path))
        else:
            equal=actual[col].eq(reference[col])
        check(name+' '+col,equal.all(),f'{int((~equal).sum())} mismatches')
    return actual


def compare_predictions():
    test=pd.concat([frames[s] for s in counts if s.endswith('_test')])
    shared = load_index(base/'analysis/common_failures/all_common_finetuned_failures.csv')
    check('shared failure IDs within all test',set(shared.index)<=set(test.index),len(shared))
    check('shared failure count',len(shared)==28,len(shared))
    for scope,ref,expected in [('validation',frames['validation'],expected_val),('all_test',test,expected_test),('common_failures',test.loc[shared.index],dict(zip(configs,[10,0,12,0])))]:
        orderdir=base/'analysis/order_robustness'/scope
        orderframes={}
        for config in configs:
            name=f'{scope}/{config}'
            f=align(load_index(orderdir/f'{config}_predictions.csv'),ref,name)
            if f is None: continue
            orderframes[config]=f
            p=f['original_p_A'].to_numpy(dtype=float)
            y=ref['label'].eq('A').to_numpy()
            correct=(p>=.5)==y
            check(name+' probability range',np.isfinite(p).all() and ((p>=0)&(p<=1)).all())
            check(name+' correct count',correct.sum()==expected[config],int(correct.sum()))
            check(name+' stored correctness',np.array_equal(correct,f['original_correct'].to_numpy().astype(bool)))
            # E04 original predictions should align physically with E09. Some older
            # JSONL files may not contain all fields; report schema gaps explicitly.
            model,stage=config.split('_')
            folder='baselines' if stage=='pretrained' else 'finetuned'
            for split in (['validation'] if scope=='validation' else [s for s in counts if s.endswith('_test')] if scope=='all_test' else []):
                oldpath=base/folder/model/f'{split}_predictions.jsonl'
                if not oldpath.is_file() and scope=='validation' and stage=='finetuned':
                    oldpath=base/'training'/model/'full/epoch_2_validation.jsonl'
                if not oldpath.is_file():
                    check(f'{name}/{split} historical predictions',False,f'not found: {oldpath}'); continue
                old=align(load_index(oldpath),frames[split],f'{name}/{split} E04/E05')
                if old is not None:
                    col=next((c for c in ['correct','original_correct'] if c in old.columns),None)
                    if col:
                        now=f.loc[old.index,'original_correct'].to_numpy().astype(bool)
                        check(f'{name}/{split} rowwise correctness',np.array_equal(old[col].to_numpy().astype(bool),now))
                    else: check(f'{name}/{split} rowwise correctness',False,'correctness column not available')
        if scope in ['all_test','validation']:
            policy=load_index(base/'analysis/selective_inference'/scope/'policy_predictions.csv')
            policy=align(policy,ref,scope+' policies',required=['label'])
            if policy is not None:
                for config,f in orderframes.items():
                    for stage in ['original','symmetric']:
                        col=f'{config}_{stage}_p_A'
                        check(f'{scope} policy {col} matches order cache',np.allclose(policy[col],f[f'{stage}_p_A'],rtol=0,atol=1e-12))
                y=ref['label'].eq('A').to_numpy()
                targets = [('qwen_finetuned_original',1394),('gate_0.99_adapted_symmetric_fusion',1404),('gate_0.99_all_checkpoint_symmetric_fusion',1408)] if scope=='all_test' else [('qwen_finetuned_original',204),('gate_0.99_adapted_symmetric_fusion',205),('gate_0.99_all_checkpoint_symmetric_fusion',202)]
                for name,n in targets:
                    check(scope+' '+name+' accuracy',((policy[name+'_p_A'].to_numpy()>=.5)==y).sum()==n,n)
                if scope=='all_test':
                    analysis=align(load_index(base/'analysis/risk_coverage/all_test/analysis_input.csv'),ref,'E11 analysis input',required=['label','city','ground'])
                    if analysis is not None:
                        for col in [c for c in policy.columns if c.endswith('_p_A')]:
                            check('E11 '+col+' matches E10',np.allclose(analysis[col],policy[col],rtol=0,atol=1e-12))
                        for config,f in orderframes.items():
                            check('E11 '+config+' instability matches E09',np.allclose(analysis[config+'_instability'],f['order_instability'],rtol=0,atol=1e-12))


def confidence_metrics():
    expected={
      'qwen_pretrained':(.8704991704299481,.368590410421908),
      'qwen_finetuned':(.9426681241602332,.37041960440574073),
      'gemma_pretrained':(.7900277110554618,.445429567599068),
      'gemma_finetuned':(.899347102278639,.33198068605619657)}
    for config in configs:
        f=load_index(base/'analysis/order_robustness/all_test'/f'{config}_predictions.csv')
        p=f['original_p_A'].to_numpy(dtype=float)
        y=f['label'].eq('A').to_numpy(); e=((p>=.5)!=y).astype(int)
        # Canonical E11/E14/E14c convention: reconstruct complement in float64.
        candidates={'canonical_E11_float64':1-np.maximum(p,1-p)}
        p32=p.astype(np.float32)
        candidates['complement_float32']=(1-np.maximum(p32,1-p32)).astype(float)
        for col in [c for c in f.columns if c.lower() in ['original_confidence','confidence','original_conf','original_p_b']]:
            if col in f.columns:
                a=f[col].to_numpy(dtype=float)
                candidates[col]=1-np.maximum(p,a) if col.lower()=='original_p_b' else 1-a
                if col.lower()=='original_p_b':
                    candidates['p_A_p_B_float32']=(1-np.maximum(p32,a.astype(np.float32))).astype(float)
        target_auc,target_ap=expected[config]
        matches=[]
        for name,score in candidates.items():
            auc=roc_auc_score(e,score); ap=average_precision_score(e,score)
            match=np.allclose([auc,ap],[target_auc,target_ap],rtol=0,atol=1e-12)
            if match: matches.append(name)
            metric_rows.append({'config':config,'score':name,'auroc':auc,'auprc':ap,'unique_scores':len(np.unique(score)), 'E09_auroc':target_auc,'E09_auprc':target_ap,'matches_E09':bool(match)})
        print(f'[INFO] {config}: E09 matches={matches}; available confidence fields={[c for c in f.columns if "conf" in c.lower() or "p_b" in c.lower()]}')
        if not matches: print('[NOTE] E09 mechanism not yet identified; inspect 09 source and JSONL precision. Canonical E11 definition remains explicit.')
    pd.DataFrame(metric_rows).to_csv(output/'confidence_metric_diagnostics.csv',index=False)
    print(pd.DataFrame(metric_rows).round(9).to_string(index=False))

section('metadata load',metadata)
section('manifest audit',manifests)
section('prediction alignment',compare_predictions)
section('confidence metric diagnostics',confidence_metrics)
pd.DataFrame(checks).to_csv(output/'audit_checks.csv',index=False)
(output/'audit_summary.json').write_text(json.dumps({'checks':len(checks),'failed':errors,'status':'FAIL' if errors else 'PASS','notes':['Path/location checks are not perceptual duplicate checks.','Nearest geographic distances do not by themselves prove the split boundary construction.','Metric diagnostics do not overwrite historical outputs.']},indent=2)+'\n')
print(f'\nAudit outputs: {output}\nFailed checks: {len(errors)}')
if errors: raise SystemExit(1)
