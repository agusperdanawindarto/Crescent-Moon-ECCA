"""ECCA V15 provisional-label development-only GPU runner. Confirmatory claims prohibited."""
import argparse, csv, json, hashlib, random, time, os
from pathlib import Path
from collections import defaultdict
import cv2, numpy as np, torch
from ecca_v14_draft import UNet, MODELS, evidence, prep, loss, metrics, selected
from mobile_ecca_matched_ablation_v18 import make_model
MODELS_PILOT=('M12','M13','M14','M15')
MODELS={**MODELS,'M12':(False,'NONE'),'M13':(True,'NONE'),'M14':(False,'ESBS'),'M15':(True,'HNBS')}
SEEDS=(42,123)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csv_read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csv_write(p,rows):
 if not rows:return
 with Path(p).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def validate(root, *, for_run=False):
 root=Path(root).resolve()
 stage=root/'00_PROTOCOL'/'V43_PROVISIONAL_DEV_PILOT_13'
 mf=stage/'dev_manifest.csv';release=stage/'DEV_PREPARATION.json'
 d=json.loads(release.read_text(encoding='utf-8-sig'))
 if d.get('scope')!='PI_ASSISTED_DEVELOPMENT_ONLY' or d.get('manifest_sha256')!=sha(mf):raise ValueError('Invalid scope/manifest')
 for name,expected in d['code_sha256'].items():
  if sha(Path(__file__).parent/name)!=expected:raise ValueError('Code hash mismatch '+name)
 for name,expected in d['documents_sha256'].items():
  if sha(stage/name)!=expected:raise ValueError('Document hash mismatch '+name)
 rows=csv_read(mf)
 if len(rows)!=63 or len({r['image_id'] for r in rows})!=63:raise ValueError('cohort mismatch')
 groups={k:defaultdict(set) for k in ('period','video_id','source_sha256')}
 for r in rows:
  if r['role'] not in ('FIT','VAL','RESERVED') or r['label_status']!='PI_ASSISTED_PROVISIONAL' or r['independent']!='NO' or r['test_release']!='NO':raise ValueError('scope violation')
  for k,g in groups.items():g[r[k]].add(r['role'])
  if r['role']=='RESERVED':continue
  for k,h in [('source','source_sha256'),('pi_mask','pi_mask_sha256'),('field_mask','field_sha256'),('pi_record','pi_record_sha256')]:
   p=(root/r[k]).resolve()
   if root not in p.parents or not p.is_file() or sha(p)!=r[h]:raise ValueError('file/path/hash mismatch '+k)
   r[k]=str(p)
  j=json.loads(Path(r['pi_record']).read_text(encoding='utf-8-sig'))
  if j.get('classification')!='POSITIVE' or j.get('source_sha256')!=r['source_sha256'] or j.get('mask_sha256')!=r['pi_mask_sha256']:raise ValueError('PI record mismatch')
  prep(r,512)
 if any(len(v)!=1 for g in groups.values() for v in g.values()):raise ValueError('group leakage')
 counts={k:sum(k in v for v in groups['period'].values()) for k in ('FIT','VAL','RESERVED')}
 if counts!={'FIT':2,'VAL':1,'RESERVED':5}:raise ValueError('group count mismatch')
 if {k:sum(r['role']==k for r in rows) for k in counts}!={'FIT':44,'VAL':7,'RESERVED':12}:raise ValueError('image count mismatch')
 if for_run:
  perm=stage/'CLOUD_PERMISSION.json'
  if not perm.is_file():raise ValueError('HOLD: documented cloud compute permission absent; no GPU pilot')
  c=json.loads(perm.read_text(encoding='utf-8-sig'))
  if c.get('scope')!='KAGGLE_PRIVATE_COMPUTE_BMKG_DEV' or not all(c.get(k) for k in ('authorized_by','date','rights_basis','evidence_file','evidence_sha256')):raise ValueError('HOLD: cloud permission incomplete')
  ev=(stage/c['evidence_file']).resolve()
  if stage.resolve() not in ev.parents or not ev.is_file() or sha(ev)!=c['evidence_sha256']:raise ValueError('HOLD: cloud evidence hash mismatch')
  if c.get('manifest_sha256')!=sha(mf):raise ValueError('HOLD: permission not bound to cohort')
  d['cloud_permission']=c
 return d,rows,counts

def validate_bcr(root, *, for_run=False):
 d,rows,counts=validate(root,for_run=for_run)
 folder=Path(root)/'00_PROTOCOL'/'V44_BCR_ECCA_V15_01'
 prepfile=folder/'BCR_PREPARATION.json'
 a=json.loads(prepfile.read_text(encoding='utf-8-sig'))
 if a['manifest_sha256']!=d['manifest_sha256'] or a['contract_sha256']!=sha(folder/'BCR01_CONTRACT_PROPOSED.md'):raise ValueError('BCR manifest/contract mismatch')
 for n,h in a['code_sha256'].items():
  if sha(Path(__file__).parent/n)!=h:raise ValueError('BCR code hash mismatch '+n)
 if for_run:
  p=folder/'BCR_PI_APPROVAL.json'
  if not p.is_file():raise ValueError('HOLD: revised normalization pilot PI approval absent')
  b=json.loads(p.read_text(encoding='utf-8-sig'))
  if b.get('scope')!='ECCA_V15_BCR01_IMAGE_STATS' or b.get('approved') is not True or b.get('contract_sha256')!=a['contract_sha256'] or b.get('manifest_sha256')!=a['manifest_sha256'] or b.get('preparation_sha256')!=sha(prepfile) or b.get('cap_seconds')!=7200 or not b.get('authorized_by') or not b.get('approval_date') or not b.get('evidence_file') or not b.get('evidence_sha256'):raise ValueError('HOLD: BCR PI approval incomplete')
  ev=(folder/b['evidence_file']).resolve()
  if folder.resolve() not in ev.parents or not ev.is_file() or sha(ev)!=b['evidence_sha256']:raise ValueError('HOLD: BCR authorization evidence missing')
  d['bcr_approval']=b
 return d,rows,counts

def validate_mobile(root,*,for_run=False):
 d,rows,counts=validate_bcr(root,for_run=for_run)
 folder=Path(root)/'00_PROTOCOL'/'V44_MOBILE_ECCA_01'
 p=folder/'MOBILE_RELEASE.json';r=json.loads(p.read_text(encoding='utf-8-sig'))
 if r['manifest_sha256']!=d['manifest_sha256'] or r['cap_seconds']!=3600 or r['models']!=['M11'] or r['seeds']!=[42,123] or r['exact_191h'] is not False:raise ValueError('mobile scope mismatch')
 for n,h in r['code_sha256'].items():
  if sha(Path(__file__).parent/n)!=h:raise ValueError('mobile code mismatch '+n)
 for n,h in r['documents_sha256'].items():
  if sha(folder/n)!=h:raise ValueError('mobile document mismatch '+n)
 if for_run and (r['approved'] is not True or r['authorized_by']!='PI'):raise ValueError('backbone replacement authorization absent')
 d['mobile_reconstruction']=r
 return d,rows,counts

def validate_ablation(root,*,for_run=False):
 d,rows,counts=validate_mobile(root,for_run=for_run)
 folder=Path(root)/'00_PROTOCOL'/'V44_MOBILE_MATCHED_ABLATION_01'
 r=json.loads((folder/'ABLATION_RELEASE.json').read_text(encoding='utf-8-sig'))
 if r['manifest_sha256']!=d['manifest_sha256'] or r['models']!=list(MODELS_PILOT) or r['seeds']!=list(SEEDS) or r['cap_seconds']!=7200:raise ValueError('ablation scope mismatch')
 for n,h in r['code_sha256'].items():
  if sha(Path(__file__).parent/n)!=h:raise ValueError('ablation code mismatch '+n)
 for n,h in r['documents_sha256'].items():
  if sha(folder/n)!=h:raise ValueError('ablation document mismatch '+n)
 if for_run and (r['approved'] is not True or r['authorized_by']!='PI'):raise ValueError('ablation authorization absent')
 d['matched_ablation']=r
 return d,rows,counts

def boundary_f1(y,p,tol=2):
 # Ignore pixels and their tolerance neighborhood; no artificial border edges.
 fg=(y==1).astype(np.uint8);pr=(p>=.5).astype(np.uint8);valid=(y!=255).astype(np.uint8)
 k=np.ones((3,3),np.uint8);safe=cv2.erode(valid,np.ones((2*tol+3,2*tol+3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
 a=(fg!=cv2.erode(fg,k))&safe;b=(pr!=cv2.erode(pr,k))&safe
 if not a.any():return float('nan')
 if not b.any():return 0.
 da=cv2.distanceTransform((~a).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE);db=cv2.distanceTransform((~b).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
 precision=float((da[b]<=tol).mean());recall=float((db[a]<=tol).mean());return 2*precision*recall/(precision+recall) if precision+recall else 0.
def row_metrics(r,y,p):
 y=y.cpu().numpy().squeeze();p=p.cpu().numpy().squeeze();m=metrics(y,p)
 tp,fp,fn=m['tp'],m['fp'],m['fn']
 return dict(image_id=r['image_id'],video_id=r['video_id'],period=r['period'],**m,recall=tp/(tp+fn),precision=tp/(tp+fp) if tp+fp else float('nan'),dice=2*tp/(2*tp+fp+fn),bf1=boundary_f1(y,p))
def period_mean(rs,key):
 groups=defaultdict(list)
 for r in rs:groups[(r['period'],r['video_id'])].append(r[key])
 p=defaultdict(list)
 for (period,_),v in groups.items():p[period].append(float(np.mean(v)))
 return float(np.mean([np.mean(v) for v in p.values()]))
def data(r,device):
 x,y,f=prep(r,512);x,y,f=x.to(device),y.to(device),f.to(device);return x,y,f,evidence(x,f)
def seed_all(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
def evaluate(net,rows,ref,device,deadline):
 net.eval();rs=[]
 with torch.no_grad():
  for r in rows:
   if time.monotonic()>=deadline:raise TimeoutError('budget reached')
   x,y,f,e=data(r,device);p=net(x,e if ref else None).sigmoid();rs.append(row_metrics(r,y,p))
 return rs
def run(root,out):
 d,rows,counts=validate_ablation(root,for_run=True)
 if not torch.cuda.is_available():raise RuntimeError('GPU required; CPU fitting prohibited by runner')
 fit=[r for r in rows if r['role']=='FIT'];val=[r for r in rows if r['role']=='VAL'];device='cuda'
 out=Path(out);out.mkdir(parents=True,exist_ok=False)
 deadline=time.monotonic()+7200
 (out/'run_context.json').write_text(json.dumps(dict(counts=counts,release=d,device=torch.cuda.get_device_name(0),torch=torch.__version__,batch_size=1,augmentation='NONE',resolution=512,threshold=.5,scope='PI_ASSISTED_PROVISIONAL_DEVELOPMENT_ONLY_MATCHED_MOBILE_ABLATION',backbone='MobileNetV2-191H-inspired reconstruction',exact_191h=False,normalization='PER_IMAGE_STATS_TRAIN_EVAL',independent_ground_truth=False),indent=2),encoding='utf-8')
 # Pilot comparator fixed before fitting: symmetric ridge evidence threshold 0.5, not optimized.
 ridge=[]
 for r in val:
  if time.monotonic()>=deadline:raise TimeoutError('budget reached')
  x,y,f,e=data(r,device);ridge.append(row_metrics(r,y,evidence(x,f,ridge=True)))
 csv_write(out/'ridge_validation.csv',ridge);ridge_score=period_mean(ridge,'iou')
 completed=[]
 for mid in MODELS_PILOT:
  for seed in SEEDS:
   if time.monotonic()>=deadline:raise TimeoutError('budget reached')
   folder=out/(mid+'_S'+str(seed));folder.mkdir();seed_all(seed);ref,kind=MODELS[mid];net=make_model(ref).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
   best=-1.;wait=0;history=[];rng=random.Random(seed);t=time.monotonic()
   try:
    for epoch in range(1,31):
     net.train();order=list(fit);rng.shuffle(order);ls=[];strata_lo=0;strata_hi=0;fallback=0;eligible=0
     for r in order:
      if time.monotonic()>=deadline:raise TimeoutError('budget reached')
      x,y,f,e=data(r,device);opt.zero_grad(set_to_none=True);z=net(x,e if ref else None);v,ids,_=loss(z,y,e,kind)
      if not torch.isfinite(v):raise RuntimeError('nonfinite loss')
      v.backward()
      if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):raise RuntimeError('nonfinite gradient')
      if ids:
       for b,ix in enumerate(ids):
        ee=e[b].detach().cpu().numpy().ravel();pp=z[b].detach().sigmoid().cpu().numpy().ravel();yy=y[b].detach().cpu().numpy().ravel()
        a=(yy==0)&(pp>=.35);lo=int((ee[ix]<.5).sum());hi=len(ix)-lo;strata_lo+=lo;strata_hi+=hi;eligible+=int(a.sum())
        fallback+=int(kind=='ESBS' and (len(ix)<2 or not np.any(a&(ee<.5)) or not np.any(a&(ee>=.5))))
      opt.step();ls.append(v.item())
     rs=evaluate(net,val,ref,device,deadline);score=period_mean(rs,'iou');history.append(dict(epoch=epoch,mean_loss=float(np.mean(ls)),val_period_iou=score,selected_low=strata_lo,selected_high=strata_hi,eligible=eligible,fallback=fallback));csv_write(folder/'history.csv',history)
     if score>best:
      best=score;wait=0;torch.save(net.state_dict(),folder/'best.pt');csv_write(folder/'best_val_metrics.csv',rs)
     else:wait+=1
     print(json.dumps(dict(model=mid,seed=seed,epoch=epoch,loss=history[-1]['mean_loss'],val_iou=score)),flush=True)
     if wait>=8:break
    # Report train-only overfit diagnostic, not an extra fit.
    net.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True))
    diagnostic=evaluate(net,fit[:min(2,len(fit))],ref,device,deadline);csv_write(folder/'fit_diagnostic.csv',diagnostic)
    status='DEV_COMPLETE_PROVISIONAL';result=dict(model_id=mid,seed=seed,val_period_iou=best,ridge_val_period_iou=ridge_score,epochs=len(history),runtime_sec=time.monotonic()-t,status=status);completed.append(result);csv_write(out/'runs.csv',completed)
    if mid=='M01' and (best<=0 or best<=ridge_score or not any(x['tp']>0 for x in diagnostic)):
     (out/'verdict.json').write_text(json.dumps(dict(status='REVISE_BASELINE_COMPETENCY',failed_seed=seed,completed=len(completed))),encoding='utf-8');return
   except Exception as ex:
    (folder/'failure.json').write_text(json.dumps(dict(type=type(ex).__name__,error=str(ex))),encoding='utf-8');raise
   finally:del net,opt;torch.cuda.empty_cache()
 (out/'verdict.json').write_text(json.dumps(dict(status='DEV_PILOT_COMPLETE_REVIEW_REQUIRED',completed=len(completed),confirmatory_claim='NONE')),encoding='utf-8')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',default='pilot_output');ap.add_argument('--check',action='store_true');a=ap.parse_args()
 try:
  if a.check:
   _,_,counts=validate_ablation(a.data);print(json.dumps(dict(status='DEV_PREPARATION_VALIDATED',counts=counts,training_started=False,cloud_permission='NOT_CHECKED_FOR_PREPARATION')))
  else:run(a.data,a.out)
 except Exception as ex:
  print(json.dumps(dict(status='HOLD_OR_FAILED',reason=str(ex),mode='CHECK' if a.check else 'RUN')));raise SystemExit(2)
if __name__=='__main__':main()
