from pathlib import Path
import csv,json,hashlib,shutil
import numpy as np
R=Path(__file__).resolve().parent.parent;P=R/'00_PROTOCOL';RES=R/'04_RESULTS'
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rs):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(y,p,t=.5):
 y=np.asarray(y);p=np.asarray(p,float)
 if y.shape!=p.shape or not set(np.unique(y))<={0,1,255} or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('invalid inputs')
 fg=y==1;bg=y==0
 if not fg.any() or not bg.any():raise ValueError('confirmed positive and valid background required')
 pred=p>=t;tp=int((fg&pred).sum());fp=int((bg&pred).sum());fn=int((fg&~pred).sum());tn=int((bg&~pred).sum())
 return dict(tp=tp,fp=fp,fn=fn,tn=tn,fpr_bg=fp/(fp+tn),iou=tp/(tp+fp+fn))
def selected(p,e,y,tau=.35,rho=.005,kind='ESBS',seed=42):
 p=np.asarray(p,float).ravel();e=np.asarray(e,float).ravel();y=np.asarray(y).ravel()
 if not (len(p)==len(e)==len(y)):raise ValueError('shape mismatch')
 a=np.flatnonzero((y==0)&(p>=tau));k=min(len(a),max(1,int(np.floor(rho*(y==0).sum()))))
 ranked=a[np.lexsort((a,-p[a]))];g=e>=.5
 if kind=='RANDOM':g=np.random.default_rng(seed).permutation(g)
 if kind=='HNBS' or k<2:return ranked[:k]
 lo=ranked[~g[ranked]];hi=ranked[g[ranked]]
 if not len(lo) or not len(hi):return ranked[:k]
 first=[lo[0],hi[0]];return np.array(first+[j for j in ranked if j not in first][:k-2],dtype=int)
def checks():
 y=np.array([1,1,0,0,0,255]);a=metrics(y,[.9,.1,.8,.1,.1,.99]);assert a==dict(tp=1,fp=1,fn=1,tn=2,fpr_bg=1/3,iou=1/3)
 b=metrics(y,[.9,.1,.2,.1,.1,.99]);assert b['fpr_bg']==0 and b['iou']==.5
 for yy in ([0,0],[1,255]):
  try:metrics(yy,[.1,.9])
  except ValueError:pass
  else:raise AssertionError('invalid cohort allowed')
 p=np.full(400,.05);e=np.r_[np.zeros(200),np.ones(200)];y=np.zeros(400,int);p[[0,1,200,201]]=[.99,.98,.9,.89]
 assert list(selected(p,e,y,kind='HNBS'))==[0,1] and set(selected(p,e,y))=={0,200}
 for k in ('HNBS','ESBS','RANDOM'):
  assert len(selected(p,e,y,kind=k))==2
  assert len(selected(p,e,np.full(400,255),kind=k))==0
  assert len(selected(np.zeros(400),e,y,kind=k))==0
  yy=y.copy();yy[0]=255;yy[200]=1;assert all(yy[i]==0 for i in selected(p,e,yy,kind=k))
 return {'metric_checks':'PASS','selection_checks':'PASS','scope':'synthetic reference tests only; not training implementation or empirical evidence','training_runs':0}
if __name__=='__main__':
 result=checks()
 protocol=P/'EXPERIMENT_PROTOCOL_V14.md';assert protocol.is_file()
 for f in (P/'RQ_TRACEABILITY.csv',P/'RUN_MATRIX.csv',P/'GATE_STATUS.csv',RES/'RQ_VERDICT.csv'):
  b=f.with_name(f.stem+'_PRE_V14'+f.suffix)
  if not b.exists():shutil.copy2(f,b)
 models=[('M01','UNet',0,'NONE'),('M02','DeepLabV3plus',0,'NONE'),('M03','MaskRCNN',0,'NONE'),('M04','MobileNetV2-191H',0,'NONE'),('M05','UNet_CAFR',1,'NONE'),('M06','UNet_ESBS',0,'ESBS'),('M07','ECCA',1,'ESBS'),('M08','UNet_CAFR_HNBS',1,'HNBS'),('M09','UNet_CAFR_RANDOM_QUOTA',1,'RANDOM'),('M10','UNet_RIDGE_CONTROL',0,'NONE')]
 runs=[dict(run_id=f'{m}_S{s}',model_id=m,model=name,cafr=c,esbs=int(loss=='ESBS'),auxiliary_loss=loss,evidence_input='CONVENTIONAL_RIDGE' if m=='M10' else 'BILATERAL' if c or loss=='ESBS' else 'NONE',seed=s,outer_split='PENDING',status='HOLD',condition='REPRODUCTION_GATE' if m=='M04' else 'DESIGN_AND_DATA_GATE') for m,name,c,loss in models for s in (42,123,2025)]
 assert len(runs)==30 and len({r['run_id'] for r in runs})==30
 write(P/'RUN_MATRIX.csv',runs)
 trace=[dict(rq='RQ1',mc='CAFR',experiment='E01/E02/E04/E05',primary_endpoint='low_contrast_positive_IoU',comparison='M05-M01 primary; M07-M06 supportive; M05-M10 specificity',decision='Adjusted lower bound Delta IoU > 0; data and design gates'),dict(rq='RQ2',mc='ESBS',experiment='E03/E04/E05',primary_endpoint='positive_valid_background_FPR AND positive_foreground_IoU',comparison='M07-M05 primary; M06-M01 supportive; M07-M08/M09 specificity',decision='Adjusted upper Delta FPR < 0 AND lower Delta IoU > -delta; margin pending PI')]
 write(P/'RQ_TRACEABILITY.csv',trace)
 ev=[dict(experiment='E01',purpose='All-positive baseline comparison',models='M01-M10',endpoint='IoU Dice BF1 resource metrics'),dict(experiment='E02',purpose='RQ1 low-contrast subset',models='M05 vs M01; M07 vs M06',endpoint='IoU primary'),dict(experiment='E03',purpose='RQ2 conjunction',models='M07 vs M05; M06 vs M01 supportive',endpoint='FPR_bg superiority AND IoU noninferiority'),dict(experiment='E04',purpose='Factorial ablation',models='M01 M05 M06 M07',endpoint='CAFR ESBS effects; interaction exploratory'),dict(experiment='E05',purpose='Specificity against controls',models='M05 vs M10; M07 vs M08 M09',endpoint='IoU and FPR_bg; subgroup effect')]
 write(P/'EVALUATION_MATRIX_V14.csv',ev)
 gates=read(P/'GATE_STATUS.csv');updates={'RQ2_SCOPE_AMENDMENT':('PASS_PI_APPROVAL','PI approved positive valid-background FPR with IoU noninferiority 2026-12-15'),'RQ2':('HOLD','Negative-image prerequisite removed; zero approved positive masks at V13; margin and design pending'),'RQ2_MARGIN':('PENDING_PI','Proposed absolute IoU delta 0.02 from V1; not yet approved'),'MC2_ALIGNMENT':('PASS_SCOPE','ESBS applied on verified background of positive images; novelty not established'),'FEASIBILITY_RECOVERY':('HOLD','RQ2 scope approved; independent GT, adequacy, artifact and license gates unresolved'),'EXPERIMENTAL_DESIGN_FREEZE':('HOLD','V14 draft; final margin, grouping, tuning, code and PI H09 pending'),'TRAINING':('HOLD','No scientific release'),'METRIC_REFERENCE_TEST':('PASS','Synthetic metric and selector tests only')}
 gates=[g for g in gates if g['gate'] not in updates]+[dict(gate=k,status=v[0],reason=v[1]) for k,v in updates.items()]
 write(P/'GATE_STATUS.csv',gates)
 write(RES/'RQ_VERDICT.csv',[dict(rq='RQ1',status='NOT_TESTED',evidence='',reason='Training HOLD'),dict(rq='RQ2',status='NOT_TESTED',evidence='',reason='Revised positive-background endpoint; training HOLD')])
 (P/'PI_RQ2_APPROVAL_V14.md').write_text('2026-12-15 | PI explicitly approved revised RQ2: false positives on validated positive-image background with IoU noninferiority; adjust MC2 and experiment design, no new data or architecture. Margin 0.02 and design freeze not separately approved. No training authorization. Prior version preserved.\n',encoding='utf-8')
 (P/'ACTIVE_EXPERIMENT_PROTOCOL.txt').write_text('EXPERIMENT_PROTOCOL_V14.md\nStatus: DRAFT / TRAINING HOLD\n',encoding='utf-8')
 (P/'METRIC_REFERENCE_TEST_V14.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 for f in ['RUN_MATRIX.csv','RQ_TRACEABILITY.csv','GATE_STATUS.csv']:shutil.copy2(P/f,P/(Path(f).stem+'_V14.csv'))
 artifacts=[protocol,P/'PI_RQ2_APPROVAL_V14.md',P/'RUN_MATRIX_V14.csv',P/'RQ_TRACEABILITY_V14.csv',P/'GATE_STATUS_V14.csv',P/'EVALUATION_MATRIX_V14.csv',P/'METRIC_REFERENCE_TEST_V14.json',Path(__file__),RES/'RQ_VERDICT.csv']
 write(P/'EVIDENCE_HASHES_V14.csv',[dict(file=str(f.relative_to(R)),sha256=sha(f)) for f in artifacts])
 print(json.dumps(dict(result=result,planned_configurations=len(models),planned_fits_per_outer_split=len(runs),rq_traceability=len(trace),evaluation_rows=len(ev),gate_status='HOLD',evidence_hashes=len(artifacts)),indent=2))
