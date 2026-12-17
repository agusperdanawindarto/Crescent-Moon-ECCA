"""ECCA V14 draft implementation, technical tests only. No training entrypoint."""
from pathlib import Path
import csv,json,hashlib,collections,sys,shutil,time
import cv2,numpy as np,torch
from torch import nn
import torch.nn.functional as F
R=Path(__file__).resolve().parent.parent;P=R/'00_PROTOCOL';A=P/'V43_GT_ACCEPTANCE_06';O=P/'V43_CODE_IMPLEMENTATION_10'
from rq2_alignment_v14 import selected,metrics,checks
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wr(p,rs):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def shift(x,dy,dx):
 h,w=x.shape[-2:];z=F.pad(x,(max(-dx,0),max(dx,0),max(-dy,0),max(dy,0)))
 y=max(dy,0);j=max(dx,0);return z[...,y:y+h,j:j+w]
@torch.no_grad()
def evidence(x,field,ridge=False):
 # DRAFT discretization: 4 orientations, two offsets, 3 tangent samples.
 # Input-only observation field; robust range excludes padding/artifacts.
 I=(.299*x[:,0:1]+.587*x[:,1:2]+.114*x[:,2:3]);valid=field.bool()
 dyn=torch.stack([(torch.quantile(v,.95)-torch.quantile(v,.05)) if v.numel() else I.new_tensor(0.) for v in [I[b][valid[b]] for b in range(len(I))]]).reshape(-1,1,1,1)
 out=torch.zeros_like(I)
 for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
  ty,tx=-dx,dy
  for dist in (2,4):
   c=[shift(I,t*ty,t*tx) for t in (-1,0,1)]
   l=[shift(I,t*ty-dist*dy,t*tx-dist*dx) for t in (-1,0,1)]
   r=[shift(I,t*ty+dist*dy,t*tx+dist*dx) for t in (-1,0,1)]
   ok=valid.clone()
   for k in (-1,0,1):
    for off in (-dist,0,dist):ok &= shift(field,k*ty+off*dy,k*tx+off*dx).bool()
   C,L,H=[torch.stack(z).mean(0) for z in (c,l,r)]
   fl=torch.stack(l+r);med=fl.median(0).values;mad=(fl-med).abs().median(0).values
   den=1.4826*mad+.001*dyn
   num=C-(L+H)/2 if ridge else torch.minimum(C-L,C-H)
   z=torch.where(ok&(den>0),torch.tanh(torch.clamp_min(num,0)/den.clamp_min(1e-12)),0.)
   # Require adjacent tangent support, no arc completion.
   z=torch.minimum(z,torch.minimum(shift(z,ty,tx),shift(z,-ty,-tx)))
   out=torch.maximum(out,z)
 return out.detach()
class Block(nn.Sequential):
 def __init__(self,a,b):
  super().__init__(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU())
class UNet(nn.Module):
 def __init__(self,refine=False):
  super().__init__();w=[16,32,64,128,256];self.refine=refine
  self.enc=nn.ModuleList([Block(a,b) for a,b in zip([3]+w[:-1],w)])
  self.up=nn.ModuleList([nn.ConvTranspose2d(a,b,2,stride=2) for a,b in zip(w[:0:-1],w[-2::-1])])
  self.dec=nn.ModuleList([Block(2*b,b) for b in w[-2::-1]])
  self.head=nn.Conv2d(w[0],1,1)
  if refine:
   self.gate=nn.Conv2d(w[-1]+1,w[-1],1);self.res=nn.Conv2d(w[-1]+1,w[-1],1)
 def forward(self,x,e=None):
  skips=[]
  for b in self.enc[:-1]:x=b(x);skips.append(x);x=F.max_pool2d(x,2)
  x=self.enc[-1](x)
  if self.refine:
   assert e is not None
   c=F.interpolate(e,size=x.shape[-2:],mode='bilinear',align_corners=False);v=torch.cat([x,c],1)
   x=x+.25*torch.sigmoid(self.gate(v))*self.res(v)*c
  for u,d,s in zip(self.up,self.dec,reversed(skips)):x=d(torch.cat([u(x),s],1))
  return self.head(x)
def aux_loss(z,y,e,kind='ESBS',seed=42):
 # Per-image exact V14 reference selector; no gradients through indices/evidence.
 losses=[];ids=[]
 for i in range(z.shape[0]):
  flat=z[i].reshape(-1);p=flat.detach().sigmoid().cpu().numpy()
  idx=selected(p,e[i].detach().cpu().numpy(),y[i].detach().cpu().numpy(),kind=kind,seed=seed+i)
  ids.append(idx)
  losses.append(F.softplus(flat[torch.as_tensor(idx,device=z.device,dtype=torch.long)]).mean() if len(idx) else flat.sum()*0)
 return torch.stack(losses).mean(),ids
def loss(z,y,e=None,kind='NONE'):
 valid=y!=255;fg=y==1;p=z.sigmoid()
 assert valid.any() and fg.any()
 bce=F.binary_cross_entropy_with_logits(z[valid],fg[valid].float())
 dice=1-(2*(p*fg).sum()+1e-6)/((p*valid).sum()+fg.sum()+1e-6)
 base=bce+dice
 if kind=='NONE':return base,[],base
 extra,ids=aux_loss(z,y,e,kind)
 return base+.01*extra,ids,base
MODELS={'M01':(False,'NONE'),'M05':(True,'NONE'),'M06':(False,'ESBS'),'M07':(True,'ESBS'),'M08':(True,'HNBS'),'M09':(True,'RANDOM'),'M10':(True,'NONE')}
def prep(r,n=256):
 im=cv2.cvtColor(cv2.imread(r['source']),cv2.COLOR_BGR2RGB);m=cv2.imread(r['pi_mask'],-1);field=cv2.imread(r['field_mask'],-1)
 assert im.shape[:2]==m.shape==field.shape
 h,w=m.shape;s=n/max(h,w);ww,hh=round(w*s),round(h*s);im[field==0]=0
 x=np.zeros((n,n,3),np.uint8);y=np.full((n,n),255,np.uint8);v=np.zeros((n,n),np.uint8)
 x[:hh,:ww]=cv2.resize(im,(ww,hh),interpolation=cv2.INTER_AREA);y[:hh,:ww]=cv2.resize(m,(ww,hh),interpolation=cv2.INTER_NEAREST);v[:hh,:ww]=cv2.resize(field,(ww,hh),interpolation=cv2.INTER_NEAREST)
 y[v==0]=255;x[v==0]=0
 assert (y==1).any() and (y==0).any()
 return torch.from_numpy(x).permute(2,0,1)[None].float()/255,torch.from_numpy(y)[None,None].long(),torch.from_numpy(v)[None,None].float()
def main():
 O.mkdir(exist_ok=True);torch.set_num_threads(2);torch.manual_seed(42);t=time.perf_counter()
 q=rd(A/'review_queue_65.csv');rec={x['image_id']:x for x in rd(A/'DISAGREEMENT_REVIEW_09'/'PI_AI_RECONCILIATION_65.csv')};assert len(q)==len(rec)==65
 rows=[]
 for a in q:
  r=rec[a['image_id']];j=json.loads(Path(r['pi_record']).read_text(encoding='utf-8'))
  assert sha(a['source'])==a['source_sha256']==j['source_sha256'] and sha(r['pi_mask'])==r['pi_mask_sha256']==j['mask_sha256'] and sha(a['field_mask'])==a['field_sha256']
  assert j['classification']=='POSITIVE'
  rows.append(dict(image_id=a['image_id'],video_id=a['video_id'],period=a['period'],source=a['source'],source_sha256=a['source_sha256'],pi_mask=r['pi_mask'],pi_mask_sha256=r['pi_mask_sha256'],field_mask=a['field_mask'],field_sha256=a['field_sha256'],role='HOLD_AMBIGUOUS' if r['ai_reassessment']=='HOLD_AMBIGUOUS' else 'PI_ASSISTED_PROVISIONAL',independent='NO',training_release='NO',test_release='NO'))
 wr(O/'provisional_pi_manifest_65.csv',rows);assert sum(r['role']=='PI_ASSISTED_PROVISIONAL' for r in rows)==63
 # Unit tests, no fitting, no optimizer or checkpoint. Actual PI-assisted images.
 tests=[];core=['V09_F00265','V10_F00276','V03_F00256','V12_F00243'];by={r['image_id']:r for r in rows}
 for i in core:
  x,y,f=prep(by[i]);e=evidence(x,f);assert torch.isfinite(e).all() and e.min()>=0 and e.max()<=1
  e2=evidence(x*1.7+.12,f);err=(e-e2).abs().max().item()
  tests.append(dict(image_id=i,foreground=int((y==1).sum()),evidence_finite='PASS',affine_max_abs_diff=err,affine_check='PASS' if err<.002 else 'REVISE_NUMERIC',scope='DRAFT_TECHNICAL'))
 wr(O/'evidence_checks_4.csv',tests)
 x,y,f=prep(by[core[0]]);e=evidence(x,f);er=evidence(x,f,True)
 # Empty eligible set differentiable zero; ignored targets cannot contribute to selector.
 zz=torch.full((1,1,4,4),-10.,requires_grad=True);yy=torch.full_like(zz,255,dtype=torch.long);v,ids=aux_loss(zz,yy,zz.detach(),'ESBS');v.backward();assert v.item()==0 and zz.grad.abs().sum()==0 and len(ids[0])==0
 results=[]
 for model,(ref,kind) in MODELS.items():
  torch.manual_seed(42);net=UNet(ref);net.eval();z=net(x,er if model=='M10' else e if ref else None);assert z.shape==y.shape and torch.isfinite(z).all()
  v,ids,base=loss(z,y,e,kind);assert torch.isfinite(v);v.backward()
  assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
  n=sum(len(a) for a in ids);assert all((y[i].numpy().reshape(-1)[a]==0).all() for i,a in enumerate(ids))
  results.append(dict(model_id=model,params=sum(p.numel() for p in net.parameters()),forward='PASS',loss_finite='PASS',gradient_finite='PASS',selected_background=n,scope='UNTRAINED_TECHNICAL_NO_OPTIMIZER'))
  del net,z,v,base
 wr(O/'model_smoke_7.csv',results)
 assert len({r['params'] for r in results if r['model_id'] in ('M05','M07','M08','M09','M10')})==1
 assert len({r['selected_background'] for r in results if r['model_id'] in ('M07','M08','M09')})==1
 summary=dict(pi_assisted_candidates=63,held_ambiguous=2,independent_ground_truth=0,evidence_checks=len(tests),model_checks=len(results),actual_fits=0,optimizer_steps=0,torch_version=torch.__version__,device='CPU',resolution_smoke=256,elapsed_s=round(time.perf_counter()-t,2),reference_checks=checks(),status='DRAFT_TECHNICAL_ONLY',training='HOLD')
 (O/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 (O/'IMPLEMENTATION_NOTES.md').write_text('V4.3 implementation draft, V14 preserved. Seven matched U-Net configurations implemented. Choices not frozen: widths 16/32/64/128/256, bottleneck refinement with gated residual multiplied by evidence and alpha .25; directional 4 orientations, offsets 2/4, 3 tangent samples, robust field q95-q05, flank MAD, tangent minimum; conventional ridge same topology with symmetric mean contrast. Smoke 256 only, candidate final resolution 512 remains. V14 exact NumPy selection called on detached probabilities; differentiable BCE on selected logits. No optimizer steps, no model predictions reported as science, no test split, no training. M02/M03/M04 and full training runner not implemented here. 63 PI-assisted provisional candidates, 2 excluded; no independent GT. No new proposed architecture or dataset; choices require formula/design review before freeze. CPU runtime not a performance benchmark.\n',encoding='utf-8')
 gate=P/'GATE_STATUS.csv';bak=P/'GATE_STATUS_PRE_CODE10.csv'
 if not bak.exists():shutil.copy2(gate,bak)
 gs=[r for r in rd(gate) if r['gate']!='ECCA_CODE_DRAFT']+[dict(gate='ECCA_CODE_DRAFT',status='PASS_TECHNICAL_ONLY',reason='7 matched configurations forward/loss/gradient tested, no optimizer; design not frozen')]
 wr(gate,gs)
 wr(O/'EVIDENCE_HASHES.csv',[dict(file=str(p.relative_to(R)),sha256=sha(p)) for p in sorted(list(O.glob('*'))+[Path(__file__)]) if p.is_file() and p.name!='EVIDENCE_HASHES.csv'])
 print(json.dumps(summary,indent=2));print(json.dumps(results,indent=2))
if __name__=='__main__':main()
