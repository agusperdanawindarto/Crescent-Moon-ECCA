from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'02_CODE'))
import torch
from mobile_ecca_matched_ablation_v18 import make_model
from ecca_v14_draft import evidence, loss
torch.set_num_threads(2)
torch.manual_seed(42)
x=torch.rand(1,3,512,512)
field=torch.ones(1,1,512,512)
y=torch.zeros_like(field,dtype=torch.long)
y[:,:,100:110,120:150]=1
e=evidence(x,field)
for refine,kind in [(False,'NONE'),(True,'NONE'),(False,'ESBS'),(True,'ESBS'),(False,'HNBS'),(True,'HNBS')]:
    m=make_model(refine)
    m.eval()
    with torch.no_grad():
        z=m(x,e if refine else None)
        value,_,_=loss(z,y,e,kind)
    assert z.shape==field.shape and torch.isfinite(z).all() and torch.isfinite(value)
    print('PASS',refine,kind,float(value))
