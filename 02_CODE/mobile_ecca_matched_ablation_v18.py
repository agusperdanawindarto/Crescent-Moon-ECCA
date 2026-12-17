"""Matched MobileNetV2 reconstruction ablation; original M11 retained frozen."""
import torch
from torch.nn import functional as F
from mobile191h_inspired_ecca_v17 import MobileECCA
from bcr_ecca_v15_policy import configure_image_stats
class MobileWithoutCAFR(MobileECCA):
 def __init__(self):
  super().__init__()
  # Construct original first to preserve RNG and identical shared initial tensors.
  del self.gate,self.res
 def forward(self,x,e=None):
  assert x.shape[-2:]==(512,512)
  saved=[]
  for i,b in enumerate(self.encoder):
   x=b(x)
   if i in (1,3,6,13):saved.append(x)
  x=self.refine(x);saved.append(x);x=self.pool(x)
  for i,(up,dec) in enumerate(zip(self.up,self.decoder)):
   x=up(x)
   if i<5:x=torch.cat([x,saved[-1-i]],1)
   x=dec(x)
  return self.head(x)
def make_model(refine=False):
 return configure_image_stats(MobileECCA() if refine else MobileWithoutCAFR())
