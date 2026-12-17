"""MobileNetV2-191H-inspired ECCA development reconstruction.
Not an exact implementation of the 191-layer author graph. Decoder channels,
skip paths and binary logits are explicit reconstruction choices.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2
from bcr_ecca_v15_policy import configure_image_stats

def conv(a,b):
 return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU6())
class MobileECCA(nn.Module):
 def __init__(self):
  super().__init__()
  # Standard MobileNetV2 inverted-residual stages; omit classification expansion.
  self.encoder=mobilenet_v2(weights=None).features[:18]
  self.refine=conv(320,256)
  self.pool=nn.MaxPool2d(2)
  self.gate=nn.Conv2d(257,256,1)
  self.res=nn.Conv2d(257,256,1)
  widths=[256,160,96,48,32,16,16]
  skips=[256,96,32,24,16,0]
  self.up=nn.ModuleList([nn.ConvTranspose2d(a,b,2,stride=2) for a,b in zip(widths[:-1],widths[1:])])
  self.decoder=nn.ModuleList([conv(b+c,b) for b,c in zip(widths[1:],skips)])
  self.head=nn.Conv2d(16,1,1)
 def forward(self,x,e=None):
  assert e is not None and x.shape[-2:]==(512,512)
  saved=[]
  for i,b in enumerate(self.encoder):
   x=b(x)
   if i in (1,3,6,13):saved.append(x)
  x=self.refine(x);saved.append(x);x=self.pool(x)
  # Original ECCA CAFR, not failed R005 area pooling.
  c=F.interpolate(e,size=x.shape[-2:],mode='bilinear',align_corners=False)
  v=torch.cat([x,c],1);x=x+.25*torch.sigmoid(self.gate(v))*self.res(v)*c
  for i,(up,dec) in enumerate(zip(self.up,self.decoder)):
   x=up(x)
   if i<5:x=torch.cat([x,saved[-1-i]],1)
   x=dec(x)
  return self.head(x)
def make_model(refine=True):
 if not refine:raise ValueError('M11 only')
 return configure_image_stats(MobileECCA())
