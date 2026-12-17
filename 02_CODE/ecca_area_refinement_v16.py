from torch.nn import functional as F
from ecca_v14_draft import UNet
from bcr_ecca_v15_policy import configure_image_stats
class ECCARefined(UNet):
 def __init__(self):super().__init__(True)
 def forward(self,x,e=None):
  skips=[]
  for b in self.enc[:-1]:x=b(x);skips.append(x);x=F.max_pool2d(x,2)
  x=self.enc[-1](x)
  assert e is not None
  c=F.adaptive_avg_pool2d(e,x.shape[-2:]);v=__import__('torch').cat([x,c],1)
  x=x+.25*__import__('torch').sigmoid(self.gate(v))*self.res(v)*c
  for u,d,s in zip(self.up,self.dec,reversed(skips)):x=d(__import__('torch').cat([u(x),s],1))
  return self.head(x)
def make_model(refine=True):
 if not refine:raise ValueError('M07 only')
 return configure_image_stats(ECCARefined())
