"""ECCA BCR V15: consistent single-image normalization, no topology/loss change.
Research amendment candidate; use same policy on every comparator.
"""
import torch
from ecca_v14_draft import UNet
def _single_image(module,args):
 if not args or args[0].ndim!=4 or args[0].shape[0]!=1:
  raise ValueError('BCR normalization requires batch_size=1, independent per-image statistics')
def configure_image_stats(model):
 for m in model.modules():
  if isinstance(m,torch.nn.BatchNorm2d):
   m.track_running_stats=False
   m.running_mean=None
   m.running_var=None
   m.num_batches_tracked=None
 model.register_forward_pre_hook(_single_image)
 return model
def make_model(refine=False):
 return configure_image_stats(UNet(refine))
