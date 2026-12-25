"""Geometry-first matched completion experiment. Requires existing V65B.
Uses uncompressed historical projection, not a bounded persistent codec.
No test access; frozen backbone provides context, not the primary forecast.
"""
import torch
from torch import nn
import torch.nn.functional as F
import dwd_v65b as v
import inspect

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(7,32,3,padding=1),nn.ReLU(),
            nn.Conv2d(32,32,3,padding=2,dilation=2),nn.ReLU(),
            nn.Conv2d(32,32,3,padding=4,dilation=4),nn.ReLU(),nn.Conv2d(32,2,1))
        nn.init.normal_(self.net[-1].weight,std=.01)
        nn.init.constant_(self.net[-1].bias,-2.)
    def forward(self,z,p,arm):
        raw,corr=p[:,0:1],p[:,1:2]
        x,y={'raw':(raw,raw),'corrected':(corr,corr),'dual':(raw,corr)}[arm]
        prior=y
        # Local support at 5, 10 and 20 cm (Chebyshev distance).
        features=torch.cat([x,y,F.max_pool2d(prior,3,1,1),
            F.max_pool2d(prior,5,1,2),F.max_pool2d(prior,9,1,4),
            z[:,:1].clamp(-12,12)/6,z[:,1:2].clamp(-12,12)/6],1)
        remove,add=self.net(features).chunk(2,dim=1)
        # Separate removal and completion probabilities. Geometry is the
        # primary hypothesis; the frozen neural logits are context only.
        prob=prior*(1-remove.sigmoid())+(1-prior)*add.sigmoid()
        logits=torch.logit(prob.clamp(1e-5,1-1e-5))
        return torch.cat([logits,z[:,1:]],1)

def self_test():
    torch.manual_seed(66)
    net=Head(); z=torch.randn(2,2,32,32); p=torch.zeros(2,2,32,32)
    p[:,0,:,12]=1;p[:,1,:,13]=1
    for arm in v.ARMS:
        net.zero_grad(); out=net(z,p,arm)
        assert out.shape==z.shape and torch.isfinite(out).all()
        F.binary_cross_entropy_with_logits(out[:,:1],p[:,1:2]).backward()
        assert net.net[0].weight.grad.norm()>0
    assert not torch.equal(net(z,p,'raw'),net(z,p,'corrected'))
    print('Synthetic forward, geometry sensitivity and gradient checks passed.')

if __name__=='__main__':
    self_test()
    # Reuse the verified data preparation, matched training and integrity
    # checks. Guard exact source edits rather than silently changing behavior.
    source=inspect.getsource(v.main)
    edits=[("'v65b_'+", "'v66a_'+"),
      ("primary='dual vs raw 2s historical Dice'", "primary='dual vs raw 2s historical Dice',architecture='geometry-first add/remove'"),
      ("predictions.update({k:n(z,p,k)[:,0].cpu().numpy()>=.5 for k,n in nets.items()})", "predictions.update({k:n(z,p,k)[:,0].cpu().numpy()>=0. for k,n in nets.items()})\n                predictions.update({'projected_raw':p[:,0].cpu().numpy()>0,'projected_corrected':p[:,1].cpu().numpy()>0})"),
      ("('raw','calibrated')]:", "('raw','calibrated'),('dual','projected_corrected'),('corrected','projected_corrected'),('projected_corrected','projected_raw')]:")]
    for old,new in edits:
        if source.count(old)!=1: raise RuntimeError('V65B source mismatch: '+old)
        source=source.replace(old,new)
    v.Head=Head
    exec(compile(source,'<v66a_matched_runner>','exec'),v.__dict__)
    v.main()
