"""V65B diagnostic wrapper. Run beside original dwd_v65b.py."""
import sys
import torch
import dwd_v65b as v

Original = v.Head
class DiagnosticHead(Original):
    def __init__(self):
        super().__init__()
        # Small nonzero initialization allows first-step encoder gradients.
        torch.nn.init.normal_(self.net[-1].weight, std=0.001)
        self.calls = 0
        self.initial = [p.detach().clone() for p in self.parameters()]
        self.net[0].weight.register_hook(self.gradient)
    def gradient(self, grad):
        if self.calls <= 4:
            print('Encoder gradient norm:', grad.norm().item(), flush=True)
        if not torch.isfinite(grad).all():
            raise RuntimeError('Nonfinite encoder gradient')
        return grad
    def forward(self,z,p,arm):
        out=super().forward(z,p,arm)
        if self.calls < 4:
            with torch.no_grad():
                diff=(p[:,0]!=p[:,1]).float().mean().item()
                delta=(out[:,0]-z[:,0]).abs().mean().item()
                change=sum((q-r.to(q.device)).square().sum().item() for q,r in zip(self.parameters(),self.initial))**0.5
                print(f'{arm}: input_difference={diff:.8f} residual={delta:.8f} weight_change={change:.8f}',flush=True)
                if diff == 0:
                    print('WARNING: raw and corrected geometry identical in this batch',flush=True)
        self.calls+=1
        return out

if __name__=='__main__':
    # Install hooks after deepcopy: PyTorch parameter hooks are not copied.
    import copy
    original_copy=copy.deepcopy
    def audited_copy(obj,*args,**kwargs):
        result=original_copy(obj,*args,**kwargs)
        if isinstance(result,DiagnosticHead):
            result.net[0].weight.register_hook(result.gradient)
        return result
    v.Head=DiagnosticHead
    v.copy.deepcopy=audited_copy
    v.main()
