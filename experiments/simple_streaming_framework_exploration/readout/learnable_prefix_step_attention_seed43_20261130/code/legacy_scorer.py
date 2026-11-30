"""A2 readout alternatives; full causal Step histories, original three-class likelihood."""
import torch
from torch import nn
from torch.nn import functional as F

class SafeBatchNorm(nn.BatchNorm1d):
    def forward(self,x):
        # The original scorer's BN is retained; a singleton cannot estimate batch variance.
        if self.training and len(x)==1:
            return F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,
                                training=False,momentum=self.momentum,eps=self.eps)
        return super().forward(x)

def scorer(width):
    # Same token scorer architecture as existing Step-only learnable aggregation.
    return nn.Sequential(nn.Linear(width,256),SafeBatchNorm(256),nn.ReLU(),
                         nn.Dropout(.3),nn.Linear(256,1))

