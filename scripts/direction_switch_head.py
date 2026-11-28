"""H1 movement parameterization with one learned hold probability and eight alternative directions."""
import torch
from torch import nn
from torch.nn import functional as F


class DirectionSwitchHead(nn.Module):
    def __init__(self, *, hold_only=False):
        super().__init__()
        self.hold_only = hold_only
        width = 32 if hold_only else 128
        self.hidden=nn.Linear(137,width)
        self.output=nn.Linear(width,1 if hold_only else 9)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,features,logits,previous):
        encoded=F.one_hot(previous,9).to(features.dtype)
        residual=self.output(F.relu(self.hidden(torch.cat((features,encoded),1))))
        prior=previous[:,None]
        slots=torch.arange(8,device=logits.device).expand(logits.shape[0],8)
        changed_directions=slots+(slots>=prior).long()
        others=logits.gather(1,changed_directions)
        hold_logit=logits.gather(1,prior)-torch.logsumexp(others,1,keepdim=True)+residual[:,:1]
        alternatives = others if self.hold_only else others + residual[:,1:]
        choice=F.log_softmax(alternatives,1)+F.logsigmoid(-hold_logit)
        return torch.zeros_like(logits).scatter(1,changed_directions,choice).scatter(1,prior,F.logsigmoid(hold_logit))
