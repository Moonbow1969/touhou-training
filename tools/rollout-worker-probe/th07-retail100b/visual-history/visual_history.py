"""Causal token state for one original-camera policy stream."""
import torch

LAGS=(4,12,24)

class VisualHistory:
    def __init__(self,model):
        self.model=model
        self.tokens={}
        self.last_tick=None
        self.last_image=None
        self.last_index=None

    def forward(self,index,tick,image):
        if self.last_tick is not None and tick<=self.last_tick:
            self.tokens.clear()
            self.last_image=None
            self.last_index=None
        delta_index=self.last_index if self.last_image is not None and self.last_tick==tick-4 else -1
        delta=(image-self.last_image).abs() if delta_index!=-1 else torch.zeros_like(image)
        camera=torch.stack((image,delta))[None]
        past=torch.zeros((1,3,128),dtype=image.dtype)
        present=torch.zeros((1,3),dtype=torch.bool)
        indices=[-1,-1,-1]
        for j,lag in enumerate(LAGS):
            prior=self.tokens.get(tick-lag)
            if prior is not None:
                indices[j],feature=prior
                past[0,j].copy_(feature)
                present[0,j]=True
        output=self.model(camera,past,present)
        token=output[5][0]
        self.tokens={t:v for t,v in self.tokens.items() if t>tick-24}
        self.tokens[tick]=(index,token)
        self.last_tick,self.last_image,self.last_index=tick,image,index
        return output,indices,delta_index

