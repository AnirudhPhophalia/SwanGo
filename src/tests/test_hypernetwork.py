import torch

from src.model.hypernetwork import HyperNetwork

hyper = HyperNetwork()

dummy = torch.randn(
    2,
    3584
)

outputs = hyper(dummy)

for k,v in outputs.items():
    print(k,v.shape)