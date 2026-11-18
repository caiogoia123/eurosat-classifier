import torch

m = torch.tensor([[8,2], [3,27]])
print(m)
total = m.sum(dim=1)
print(total.unsqueeze(1))

print(m / total.unsqueeze(1))