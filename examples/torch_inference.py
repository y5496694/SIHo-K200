"""Exercise common CUDA and Vulkan device arguments with the same network."""
import sys
import torch

device = sys.argv[1] if len(sys.argv)>1 else "cuda"
torch.manual_seed(42)
model = torch.nn.Sequential(torch.nn.Linear(1024, 768), torch.nn.GELU(), torch.nn.Linear(768, 512)).eval()
if device == "cuda":
    model.cuda()
else:
    model.to(torch.device(device))
x = torch.randn(256, 1024, device=device)
y = model(x.to(device))
assert tuple(y.shape) == (256, 512) and y.isfinite().all()
print(f"Output shape {tuple(y.shape)}, sample {y[0,:3].tolist()}")
