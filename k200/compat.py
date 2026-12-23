"""Local device-argument translation for eager PyTorch inference scripts."""
from torch.overrides import TorchFunctionMode
import torch


def _target(value):
    if not isinstance(value, (str, torch.device, int)) or isinstance(value, bool):
        return False
    if isinstance(value, int):
        idx = value
    else:
        text = str(value)
        if text.split(":", 1)[0] not in ("cuda", "vulkan"):
            return False
        idx = torch.device(text).index
    if idx not in (None, 0):
        raise ValueError("Only logical cuda:0 or vulkan:0 can be mapped. KL1 partitions internally.")
    return True


class MapDevices(TorchFunctionMode):
    """Tensors live on CPU. Only device arguments are rewritten in this thread."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = dict(kwargs or {})
        if func is torch.Tensor.cuda:
            device = args[1] if len(args)>1 else kw.pop("device", None)
            if device is not None and not _target(device):
                raise ValueError(f"unexpected cuda() target {device}")
            kw.pop("non_blocking", None)
            if len(args)>3:
                kw["memory_format"] = args[3]
            return args[0].to(device="cpu", **kw)
        if func is torch.Tensor.to and len(args)>1 and _target(args[1]):
            args = (args[0], torch.device("cpu"), *args[2:])
        if "device" in kw and _target(kw["device"]):
            kw["device"] = torch.device("cpu")
        return func(*args, **kw)
