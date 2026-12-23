"""Local, tensor-only overrides for the fixed DreamShaper component layouts."""
from pathlib import Path


def validate_tensor(data, name, shape, path):
    entry = data.get_slice(name)
    if entry.get_dtype() not in ("F16", "BF16", "F32"):
        raise ValueError(f"{path}: {name} must be FP16, BF16 or FP32")
    if tuple(entry.get_shape()) != tuple(shape):
        raise ValueError(f"{path}: {name} must have shape {tuple(shape)}")


def weight_file(path):
    # Check the named file, not the extensionless backing blob in an HF cache.
    p = Path(path).expanduser()
    if p.suffix.lower() != ".safetensors" or not p.is_file():
        raise ValueError(f"Expected an existing .safetensors file: {p}")
    return p


def load_component(model, path):
    """Validate every key, dtype and shape before attaching any mapped tensor."""
    from safetensors import safe_open
    expected = model.state_dict()
    with safe_open(str(weight_file(path)), framework="pt", device="cpu") as data:
        names = set(data.keys())
        missing, extra = expected.keys() - names, names - expected.keys()
        if missing or extra:
            raise ValueError(f"{path}: expected a full {type(model).__name__} checkpoint. "
                             f"Missing {sorted(missing)[:3]}, unexpected {sorted(extra)[:3]}")
        for name, tensor in expected.items():
            validate_tensor(data, name, tensor.shape, path)
        return {name: data.get_tensor(name) for name in expected}
