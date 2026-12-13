import torch


def load_weights(model, checkpoint, prefer_ema=True):
    state = checkpoint
    if prefer_ema and checkpoint.get("ema") is not None:
        state = checkpoint["ema"]
    for key in ("model", "state_dict", "module"):
        if key in state:
            state = state[key]
    weights = {}
    for name, tensor in state.items():
        while name.startswith(("module.", "_orig_mod.", "model.")):
            name = name.split(".", 1)[1]
        if name in weights:
            raise ValueError(f"Duplicate checkpoint key {name}")
        weights[name] = tensor
    expected = model.state_dict()
    missing = expected.keys() - weights.keys()
    if missing:
        raise RuntimeError(f"Missing weights {sorted(missing)}")
    model.load_state_dict(weights, strict=True)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu")
