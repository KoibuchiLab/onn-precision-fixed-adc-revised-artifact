"""Shared data/provenance helpers for the phase-compiled in-house extension."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[2] / "inhouse_resnet_revision"

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, value):
    def clean(x):
        if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)): return [clean(v) for v in x]
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): x = float(x)
        if isinstance(x, Path): return str(x)
        if isinstance(x, float) and not math.isfinite(x): return None
        return x
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

def load_model(name, checkpoint=None):
    source = ROOT / 'assets/resnet.py'
    spec = importlib.util.spec_from_file_location('pinned_resnet_inhouse', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = getattr(module, 'cifar10_' + name)(pretrained=False).eval()
    checkpoint = Path(checkpoint) if checkpoint else ROOT / 'assets' / {
        'resnet20': 'cifar10_resnet20-4118986f.pt',
        'resnet56': 'cifar10_resnet56-187c023a.pt'}[name]
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return model, checkpoint

def load_images(root, train, limit):
    dataset = CIFAR10(root=str(root), train=train, download=False)
    if limit < 1 or limit > len(dataset): raise ValueError('invalid image count')
    images = torch.from_numpy(np.asarray(dataset.data[:limit]).copy()).permute(0,3,1,2).float().div_(255)
    labels = torch.tensor(dataset.targets[:limit], dtype=torch.long)
    mean = torch.tensor([.4914, .4822, .4465]).view(1,3,1,1)
    std = torch.tensor([.2023, .1994, .2010]).view(1,3,1,1)
    return (images - mean).div_(std).contiguous(), labels
