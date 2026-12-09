"""
CPU smoke tests. They use tiny stub encoders, so no model weights are
downloaded and no GPU is needed:  pytest -q
"""
import types

import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.dataset import ClosedDataset, split_by_image
from src.models import MedVQALite
from src.utils import wilson_interval

DIM = 768


class StubViT(nn.Module):
    def forward(self, pixel_values):
        b = pixel_values.shape[0]
        g = torch.Generator().manual_seed(0)
        return types.SimpleNamespace(last_hidden_state=torch.randn(b, 5, DIM, generator=g))


class StubText(nn.Module):
    """Embeds token ids but (like a real encoder's output at pad positions) is
    NOT forced to be identical for different pad ids."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(100, DIM)

    def forward(self, input_ids, attention_mask):
        return types.SimpleNamespace(last_hidden_state=self.emb(input_ids))


def make_model(**kw):
    torch.manual_seed(0)
    return MedVQALite(StubViT(), StubText(), **kw).eval()


def batch():
    pixel_values = torch.zeros(2, 3, 8, 8)
    input_ids = torch.tensor([[1, 2, 3, 0, 0, 0], [4, 5, 0, 0, 0, 0]])
    mask = (input_ids != 0).long()
    return pixel_values, input_ids, mask


def test_forward_shapes():
    out = make_model()(*batch())
    logit, alpha, beta = out
    assert logit.shape == (2, 1)
    assert alpha.shape == beta.shape == (2, 1)


def test_padding_tokens_do_not_affect_output():
    model = make_model()
    pv, ids, mask = batch()
    ids_other_pad = ids.clone()
    ids_other_pad[mask == 0] = 77  # different content at padded positions only
    with torch.no_grad():
        a = model(pv, ids, mask)[0]
        b = model(pv, ids_other_pad, mask)[0]
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("ablate", ["no_image", "no_text"])
def test_ablations_run(ablate):
    logit, _, _ = make_model(ablate=ablate)(*batch())
    assert logit.shape == (2, 1)


def test_bad_ablation_rejected():
    with pytest.raises(ValueError):
        make_model(ablate="nope")


def test_wilson_interval_matches_reported_baseline():
    lo, hi = wilson_interval(168, 251)  # the 66.93% VQA-RAD closed result
    assert 0.60 < lo < 0.62 and 0.72 < hi < 0.74


def _sample(color, answer):
    return {"image": Image.new("RGB", (4, 4), color), "question": "q", "answer": answer}


def test_split_by_image_has_no_image_overlap():
    colors = [(i * 10, 0, 0) for i in range(20)]
    samples = [_sample(c, a) for c in colors for a in ("yes", "no")]  # 2 Qs / image
    ds = ClosedDataset(None, None, None, samples=samples)
    train, val = split_by_image(ds, val_fraction=0.2, seed=0)
    key = lambda s: s["image"].tobytes()
    assert not {key(s) for s in train.samples} & {key(s) for s in val.samples}
    assert len(train) + len(val) == len(samples)
    assert len(val) > 0
