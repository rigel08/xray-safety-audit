import numpy as np
import torch

from src.engine import to_input
from src.gradcam import attention_audit, feature_maps, grad_cam, outside_share
from src.model import XrayNet

CPU = torch.device("cpu")


def small_model():
    torch.manual_seed(0)
    return XrayNet(pretrained=False).eval()


def test_closed_form_matches_autograd_grad_cam():
    model = small_model()
    image = np.random.default_rng(0).integers(0, 256, (1, 128, 128), dtype=np.uint8)
    maps = feature_maps(model, to_input(torch.from_numpy(image))).detach().requires_grad_(True)
    logits = model.head(torch.flatten(model.pool(maps), 1))
    (logits[0, 1] - logits[0, 0]).backward()
    by_gradient = (maps.grad.mean(dim=(2, 3), keepdim=True) * maps).sum(1, keepdim=True).relu()
    by_gradient = torch.nn.functional.interpolate(
        by_gradient, size=(128, 128), mode="bilinear", align_corners=False)[0, 0].detach()
    expected = (by_gradient / by_gradient.sum().clamp(min=1e-12)).numpy()
    assert np.allclose(grad_cam([model], image, CPU)[0], expected, atol=1e-6)


def test_feature_maps_agree_with_the_model_forward_pass():
    model = small_model()
    x = to_input(torch.zeros((1, 128, 128), dtype=torch.uint8))
    with torch.no_grad():
        pooled = torch.flatten(model.pool(feature_maps(model, x)), 1)
        assert torch.allclose(model.classify(pooled), model(x))


def test_outside_share():
    cams = np.zeros((3, 4, 4))
    cams[0, 0, 0] = cams[0, 3, 3] = 0.5
    cams[1, 0, 0] = 1.0
    masks = np.zeros((3, 4, 4), bool)
    masks[:, 0, 0] = True
    share = outside_share(cams, masks)
    assert share[0] == 0.5 and share[1] == 0.0 and np.isnan(share[2])


def test_attention_audit_never_clears_an_unchecked_image():
    assert attention_audit(0.9, 0.7, True, True)[0] == "flag"
    assert attention_audit(0.5, 0.7, True, True)[0] == "clear"
    assert attention_audit(0.1, 0.7, False, False)[0] == "not checked"
    assert attention_audit(0.1, 0.7, True, False)[0] == "not checked"
    assert attention_audit(float("nan"), 0.7, True, True)[0] == "not checked"
