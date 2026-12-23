import torch

from ..contracts import Capabilities
from .base import Batch, CaptureSpec, load_weights

SITES = {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512, "avgpool": 512}


def configure(m):
    if (
        set(m) - {"adapter", "num_classes", "preprocess"}
        or type(m["num_classes"]) is not int
        or m["num_classes"] < 1
    ):
        raise ValueError("invalid resnet18 configuration")
    p = m["preprocess"]
    if (
        set(p) != {"resize", "normalization"}
        or p["resize"] < 1
        or p["normalization"] not in ("imagenet", "none")
    ):
        raise ValueError("invalid preprocessing")
    return Capabilities(
        ("image",),
        "class_logits",
        None,
        {k: ("spatial_mean",) for k in SITES},
    )


class ResNet(torch.nn.Module):
    def __init__(self, root, c):
        super().__init__()
        from torchvision import transforms as T
        from torchvision.models import resnet18

        m = c["model"]
        p = m["preprocess"]
        self.model = (
            resnet18(weights=None, num_classes=m["num_classes"])
            .to(c["device"])
            .requires_grad_(False)
        )
        ops = [T.Resize((p["resize"],) * 2), T.ToTensor()]
        if p["normalization"] == "imagenet":
            ops.append(T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
        self.transform = T.Compose(ops)

    def prepare(self, prompts):
        return Batch(
            {
                "x": torch.stack([self.transform(p.image) for p in prompts]).to(
                    self.model.fc.weight.device
                )
            },
            {},
        )

    def forward_prompt(self, batch):
        return self.model(batch.inputs["x"])

    def score_candidates(self, batch, task):
        return self.forward_prompt(batch)[:, list(task.indices)]

    def capture_root(self):
        return self.model

    def capture_sites(self):
        return {
            name: CaptureSpec(
                getattr(self.model, name),
                width,
                "post residual ReLU" if name != "avgpool" else "adaptive average",
                "BCHW",
            )
            for name, width in SITES.items()
        }

    def load_snapshot(self, snapshot):
        self.model.load_state_dict(load_weights(snapshot.path, snapshot.format), strict=True)
