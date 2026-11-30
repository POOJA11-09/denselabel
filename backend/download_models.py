"""Download all model weights once (into HF_HOME / TORCH_HOME), so the app starts fast.

    docker compose exec backend python scripts/download_models.py      (inside Docker)
    python scripts/download_models.py                                  (local)

SAM 3 is gated: request access at https://huggingface.co/facebook/sam3 and put HF_TOKEN in .env.
"""
import os
import sys

token = os.environ.get("HF_TOKEN") or None
ok = True


def step(name, fn):
    global ok
    print(f"- {name} ...", end=" ", flush=True)
    try:
        fn()
        print("ok")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"FAILED: {type(exc).__name__}: {exc}")


def sam2():
    from transformers import Sam2Model, Sam2Processor

    Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny", token=token)
    Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny", token=token)


def sam3():
    from transformers import Sam3Model, Sam3Processor

    Sam3Processor.from_pretrained("facebook/sam3", token=token)
    Sam3Model.from_pretrained("facebook/sam3", token=token)


def maskrcnn():
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)


step("SAM 2.1 hiera-tiny (clicks)", sam2)
step("Mask R-CNN ResNet-50-FPN v2 COCO", maskrcnn)
if token:
    step("SAM 3 (text prompts, gated)", sam3)
else:
    print("- SAM 3 skipped: set HF_TOKEN in .env after your access request was approved")
sys.exit(0 if ok else 1)
