"""Inference engine (PyTorch ResNet50, fine-tuned end-to-end with train_torch.py)."""
import io, os, threading
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "models", "resnet50_torch.pt")
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def load_image(src) -> Image.Image:
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    return ImageOps.exif_transpose(Image.open(src)).convert("RGB")


def to_tensor(img: Image.Image) -> torch.Tensor:
    """Same pipeline as training/eval: 256px bilinear -> 224 antialiased -> ImageNet norm."""
    a = np.asarray(img.resize((256, 256), Image.BILINEAR))
    x = torch.from_numpy(a).permute(2, 0, 1)[None].to(DEV).float() / 255
    x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
    return (x - MEAN) / STD


def image_quality_warnings(img: Image.Image):
    w = []
    arr = np.asarray(img, dtype="float32")
    if min(img.size) < 128:
        w.append("Image is very small; accuracy may suffer.")
    if (arr.max(axis=2) - arr.min(axis=2)).mean() > 25:
        w.append("Image is strongly coloured. Brain MRI slices are normally greyscale, so this may not be an MRI.")
    return w


class Classifier:
    def __init__(self):
        m = torchvision.models.resnet50()
        m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 4))
        m.load_state_dict(torch.load(WEIGHTS, map_location=DEV))
        self.model = m.to(DEV).eval()
        self.lock = threading.Lock()

    @torch.no_grad()
    def probs(self, x):
        return (self.model(x).softmax(1) + self.model(x.flip(3)).softmax(1))[0].cpu().numpy() / 2  # flip TTA

    def predict(self, img: Image.Image) -> dict:
        x = to_tensor(img)
        with self.lock:
            p = self.probs(x)
        top = int(p.argmax())
        return {"label": CLASS_NAMES[top], "confidence": float(p[top]),
                "probabilities": {c: float(p[i]) for i, c in enumerate(CLASS_NAMES)}}

    def gradcam(self, img: Image.Image, class_index: int, size=512, alpha=0.45) -> str:
        import base64
        from matplotlib import colormaps
        feats = {}
        h = self.model.layer4.register_forward_hook(lambda m, i, o: feats.setdefault("a", o))
        try:
            with self.lock, torch.enable_grad():
                x = to_tensor(img)
                score = self.model(x)[0, class_index]
                a = feats["a"]
                g = torch.autograd.grad(score, a)[0]
        finally:
            h.remove()
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1))[0].detach().cpu().numpy()
        cam = cam / (cam.max() + 1e-8)
        base_img = img.resize((size, size))
        heat = np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize((size, size), Image.BICUBIC), dtype="float32") / 255
        col = colormaps["jet"](heat)[..., :3] * 255
        mask = (heat ** 0.7)[..., None] * alpha
        out = np.asarray(base_img, dtype="float32") * (1 - mask) + col * mask
        buf = io.BytesIO(); Image.fromarray(out.astype("uint8")).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
