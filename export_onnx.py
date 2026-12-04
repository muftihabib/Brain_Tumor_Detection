"""Export the fine-tuned ResNet50 to ONNX for in-browser inference (GitHub Pages).
Outputs: logits (B,4) and class-activation maps (B,4,7,7).
For a GAP+Linear head, Grad-CAM equals CAM, so the heat-map is computed inside the graph."""
import os, torch, torch.nn as nn, torchvision
ROOT = os.path.dirname(os.path.abspath(__file__))
class Wrap(nn.Module):
    def __init__(self):
        super().__init__()
        m = torchvision.models.resnet50(); m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 4))
        m.load_state_dict(torch.load(os.path.join(ROOT, "models", "resnet50_torch.pt"), map_location="cpu"))
        self.m = m.eval()
    def forward(self, x):
        m = self.m
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        a = m.layer4(m.layer3(m.layer2(m.layer1(x))))          # B,2048,7,7
        W, b = m.fc[1].weight, m.fc[1].bias
        logits = a.mean((2, 3)) @ W.T + b
        cam = torch.einsum("kc,bchw->bkhw", W, a)
        return logits, cam
if __name__ == "__main__":
    w = Wrap(); x = torch.randn(2, 3, 224, 224)
    torch.onnx.export(w, x, os.path.join(ROOT, "docs", "model", "resnet50.onnx"), input_names=["input"], output_names=["logits", "cam"],
                      dynamic_axes={"input": {0: "b"}, "logits": {0: "b"}, "cam": {0: "b"}}, opset_version=17, dynamo=False)
    print("exported")
