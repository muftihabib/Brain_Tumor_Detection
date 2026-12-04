"""Brain-tumour MRI classifier web app.   Run:  python app/server.py"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flask import Flask, jsonify, request, send_from_directory
from engine import Classifier, CLASS_NAMES, image_quality_warnings, load_image, ROOT
import csv

app = Flask(__name__, static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static"), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
ALLOWED = {"jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"}

print("Loading models ...", flush=True)
clf = Classifier()
print("Model ready", flush=True)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/info")
def info():
    metrics = []
    p = os.path.join(ROOT, "results", "model_comparison.csv")
    if os.path.exists(p):
        metrics = list(csv.DictReader(open(p)))
    ens = os.path.join(ROOT, "results", "ensemble_metrics.json")
    import json
    return jsonify(models=[], classes=CLASS_NAMES, metrics=metrics,
                   ensemble=json.load(open(ens)) if os.path.exists(ens) else None)


@app.post("/api/predict")
def predict():
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify(error="No image uploaded."), 400
    if f.filename.rsplit(".", 1)[-1].lower() not in ALLOWED:
        return jsonify(error="Unsupported file type. Please upload a JPG, PNG, BMP, WEBP or TIFF image."), 400
    try:
        img = load_image(f.read())
    except Exception:
        return jsonify(error="That file could not be read as an image."), 400
    t = time.time()
    res = clf.predict(img)
    res["warnings"] = image_quality_warnings(img)
    if res["confidence"] < 0.6:
        res["warnings"].append("The models are not confident about this image. Treat the result with extra caution.")
    try:
        idx = CLASS_NAMES.index(res["label"])
        res["heatmap"] = clf.gradcam(img, idx)
    except Exception as e:  # heatmap is a bonus; never fail the prediction
        print("gradcam failed:", e, flush=True)
        res["heatmap"] = None
    res["seconds"] = round(time.time() - t, 2)
    return jsonify(res)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
