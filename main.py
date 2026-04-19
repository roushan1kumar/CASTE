from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
import torch

from cnn_model import CNNFeatureExtractor
from utils import load_image, cosine_similarity

app = FastAPI()

cnn = CNNFeatureExtractor()

# -------------------------
# HOME PAGE
# -------------------------
@app.get("/", response_class=HTMLResponse)
def home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

# -------------------------
# IMAGE VERIFY API
# -------------------------
@app.post("/verify")
async def verify(file1: UploadFile = File(...), file2: UploadFile = File(...)):

    img1 = load_image(await file1.read())
    img2 = load_image(await file2.read())

    feat1 = cnn.extract(img1)
    feat2 = cnn.extract(img2)

    score = cosine_similarity(feat1, feat2)

    return {
        "similarity": float(score),
        "verified": bool(score > 95)
    }