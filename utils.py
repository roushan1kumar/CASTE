import io
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# -------------------------
# LOAD IMAGE
# -------------------------
def load_image(file_bytes):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return img

# -------------------------
# COSINE SIMILARITY (FIXED)
# -------------------------
def cosine_similarity(v1, v2):
    v1 = torch.tensor(v1).float()
    v2 = torch.tensor(v2).float()

    v1 = v1.view(1, -1)
    v2 = v2.view(1, -1)

    sim = F.cosine_similarity(v1, v2).item()

    return sim * 100  # convert to percentage