import os
import random
from PIL import Image, ImageDraw, ImageFont
import numpy as np

os.makedirs("dataset/real", exist_ok=True)
os.makedirs("dataset/fake", exist_ok=True)

names = ["Rahul Kumar","Amit Sharma","Sneha Devi","Ravi Singh","Neha Verma"]
castes = ["OBC", "SC", "ST", "GEN"]

def create_image(text, path):
    img = Image.new("RGB", (400, 250), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), text, fill="black")
    img.save(path)

count = 0

for i in range(10000):

    name = random.choice(names)
    caste = random.choice(castes)
    reg = f"REG{random.randint(1000,9999)}"

    # REAL
    text_real = f"Name:{name}\nCaste:{caste}\nReg:{reg}"
    create_image(text_real, f"dataset/real/{i}.jpg")

    # FAKE (slightly modified)
    fake_caste = random.choice(castes)
    text_fake = f"Name:{name}\nCaste:{fake_caste}\nReg:{reg}"
    create_image(text_fake, f"dataset/fake/{i}.jpg")

    count += 1

print("Dataset created:", count*2)