import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
import torchvision.transforms as transforms
from PIL import Image

class CNNFeatureExtractor:
    def __init__(self, device='cpu'):
        self.device = device
        # Use default weights
        weights = ResNet50_Weights.DEFAULT
        self.model = resnet50(weights=weights)
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model.eval()
        self.model.to(self.device)

        # Use standard ImageNet normalization
        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
    
    def extract(self, pil_img: Image.Image):
        img = self.transform(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(img)
        return feat.squeeze().cpu().numpy()