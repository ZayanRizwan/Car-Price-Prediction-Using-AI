import torch
import os

import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Load the model once to reuse
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 3)  # 3 classes: worst, ok, better

model_path = os.path.join(os.path.dirname(__file__), 'models', 'car_condition_classifier.pth')
model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

model.eval()

# Preprocessing pipeline for image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_condition(image_file):
    image = Image.open(image_file).convert("RGB")
    input_tensor = transform(image).unsqueeze(0)  # Add batch dimension

    with torch.no_grad():
        outputs = model(input_tensor)
        _, predicted = torch.max(outputs, 1)

    # Map index to class
    labels = ['worst', 'ok', 'better']
    return labels[predicted.item()]
