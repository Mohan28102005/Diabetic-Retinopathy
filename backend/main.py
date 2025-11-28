from fastapi import FastAPI, UploadFile, File
from PIL import Image
from io import BytesIO
import torch
import torch.nn.functional as F
import numpy as np
from torchvision.transforms import v2
import base64
import cv2
from fastapi.middleware.cors import CORSMiddleware
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from model_def import TinyVGG
torch.serialization.add_safe_globals([TinyVGG])
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
INPUT_UNITS = 3
HIDDEN_UNITS = 32
OUTPUT_UNITS = 5   
MODEL_PATH ="/home/mohan/Desktop/Diabetic Retinopathy/backend/model/tinyvgg_model_state.pth"
state_dict = torch.load(MODEL_PATH, map_location="cpu",weights_only=False)
model = TinyVGG(INPUT_UNITS, HIDDEN_UNITS, OUTPUT_UNITS)
model.load_state_dict(state_dict)
model.eval()

target_layers = [model.conv_block_1[2]]
cam = GradCAM(model=model, target_layers=target_layers)
class_names = ["No DR","Mild","Moderate","Severe","Proliferative DR"]

data_transform = v2.Compose([
    v2.Resize((224,224)),
    v2.ToTensor(),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    contents = await file.read()
    pil_image = Image.open(BytesIO(contents)).convert("RGB")

    tensor_image = data_transform(pil_image).unsqueeze(0)  
    image = tensor_image.squeeze(0)   

    mean = torch.tensor([0.485, 0.456, 0.406]).reshape(3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225]).reshape(3,1,1)
    unnorm = image * std + mean  
    unnorm = torch.clamp(unnorm, 0, 1)

    rgb_image = unnorm.permute(1,2,0).numpy()
    rgb_image = (rgb_image - rgb_image.min()) / (rgb_image.max() - rgb_image.min())

    outputs = model(tensor_image)
    probs = F.softmax(outputs, dim=1)
    predicted_class = torch.argmax(probs, dim=1).item()
    confidence = float(probs[0][predicted_class])

    targets = [ClassifierOutputTarget(predicted_class)]
    heatmap = cam(input_tensor=tensor_image, targets=targets)[0]

    cam_image = show_cam_on_image(rgb_image, heatmap, use_rgb=True)

    _, buffer = cv2.imencode(".jpg", cam_image)
    cam_base64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "predicted_class": class_names[predicted_class],
        "confidence": confidence,
        "gradcam": cam_base64
    }
