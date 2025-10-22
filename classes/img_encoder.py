import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import torchvision.models as models

def load_and_preprocess_image(image_path):

    image = Image.open(image_path).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((128, 128)), 
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  
    ])
    
    image = transform(image).unsqueeze(0) #batch d
    
    return image

def compute_image_embeddings(img_path, embedding_dim):
    resnet = models.resnet34(weights='ResNet34_Weights.DEFAULT')

    # Final fc layer for d+out = 768
    num_features = resnet.fc.in_features
    # embedding_dim = 768
    resnet.fc = nn.Linear(num_features, embedding_dim)

    resnet.eval()

    image_path = img_path #f'/home/marmot/Pranav/pixel-nerf/GT_images/cars_train/0/rgb/0000{10+index}.png'

    input_image = load_and_preprocess_image(image_path)

    with torch.no_grad():
        embeddings = resnet(input_image)

    return embeddings

