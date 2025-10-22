import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from einops import rearrange
from PIL import Image
import torchvision.models as models


# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# viewpoints = np.array([[-0.26637145, 1.09504828, 0.64800888],[-1.0923569, -0.39292975, -0.5851176],[-0.79165338, 0.60467962, 0.83525295], [0.13713198, -1.01786084, 0.79696558], [-0.0375986, 0.47571819, 1.2092471], [0.60095637, 1.07544278, 0.41505936], [0.46327552, 0.16599908, -1.20325396], [-0.34209815, -1.0671601, -0.65889162], [-0.06976766, 0.24119281, 1.27552283], [-1.29588891, 0.10039925, -0.02432957]])

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                FeedForward(dim, mlp_dim, dropout = dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)

class ViT(nn.Module):
    def __init__(self, dim:int, depth:int, num_heads:int, pool = 'cls', dim_head = 64, dropout = 0.1, emb_dropout = 0.1):
        super().__init__()
        
        self.cls_token = nn.Parameter(torch.zeros(1,1, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.pos_dim = dim

        self.transformer = Transformer(dim, depth, num_heads, dim_head, dim, dropout)
        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Linear(dim, 1)
        self.img_encodings = []

    def compute_positional_encodings(self, world_coords):
        # example world coords = np.array([[0.3,0.3,0.5],[0.4,0.1,0.6]])
        # embed dim = 768
        assert self.pos_dim % 6 == 0, "Embedding dimension must be divisible by 6 for 3D coordinates"
        num_positions = world_coords.shape[0]
        pe = np.zeros((num_positions, self.pos_dim))

        div_term = np.exp(np.arange(0, self.pos_dim // 6, 1) * -(np.log(10000.0) / (self.pos_dim // 6)))
        
        pe[:, 0::6] = np.sin(world_coords[:, 0:1] * div_term)
        pe[:, 1::6] = np.cos(world_coords[:, 0:1] * div_term)        
        pe[:, 2::6] = np.sin(world_coords[:, 1:2] * div_term)
        pe[:, 3::6] = np.cos(world_coords[:, 1:2] * div_term)        
        pe[:, 4::6] = np.sin(world_coords[:, 2:3] * div_term)
        pe[:, 5::6] = np.cos(world_coords[:, 2:3] * div_term)        
        return pe

    def load_and_preprocess_image(self, image_path:str):
        image = Image.open(image_path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((128, 128)), 
            transforms.ToTensor(), 
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  
        ])
        image = transform(image).unsqueeze(0) #batch d
        return image

    def compute_image_embeddings(self, img_path:str, device:torch.device):
        resnet = models.resnet34(weights='ResNet34_Weights.DEFAULT')
        num_features = resnet.fc.in_features
        embedding_dim = 768
        resnet.fc = nn.Linear(num_features, embedding_dim)
        resnet.eval()
        input_image = self.load_and_preprocess_image(img_path)
        with torch.no_grad():
            embeddings = resnet(input_image)
        
        embeddings = embeddings.to(device)
        if len(self.img_encodings) == 0:
            self.img_encodings = embeddings
        else:
            self.img_encodings = torch.cat((self.img_encodings, embeddings), dim=0)

    def forward(self, node_inputs, image_inputs, pos_encoding):
        pos_embeddings = pos_encoding
        img_encodings = image_inputs
        b, n, dim = img_encodings.shape
        cls_tokens = self.cls_token.expand(b, -1, -1)  

        # x = torch.cat((cls_tokens, img_encodings), dim=1) # Already handled during image encoding generation
        x = img_encodings
        x += pos_embeddings  
        x = self.dropout(x)
        x = self.transformer(x)
        x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]
        x = self.to_latent(x)
        return self.mlp_head(x)
    
    # def forward(self, world_coords, img_path:str, device):
    #     !!! # Change this to NOT concat image embeddings but calculate them from given directory [Parallelization]
    #     pos_embeddings = torch.FloatTensor(self.compute_positional_encodings(world_coords)).to(device)
    #     self.compute_image_embeddings(img_path, device)
    #     self.img_encodings = self.img_encodings.to(device)
    #     img_encodings = self.img_encodings.unsqueeze(0)
    #     b, n, dim = img_encodings.shape
    #     cls_tokens = self.cls_token.expand(b, -1, -1)  

    #     x = torch.cat((cls_tokens, img_encodings), dim=1)
    #     x += pos_embeddings  
    #     x = self.dropout(x)
    #     x = self.transformer(x)
    #     x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]
    #     x = self.to_latent(x)
    #     return self.mlp_head(x)