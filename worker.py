'''
Do not run ViT here
Script calculates the features needed for forward call and network training
'''

import torch.nn as nn
from torchvision import transforms
import torchvision.models as models
from PIL import Image

import os
import imageio
import numpy as np
import torch
from env import Env
from parameters import *
import scipy.signal as signal

def discount(x, gamma):
    return signal.lfilter([1], [1, -gamma], x[::-1], axis=0)[::-1]

class Worker:
    def __init__(self, metaAgentID:int, global_step:int, start_idx:np.array, expt_name:str, pixnerf_weights_path:str, device='cuda'):
        self.device = device
        self.metaAgentID = metaAgentID
        self.global_step = global_step
        self.step_idx = start_idx
        self.env = Env(start_idx, global_step, expt_name, gt_true_path, vp_render_path, gt_render_path, pixnerf_weights_path, device)

        self.experience = None

    def run_episode(self, currEpisode):
        episode_buffer = []
        perf_metrics = dict()
        for i in range(4):
            episode_buffer.append([])

        nearest_k_coords, nearest_k_imgs = self.env.reset() # 0th coord is the query coord
        # self.step_idx += np.random.randint(1, 4)
        self.step_idx = np.random.randint(10, 48) 
        

        node_inputs = nearest_k_coords #(K+1,3)
        node_inputs = torch.FloatTensor(node_inputs).unsqueeze(0).to(self.device)
        
        image_inputs = self.calc_img_embeddings(nearest_k_imgs) # k 
        image_inputs = image_inputs.unsqueeze(0).to(self.device)

        pos_encoding = self.calculate_position_embedding(nearest_k_coords)
        pos_encoding = torch.from_numpy(pos_encoding).float().unsqueeze(0).to(self.device) # (1, sample_size+2, 32)

        for i in range(4):
            episode_buffer[0] += node_inputs
            episode_buffer[1] += image_inputs
            episode_buffer[2] += pos_encoding

            nearest_k_coords, nearest_k_imgs, gt_delta_psnr = self.env.step(self.step_idx)
            # self.step_idx += np.random.randint(1, 4)
            self.step_idx = np.random.randint(10, 48) 

            episode_buffer[3] += torch.FloatTensor([[[gt_delta_psnr]]]).unsqueeze(0).unsqueeze(0)

            node_inputs = nearest_k_coords
            node_inputs = torch.FloatTensor(node_inputs).unsqueeze(0).to(self.device)
            image_inputs = self.calc_img_embeddings(nearest_k_imgs)
            image_inputs = image_inputs.unsqueeze(0).to(self.device)

            pos_encoding = self.calculate_position_embedding(nearest_k_coords)
            pos_encoding = torch.from_numpy(pos_encoding).float().unsqueeze(0).to(self.device) # (1, sample_size+2, 32)

        perf_metrics['final_psnr'] = self.env.psnr
        perf_metrics['final_ssim'] = self.env.ssim
        # print('{} Goodbye world! We did it!'.format(i))

        self.env.cleanup()

        self.experience = episode_buffer
        return perf_metrics

    def work(self, currEpisode):
        '''
        Interacts with the environment. The agent gets either gradients or experience buffer
        '''
        self.currEpisode = currEpisode
        self.perf_metrics = self.run_episode(currEpisode)

    def load_and_preprocess_image(self, image_path:str):
        image = Image.open(image_path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((128, 128)), 
            transforms.ToTensor(), 
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  
        ])
        image = transform(image).unsqueeze(0) #batch d
        return image

    def calc_img_embeddings(self, img_paths:list):
        resnet = models.resnet34(weights='ResNet34_Weights.DEFAULT')
        num_features = resnet.fc.in_features
        embedding_dim = IMG_EMBED_DIM
        resnet.fc = nn.Linear(num_features, embedding_dim)
        resnet.eval()
        img_encodings = torch.zeros((1, embedding_dim)).to(self.device) # Pass an empty image for query point

        for i in range(len(img_paths)):
            input_image = self.load_and_preprocess_image(img_paths[i])
            with torch.no_grad():
                embeddings = resnet(input_image)
            
            embeddings = embeddings.to(self.device)
            img_encodings = torch.cat((img_encodings, embeddings), dim=0)
        return img_encodings

    def calculate_position_embedding(self, world_coords, pos_dim = IMG_EMBED_DIM):
        assert pos_dim % 6 == 0, "Embedding dimension must be divisible by 6 for 3D coordinates"
        num_positions = world_coords.shape[0]
        pe = np.zeros((num_positions, pos_dim))

        div_term = np.exp(np.arange(0, pos_dim // 6, 1) * -(np.log(10000.0) / (pos_dim // 6)))
        
        pe[:, 0::6] = np.sin(world_coords[:, 0:1] * div_term)
        pe[:, 1::6] = np.cos(world_coords[:, 0:1] * div_term)        
        pe[:, 2::6] = np.sin(world_coords[:, 1:2] * div_term)
        pe[:, 3::6] = np.cos(world_coords[:, 1:2] * div_term)        
        pe[:, 4::6] = np.sin(world_coords[:, 2:3] * div_term)
        pe[:, 5::6] = np.cos(world_coords[:, 2:3] * div_term)        
        return pe
    



if __name__=='__main__':
    device = torch.device('cuda')
    worker = Worker(1, 30, np.array([1.0, 1.0, 1.0]), expt_name, pixnerf_weights_path)
    worker.run_episode(30)
    # Done