'''
Save all input images in the directory vp_path. This script considers
the highest index name image as the newest input image and calculates psnr

Input -
* Viewpoints save path
* Viewpoints list
* Ground truth images path

Output - 
* PSNR value of gt comparison images
'''

import os
import subprocess
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import imageio
import tqdm
from pyhocon import ConfigFactory
import warnings
warnings.simplefilter(action='ignore', category=UserWarning)

from utils.render import NeRFRenderer
from utils.pixel_nerf import PixelNeRFNet
from utils import util



class pixNerf_eval:
    def __init__(self, vp_path:str, gt_path:str, rendered_img_path:str, chkpt_path:str, expt_name:str, device:torch.device) -> None:
        self.gt_path = gt_path
        self.vp_path = vp_path
        self.out_path = rendered_img_path
        self.device = device
        self.get_conf()
        self.net = PixelNeRFNet(self.conf['model']).to(self.device).load_weights(chkpt_path, expt_name)
        self.renderer = NeRFRenderer.from_conf(self.conf["renderer"], eval_batch_size=50000).to(device=device)
        self.render_par = self.renderer.bind_parallel(self.net, '0', simple_output=True).eval()

    def get_conf(self) -> None:
        default_conf = "utils/conf/default_mv.conf"
        EXPCONF_PATH = os.path.join('', "utils/expconf.conf")
        expconf = ConfigFactory.parse_file(EXPCONF_PATH)
        a_conf = expconf.get_string("config." + 'srn', default_conf)
        self.conf = ConfigFactory.parse_file(a_conf)

    def input_img(self, image_path:str, pose_4d:np.array) -> None:
        focal = torch.tensor(131.25, dtype=torch.float32, device=self.device)
        cam_pose = torch.tensor(pose_4d, dtype=torch.float32, device=self.device)
        # cam_pose = torch.eye(4, device=self.device)
        in_sz = 128
        image_to_tensor = util.get_image_to_tensor_balanced()
        image = Image.open(image_path).convert("RGB")
        image = T.Resize(in_sz)(image)
        image = image_to_tensor(image).to(device=self.device)

        self.net.encode(image.unsqueeze(0), cam_pose.unsqueeze(0), focal)

    def render_gt_images(self, viewpoints:np.array, out_path:str):
        for i in range(len(viewpoints)):
            # print('viewpoint - ', viewpoints[i])
            self.render_new_vp(viewpoints[i], i, out_path)

    def render_new_vp(self, new_vp:np.array, idx, out_path:str) -> None:
        z_near, z_far = 0.8, 1.8
        focal = torch.tensor(131.25, dtype=torch.float32, device=self.device)
        H = W = 128

        # _coord_to_blender = util.coord_to_blender()
        # _coord_from_blender = util.coord_from_blender()

        # print("Generating rays")
        render_poses = torch.tensor(new_vp).unsqueeze(0)
        # print(render_poses)
        render_rays = util.gen_rays(render_poses, W, H, focal, z_near, z_far).to(device=self.device)

        with torch.no_grad():
            all_rgb_fine = []
            for rays in torch.split(render_rays.view(-1, 8), 80000, dim=0):
            # for rays in tqdm.tqdm(torch.split(render_rays.view(-1, 8), 80000, dim=0)):
                rgb, _depth = self.render_par(rays[None])
                all_rgb_fine.append(rgb[0])
            _depth = None
            rgb_fine = torch.cat(all_rgb_fine)
            frames = (rgb_fine.view(1, H, W, 3).cpu().numpy() * 255).astype(np.uint8)

            save_path = out_path + '_{}.png'.format(idx) #os.path.join(frames_dir_name, "{:04}.png".format(i))
            im = Image.fromarray(frames.squeeze(0))
            im.save(save_path)
            # imageio.imwrite(save_path, frames)
            # print("Wrote to", save_path)
        # print('Rendered')





if __name__ == '__main__':
    vp_path = '/vp_imgs'
    gt_path = '/gt_imgs'
    out_path = '/img_out'
    weights_path = '/home/marmot/Apoorva/Active_perception/dev/utils/checkpoints'
    device = torch.device('cuda')
    test = pixNerf_eval(vp_path, gt_path, out_path, weights_path, 'srn_car', device)
    test_vp = np.array([1.0, 1.0, 1.0])
    test.render_new_vp(test_vp, 1)
