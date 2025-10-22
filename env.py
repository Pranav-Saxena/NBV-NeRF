import os
import numpy as np
import torch
from PIL import Image
import cv2
import skimage
import shutil

from pixNerf import pixNerf_eval
from classes.blender_utils import blender_utils
from utils.util import psnr, get_image_to_tensor_balanced

from parameters import MESH_PATHS, NUM_GT_IMGS, K_SIZE, DIST_RANGE
from controller import near_sampling

# ['num steps', 'mean psnr', 'delta_psnr']


class Env:
    def __init__(self, start_pose:np.array, ep_num:int, expt_name:str, gt_out_path:str, vp_true_out_path:str, vp_render_out_path:str, pixnerf_weights_path:str, device:torch.device) -> None:
        self.episode = ep_num
        self.gt_path = gt_out_path
        self.vp_true_out_path = vp_true_out_path
        self.vp_render_out_path = vp_render_out_path
        self.expt_name = expt_name

        if not os.path.exists(self.gt_path):
            os.mkdir(self.gt_path)
        if not os.path.exists(self.vp_true_out_path):
            os.mkdir(self.vp_true_out_path)
        if not os.path.exists(self.vp_render_out_path):
            os.mkdir(self.vp_render_out_path)
        if not os.path.exists(self.vp_render_out_path + '/' + str(self.episode) + '/'):
            os.mkdir(self.vp_render_out_path + '/' + str(self.episode) + '/')

        self.device = device
        self.num_gt = NUM_GT_IMGS
        self.start = start_pose
        mesh_idx = np.random.randint(low=0, high=len(MESH_PATHS))
        self.mesh_path = MESH_PATHS[mesh_idx]
        self.weights_path = pixnerf_weights_path
        self.renderer = blender_utils(self.episode, self.mesh_path)
        self.controller = near_sampling(self.start, 1.3)
        self.viewpoints = []
        self.num_steps = 1
        self.pixnerf_eval = pixNerf_eval(self.vp_true_out_path, self.gt_path, self.vp_render_out_path, pixnerf_weights_path, expt_name, self.device)
        self.episode_perf = {}
        # self.startup()

    def renew_pixelnerf(self):
        self.pixnerf_eval = pixNerf_eval(self.vp_true_out_path, self.gt_path, self.vp_render_out_path, self.weights_path, self.expt_name, self.device)

    def get_pose(self, pose_path:str) -> np.array:
        self._coord_trans = np.diag(np.array([1, -1, -1, 1], dtype=np.float32))
        focal, cx, cy = 131.25, 64.0, 64.0
        f = open(pose_path)
        a = f.read()
        # print(a)
        a = a[0:-1]
        # print(a)
        a = a.split(' ')
        # print(a)
        pose4d = np.array(a, dtype=np.float32).reshape(4,4)
        pose = pose4d @ self._coord_trans
        return pose

    def get_nearest_neighbors(self, new_vp):
        viewpoints_list = np.array(self.viewpoints).reshape(-1, 3)
        indices = []
        if len(viewpoints_list) < K_SIZE:
            indices = list(range(len(viewpoints_list)))
            if len(indices) > 0:
                while len(indices) < K_SIZE:
                    indices += indices
                indices = indices[0:K_SIZE]
            # for i in range(len(viewpoints_list) - K_SIZE):
            #     indices.append(indices[i]) # repeat coords
        else:
            dists = np.linalg.norm(viewpoints_list - new_vp, axis = 1)
            sorted = np.sort(dists)
            for i in range(K_SIZE):
                idx = np.where(dists == sorted[i])[0][0]
                indices.append(idx)
        # print(indices)
        return indices

    def eval_step(self, viewpoint:np.array, evaluate:bool) -> float:
        neib_indices = self.get_nearest_neighbors(viewpoint)
        self.viewpoints.append(viewpoint)
        self.renderer.get_viewpoint_img(viewpoint, self.vp_true_out_path, len(self.viewpoints)) # Save true image
        new_img_path = self.vp_true_out_path + '/' + str(self.episode) + '/' + '%06d.png' % len(self.viewpoints)
        new_pose_path = self.vp_true_out_path + '/' + str(self.episode) + '/' + '%06d.txt' % len(self.viewpoints)

        # Re-initialie pixelnerf and add closest K images to it
        self.renew_pixelnerf()
        for idx in neib_indices:
            img_path = self.vp_true_out_path + str(self.episode) + '/' + '%06d.png' % (idx+1) # Not 0 indexed
            pose_path = self.vp_true_out_path + str(self.episode) + '/' + '%06d.txt' % (idx+1)
            pose4d = self.get_pose(pose_path)
            self.pixnerf_eval.input_img(img_path, pose4d) # Encode image in pixelnerf

        if evaluate:
            self.pixnerf_eval.render_gt_images(self.gt_viewpoints, self.vp_render_out_path + '/' + str(self.episode) + '/') # Generate ground_truth renderings for comparison

        avg_psnr = 0.0
        avg_ssim = 0.0
        if evaluate:
            for i in range(self.num_gt):
                curr_gt_img_path = self.gt_path + '/' + str(self.episode) + '/rgb/' + '%06d.png' % i
                curr_gt_img = np.array(Image.open(curr_gt_img_path).convert("RGB")) /255.0

                curr_render_img_path = self.vp_render_out_path + '/' + str(self.episode) + '/' + '_{}.png'.format(i)
                curr_gt_render_img = np.array(Image.open(curr_render_img_path).convert("RGB"))/255.0

                avg_psnr += psnr(curr_gt_render_img, curr_gt_img)

                # SSIM calculation
                curr_gt_img = cv2.imread(curr_gt_img_path)
                curr_gt_img = cv2.cvtColor(curr_gt_img, cv2.COLOR_BGR2GRAY)
                curr_gt_render_img = cv2.imread(curr_render_img_path)
                curr_gt_render_img = cv2.cvtColor(curr_gt_render_img, cv2.COLOR_BGR2GRAY)
                (ssim, _) = skimage.metrics.structural_similarity(curr_gt_render_img, curr_gt_img, full=True)
                avg_ssim += ssim # skimage.measure.compare_ssim(curr_gt_render_img, curr_gt_img, multichannel=True, data_range=1,)
        avg_psnr = avg_psnr / self.num_gt
        avg_ssim = avg_ssim / self.num_gt
        self.ssim = avg_ssim
        self.prev_psnr = avg_psnr
        return avg_psnr, neib_indices, new_img_path

    def generate_random_images(self, num_images:int) -> None:
        for _ in range(num_images):
            x = np.random.rand()
            y = np.random.rand()
            z = np.random.rand()
            viewpoint = np.array([x, y, z])
            self.renderer.get_viewpoint_img(viewpoint, self.vp_out_path)

    def step(self, step_to_coord):
        # Return nearest k coords and nearest k images
        # The 0th coordinate of world coordinates is query point
        # Nearest k images are returned as list of paths to the images
        gt_psnr, neib_indices, new_img_path = self.eval_step(step_to_coord, evaluate=True)
        new_coord = self.controller.sample_near_point(step_to_coord, DIST_RANGE)
        neib_indices = self.get_nearest_neighbors(new_coord)
        img_paths = []
        for neibs in neib_indices:
            img_path = self.vp_true_out_path + str(self.episode) + '/' + '%06d.png' % (neibs+1) # Not 0 indexed
            img_paths.append(img_path)
            print(f"{neibs} : {new_coord}")
            print(np.array(self.viewpoints[neibs]).reshape(1,3))
            new_coord = np.concatenate((new_coord, np.array(self.viewpoints[neibs]).reshape(1,3)), axis=0)
        delta_psnr = gt_psnr - self.prev_psnr
        self.psnr = gt_psnr

        return new_coord, img_paths, gt_psnr - delta_psnr

    # def startup(self) -> None:

    def reset(self):
        # Get ground truth images
        self.renderer.get_gt_images(1.3, self.num_gt, self.gt_path)
        self.gt_viewpoints = []
        for i in range(self.num_gt):
            pose_path = self.gt_path + '/' + str(self.episode) + '/pose/' + '%06d.txt' % i
            # print(pose_path)
            pose = self.get_pose(pose_path)
            self.gt_viewpoints.append(pose)

        # Return nearest k coords and nearest k images
        # The 0th coordinate of world coordinates is query point
        # Nearest k images are returned as list of paths to the images
        gt_psnr, neib_indices, new_img_path = self.eval_step(self.start, evaluate=False)
        new_coord = self.controller.sample_near_point(self.start, DIST_RANGE)

        neib_indices = self.get_nearest_neighbors(new_coord)

        img_paths = []
        for neibs in neib_indices:
            img_path = self.vp_true_out_path + str(self.episode) + '/' + '%06d.png' % (neibs+1) # Not 0 indexed
            img_paths.append(img_path)
            new_coord = np.concatenate((new_coord, np.array(self.viewpoints[neibs]).reshape(1,3)), axis=0)

        self.psnr0 = gt_psnr
        self.prev_psnr = gt_psnr
        return new_coord, img_paths
        # gt_psnr, neib_indices, new_img_path = self.eval_step(self.start, evaluate=True)
        # self.psnr0 = gt_psnr
        # self.prev_psnr = gt_psnr
        # self.world_coords = self.controller.sample_near_point(self.start, DIST_RANGE)
        # return self.world_coords, new_img_path

    def sample_spherical(self, n, radius=1.):
        xyz = np.random.normal(size=(n,3))
        xyz = self.normalize(xyz) * radius
        return xyz

    def normalize(self, vec):
        return vec / (np.linalg.norm(vec, axis=-1, keepdims=True) + 1e-9)
    
    def cleanup(self):
        vp_saves_path = self.vp_true_out_path + str(self.episode)
        shutil.rmtree(vp_saves_path)

        gt_true_path = self.gt_path + '/' + str(self.episode)
        shutil.rmtree(gt_true_path)

        gt_render_path = self.vp_render_out_path + '/' + str(self.episode)
        shutil.rmtree(gt_render_path)




if __name__ == '__main__':
    expt_name = 'srn_car'
    gt_save_dir = '/home/marmot/Apoorva/Active_perception/dev/test/gt/'
    vp_true_save_dir = '/home/marmot/Apoorva/Active_perception/dev/test/view_true/'
    vp_render_save_dir = '/home/marmot/Apoorva/Active_perception/dev/test/view_render/'
    weights_path = '/home/marmot/Apoorva/Active_perception/dev/utils/checkpoints'
    device = torch.device('cuda')

    test = Env(np.array([1.0, 1.0, 1.0]), 0, expt_name, gt_save_dir, vp_true_save_dir, vp_render_save_dir, weights_path, device)

    val = test.eval_step(np.array([-0.5, -0.5, 1.0]), True)
    print('step 2 delta PSNR - ', val)
    val = test.eval_step(np.array([-0.5, 0.5, 1.0]), True)
    print('step 3 delta PSNR - ', val)
    val = test.eval_step(np.array([0.5, -0.5, 1.0]), True)
    print('step 4 delta PSNR - ', val)

'''TODO
* Add more cars models for training
'''
