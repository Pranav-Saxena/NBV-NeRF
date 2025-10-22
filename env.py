import os
import numpy as np
import torch
from PIL import Image
import cv2
import skimage
import shutil
from pixNerf import pixNerf_eval
from utils.util import psnr, get_image_to_tensor_balanced
from parameters import SCAN_PATHS, NUM_GT_IMGS, K_SIZE, DIST_RANGE
from data.dtu import DTUDataset
import yaml
# ['num steps', 'mean psnr', 'delta_psnr']


class Env:
    def __init__(self, start_idx:np.array, ep_num:int, expt_name:str, gt_out_path:str, vp_true_out_path:str, vp_render_out_path:str, pixnerf_weights_path:str, device:torch.device) -> None:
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
        self.start = start_idx

        self.scan_idx = np.random.randint(low=0,high = len(SCAN_PATHS))
        self.scan_path = SCAN_PATHS[self.scan_idx]
        
        self.weights_path = pixnerf_weights_path
        
        # self.renderer = blender_utils(self.episode, self.mesh_path)
        # self.controller = near_sampling(self.start, 1.3)

        self.viewpoints = {"viewpoints":[],"indices":[]}
        self.num_steps = 1
        self.pixnerf_eval = pixNerf_eval(self.vp_true_out_path, self.gt_path, self.vp_render_out_path, pixnerf_weights_path, expt_name, self.device)
        self.episode_perf = {}

    def renew_pixelnerf(self):
        self.pixnerf_eval = pixNerf_eval(self.vp_true_out_path, self.gt_path, self.vp_render_out_path, self.weights_path, self.expt_name, self.device)

    def get_pose(self, pose_idx) -> np.array:
        self._coord_trans = np.diag(np.array([1, -1, -1, 1], dtype=np.float32))
        focal, cx, cy = 721.93825, 205.8013, 154.7675

        f = open("config/data/dtu.yaml",'r')
        cfg = yaml.safe_load(f)

        dtu = DTUDataset('train','data/dataset/dtu_dataset/rs_dtu_4/DTU',49,[300, 400],0.1,3.5,None,'opencv',None)
        pose = dtu.__getitem__(self.scan_idx)["poses"][pose_idx]
        pose_cpu = pose.cpu()
        pose4d = pose_cpu.numpy()

        pose = pose4d @ self._coord_trans
        return pose

    def eval_step(self, step_idx:np.array, evaluate:bool) -> float:

        viewpoint_pose = self.get_pose(step_idx)
        viewpoint = (viewpoint_pose[0,3],viewpoint_pose[1,3],viewpoint_pose[2,3])

        neib_indices = self.get_nearest_neighbors(viewpoint)
        self.viewpoints["viewpoints"].append(viewpoint)
        self.viewpoints["indices"].append(step_idx)
        scan_path = SCAN_PATHS[self.scan_idx]

        # self.renderer.get_viewpoint_img(viewpoint, self.vp_true_out_path, len(self.viewpoints)) # Save true image

        source_file_path = f"{scan_path}/image/{step_idx:06d}.png" 
        destination_directory = f"{self.vp_true_out_path}{self.episode}/"  
        # print(len(self.viewpoints["viewpoints"]))
        self.copy_single_file(source_file_path, destination_directory,rename_idx=len(self.viewpoints["viewpoints"])) #save true image

        new_img_path = self.vp_true_out_path + '/' + str(self.episode) + '/' + '%06d.png' % len(self.viewpoints["viewpoints"])

        # Re-initialize pixelnerf and add closest K images to it
        self.renew_pixelnerf()

        for idx in neib_indices:
            img_path = self.vp_true_out_path + str(self.episode) + '/' + '%06d.png' % (idx+1) 

            pose4d = self.get_pose(self.viewpoints["indices"][idx])
            self.pixnerf_eval.input_img(img_path, pose4d) # Encode image in pixelnerf

        if evaluate:
            self.pixnerf_eval.render_gt_images(self.gt_viewpoints, self.vp_render_out_path + '/' + str(self.episode) + '/') # Generate ground_truth renderings for comparison

        avg_psnr = 0.0
        avg_ssim = 0.0
        if evaluate:
            for i in range(self.num_gt):
                curr_gt_img_path = self.gt_path + '/' + str(self.episode) + '/image/' + '%06d.png' % i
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

    def get_nearest_neighbors(self, new_vp):
        viewpoints_list = np.array(self.viewpoints["viewpoints"]).reshape(-1, 3)
        indices = []
        if len(viewpoints_list) < K_SIZE:
            indices = list(range(len(viewpoints_list)))
            if len(indices) > 0:
                while len(indices) < K_SIZE:
                    indices += indices
                indices = indices[0:K_SIZE]
        else:
            dists = np.linalg.norm(viewpoints_list - new_vp, axis = 1)
            sorted = np.sort(dists)
            for i in range(K_SIZE):
                idx = np.where(dists == sorted[i])[0][0]
                indices.append(idx)
        return indices
    
    def step(self, step_idx):
        # Return nearest k coords and nearest k images
        # The 0th coordinate of world coordinates is query point
        # Nearest k images are returned as list of paths to the images
        
        gt_psnr, neib_indices, new_img_path = self.eval_step(step_idx, evaluate=True)
        pose_new_coord = self.get_pose(step_idx)
        new_coord = np.array([pose_new_coord[0,3],pose_new_coord[1,3],pose_new_coord[2,3]])
        new_coord = new_coord.reshape(1,3)

        neib_indices = self.get_nearest_neighbors(new_coord) # len = 4
        
        img_paths = []
        for neibs in neib_indices:
            img_path = self.vp_true_out_path + str(self.episode) + '/' + '%06d.png' % (neibs+1) # Not 0 indexed
            img_paths.append(img_path)
            new_coord = np.concatenate((new_coord, np.array(self.viewpoints["viewpoints"][neibs]).reshape(1,3)), axis=0)
        delta_psnr = gt_psnr - self.prev_psnr
        self.psnr = gt_psnr

        return new_coord, img_paths, gt_psnr - delta_psnr

    def copy_single_file(self,source_file, dest_dir,rename_idx = None):

        os.makedirs(dest_dir, exist_ok=True)

        file_name = os.path.basename(source_file)
        if rename_idx is not None:
            # print(rename_idx,len(str(rename_idx)))
            if len(str(rename_idx)) ==1:
                f_temp = file_name[:-6]+"0"+str(rename_idx)+file_name[-4:]
                file_name = f_temp
            else:
                f_temp = file_name[:-6]+str(rename_idx)+file_name[-4:]
                file_name = f_temp

        dest_file = os.path.join(dest_dir, file_name)
        # print(dest_file)
        
        if os.path.isfile(source_file):

            shutil.copy2(source_file, dest_file)
        else:
            print(f"File not found: {source_file}")

    def get_gt_images(self,s_idx,gt_path):
        scan_path = SCAN_PATHS[s_idx]
        data = np.load(f'{scan_path}/cameras.npz')
        selected_data = {}
        for idx in range(10):
            selected_data[f"world_mat_inv_{idx}.npy"] = data[f"world_mat_inv_{idx}.npy"]
            selected_data[f"world_mat_{idx}.npy"] = data[f"world_mat_{idx}.npy"]
            selected_data[f"scale_mat_inv_{idx}.npy"] = data[f"scale_mat_inv_{idx}.npy"]
            selected_data[f"scale_mat_{idx}.npy"] = data[f"scale_mat_{idx}.npy"]
            selected_data[f"camera_mat_inv_{idx}.npy"] = data[f"camera_mat_inv_{idx}.npy"]
            selected_data[f"camera_mat_{idx}.npy"] = data[f"camera_mat_{idx}.npy"]
        if not os.path.exists(f"{gt_path}/{self.episode}/"):
            os.mkdir(f"{gt_path}/{self.episode}/")
        np.savez(f"{gt_path}/{self.episode}/cameras.npz", **selected_data)
        if not os.path.exists(f"{gt_path}/{self.episode}/image/"):
            os.mkdir(f"{gt_path}/{self.episode}/image/")
        for i in range(10):
            source_file_path = f"{scan_path}/image/00000{i}.png" 
            destination_directory = f"{gt_path}/{self.episode}/image/"  
            self.copy_single_file(source_file_path, destination_directory)
        return

    def reset(self):
        # Get ground truth images
        self.get_gt_images(self.scan_idx,self.gt_path)

        self.gt_viewpoints = []
        for i in range(self.num_gt):
            pose = self.get_pose(i) # data["poses"] 0 to 9
            self.gt_viewpoints.append(pose)

        # Return nearest k coords and nearest k images
        # The 0th coordinate of world coordinates is query point
        # Nearest k images are returned as list of paths to the images

        gt_psnr, neib_indices, new_img_path = self.eval_step(self.start, evaluate=False)

        pose_new_coord = self.get_pose(self.start+1)
        new_coord = np.array([pose_new_coord[0,3],pose_new_coord[1,3],pose_new_coord[2,3]])
        new_coord = new_coord.reshape(1, 3)


        neib_indices = self.get_nearest_neighbors(new_coord)

        img_paths = []
        for neibs in neib_indices:
            img_path = self.vp_true_out_path + str(self.episode) + '/' + '%06d.png' % (neibs+1) # Not 0 indexed
            img_paths.append(img_path)
            # print(f"{neibs} : {new_coord}")
            # print(np.array(self.viewpoints["viewpoints"][neibs]).reshape(1,3))
            new_coord = np.concatenate((new_coord, np.array(self.viewpoints["viewpoints"][neibs]).reshape(1,3)), axis=0)

        self.psnr0 = gt_psnr
        self.prev_psnr = gt_psnr
        return new_coord, img_paths # new_coord (K+1,3)
    
    def cleanup(self):
        vp_saves_path = self.vp_true_out_path + str(self.episode)
        shutil.rmtree(vp_saves_path)

        gt_true_path = self.gt_path + '/' + str(self.episode)
        shutil.rmtree(gt_true_path)

        gt_render_path = self.vp_render_out_path + '/' + str(self.episode)
        shutil.rmtree(gt_render_path)

if __name__ == '__main__':
    expt_name = 'srn_car'
    gt_save_dir = '/home/marmot/Pranav/latest/dev/test/gt/'
    vp_true_save_dir = '/home/marmot/Pranav/latest/dev/test/view_true/'
    vp_render_save_dir = '/home/marmot/Pranav/latest/dev/test/view_render/'
    weights_path = '/home/marmot/Pranav/latest/dev/utils/checkpoints'
    device = torch.device('cuda')

    test = Env(np.array([1.0, 1.0, 1.0]), 0, expt_name, gt_save_dir, vp_true_save_dir, vp_render_save_dir, weights_path, device)

    val = test.eval_step(np.array([-0.5, -0.5, 1.0]), True)
    print('step 2 delta PSNR - ', val)
    val = test.eval_step(np.array([-0.5, 0.5, 1.0]), True)
    print('step 3 delta PSNR - ', val)
    val = test.eval_step(np.array([0.5, -0.5, 1.0]), True)
    print('step 4 delta PSNR - ', val)