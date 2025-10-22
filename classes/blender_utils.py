import numpy as np
import subprocess



class blender_utils:
    def __init__(self, currEpisode:int, mesh_path:str) -> None:
        self.ep_num = currEpisode
        # print(self.ep_num)
        self.mesh_path = mesh_path

    def get_gt_images(self, radius:float, num_imgs:int, out_path:str) -> None:
        command = [
            "blender", 
            "--background", 
            "--python", "/home/marmot/Apoorva/Active_perception/dev/parallelized/classes/render_gt.py", 
            "--", 
            "--out_path", f"{out_path}", 
            "--mesh_path", self.mesh_path,
            "--ep_num", f"{self.ep_num}", 
            "--num_obs", f"{num_imgs}", 
            "--sphere_radius", f"{radius}"
        ]

        result = subprocess.run(command, capture_output=True, text=True)    
        # print("stdout:", result.stdout)
        # print("stderr:", result.stderr)
        # print("returncode:", result.returncode)

    def get_viewpoint_img(self, viewpoint:np.array, out_path:str, img_idx:int) -> None:
        command = [
            "blender", 
            "--background", 
            "--python", "/home/marmot/Apoorva/Active_perception/dev/parallelized/classes/render_vp_img.py", 
            "--", 
            "--output_dir", f"{out_path}", 
            "--mesh_fpath", self.mesh_path, 
            "--ep_num", str(self.ep_num),
            "--img_id", str(img_idx),
            "--cam_x", str(viewpoint[0]),
            "--cam_y", str(viewpoint[1]),
            "--cam_z", str(viewpoint[2])
        ]

        result = subprocess.run(command, capture_output=True, text=True)

        # print("stdout:", result.stdout)
        # print("stderr:", result.stderr)
        # print("returncode:", result.returncode)





if __name__ == '__main__':
    base_path = '/home/marmot/Apoorva/Active_perception/dev/parallelized/'
    mesh_path = base_path + 'models/44/models/model_normalized.obj'
    gt_out_dir = base_path + 'classes/test/gt/'
    test_out_dir = base_path + 'classes/test/view/'
    test = blender_utils(22, mesh_path)
    test.get_gt_images(1.3, 25, gt_out_dir)
    test.get_viewpoint_img(np.array([1.0, 1.0, 1.0]), test_out_dir, 0)
    test.get_viewpoint_img(np.array([0.0, 0.0, 0.0]), test_out_dir, 1)
    test.get_viewpoint_img(np.array([0.5, 0.5, 0.5]), test_out_dir, 2)
