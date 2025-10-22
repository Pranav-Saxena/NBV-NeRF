import argparse
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(__file__))

import util
import blender_interface

p = argparse.ArgumentParser(description='Renders given obj file by rotation a camera around it.')
p.add_argument('--mesh_path', type=str, required=True, help='Path to obj file')
p.add_argument('--ep_num', type=int, required=True, help='Current episode number')
p.add_argument('--out_path', type=str, required=True, help='Saves captured images here')
p.add_argument('--num_obs', type=int, required=True, help='Number of images in ground truth, equally spaced')
p.add_argument('--sphere_radius', type=float, required=True, help='Capture radius')

argv = sys.argv
argv = sys.argv[sys.argv.index("--") + 1:]

opt = p.parse_args(argv)

# instance_name = opt.mesh_path.split('/')[-3]
# instance_dir = os.path.join(opt.out_path, instance_name)

renderer = blender_interface.BlenderInterface(resolution=128)

cam_locations = util.sample_spherical(opt.num_obs, opt.sphere_radius)

obj_location = np.zeros((1,3))
cv_poses = util.look_at(cam_locations, obj_location)

blender_poses = [util.cv_cam2world_to_bcam2world(m) for m in cv_poses]

shapenet_rotation_mat = np.array([[1.0000000e+00,  0.0000000e+00,  0.0000000e+00],
                                  [0.0000000e+00, -1.0000000e+00, -1.2246468e-16],
                                  [0.0000000e+00,  1.2246468e-16, -1.0000000e+00]])
rot_mat = np.eye(3)
hom_coords = np.array([[0., 0., 0., 1.]]).reshape(1, 4)
obj_pose = np.concatenate((rot_mat, obj_location.reshape(3,1)), axis=-1)
obj_pose = np.concatenate((obj_pose, hom_coords), axis=0)
# try:
#     num_items = len(os.listdir(opt.out_dir))
# except:
#     num_items=0
out_path = opt.out_path + '/' + str(opt.ep_num)
out_dir = out_path #os.path.join(out_path, str(num_items))
print('OUT DIR - ', out_dir)
renderer.import_mesh(opt.mesh_path, scale=1., object_world_matrix=obj_pose)
renderer.render(out_dir, blender_poses, write_cam_params=True)
# renderer.testpose()