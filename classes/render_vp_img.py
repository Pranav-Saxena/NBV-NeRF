import argparse
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(__file__))

import util
import blender_interface

p = argparse.ArgumentParser(description='Renders image at given viewpoint')
p.add_argument('--mesh_fpath', type=str, required=True, help='Path to obj file')
p.add_argument('--output_dir', type=str, required=True, help='Save output image at')
p.add_argument('--img_id', type=str, required=True, help='Name of saved image')
p.add_argument('--ep_num', type=str, required=True, help='Episode Number')
p.add_argument('--cam_x',type=float,required=True, help = "x coord of cam loc")
p.add_argument('--cam_y',type=float,required=True, help = "y coord of cam loc")
p.add_argument('--cam_z',type=float,required=True, help = "z coord of cam loc")
argv = sys.argv
argv = sys.argv[sys.argv.index("--") + 1:]

opt = p.parse_args(argv)

# instance_name = opt.mesh_fpath.split('/')[-3]
# instance_dir = os.path.join(opt.output_dir, instance_name)

renderer = blender_interface.BlenderInterface(resolution=128)

cam_locations = np.array([[float(opt.cam_x), float(opt.cam_y), float(opt.cam_z)]]) #[[float(opt.cam_x),float(opt.cam_y),float(opt.cam_z)]]
# cam_locations = np.array(cam_locations)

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
out_dir = opt.output_dir + opt.ep_num + '/' #+ opt.img_id #os.path.join(opt.output_dir,opt.img_id)

renderer.import_mesh(opt.mesh_fpath, scale=1., object_world_matrix=obj_pose)
renderer.render_across_ep(out_dir, int(opt.img_id), blender_poses, write_cam_params=True)
# renderer.testpose()