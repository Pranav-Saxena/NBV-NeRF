import os
import util
import bpy
from mathutils import Matrix, Vector


class BlenderInterface():
    def __init__(self, resolution=128, background_color=(255,255,255)):
        self.resolution = resolution

        # Delete the default cube (default selected)
        bpy.ops.object.delete()

        # Deselect all. All new object added to the scene will automatically selected.
        self.blender_renderer = bpy.context.scene.render
  #      self.blender_renderer.use_antialiasing = False
        self.blender_renderer.resolution_x = resolution
        self.blender_renderer.resolution_y = resolution
        self.blender_renderer.resolution_percentage = 100
        self.blender_renderer.image_settings.file_format = 'PNG'  # set output format to .png

        self.blender_renderer.film_transparent  = 0
        color_settings = bpy.context.scene.view_settings
        color_settings.view_transform = 'Standard'

        world = bpy.context.scene.world
        # world.color = background_color

        #world.light_settings.use_environment_light = True
        #world.light_settings.environment_color = 'SKY_COLOR'
        world.use_nodes=True
        world.node_tree.nodes.clear()
        # world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1 # Adjust strength if needed
        # # Set environment color to 'SKY_COLOR'
        # world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1.0, 0.92)  # Adjust RGB values for sky color

        
        emission_node = world.node_tree.nodes.new(type='ShaderNodeEmission')
        emission_node.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)  # Set to pure white color (RGB)

        # Create a new world output node and link the emission node to it
        world_output = world.node_tree.nodes.new(type='ShaderNodeOutputWorld')
        world.node_tree.links.new(emission_node.outputs['Emission'], world_output.inputs['Surface'])

        # Optional: Adjust the strength of the emission node if needed
        emission_node.inputs['Strength'].default_value = 1.0

        # Update the scene to reflect changes
        bpy.context.view_layer.update()
        # bg_node = world.node_tree.nodes.new(type='ShaderNodeBackground')
        # bg_node.inputs['Color'].default_value = (1,1,1,0.9) 
        # world_output = world.node_tree.nodes.new(type='ShaderNodeOutputWorld')
        # world.node_tree.links.new(bg_node.outputs['Background'], world_output.inputs['Surface'])
        # bg_node.inputs['Strength'].default_value = 1.0
        # bpy.context.view_layer.update()

#        world.light_settings.environment_energy = 1.
        # world.mist_settings.use_mist = False
        # world.use_sky_paper = False
        # world.use_sky_blend = False
        # world.use_sky_real = False


#--------------------------------------------
        lamp1 = bpy.data.lights.new('lamp1','SUN')

        # lamp1 = bpy.data.lamps['Lamp']
        # lamp1.type = 'SUN'
        lamp1.use_shadow = False
        # lamp1.use_specular = False
        lamp1.energy = 1.

        # bpy.ops.object.lamp_add(type='SUN')
        bpy.ops.object.light_add(type='SUN')
        # lamp2 = bpy.data.lamps['Sun']
        lamp2=bpy.data.lights.new('lamp2','SUN')
        lamp2.use_shadow = False
        # lamp2.use_specular = False
        lamp2.energy = 1.

        bpy.data.objects['Sun'].rotation_euler = bpy.data.objects['Light'].rotation_euler
        bpy.data.objects['Sun'].rotation_euler[0] += 180

#-------edit this part----------------------------------------
        bpy.ops.object.light_add(type='SUN')
        # lamp2 = bpy.data.lamps['Sun.001']

        sun_dup = bpy.data.objects.get("Sun.001")


        lamp2 = sun_dup.data
        # lamp2=bpy.data.lights.new('lamp3','SUN')
        lamp2.use_shadow = False
        # lamp2.shadow_method = 'NOSHADOW'
        # lamp2.use_specular = False
        lamp2.energy = 0.3
        bpy.data.objects['Sun'].rotation_euler = bpy.data.objects['Light'].rotation_euler
        bpy.data.objects['Sun.001'].rotation_euler[0] += 90

#----dump-----------
        # print(sun)
        # for obj in bpy.data.objects:
        #     print(obj.name)
        # sun.select_set(True)
        # bpy.context.view_layer.objects.active = sun
        # bpy.ops.object.duplicate()
        # sun_dup = bpy.context.object
        # sun_dup.name = "Sun.001"
# ---------------------------------------------------------------------------------------------------------------------------------------------
        # Set up the camera
        self.camera = bpy.context.scene.camera
        self.camera.data.sensor_height = self.camera.data.sensor_width # Square sensor
        util.set_camera_focal_length_in_world_units(self.camera.data, 525./512*resolution) # Set focal length to a common value (kinect)

        bpy.ops.object.select_all(action='DESELECT')


    def import_mesh(self, fpath, scale=1., object_world_matrix=None):
        ext = os.path.splitext(fpath)[-1]
        if ext == '.obj':
            bpy.ops.import_scene.obj(filepath=str(fpath), split_mode='OFF')
        elif ext == '.ply':
            bpy.ops.import_mesh.ply(filepath=str(fpath))

        obj = bpy.context.selected_objects[0]
        util.dump(bpy.context.selected_objects)
        # print(obj.name)
        obj.hide_viewport = False
        obj.hide_render = False
        for collection in bpy.data.collections:
            if obj.name in collection.objects:
                collection.hide_viewport = False
                collection.hide_render = False
        obj.display_type = 'SOLID'  # Options include 'BOUNDS', 'WIRE', 'SOLID', 'TEXTURED'

        # Update the scene to reflect changes
        bpy.context.view_layer.update()

        if object_world_matrix is not None:
            obj.matrix_world = object_world_matrix

        bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
        obj.location = (0., 0., 0.) # center the bounding box!

        if scale != 1.:
            bpy.ops.transform.resize(value=(scale, scale, scale))

        # Disable transparency & specularities
        M = bpy.data.materials
        # print(M)
        # for i in range(len(M)):
        #     print(M[i])
        #     M[i].use_transparency = False
        #     M[i].specular_intensity = 0.0

        # Disable texture interpolation
        T = bpy.data.textures
        # print(T)
        for i in range(len(T)):
            try:
                # print("suceeded")
                T[i].use_interpolation = False
                T[i].use_mipmap = False
                T[i].use_filter_size_min = True
                T[i].filter_type = "BOX"
            except:
                # print("herre in excpeto")
                continue

    def render(self, output_dir, blender_cam2world_matrices, write_cam_params=False):

        if write_cam_params:
            img_dir = os.path.join(output_dir, 'rgb')
            pose_dir = os.path.join(output_dir, 'pose')

            util.cond_mkdir(img_dir)
            util.cond_mkdir(pose_dir)
        else:
            img_dir = output_dir
            util.cond_mkdir(img_dir)

        if write_cam_params:
            K = util.get_calibration_matrix_K_from_blender(self.camera.data)
            with open(os.path.join(output_dir, 'intrinsics.txt'),'w') as intrinsics_file:
                intrinsics_file.write('%f %f %f 0.\n'%(K[0][0], K[0][2], K[1][2]))
                intrinsics_file.write('0. 0. 0.\n')
                intrinsics_file.write('1.\n')
                intrinsics_file.write('%d %d\n'%(self.resolution, self.resolution))

        for i in range(len(blender_cam2world_matrices)):
            self.camera.matrix_world = blender_cam2world_matrices[i]

            # Render the object
            if os.path.exists(os.path.join(img_dir, '%06d.png' % i)):
                continue

            # Render the color image
            self.blender_renderer.filepath = os.path.join(img_dir, '%06d.png'%i)
            bpy.ops.render.render(write_still=True)

            if write_cam_params:
                # Write out camera pose
                RT = util.get_world2cam_from_blender_cam(self.camera)
                cam2world = RT.inverted()
                # print("cam 2 world",type(cam2world))
                # print("here")
                # rot = Matrix(
                #     ((0, -1, 0, 0),
                #     (1, 0, 0, 0),
                #     (0, 0, 1, 0),
                #     (0, 0, 0, 1))
                # )
                # cam2world = rot @ cam2world
                with open(os.path.join(pose_dir, '%06d.txt'%i),'w') as pose_file:
                    matrix_flat = []
                    for j in range(4):
                        for k in range(4):
                            # if j==1:
                            #     i=2
                            # elif j==2:
                            #     i=1
                            # else:
                                # i=j
                            matrix_flat.append(cam2world[j][k])

                    pose_file.write(' '.join(map(str, matrix_flat)) + '\n')

        # Remember which meshes were just imported
        meshes_to_remove = []
        for ob in bpy.context.selected_objects:
            meshes_to_remove.append(ob.data)

        bpy.ops.object.delete()

        # Remove the meshes from memory too
        for mesh in meshes_to_remove:
            bpy.data.meshes.remove(mesh)
        for obj in bpy.context.scene.objects:
            print(obj.name)

    def render_across_ep(self, output_dir, img_id, blender_cam2world_matrices, write_cam_params=False):

        if write_cam_params:
            img_dir = os.path.join(output_dir)
            pose_dir = os.path.join(output_dir)

            util.cond_mkdir(img_dir)
            util.cond_mkdir(pose_dir)
        else:
            img_dir = output_dir
            util.cond_mkdir(img_dir)

        print(output_dir)

        if write_cam_params and img_id == 0:
            K = util.get_calibration_matrix_K_from_blender(self.camera.data)
            with open(os.path.join(output_dir, 'intrinsics.txt'),'w') as intrinsics_file:
                intrinsics_file.write('%f %f %f 0.\n'%(K[0][0], K[0][2], K[1][2]))
                intrinsics_file.write('0. 0. 0.\n')
                intrinsics_file.write('1.\n')
                intrinsics_file.write('%d %d\n'%(self.resolution, self.resolution))

        for i in range(len(blender_cam2world_matrices)):
            self.camera.matrix_world = blender_cam2world_matrices[i]

            # Render the object
            if os.path.exists(os.path.join(img_dir, '%06d.png' % img_id)):
                continue
            print(img_dir, '%06d.png' % img_id)

            # Render the color image
            self.blender_renderer.filepath = os.path.join(img_dir, '%06d.png'%img_id)
            bpy.ops.render.render(write_still=True)

            if write_cam_params:
                # Write out camera pose
                RT = util.get_world2cam_from_blender_cam(self.camera)
                cam2world = RT.inverted()
                with open(os.path.join(pose_dir, '%06d.txt'%img_id),'w') as pose_file:
                    matrix_flat = []
                    for j in range(4):
                        for k in range(4):
                            matrix_flat.append(cam2world[j][k])

                    pose_file.write(' '.join(map(str, matrix_flat)) + '\n')

        # Remember which meshes were just imported
        meshes_to_remove = []
        for ob in bpy.context.selected_objects:
            meshes_to_remove.append(ob.data)

        bpy.ops.object.delete()

        # Remove the meshes from memory too
        for mesh in meshes_to_remove:
            bpy.data.meshes.remove(mesh)
        for obj in bpy.context.scene.objects:
            print(obj.name)

    def testpose(self):
        bpy.ops.curve.primitive_bezier_circle_add(radius=1, location=(0, 0, 0))

        # Add a camera to the scene
        bpy.ops.object.camera_add(location=(0,0,-0.2))
        camera = bpy.context.object

        # Add an empty object (used as the tracking target)
        # bpy.ops.object.empty_add(location=(0, 0, 0))
        # empty = bpy.context.object
        # for obj in bpy.context.scene.objects:
        #     if obj.type == 'MESH':
        #         print(obj.name)

        # car =  bpy.data.objects.get("car")
        bpy.ops.object.empty_add(location=(0, 0, 0))
        empty = bpy.context.object
        # Make the camera track the empty object
        track_constraint = camera.constraints.new(type='TRACK_TO')
        track_constraint.target = empty
        track_constraint.track_axis = 'TRACK_NEGATIVE_Z'
        track_constraint.up_axis = 'UP_Y'
        empty.location = (0, 0, 0)
        empty.keyframe_insert(data_path="location", frame=1)
        empty.location = (10, 0, 0)
        empty.keyframe_insert(data_path="location", frame=100)
        # Move the camera around and get its locations
        camera_locations = []
        for frame in range(1, 101):
            bpy.context.scene.frame_set(frame)
            loc = camera.location.copy()
            camera_locations.append((frame, loc.x, loc.y, loc.z))

        # Print the camera locations
        for frame, x, y, z in camera_locations:
            print(f"Frame {frame}: Location ({x}, {y}, {z})")

