import numpy as np



class near_sampling:
    def __init__(self, start_coord, sphere_radius) -> None:
        self.world_coords = start_coord
        self.radius = sphere_radius
    
    def sample_near_point(self, curr_coord, dist_range):
        while True:
            rand_x = np.random.uniform(-1, 1)
            rand_y = np.random.uniform(-1, 1)
            rand_z = np.random.uniform(-1, 1)
            new_coord = np.array([rand_x, rand_y, rand_z])
            unit_vector = new_coord / (np.linalg.norm(new_coord, axis=-1, keepdims=True) + 1e-9) # Randomly sample a new coord
            # dist_to_walk = np.random.uniform(dist_range[0], dist_range[1])
            radius = np.random.uniform(0.5, 1.5)
            new_coord = radius*unit_vector
            vector = new_coord

            # Use below for RL agent when want to move only a certain distance towards a new direction

            # vector = curr_coord + dist_to_walk * radius * unit_vector
            # dist = np.linalg.norm(curr_coord - vector)
            # print(dist)
            # if dist > dist_range[0] and dist < dist_range[1]: # Found a point within range
            # try:
            #     self.world_coords = np.concatenate((vector, self.world_coords), axis=0)
            # except:
            #     self.world_coords = np.concatenate((np.array([vector]), self.world_coords), axis=0)
            # self.world_coords = self.world_coords.reshape(-1, 3)
            break
        return np.array(vector).reshape(1, 3)
        # return self.world_coords