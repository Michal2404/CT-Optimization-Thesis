# -*- coding: utf-8 -*-
"""
Geometric Independent Poses (GIP) are generated here and save to .txt file to be used in further optimization-steps
"""
from utils_pose_opimization import *

pose_count = POSE_COUNT
version = VERSION

if __name__ == '__main__':
    limits = np.array([[-np.pi, np.pi], [0, np.pi]])
    coordinates_init = np.array([(random.uniform(*limits[0]), random.uniform(*limits[1])) for _ in range(pose_count)])
    
    if version == 'random':
        coordinates_geom_opt = coordinates_init
    
    if version == 'classic_opt':
        coordinates_geom_opt = optimizer(pose_count, coordinates_init, version=version,
                                         constraints=None).reshape(-1, 2)
    
    print(coordinates_init)
    print(coordinates_geom_opt)
    # File path
    file_path = "GIP_24.txt"  
    # Writing array to file
    np.savetxt(file_path, coordinates_geom_opt)
    
    