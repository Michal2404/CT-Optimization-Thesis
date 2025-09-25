"""
Created on Tue Nov 21 11:47:04 2023
ROTATION_QUALITY_METRICS_V1!
Normaler Ansatz mit 8 Vektoren, die optimiert werden.
@author: mic52380
"""
from config import *
import numpy as np
import trimesh
from copy import copy
from write_trajectory import write_trajectory
from tqdm import tqdm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from independence_metrics import *
from scipy.spatial.transform import Rotation as R
import multiprocessing

'''
class Phantom is used for calculating quality-metrics for a projection from given coordinates.
The order of transformations of the mesh (-beta, -alpha, 0 ,'ryzx') corresponds to the inverted 
transformations of the coordinate system, which are computed in the following order (alpha, beta, 0, 'rzyx').
Projection's length is computed along z-Axis. 
Example:
We want to have a projection from the angle (alpha=30, beta=60). For that, we rotate the mesh -60 degrees around
y-Axis and -30 degrees around z-Axis. Then we project along z -Axis. This corresponds to rotating the coordinate
system 30 degrees around z-Axis and 60 degrees around y-Axis.
'''
class Phantom:
    
    def __init__(self, PHANTOM_ADDRESS, PITCH):
        # load the stl and create trimesh object/numpy array of it
        self.mesh = trimesh.load_mesh(PHANTOM_ADDRESS)
        #size of voxel
        self.PITCH = PITCH
        # to calculate modified squared sum quality metric, 30% of maximum edge length
        self.l_thres = np.max(self.mesh.extents)*0.3
        print(f'l_thres={self.l_thres}mm')
        
    def metrics(self, coordinates, pose_list=None):
        # rotate and calculate the various metrics
        # mesh copied so that rotations do not stack
        mesh = copy(self.mesh)
        alpha, beta = coordinates
        R = trimesh.transformations.euler_matrix(-beta, -alpha, 0, 'ryzx')
        mesh = mesh.apply_transform(R)
        mesh_voxelized = mesh.voxelized(self.PITCH).fill()
        mesh_matrix = mesh_voxelized.matrix
        # project into a 2D array
        img = mesh_matrix.sum(axis=2)
        # return modified sqared sum, in mm^4

        return np.sum(img*np.sum(img*np.maximum(0,img-self.l_thres))*self.PITCH**2)


'''
Function to rotate a given set of coordinates fully around the sphere.
'''
def rotatePosesAllAround(phantom, coordinates, STEP_COUNT, process_i, NUM_PROCESSES):
    # Define the angular step size for the rotations
    step_size               = 2 * np.pi / STEP_COUNT
    best_quality_score_set  = np.inf
    worst_quality_score_set = 0
    best_coordinates        = coordinates.copy()
    worst_coordinates       = coordinates.copy()
    
    # Define rotation matrices around y and x Axis. We rotate 360 around z Axis and 180 around x Axis.
    rotation_z_axis         = np.array([0, 0, 1])
    rotation_matrix_z       = R.from_rotvec(step_size * rotation_z_axis)
    rotation_x_axis         = np.array([1, 0, 0])
    rotation_matrix_x       = R.from_rotvec(step_size * rotation_x_axis)
    
    # Define the initial rotation around x Axis for a given process
    rotation_matrix_x_init  = R.from_rotvec((np.pi/NUM_PROCESSES) * process_i * rotation_x_axis)
    k_start                 = process_i * ((STEP_COUNT//2)//NUM_PROCESSES)
    k_end                   = (process_i+1) * ((STEP_COUNT//2)//NUM_PROCESSES)
    
    # Get the initial rotation
    coordinates_cartesian = spherical_to_cartesian(coordinates)
    for j in range(len(coordinates_cartesian)):
        coordinates_cartesian[j] = rotation_matrix_x_init.apply(coordinates_cartesian[j])
    coordinates = cartesian_to_spherical(coordinates_cartesian)

    for k in tqdm(range(k_start, k_end)):

        for i in tqdm(range(STEP_COUNT)):

            quality_score = np.array([phantom.metrics(x) for x in coordinates])


            quality_score_set = np.sum(quality_score)
            print(quality_score_set)
            plot(spherical_to_cartesian(coordinates), rotation_angles=[step_size*i, step_size*k])           
            if quality_score_set < best_quality_score_set:
                best_quality_score_set = quality_score_set
                best_coordinates = coordinates.copy()       
            if quality_score_set > worst_quality_score_set:
                worst_quality_score_set = quality_score_set
                worst_coordinates = coordinates.copy()
                
            # rotate around z-Axis
            coordinates_cartesian = spherical_to_cartesian(coordinates)
            for j in range(len(coordinates_cartesian)):
                coordinates_cartesian[j] = rotation_matrix_z.apply(coordinates_cartesian[j])
            coordinates = cartesian_to_spherical(coordinates_cartesian) 
            
        # Finish the rotation to get the full rotation
        coordinates_cartesian = spherical_to_cartesian(coordinates)
        for j in range(len(coordinates_cartesian)):
            coordinates_cartesian[j] = rotation_matrix_z.apply(coordinates_cartesian[j])
        coordinates = cartesian_to_spherical(coordinates_cartesian) 
        
        # rotate around x-Axis
        coordinates_cartesian = spherical_to_cartesian(coordinates)
        for j in range(len(coordinates_cartesian)):
            coordinates_cartesian[j] = rotation_matrix_x.apply(coordinates_cartesian[j])
        coordinates = cartesian_to_spherical(coordinates_cartesian)


    

    return best_quality_score_set, best_coordinates, worst_quality_score_set, worst_coordinates


'''
multiprocessing function to get data from all initialized processes and to merge them
'''
def process_data(phantom, coordinates, result_queue, STEP_COUNT, process_i, NUM_PROCESSES):
    try:
        result_best_set, result_best_coords, result_worst_set, result_worst_coords = rotatePosesAllAround(phantom, coordinates, STEP_COUNT, process_i, NUM_PROCESSES)
        results_chunk = []
        results_chunk.append(result_best_set)
        results_chunk.append(result_best_coords)
        results_chunk.append(result_worst_set)
        results_chunk.append(result_worst_coords)
        result_queue.put(results_chunk)
    except Exception as e:
        print(f'Error in process {i}: {e}')
    

'''
Visualize rotated mesh
'''
def plot_3d(mesh, coordinates, flag=None):
    # Create a Matplotlib 3D 
     mesh = mesh.copy()
     alpha, beta = coordinates
     R = trimesh.transformations.euler_matrix(-beta, -alpha, 0, 'ryzx')
     mesh = mesh.apply_transform(R)
     fig = plt.figure()
     ax = fig.add_subplot(111, projection='3d')     
     # Plot the mesh
     ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2], triangles=mesh.faces, cmap='viridis')
     # Set plot labels and title
     ax.set_xlabel('X')
     ax.set_ylabel('Y')
     ax.set_zlabel('Z')
     plt.title(f'rotation angles = {np.rad2deg(coordinates)}')
     # Show the plot
     plt.savefig(f'plots/phantom_{np.rad2deg(coordinates)}_{flag}.png')
     plt.close()


'''
Visualize projection from given coordiantes
'''
def plot_projections(phantom, coordinates, flag=None, get_size = False, save_fig = True):
    # rotate and calculate the various metrics
    # mesh copied so that rotations do not stack
    mesh = phantom.mesh.copy()
    alpha, beta = coordinates
    R = trimesh.transformations.euler_matrix(-beta, -alpha, 0, 'ryzx')
    mesh = mesh.apply_transform(R)
    mesh_voxelized = mesh.voxelized(phantom.PITCH*0.5).fill()
    mesh_matrix = mesh_voxelized.matrix  
    # project into a 2D array
    img = mesh_matrix.sum(axis=2)
    if save_fig:
        # Plot a projection and save to .png
        plt.imshow(img, interpolation='nearest')
        plt.savefig(f'plots/projection_{np.rad2deg(coordinates)}_{flag}.png')
        plt.close()
    # Return the size of the max extents of a given projection to calculate the optimal distance between source and object
    if get_size:    
        img_size = getProjectionSize(img, coordinates)
        return img_size


def getProjectionSize(img, coords):
    print(np.shape(img))
    
    # Find the coordinates of non-zero pixels
    nonzero_coords = np.column_stack(np.where(img != 0))
    # Calculate pairwise distances between non-zero pixels
    distances = squareform(pdist(nonzero_coords))
    # Find the maximum distance
    max_distance = np.max(distances)
    # Find the indices corresponding to the maximum distance
    max_indices = np.unravel_index(np.argmax(distances), distances.shape)
    # Get the coordinates of the pixels with maximum distance
    pixel1_coords = nonzero_coords[max_indices[0]]
    pixel2_coords = nonzero_coords[max_indices[1]]
    
    print("Coordinates of pixel 1:", pixel1_coords)
    print("Coordinates of pixel 2:", pixel2_coords)
    print("Maximum Distance between non-zero pixels:", max_distance)
    
    return max_distance

if __name__ == '__main__':
    # get the geometrically optimize set of POSE_COUNT poses
    limits              = np.array([[-np.pi, np.pi],[0, np.pi/2]])
    coords_init         = np.array([(random.uniform(*limits[0]), random.uniform(*limits[1])) for _ in range(POSE_COUNT)])
    coords_opt          = optimizer(POSE_COUNT, coords_init, iterations=10, version='v1', constraints=None)
    coords_opt          = coords_opt.reshape(-1, 2)
    phantom             = Phantom(PHANTOM_ADDRESS, PITCH)
    plot_vectors(coords_init, 'g', cost_function(coords_init))
    # Create a multiprocessing queue to collect results
    result_queue = multiprocessing.Queue()
    
    # Create processes
    processes = []
    for i in range(NUM_PROCESSES):
        print(f'i: {i}')
        p = multiprocessing.Process(target=process_data, args=(phantom, coords_opt, result_queue, STEP_COUNT, i, NUM_PROCESSES))
        processes.append(p)
        p.start()
    
    # Wait for all processes to finish
    for p in processes:
        print('joining processes')
        p.join()
    
    # Collect results from the queue
    results = []
    while not result_queue.empty():
        results.append(result_queue.get())
    
    # Get the worst quality set and best quality set for the worst case analyze
    best_quality = np.inf
    worst_quality = 0
    best_set = coords_opt
    worst_set = coords_opt 
    for results_process in results:
        if results_process[0] < best_quality:
            best_quality = results_process[0]
            best_set = results_process[1]
        if results_process[2] > worst_quality:
            worst_quality = results_process[2]
            worst_set = results_process[3]          
    print(f'best_quality = {best_quality}')
    print(f'best_set = {np.rad2deg(best_set)}')
    print(f'worst_quality = {worst_quality}')
    print(f'worst_set = {np.rad2deg(worst_set)}')
    
    # Plot best and worst projections and get the sizes for each projection for optimization of the source distance
    sizes = []
    for coordinates in best_set:
        plot_3d(phantom.mesh, coordinates, flag="best")
        size = plot_projections(phantom, coordinates, flag="best", get_size=True)
        sizes.append(size)
   
    # Print the optimized distances of Source to the object
    # size_catty is the size of the projection from the reference position (0,0). To compute lqor we use different formula.
    # The different formula is basically the proportion of the arch length (=1790mm) to the edge length of the detector (=300mm) times hr
    size_catty = plot_projections(phantom, (np.deg2rad(0),np.deg2rad(90)), get_size=True, save_fig=False)
    
    for i, size in enumerate(sizes):
        print(f'Abstand Quelle-Objekt for projection {np.rad2deg(best_set[i])} = {size/size_catty * 100} % of lqor')
    
    # for FLUX the angles need to by transformed:
    # alpha = -alpha
    # beta = 90 - beta
    # for KUKA only beta is transformed:
    # beta = 90 - beta
    bestcase_points_xml = best_set.copy()
    bestcase_points_xml[:,1] = np.pi/2 - bestcase_points_xml[:,1]
    bestcase_points_xml[:,0] = -bestcase_points_xml[:,0] 
    worstcase_points_xml = worst_set.copy()
    worstcase_points_xml[:,1] = np.pi/2 - worstcase_points_xml[:,1]
    worstcase_points_xml[:,0] = -worstcase_points_xml[:,0]
    
    # Saving the results to .xml File which is compatible with FLUX. 
    # REMEMBER to set alpha = -alpha when applying the angles for KUKA.
    #write_trajectory(MODEL  + '_random', coords_init, s_distance=SOURCE_DISTANCE, d_distance=DETECTOR_DISTANCE, img_size=IMAGE_SIZE)
    #write_trajectory(MODEL + '_worst', worstcase_points_xml, s_distance=SOURCE_DISTANCE, d_distance=DETECTOR_DISTANCE, img_size=IMAGE_SIZE)
    