import matplotlib.pyplot as plt
import scipy.optimize as spo
import multiprocessing
import numpy as np
import trimesh
import random
import time
import math
from scipy.spatial.distance import pdist, squareform
from scipy.spatial.transform import Rotation as R
from mpl_toolkits.mplot3d import Axes3D
from math import sin, cos, atan2, sqrt
from multiprocessing import Pool
from itertools import product
from icecream import ic
from copy import copy
from tqdm import tqdm
from config import *


class Phantom:

    def __init__(self, PHANTOM_ADDRESS, PITCH):
        # load the stl and create trimesh object/numpy array of it
        self.mesh = trimesh.load_mesh(PHANTOM_ADDRESS)
        # size of voxel
        self.pitch = PITCH
        # to calculate modified squared sum quality metric, 30% of maximum edge length
        self.l_thres = np.max(self.mesh.extents) * 0.3
        print(f'l_thres={self.l_thres}mm')

    def metrics(self, coordinates, save_fig=True):
        # rotate and calculate the various metrics
        # mesh copied so that rotations do not stack
        mesh = copy(self.mesh)
        alpha, beta = coordinates
        R = trimesh.transformations.euler_matrix(-beta, -alpha, 0, 'ryzx')
        mesh = mesh.apply_transform(R)
        mesh_voxelized = mesh.voxelized(self.pitch).fill()
        mesh_matrix = mesh_voxelized.matrix
        # project into a 2D array
        img = mesh_matrix.sum(axis=2)
        # Create histogram without 0 pixels
        hist, bins = np.histogram(img.flatten(), bins=np.max(img), range=(1, np.max(img)))
        # Calculate the variance of each histogram
        variance = np.var(img.flatten())
        # Calculate the spread and Contrast
        spread = np.std(img)
        contrast = np.max(hist) / np.sum(hist)
        # Calculate modified squared sum of Durchstrahlungslänge
        d_laenge = np.sum(img * np.sum(img * np.maximum(0, img - self.l_thres)) * self.pitch ** 2 * 1e-9)
        # cost function: possilby small d_laenge and large contrast -> minimize u(x) = d_laenge / contrast
        u = d_laenge / contrast
        if save_fig:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
            ax1.bar(bins[:-1], hist, width=1, color='blue', alpha=0.7,
                    label=f'variance = {round(variance, 2)}\ncontrast = {round(contrast, 2)}\nd_länge = {round(d_laenge)}\nu = {u}')
            ax1.set_xlabel('Durchstrahlungslänge')
            ax1.set_ylabel('Frequency')
            ax1.set_title('Histogram')
            ax1.legend()

            ax2.imshow(img, interpolation='nearest')
            ax2.set_title(f'Projection {np.rad2deg(coordinates)}')

            # plt.show()
            plt.savefig(f'histograms/{np.rad2deg(coordinates)}.jpg')
            plt.close()

        return d_laenge, 1 / contrast


def getNormalsOBB(phantom, coordinates=[0, 0]):
    def getBasis(vectors):
        vectors = [tuple(vector) for vector in vectors]
        basis = []
        basis.append(vectors[0])
        for vector in vectors[1:]:
            vector_to_check = np.array(vector)
            vector_to_check = tuple(-vector_to_check)
            # Check if vector is linearly independent to basis vectors
            if vector_to_check not in basis:
                basis.append(vector)
        return basis
    # plotMesh(mesh, coordinates)

    # Get the mesh and rotate it for given coordinates
    mesh = phantom.mesh.copy()
    original_bbox = mesh.bounding_box
    original_dimensions = original_bbox.primitive.extents
    alpha, beta = coordinates
    R = trimesh.transformations.euler_matrix(-beta, -alpha, 0, 'ryzx')
    mesh = mesh.apply_transform(R)

    # Get the oriented bounding box of the mesh
    obb = mesh.bounding_box_oriented

    # Get the normal vectors for each face of the OBB
    normals_obb = obb.face_normals

    # Round the vectors for easier computations later
    normals_obb = np.array([[round(element, 4) for element in row] for row in normals_obb])
    # print(f"Normal Vectors of oriented Bounding Box Faces:\n{normals_obb}")

    # Convert inner lists to tuples for hashability
    normals_obb_tuples = [tuple(inner_list) for inner_list in normals_obb]

    # Use set to get unique elements
    unique_elements_set = set(normals_obb_tuples)

    # Convert back to lists
    unique_elements_list = [list(inner_tuple) for inner_tuple in unique_elements_set]
    # print(f"\nUnique Normal Vectors of OBB:\n{np.array(unique_elements_list)}")
    # plot_vex(normals_obb)

    # Get the basis (set of linear independent) unique vectors
    basis_normals_obb = getBasis(np.array(unique_elements_list))
    # print(f'\nBasis of Normal Vectors of OBB:\n{np.array(basis_normals_obb)}')
    return np.array(basis_normals_obb)


# coverts array of spherical points to an array of cartesian points
def spherical_to_cartesian(x_spherical):
    phi = x_spherical[:, 0]
    theta = x_spherical[:, 1]
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return np.column_stack([x, y, z])


# converts array of cartesian points to an array of spherical points
def cartesian_to_spherical(x_cartesian):
    spherical = []
    for point in x_cartesian:
        x, y, z = point
        theta = atan2(sqrt(x * x + y * y), z)
        phi = atan2(y, x)
        spherical.append([phi, theta])
    return np.array(spherical)


def cost_function(x_spherical_flat):
    x_spherical = x_spherical_flat.reshape(-1, 2)
    x_cartesian = spherical_to_cartesian(x_spherical)
    U = 0
    for m in range(1, len(x_cartesian)):
        for n in range(m + 1, len(x_cartesian) + 1):
            U = U + (np.dot(x_cartesian[m - 1], x_cartesian[n - 1])) ** (len(x_spherical_flat))

    return U


'''
In the optimize function runs the main part of the optimization process.
'''


def optimize(x_spherical, version, constraints=None):
    # Cost function works with flattened spherical coordinates
    x_spherical_flat = x_spherical.flatten()

    # initialize bounds
    bounds = [(None, None)] * len(x_spherical_flat)
    for i in range(0, len(x_spherical_flat), 2):
        for i in range(0, len(x_spherical_flat), 2):
            bounds[i] = (-np.pi, np.pi)  # Bounds for phi
            bounds[i + 1] = (0, np.pi)  # Bounds for theta

    # initialize constraints: constaraints is a 3 x 2 array constructed like this:
    # [[phi1, theta1], [phi2, theta2], [phi3, theta3]]
    con1 = lambda x: x[0] - constraints[0][0]
    con2 = lambda x: x[1] - constraints[0][1]
    con3 = lambda x: x[2] - constraints[1][0]
    con4 = lambda x: x[3] - constraints[1][1]
    con5 = lambda x: x[4] - constraints[2][0]
    con6 = lambda x: x[5] - constraints[2][1]

    cons = [{'type': 'eq', 'fun': con1},
            {'type': 'eq', 'fun': con2},
            {'type': 'eq', 'fun': con3},
            {'type': 'eq', 'fun': con4},
            {'type': 'eq', 'fun': con5},
            {'type': 'eq', 'fun': con6}]

    # Apply constraints only for v2
    if version == 'classic_opt':
        result = spo.minimize(cost_function, x_spherical_flat, method='SLSQP', bounds=bounds,
                              options={'ftol': 1e-1000, 'maxiter': 100})
    elif version == 'normalsOBB_opt':
        result = spo.minimize(cost_function, x_spherical_flat, method='SLSQP',
                              constraints=cons, options={'ftol': 1e-1000, 'maxiter': 100})

    return result.x


'''
Optimizer runs the function optimize x-times in a for loop and saves the best result
of all iterations.
'''


def optimizer(n, init_points, version, constraints):
    iterations = ITERATIONS
    best_result = optimize(init_points, version, constraints)

    for i in tqdm(range(iterations)):
        x = np.array([(random.uniform(-np.pi, np.pi), random.uniform(0, np.pi / 2))
                      for _ in range(n)])
        result = optimize(x, version, constraints)

        if cost_function(result) < cost_function(best_result):
            best_result = result
            print(f'Optimized f value is: {cost_function(best_result)}')

    return best_result




'''
Create 12 Variations of the given coordinates-set by rotating around every of the Main Axes in 90 degree steps. For every variation
look for a quality metrics.
'''


def getVariations(coordinates, phantom, constraints):
    best_quality_score_set = np.inf
    worst_quality_score_set = 0
    best_coordinates = coordinates.copy()
    worst_coordinates = coordinates.copy()
    step_size = np.pi / 2
    constraints_cartesian = spherical_to_cartesian(constraints)

    # Iterate over every Axis: rotate -> compute -> assign
    for i in range(3):
        rotation_axis = constraints_cartesian[i]
        #print(rotation_axis)
        rotation_matrix = R.from_rotvec(step_size * rotation_axis)

        # Iterate over 4 variations for every Axis
        for k in range(4):
            # Rotate every vector in the set
            coordinates_cartesian = spherical_to_cartesian(coordinates)
            for j in range(len(coordinates_cartesian)):
                coordinates_cartesian[j] = rotation_matrix.apply(coordinates_cartesian[j])
            coordinates = cartesian_to_spherical(coordinates_cartesian)

            # Compute the quality values
            quality_score = np.array([phantom.metrics(x) for x in coordinates])
            quality_score = quality_score[:, 0]
            print(quality_score)
            quality_score_set = np.sum(quality_score)

            # Assign new worst/best quality score if it's the case
            if quality_score_set < best_quality_score_set:
                best_quality_score_set = quality_score_set
                best_coordinates = coordinates.copy()
                #print(f'new BEST coordinates:\n{np.rad2deg(best_coordinates)}')
            if quality_score_set > worst_quality_score_set:
                worst_quality_score_set = quality_score_set
                worst_coordinates = coordinates.copy()

            print(f'quality_score_set after {k + 1} iteration, {i + 1} Axis: {quality_score_set}')
            print(f'BEST quality_score_set after {k + 1} iteration, {i + 1} Axis: {best_quality_score_set}\n')
            #plot(spherical_to_cartesian(coordinates), flag=f'{i + 1} Axis, {k + 1} variation')
            # plotMesh(mesh.copy(), spherical_to_cartesian(coordinates))

    print(f'BEST quality_score_set overall: {best_quality_score_set}\n')
    print(f'BEST coordinates overall: \n{np.rad2deg(best_coordinates)}\n')
    return best_quality_score_set, best_coordinates, worst_quality_score_set, worst_coordinates


def getProjectionSize(phantom, coordinates):
    # rotate and calculate the various metrics
    # mesh copied so that rotations do not stack
    mesh = phantom.mesh.copy()
    alpha, beta = coordinates
    R = trimesh.transformations.euler_matrix(-beta, -alpha, 0, 'ryzx')
    mesh = mesh.apply_transform(R)
    mesh_voxelized = mesh.voxelized(phantom.pitch * 0.5).fill()
    mesh_matrix = mesh_voxelized.matrix

    # project into a 2D array
    img = mesh_matrix.sum(axis=2)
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

    #print("Coordinates of pixel 1:", pixel1_coords)
    #print("Coordinates of pixel 2:", pixel2_coords)
    #print("Maximum Distance between non-zero pixels:", max_distance)

    return max_distance


def rotateOverGrid(grid, coordinates):
    grid_values = grid[:-1, :-1]
    print(f'shape of the grid: {np.shape(grid_values)}')
    rounding_factor = 360 / len(grid_values)
    coordinates_geom_opt_rounded = np.round(np.rad2deg(coordinates))
    print(f'geometrically optimized rounded coordinates:\n{coordinates_geom_opt_rounded}')
    quality_metrics_data = np.zeros(len(grid_values))
    quality_metrics_coordinates = []
    for i in range(len(grid_values)):
        # rotate coordinates and adjust overflown values
        coordinates_geom_opt_rounded[:, 0] += rounding_factor
        mask = coordinates_geom_opt_rounded[:, 0] > 180
        coordinates_geom_opt_rounded[mask, 0] = -180 + rounding_factor
        rotated_coordinates = coordinates_geom_opt_rounded.copy()
        quality_metrics_coordinates.append(rotated_coordinates)
        # check the quality and save to the array
        quality_value = 0
        for coordinate_pair in coordinates_geom_opt_rounded:
            phi_value = int(coordinate_pair[0] + 179)
            theta_value = int(coordinate_pair[1])
            quality_value += grid_values[phi_value, theta_value]
        quality_metrics_data[i] = quality_value

    # The minimal quality value corresponds to the best score, so we save the given coordinates as the best ones.
    #print(f'worst quality value: {max(quality_metrics_data)}, on the arg: {np.argmax(quality_metrics_data)}')
    #print(f'best quality value: {min(quality_metrics_data)}, on the arg: {np.argmin(quality_metrics_data)}')
    #print(f'best quality coordinates:\n{quality_metrics_coordinates[np.argmin(quality_metrics_data)]}')
    best_set = np.deg2rad(quality_metrics_coordinates[np.argmin(quality_metrics_data)])
    return best_set


def plot(x_cartesian, color, rotation_angles=None, flag=None):
    v = x_cartesian
    if rotation_angles is not None:
        rotation_z, rotation_x = rotation_angles
        plt.title(f'rotation angles: z = {round(np.rad2deg(rotation_z))}, x = {round(np.rad2deg(rotation_x))}')

    ax = plt.axes(projection='3d')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    start = [0, 0, 0]
    for i in range(len(v)):
        ax.quiver(start[0], start[1], start[2], v[i][0], v[i][1], v[i][2],  linewidth=1.5, arrow_length_ratio=0.3, color=color)
        ax.scatter( v[i][0], v[i][1], v[i][2], marker='o', color='yellow', s=120)

    u = np.linspace(-np.pi, np.pi, 100)
    v = np.linspace(0, np.pi, 100)

    x = 1 * np.outer(np.cos(u), np.sin(v))
    y = 1 * np.outer(np.sin(u), np.sin(v))
    z = 1 * np.outer(np.ones(np.size(u)), np.cos(v))

    ax.plot_surface(x, y, z, rstride=4, cstride=4, color='g', linewidth=0, alpha=0.08)
    
    
    # Adding lines of latitude
    for theta in np.linspace(0, np.pi, 9):
        x_line = np.outer(np.cos(u), np.sin(theta))
        y_line = np.outer(np.sin(u), np.sin(theta))
        z_line = np.outer(np.ones(np.size(u)), np.cos(theta))
        ax.plot_wireframe(x_line, y_line, z_line, color='black', alpha=0.1)

    
    if rotation_angles is not None:
        rotation_x_deg = str(round(np.rad2deg(rotation_x))).zfill(3)
        rotation_z_deg = str(round(np.rad2deg(rotation_z))).zfill(3)

        plt.savefig(f'rotation_plots/rot_{rotation_x_deg}_{rotation_z_deg}.png')
    if flag is not None:
        plt.savefig(f"rotation_plots/{flag}.png")
    else:
        plt.show()
    # plt.show()
