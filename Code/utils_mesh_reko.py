#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 20 12:15:22 2023

@author: luisascharff
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Jun 14 15:27:28 2023

@author: luisascharff
"""
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import io, exposure
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from skimage import measure
from skimage.filters import threshold_otsu
from tqdm import tqdm


################################# Function Definition ################################
''' 
Function to create array of greyscale values out of images.

@param dim: Int array, dimension of the images
@param folder_path: folder path where the images are stored
@param name: name of images set

@return: scaled array with greyscale values of the images
'''

def image_to_array(dim, folder_path, name):
    # extract dimensions from array
    x_dim, y_dim, z_dim = dim

    # create array body for images
    empty = np.zeros([x_dim, y_dim, z_dim])
    digits = 4
    num = z_dim - 1

    # extract information from files
    for i in range(num):
        full_path = f'{folder_path}//{name}_{(i) % num + 1:0{digits}}.png' # must change this if working with windows
        tmp = np.asarray(io.imread(full_path, as_gray=True))

        empty[:, i, :] = tmp
        if (i % 50 == 0):
            print(i)

    volume_crop = np.uint16((256 * 256) * empty)

    return empty, volume_crop

'''
Function to calculate threshold.

@param volume: array scaled to right dimension (output array from image_to_array function)
@param thresh_method: otsu by default, but can be changed to accomodate different thresholding methods
@param optimal_thresh: calculates optimal threshold for cat

@return: returns Integer value of threshold 
'''

def threshold(volume, thresh_method=threshold_otsu, optimal_thresh=True):
    if thresh_method == threshold_otsu:
        threshold = threshold_otsu(volume)
        if optimal_thresh == True:
            threshold = threshold * 1.33249

    return threshold

''' 
Function to plot the histogram.

@param volume: array scaled to right dimension (output array from image_to_array function)
@param bins: type Integer, number of bins
@param thresh: Integer value of threshold

@returns plot: histogram of image data with threshold
'''

def histogram(volume, bins, thresh):
    hist_orig, edges_orig = np.histogram(volume, bins=bins)

    # delete values at index 0
    # hist_orig = np.delete(hist_orig, 0)
    # edges_orig = np.delete(edges_orig, 0)

    # plot data
    plt.plot(edges_orig[:-1], hist_orig)
    plt.fill_between(edges_orig[:-1], hist_orig, step="pre", alpha=0.1)

    # plot threshold into histogram
    plt.axvline(thresh, color='r', ls='--', label=f'Threshold: {thresh:.2f}')
    plt.legend()

    # scale axes and set title
    plt.yscale('log')
    plt.title('Global Histogram')
    plt.show()

'''
Function to turn volume into mesh.

@param volume: array scaled to right dimension (output array from image_to_array function)
@param min_len: Integer value of minimal length of concatenated voxels, used to split noise voxels 
@param dim: Int array, dimension of images
@param show_bounding_box: if set to true, bounding box values will be shown
@param thresh: threshold 

@return mesh: biggest of the submeshes, watertight
'''

def volume_to_mesh(volume, dim, thresh, show_bounding_box=False, show_plot=False):
    # use marching cubes function to find out vertices and faces
    vert, face, _, _ = measure.marching_cubes(volume, level=thresh, step_size=2)

    # generate mesh from the vertices
    tmp_mesh = trimesh.Trimesh(vertices=vert, faces=face)

    # check if mesh is watertight
    if not tmp_mesh.is_watertight:
        tmp_mesh.fill_holes()

    # split the mesh into sub-meshes
    tmp_sub_meshes = tmp_mesh.split(only_watertight=False)

    max_diff = 0
    idx_vol = None

    for idx, i in enumerate(tmp_sub_meshes):
        trimesh.repair.fill_holes(i)
        bounds = i.bounds
        diff = bounds[1] - bounds[0]
        vol = diff[0] * diff[1] * diff[2]

        if vol > max_diff:  # Corrected the comparison operator here
            max_diff = vol
            idx_vol = idx

    # if no watertight mesh found, raise an exception
    if idx_vol is None:
        raise ValueError("No watertight mesh found")

    mesh = tmp_sub_meshes[idx_vol]
    mesh.fill_holes()  # Call the fill_holes function

    ############ repair mesh #########
    problematic_faces = trimesh.repair.broken_faces(mesh)
    # Remove duplicate vertices
    mesh.merge_vertices()

    # Fill holes
    trimesh.repair.fill_holes(mesh)

    # If necessary, you can iterate through the vertices and faces to make custom repairs
    for idx, f in enumerate(problematic_faces):
        face = mesh.faces[f]
        # Modify or recreate the face as needed

    # After making changes, you might need to recompute various mesh properties
    mesh.process()
    mesh.fix_normals()

    # function to calculate the bounding box
    if show_bounding_box == True:
        # Calculate the minimum and maximum coordinates of the vertices
        min_coords = np.min(mesh.vertices, axis=0)
        max_coords = np.max(mesh.vertices, axis=0)
        bounds = tuple((min_coords, max_coords))

        # Calculate the extents of the bounding box using to_extents()
        extents = trimesh.bounds.to_extents(bounds)

        # Print the extents
        print("Bounding box extents:", extents[0])

    if show_plot == True:
        # create figure for plot
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Display the generated surfaces
        mesh_plot = Poly3DCollection(mesh.vertices[mesh.faces])
        mesh_plot.set_edgecolor('b')
        ax.add_collection3d(mesh_plot)
        ax.set_xlabel("x-axis")
        ax.set_ylabel("y-axis")
        ax.set_zlabel("z-axis")

        # set axis limits
        x_dim, y_dim, z_dim = dim
        ax.set_xlim(0, x_dim)
        ax.set_ylim(0, y_dim)
        ax.set_zlim(0, z_dim)
        plt.title('Plot of Mesh function')

        plt.show()

    return mesh

''' 
Function to export mesh

@param mesh: mesh to export
@param filename: name for exported mesh
'''

def export(mesh, filename):
    trimesh.exchange.stl.export_stl(mesh)
    mesh.export(filename)

'''
Function to export list of meshes with filenames
'''
def export_meshes(meshes, filenames):
    if len(meshes) != len(filenames):
        print("Number of meshes and filenames must be the same.")
        return

    for mesh, filename in zip(meshes, filenames):
        mesh.export(filename, file_type="stl")
        print(f"Mesh successfully exported to {filename}")

'''
Function to load mesh

@param filepath: filepath from where to load the .stl file
'''

def load_mesh(filepath):
    mesh = trimesh.load(filepath)

    return mesh

''' 
Function to scale mesh

@param mesh: mesh to scale
@param scale: Integer value for scaling
@param dim: Int array, dimension of images
@param show_plot: if True, reconstructed object will be plotted

@return mesh: scaled mesh
'''

def scale_mesh(mesh, scale, dim, show_plot=False):
    scale_factors = [scale for i in range(3)]
    mesh = mesh.apply_scale(scale_factors)

    # fix normals so we dont get negative volume
    mesh.fix_normals()

    if show_plot == True:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')

        mesh_plot = Poly3DCollection(mesh.vertices[mesh.faces])
        mesh_plot.set_edgecolor('b')
        ax.add_collection3d(mesh_plot)
        ax.set_xlabel("x-axis")
        ax.set_ylabel("y-axis")
        ax.set_zlabel("z-axis")

        # set axis limits
        x_dim, y_dim, z_dim = dim
        ax.set_xlim(0, x_dim)
        ax.set_ylim(0, y_dim)
        ax.set_zlim(0, z_dim)
        plt.title('Scaled Reconstructed Object')

        plt.show()

    return mesh

'''
Function to calculate volume

@param mesh: mesh where volume should be calculated

@return volume_mesh: float value of mesh volume
'''

def volume_mesh(mesh):
    if not mesh.is_watertight:
        print('Mesh is not watertight! Volume calculation might be inaccurate.')

    # store volume
    volume_mesh = mesh.volume

    return volume_mesh

'''
Function to compare volume of two meshes

@param mesh1: first mesh
@param mesh2: second mesh

@return volume_difference: returns difference of volumes
'''

def compare_volume(mesh1, mesh2):
    volume_difference = abs(mesh1.volume - mesh2.volume)

    return volume_difference

'''
Function to get the best fitting width

@:param mesh: mesh to measure

@:return length: length of mesh object
'''

def get_length(mesh):
    # Get the minimum and maximum x-coordinates of the vertices
    min_x = np.min(mesh.vertices[:, 0])
    max_x = np.max(mesh.vertices[:, 0])

    # Calculate the length by subtracting the minimum from the maximum
    length = max_x - min_x

    return length

'''
Function to get the best fitting length

@:param mesh_lst: list of meshes
@:param mesh_orig: mesh of the original object

@:return best_idx_l: index of smallest length difference
@:return min_diff: minimal difference between the original and the reconstructed length 
@:return diff_length_lst: list of length differences sorted by index of lengths in mesh_lst
'''

def best_length(mesh_lst, mesh_original):
    length_lst = []

    for mesh in mesh_lst:
        length = get_length(mesh)
        length_lst.append(length)

    orig_length = get_length(mesh_original)
    min_diff = np.infty
    diff_length_lst = []

    for idx, l in enumerate(length_lst):
        diff_l = abs(l - orig_length)
        diff_length_lst.append(diff_l)

        if diff_l < min_diff:
            min_diff = diff_l
            best_idx_l = idx

    return min_diff, best_idx_l, diff_length_lst

'''
Function to plot mesh

@param mesh: mesh to plot
@param title: title of the plot

@return: plot of the mesh with given title
'''

def mesh_plot(mesh, title):
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    mesh_plot = Poly3DCollection(mesh.vertices[mesh.faces])
    mesh_plot.set_edgecolor('b')
    ax.add_collection3d(mesh_plot)
    ax.set_xlabel("x-axis")
    ax.set_ylabel("y-axis")
    ax.set_zlabel("z-axis")

    # set axis limits
    x_dim, y_dim, z_dim = [50, 50, 50]
    ax.set_xlim(0, x_dim)
    ax.set_ylim(0, y_dim)
    ax.set_zlim(0, z_dim)
    plt.title(title)

    plt.show()

'''
Function to get width of mesh

@:param mesh: mesh to be measured
@:return width: width of the mesh
'''

def get_width(mesh):
    # Get the minimum and maximum y-coordinates of the vertices
    min_y = np.min(mesh.vertices[:, 1])
    max_y = np.max(mesh.vertices[:, 1])

    # Calculate the height by subtracting the minimum from the maximum
    width = max_y - min_y

    return width

'''
Function to get height of mesh

@:param mesh: mesh to be measured

@:return height: height of the mesh
'''

def get_height(mesh):
    # Get the minimum and maximum z-coordinates of the vertices
    min_z = np.min(mesh.vertices[:, 2])
    max_z = np.max(mesh.vertices[:, 2])

    # Calculate the height by subtracting the minimum from the maximum
    height = max_z - min_z

    return height

'''
Function to get the best fitting volume

@:param volume_lst: list of mesh volumes 
@:param orig_volume: volume of the original object

@:return min_idx: index of smallest volume difference
@:return min_val: minimal difference between the original and the reconstructed volume found in the volume list
@:return vol_diff: list of volume differences sorted by index of volumes in volume_lst
'''

def get_smallest_volume(volume_lst, orig_volume):
    min_val = np.infty
    min_idx = 0
    vol_diff = []

    for idx, vol in enumerate(volume_lst):
        volume = abs(vol - orig_volume)
        vol_diff.append(volume)

        if volume < min_val:
            min_val = volume
            min_idx = idx

    return min_idx, min_val, vol_diff

'''
Function to get the best fitting height

@:param height_lst: list of mesh heights 
@:param orig_height: height of the original object

@:return idx_h: index of smallest height difference
@:return min_diff_h: minimal difference between the original and the reconstructed height found in the height list
@:return diff_lst: list of volume differences sorted by index of volumes in volume_lst
'''

def get_height_difference(height_list, orig_height):
    min_diff_h = np.infty
    idx_h = 0
    diff_lst = []

    for idx, h in enumerate(height_list):
        diff = abs(h - orig_height)
        diff_lst.append(diff)

        if diff < min_diff_h:
            min_diff_h = diff
            idx_h = idx

    return min_diff_h, diff_lst, idx_h


'''
Function to get the best fitting width

@:param mesh_lst: list of meshes
@:param mesh_orig: mesh of the original object

@:return best_idx_w: index of smallest width difference
@:return min_diff: minimal difference between the original and the reconstructed width 
@:return diff_width_lst: list of width differences sorted by index of widths in mesh_lst
'''

def get_best_width(mesh_lst, mesh_orig):
    # Calculate widths
    width_lst = [get_width(mesh) for mesh in mesh_lst]
    orig_width = get_width(mesh_orig)

    # Initialize variables
    min_diff = np.inf
    best_idx_w = None
    diff_width_lst = []

    # Iterate over width_lst
    for idx, width in enumerate(width_lst):
        diff_width = abs(width - orig_width)
        diff_width_lst.append(diff_width)

        # Update min_diff and best_idx_w if necessary
        if diff_width < min_diff:
            min_diff = diff_width
            best_idx_w = idx

    return min_diff, best_idx_w, diff_width_lst

'''
Function to process volumes and create meshes from thresholds. Adds created meshes to defined list.

@:param volume: Simulation volume
@:param dim: Dimension of simulation
@:param axis1: Axis to be transformed if simulation axes do not equal original axes
@:param axis2: Second Axis to be transformed if simulation axes do not equal original axes
@:param threshold: List of Thresholds
@:param list: List to append meshes to (mesh_lst)
'''
def process_volume(volume, dim, scale, threshold, list, axis1 = None, axis2 = None,):
    for i in tqdm(threshold, desc="Processing volumes", unit="volume"):
        vol = volume_to_mesh(volume, dim=dim, thresh=i, show_bounding_box=False, show_plot=False)

        # Create a new mesh with the transformed vertices
        if axis1 and axis2 is not None:
            vol = transform_mesh(vol, axis1=axis1, axis2=axis2)

        vol = scale_mesh(vol, scale, dim=dim, show_plot=False)

        list.append(vol)

'''
Function to swap axes 

@param: mesh: Mesh where axes should be swapped
@param: axis1: First axis to swap
@param axis2: Second axis to swap

@return: transformed_mesh: Mesh with swapped axes
'''

def transform_mesh(mesh, dim, axis1=0, axis2=2, show_plot=False):
    # Copy the vertices of the mesh
    new_vertices = np.copy(mesh.vertices)
    
    # Swap the specified axes
    new_vertices[:, axis1], new_vertices[:, axis2] = mesh.vertices[:, axis2], mesh.vertices[:, axis1]

    # Create a new mesh with the transformed vertices
    transformed_mesh = trimesh.Trimesh(vertices=new_vertices, faces=mesh.faces)
    if show_plot == True:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')

        mesh_plot = Poly3DCollection(transformed_mesh.vertices[transformed_mesh.faces])
        mesh_plot.set_edgecolor('b')
        ax.add_collection3d(mesh_plot)
        ax.set_xlabel("x-axis")
        ax.set_ylabel("y-axis")
        ax.set_zlabel("z-axis")

        # set axis limits
        x_dim, y_dim, z_dim = dim
        ax.set_xlim(0, x_dim)
        ax.set_ylim(0, y_dim)
        ax.set_zlim(0, z_dim)
        plt.title('Scaled Reconstructed transformed Object')

        plt.show()

    return transformed_mesh

'''
Function to process meshes 

@param volume: volume to process (volume_sim)
@param dim: Dimension of Volume (dim_sim)
@param thresh: List of Thresholds (thresh)

@return: mesh, volume of mesh, height of mesh, width of mesh, length of mesh
'''

def process_mesh(volume, dim, thresh):
    vol = volume_to_mesh(volume, dim=dim, thresh=thresh, show_bounding_box=False, show_plot=False)
    vol = transform_mesh(vol)
    vol = scale_mesh(vol, 0.1, dim=dim, show_plot=False)
    return vol, volume_mesh(vol), get_height(vol), get_width(vol), get_length(vol)

'''
Function to plot the differences in geometric parameters of original object compared to reconstruction

@param: thresh: List of Thresholds
@param: diff: Geometric difference (height, length, width or volume)
@param: title: Title of Plot
@:param label: Height, Width, Length or Volume according to difference

@return: Optimal Threshold for chosen geometric property 
'''

def plot_diff(thresh, diff, title, label):
    plt.figure(figsize=(8, 8))
    plt.plot(thresh, diff, label='Difference')
    optimal_thresh = thresh[np.argmin(diff)]
    plt.axvline(optimal_thresh, ls='--', c='r', label=f'optimal {label} threshold: {optimal_thresh}')
    plt.xlabel('Threshold')
    plt.ylabel(f'{label} Difference')
    plt.title(f'Threshold vs {title} Difference')
    plt.grid(True)
    plt.legend()
    plt.show()
    return optimal_thresh

'''
Function to get geometric parameters from mesh

@param: meshes: Meshes (list) to get geometric parameters from

@return: volume, height, width, length of meshes in mesh list 
'''

def get_mesh_params(meshes):
    return zip(*[(volume_mesh(m), get_height(m), get_width(m), get_length(m)) for m in meshes])