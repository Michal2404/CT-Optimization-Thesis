#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 20 12:17:41 2023

@author: luisascharff
"""
# Imports 
import numpy as np
import trimesh.repair
from tqdm import tqdm
from meshreco import *


############################################# BASIC VARIABLES #################################

# Define lists for storing values
mesh_lst = []
vol_lst = []
height_lst = []
width_lst = []

# Set basic parameters
dim_sim = [512, 512, 512]

# Folder_path_sim: Path to the simulation images
folder_path_sim = '../../FLUX_Images/BASim/benchy_circular_24_sw'

# Name_sim: Name of single images (without the numbers) -> xxxxx_0001.png -> xxxxx is name_sim
name_sim = 'benchy_circular_24_sw'

# Variables for scaling
scale_sim = .1 # Scalling factor .1 due to defined voxel-size of the phantom (Michal 31.10.2023)
scale_orig = 1 

# Dimension of original object (Used for 3D Plot)
dim_orig = [512, 512, 512]

# Filepath_orig: Path to the original STL model of Object
filepath_orig = '..\..\Models/3dbenchy.stl'

# Step for different thresholds -> np.arange([otsu_threshold, thresh_max, step]) like this
threshold_step = 100

# Maximum threshold
thresh_max = 20000

# Axes for transformation if axes of simulation do not match axes of original
transform_ax_1 = 0
transform_ax_2 = 2

################################################ FUNCTION CALL #################################
'''
Set basic parameters for simulation and original stl

_sim = Simulation variables
_orig = original variables
'''

# Calculate volume and threshold
empty_sim, volume_sim = image_to_array(dim_sim, folder_path=folder_path_sim, name=name_sim)
thresh_sim = threshold(volume=volume_sim, thresh_method=threshold_otsu)
thresh_min = threshold(volume=volume_sim, thresh_method=threshold_otsu, optimal_thresh=False)
print("Threshold and volume done.")
print(f'Threshold sim: {thresh_sim}')
print(f'Threshold min: {thresh_min}')


# Create histogram and get main mesh
histogram(volume=volume_sim, bins=max(dim_sim), thresh=thresh_sim)
mesh_sim = volume_to_mesh(volume_sim, dim=dim_sim, thresh=thresh_sim, show_bounding_box=True, show_plot=True)
print('Histogram and Mesh_Sim done.')


# Export and load reconstructed object
mesh_sim = scale_mesh(mesh_sim, scale=scale_sim, dim = dim_sim, show_plot=True)  # changed the dimension here for smaller Cat


# Load original Cat
mesh_orig = load_mesh(filepath_orig)
mesh_orig = scale_mesh(mesh_orig, scale=scale_orig, dim=dim_orig, show_plot=True)


# Calculate and compare volumes of meshes
vol_sim = volume_mesh(mesh_sim)
vol_orig = volume_mesh(mesh_orig)

# Calculate the percentage difference
percentage_difference = (abs(vol_sim - vol_orig) / vol_orig) * 100


if mesh_sim.is_watertight:
    print("Simulation Mesh is watertight!")
else:

    print("Simulation Mesh is not watertight! Please Check the Threshold, as it is most likely the reason")

print(f"Simulation Mesh Volume: {vol_sim:.2f}")
print(f"Original Mesh Volume: {vol_orig:.2f}")
print(f"Volume Difference (%): {percentage_difference:.2f}%")


# Transform mesh
mesh_sim = transform_mesh(mesh_sim, axis1=transform_ax_1, axis2=transform_ax_2, dim = dim_sim, show_plot=True)


# Create threshold list and compare values 


# Thresholds for plotting
thresh = np.arange(thresh_sim*0.8, thresh_sim*1.2, threshold_step)

print(thresh)

# Process volumes and append meshes to mesh list
process_volume(volume=volume_sim, dim=dim_sim, axis1=transform_ax_1, axis2=transform_ax_2, scale=scale_sim, threshold=thresh, list=mesh_lst)
    


# Plot transformed mesh
mesh_plot(mesh_sim, 'Transformed Reconstructed Mesh')

# Get Lists to store values
vol_lst, height_lst, width_lst, length_lst = get_mesh_params(mesh_lst)

print(f'Original Cat Volume: {mesh_orig.volume}')
print(f'Min Value Volume: {min(vol_lst)}')
print('Height of Original Cat:', get_height(mesh_orig))

optimal_height_thresh = plot_diff(thresh, [abs(h - get_height(mesh_orig)) for h in height_lst], 'Height', 'height')
optimal_volume_thresh = plot_diff(thresh, [abs(v - mesh_orig.volume) for v in vol_lst], 'Volume', 'volume')
optimal_width_thresh = plot_diff(thresh, [abs(w - get_width(mesh_orig)) for w in width_lst], 'Width', 'width')
optimal_length_thresh = plot_diff(thresh, [abs(l - get_length(mesh_orig)) for l in length_lst], 'Length', 'length')

# Print resulting Thresholds
print(f'Optimal Height Treshold: {optimal_height_thresh:.2f}')
print(f'Optimal Volume Treshold: {optimal_volume_thresh:.2f}')
print(f'Optimal Width Treshold: {optimal_width_thresh:.2f}')
print(f'Optimal Length Treshold: {optimal_length_thresh:.2f}')

# Create Optimal Meshes with Optimal Thresholds
optimal_meshes = [volume_to_mesh(volume_sim, dim=dim_sim, thresh=t, show_bounding_box=False, show_plot=False) for t in [optimal_volume_thresh, optimal_height_thresh, optimal_width_thresh, optimal_length_thresh]]

# Export Meshes, but scale them beforehand so that they are compatible with orignal catty.stl (Michal 31.10)
for i in range(len(optimal_meshes)):
    optimal_meshes[i] = scale_mesh(optimal_meshes[i], scale=scale_sim, dim = dim_sim, show_plot=False)


export_meshes(optimal_meshes, ['Mesh.stl', 'mesh_optimal_height_independence0.stl', 'mesh_optimal_width_independence0.stl', 'mesh_optimal_length_independence0.stl'])

opt_vol_sim = volume_mesh(optimal_meshes[0])
print(f'Simulation Mesh optimized volume: {opt_vol_sim:.2f}')
opt_percentage_difference = (abs(opt_vol_sim - vol_orig) / vol_orig) * 100
print(f"Optimized volume Difference (%): {opt_percentage_difference:.2f}%")
