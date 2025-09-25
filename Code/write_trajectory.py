import numpy as np
import trimesh
from lxml import etree as ET
import os

R_COORDINATE_SYSTEMS = trimesh.transformations.euler_matrix(np.pi/2, -np.pi*1/2, 0, 'sxyz')

def write_trajectory(model, pose_list, s_distance, d_distance, img_size, N=np.Inf):
    """write a .xml file that describes the source and detector positions, 
    which FLUX can read as a raw type trajectory
    
    Parameters
    ----------
    model     : str
                name of the model, for naming the xml file
    pose_list : 1D numpy array
                from the pose optimization function, contains information about
                the optimal poses in the form of (alpha,beta)
    s_distance: float
                distance of object to source
    d_distance: float
                distance of object to detector
    img_size  : float
                size of detector in mm
    N         : int, optional
                how many poses should be written to the .xml file. Default is 
                to read all poses in pose_list.
    """
    N = min(N, len(pose_list))
    script_directory = os.path.dirname(os.path.abspath(__file__))
    xml_file_path = os.path.join(script_directory, '..', '..', 'FLUX_xml', f'{model}_{N}.xml')

    # build .xml file structure using a tree structure
    root = ET.Element("trajectory")
    for i,p in enumerate(pose_list): 
        if i >= N:
            break
        alpha, beta = p
        pose = ET.SubElement(root, "pose")
        pose.append(ET.Comment(f'this is pose no. {i+1}, {np.rad2deg(p)}'))
        # the two coord2 functions take the angles and transform them into 4x4
        # affine transformation matrices
        ET.SubElement(pose,'source').text = coord2source(alpha, beta, s_distance)
        ET.SubElement(pose,'image').text = coord2img(alpha, beta, d_distance, img_size)        
    tree = ET.ElementTree(root)
    i=0
    while os.path.exists(xml_file_path):
        i+=1
    tree.write(xml_file_path,encoding="utf-8", xml_declaration=True, pretty_print=True)

def coord2source(alpha, beta, dist, R_cs=R_COORDINATE_SYSTEMS):
    R = trimesh.transformations.euler_matrix(-beta, -alpha, 0, 'sxyz')
    T = np.diag((1,1,1,1))
    T[2,3]=dist
    return ' '.join([str(x) for x in (R_cs@R@T).flatten()])


def coord2img(alpha, beta, dist, img_size, R_cs=R_COORDINATE_SYSTEMS):
    R = trimesh.transformations.euler_matrix(-beta+np.pi, -alpha, 0, 'sxyz')
    T = np.diag((1,1,1,1))
    T[2,3]=dist
    T[0,3]=-img_size/2
    T[1,3]=-img_size/2
    return ' '.join([str(x) for x in (R_cs@R@T).flatten()])