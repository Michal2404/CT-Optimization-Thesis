'''
Here will be an algorithm implemented, which computes variation of transmission
length for a given .stl model and its orientation in 3D space. The variations
will be calculated for all possible orientations in discretized 3D space and
saved in 2D-array, which represents discrete points in spherical coordinates:

[v[0,0],v[0,1],...,v[0,n]
 ....................
 v[n,0],v[n,1],...,v[n,n]]

There will be created a 2D plot of a function var: R2 -> R, var(phi, theta)
for the analysis of extreme values.

'''
from utils_pose_opimization import *
from multiprocessing import Pool
import time
from tqdm import tqdm


def compute_value(args):
    i, j = args
    grid[i, j] = (phi[i, j], theta[i, j])
    values = phantom.metrics(grid[i, j], save_fig=False)
    return values


def normalize_array(arr):
    min_val = np.min(arr)
    max_val = np.max(arr)
    normalized_arr = (arr - min_val) / (max_val - min_val)
    return normalized_arr

if __name__ == '__main__':

    phantom = Phantom(PHANTOM_ADDRESS, PITCH)
    # Define grid for 2d spherical coordinates
    step_size = STEP_SIZE  # in degrees
    resolution = 180 // step_size
    theta_resolution = resolution + 1
    phi_resolution = 2 * resolution + 1
    theta = np.linspace(0, np.pi, theta_resolution)
    phi = np.linspace(-np.pi, np.pi, phi_resolution)
    theta, phi = np.meshgrid(theta, phi)
    grid = np.empty_like(theta, dtype=tuple)

    # Compute the values_grid using multiprocessing
    num_processes = NUM_PROCESSES
    start_time = time.time()
    with Pool(num_processes) as pool:
        indices = [(i, j) for i in range(theta.shape[0]) for j in range(theta.shape[1])]
        # Use tqdm to create a progress bar
        with tqdm(total=len(indices), position=0, leave=True) as pbar:
            results = list(tqdm(pool.imap(compute_value, indices), total=len(indices), position=1, leave=True))
            pbar.update(len(indices))
    results = np.array(results)
    # Results is a 3D array containing cost values for three different metrics:
    # u = d_laenge / contrast, u = d_lange, u = 1 / contrast
    #values_u = np.array(results[:, 0]).reshape(theta.shape)
    values_d_laenge = normalize_array(np.array(results[:, 0]).reshape(theta.shape))
    values_contrast = normalize_array(np.array(results[:, 1]).reshape(theta.shape))
    values_u = normalize_array(values_d_laenge * values_contrast)
    values = np.array([values_u, values_d_laenge, values_contrast])

    values_dict = {
        'values_u': values_u,
        'values_d_laenge': values_d_laenge,
        'values_contrast': values_contrast
    }
    end_time = time.time()
    total_time = end_time - start_time
    print(f'total execution time: {total_time}')




    # Create heat maps / contour plots for each of the metrics and save the corresponding grid
    # values to a binary file, which can be read by a different script.
    for name, value in values_dict.items():
        contour_plot = plt.contourf(np.rad2deg(phi), np.rad2deg(theta), value, levels=20)
        plt.colorbar(contour_plot)
        plt.xlabel(r'$\phi$')
        plt.ylabel(r'$\theta$')
        plt.title(f'{name}')
        #plt.show()
        plt.savefig(f'heat maps/pistoncup_{name}.jpg')
        np.save(f'grids/pistoncup_{name}.npy', value)
        plt.close()




