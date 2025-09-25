from utils_pose_opimization import *


def plotProjections(phantom, coordinates):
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

    # Plot a projection and save to .png
    plt.imshow(img, interpolation='nearest')
    plt.savefig(f'Projections/projection_{np.rad2deg(coordinates)}.png')
    plt.close()


def plot_3d(phantom, coordinates):
    # Create a Matplotlib 3D
    mesh = phantom.mesh.copy()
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

    # Save the plot
    plt.savefig(f'Projections/phantom_{np.rad2deg(coordinates)}.png')
    plt.close()


def plot_vectors(x, color, value):
    v = spherical_to_cartesian(x)
    fig = plt.figure()
    plt.title(f'{value}')
    ax = plt.axes(projection='3d')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    start = [0, 0, 0]
    for i in range(len(v)):
        if i <= 2:
            ax.quiver(start[0], start[1], start[2], v[i][0], v[i][1], v[i][2], color='r')
        else:
            ax.quiver(start[0], start[1], start[2], v[i][0], v[i][1], v[i][2], color=color)

    u = np.linspace(-np.pi, np.pi, 100)
    v = np.linspace(0, np.pi, 100)

    x = 1 * np.outer(np.cos(u), np.sin(v))
    y = 1 * np.outer(np.sin(u), np.sin(v))
    z = 1 * np.outer(np.ones(np.size(u)), np.cos(v))

    ax.plot_surface(x, y, z, rstride=4, cstride=4, color='g', linewidth=0, alpha=0.25)