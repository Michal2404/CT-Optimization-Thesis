# Main variables
MODEL               = 'calicat.stl'
VERSION             = 'classic_opt'             # Optimization version: 'random', 'classic_opt', 'normalsOBB_opt'
GRID_NAME           = 'grid_calicat_dlaenge'    # Quality Grid for picked Phantom
STEP_SIZE           = 1                         # For computation of quality grid in degrees
MODEL_ADDRESS       = "../../Models/"
PHANTOM_ADDRESS     = MODEL_ADDRESS + MODEL
SOURCE_DISTANCE     = 600
DETECTOR_DISTANCE   = 320
IMAGE_SIZE          = 80
POSE_COUNT          = 24
PITCH               = 0.5                       # Voxel size
#SIZE_CATTY          = 141
NUM_PROCESSES       = 6                         # For multiprocessing computation of quality grids
DISTANCE_SOURCE_DETECTOR = 1790
DETECTOR_SIZE_LENGTH = 300
ITERATIONS          = 100                       # SLSQP-Iterations
FILE_PATH           = "GIP_24.txt"              # File name with saved Geometric Independent Positions