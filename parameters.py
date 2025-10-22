FOLDER_NAME = 'run_2'
train_path = f'train/{FOLDER_NAME}'
model_path = f'model/{FOLDER_NAME}'
logs_path = f'logs/{FOLDER_NAME}'

gt_true_path = f'saves/gt_true/{FOLDER_NAME}'
gt_render_path = f'saves/gt_render/{FOLDER_NAME}/'
vp_render_path = f'saves/vp_imgs/{FOLDER_NAME}/'
start_coord = [1.0, 1.0, 1.0]
expt_name = 'srn_car'
pixnerf_weights_path = '/home/marmot/Apoorva/Active_perception/dev/parallelized/utils/checkpoints'


K_SIZE = 5
DIST_RANGE = [0.2, 0.4]

IMG_EMBED_DIM = 768
BATCH_SIZE = 128
CUDA_DEVICE = [0]
USE_GPU_GLOBAL = True
USE_GPU = True
LR = 0.004
DECAY_STEP = 64
STEP_TERM = 32
SUMMARY_WINDOW = 1

LOAD_MODEL = False
NUM_META_AGENT = 3

DELTA_PSNR_TOL = 0.0

START = [0.0, 0.0, 0.0]

MESH_PATHS = []
for i in range(55):
    new_path = '/home/marmot/Apoorva/Active_perception/dev/parallelized/models/{}/models/model_normalized.obj'.format(i)
    MESH_PATHS.append(new_path)
# MESH_PATHS = ['/home/marmot/Apoorva/Active_perception/dev/models/car5.obj']

EP_MAX = 500
NUM_GT_IMGS = 10
