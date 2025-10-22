import os
FOLDER_NAME = 'run_2'
train_path = f'train/{FOLDER_NAME}'
model_path = f'model/{FOLDER_NAME}'
logs_path = f'logs/{FOLDER_NAME}'

gt_true_path = f'saves/gt_true/{FOLDER_NAME}'
gt_render_path = f'saves/gt_render/{FOLDER_NAME}/'
vp_render_path = f'saves/vp_imgs/{FOLDER_NAME}/'
start_idx = 10
expt_name = 'srn_car'
pixnerf_weights_path = '/home/marmot/Pranav/latest/dev/parallelized/utils/checkpoints'


K_SIZE = 5
DIST_RANGE = [0.2, 0.4]

IMG_EMBED_DIM = 768
BATCH_SIZE = 128
CUDA_DEVICE = [0]
USE_GPU_GLOBAL = True
USE_GPU = True
LR = 0.01
DECAY_STEP = 30
SUMMARY_WINDOW = 1

LOAD_MODEL = False
NUM_META_AGENT = 3

DELTA_PSNR_TOL = 0.0

START = [0.0, 0.0, 0.0]

SCAN_PATHS = []

directory_path = '/home/marmot/Pranav/Attention-NBV/SRN-Cars/srn_cars/cars_train'
SCAN_PATHS = [i for i in os.listdir(directory_path) if os.path.isdir(os.path.join(directory_path, i))]

EP_MAX = 568
NUM_GT_IMGS = 10
