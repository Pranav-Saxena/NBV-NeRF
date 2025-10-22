FOLDER_NAME = 'run_4'
train_path = f'train/{FOLDER_NAME}'
model_path = f'model/{FOLDER_NAME}'
logs_path = f'logs/{FOLDER_NAME}'

gt_true_path = f'saves/gt_true/{FOLDER_NAME}'
gt_render_path = f'saves/gt_render/{FOLDER_NAME}/'
vp_render_path = f'saves/vp_imgs/{FOLDER_NAME}/'
start_idx = 10
expt_name = 'dtu'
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
f= open("data/dataset/dtu_dataset/rs_dtu_4/DTU/train.lst",'r')
data = f.readlines()
scans = [line.rstrip('\n') for line in data]
for i in range(len(scans)):
    new_path = f"/home/marmot/Pranav/latest/dev/parallelized/data/dataset/dtu_dataset/rs_dtu_4/DTU/{scans[i]}"
    SCAN_PATHS.append(new_path)


EP_MAX = 568
NUM_GT_IMGS = 10
