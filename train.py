import os
import glob
import ray
import random
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 
import torch
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import copy

from parameters import *
from env import Env
from vision_transformer import ViT
from runner import RLRunner
import sys

ray.init()
writer = SummaryWriter(train_path)

def writeToTensorBoard(writer, tensorboardData, curr_episode, plotMeans=True):
    if plotMeans == True:
        tensorboardData = np.array(tensorboardData)
        tensorboardData = list(np.nanmean(tensorboardData, axis=0))
        metric_name = ['final_psnr', 'final_ssim']
        final_psnr, final_ssim, loss = tensorboardData
    else:
        final_psnr, final_ssim, loss = tensorboardData

    writer.add_scalar(tag='Losses/Loss', scalar_value=loss, global_step=curr_episode)

    writer.add_scalar(tag='Perf/PSNR', scalar_value=final_psnr, global_step=curr_episode)
    writer.add_scalar(tag='Perf/SSIM', scalar_value=final_ssim, global_step=curr_episode)

def main():
    print('Welcome to Attention-NBV!')
    device = torch.device('cuda' if USE_GPU else 'cpu')
    global_model = ViT(dim = 768, depth = 6, num_heads = 16).to(device)
    curr_episode = 0
    optimizer = torch.optim.Adam(global_model.parameters(), lr=LR)
    lr_decay = torch.optim.lr_scheduler.StepLR(optimizer, step_size=DECAY_STEP, gamma=0.6)
    metric_name = ['final_psnr', 'final_ssim']
    best_perf = -np.float16('inf')
    trainingData = []

    if LOAD_MODEL:
        print('Loading Model...')
        checkpoint = torch.load(model_path + '/checkpoint.pth')
        global_model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_decay.load_state_dict(checkpoint['lr_decay'])
        curr_episode = checkpoint['episode']
        print("curr_episode set to ", curr_episode)

        best_model_checkpoint = torch.load(model_path + '/best_model_checkpoint.pth')
        best_perf = best_model_checkpoint['best_perf']
        print('best performance so far:', best_perf)
        print(optimizer.state_dict()['param_groups'][0]['lr'])

    weights = global_model.state_dict()
    meta_agents = [RLRunner.remote(i) for i in range(NUM_META_AGENT)]
    dp_model = torch.nn.DataParallel(global_model)

    jobList = []
    for i, meta_agent in enumerate(meta_agents):
        jobList.append(meta_agent.job.remote(weights, curr_episode))
        curr_episode += 1
    metric_name = ['final_psnr', 'final_ssim']
    tensorboardData = []
    trainingData = []
    experience_buffer = []
    for i in range(4): 
        # Curr world coords, img_encodings, pos_encoding, true PSNR value from gt
        experience_buffer.append([])

    try:
        while True:
            # wait for any job to be completed
            done_id, jobList = ray.wait(jobList, num_returns=NUM_META_AGENT)
            # get the results
            #jobResults, metrics, info = ray.get(done_id)[0]
            done_jobs = ray.get(done_id)
            random.shuffle(done_jobs)
            #done_jobs = list(reversed(done_jobs))
            perf_metrics = {}
            for n in metric_name:
                perf_metrics[n] = []
            for job in done_jobs:
                jobResults, metrics, info = job
                for i in range(4):
                    experience_buffer[i] += jobResults[i]
                for n in metric_name:
                    perf_metrics[n].append(metrics[n])
            
            if curr_episode % 81 == 0:
                print('Saving model', end='\n')
                f = open(logs_path + '_logs.txt', 'a')
                f.write('SAVING MODEL\n')
                f.close()
                checkpoint = {"model": global_model.state_dict(),
                              "optimizer": optimizer.state_dict(),
                              "episode": curr_episode,
                              "lr_decay": lr_decay.state_dict(),
                              "best_perf": best_perf}
                path_checkpoint = "./" + model_path + f"/checkpoint_{curr_episode}.pth"
                torch.save(checkpoint, path_checkpoint)
                print('Saved model', end='\n')
            
            if curr_episode == EP_MAX:
                print("Training Completed :D")
                sys.exit(1)
            
            update_done = False
            while len(experience_buffer[0]) >= BATCH_SIZE:
                rollouts = copy.deepcopy(experience_buffer)
                for i in range(len(rollouts)):
                    rollouts[i] = rollouts[i][:BATCH_SIZE]
                for i in range(len(experience_buffer)):
                    experience_buffer[i] = experience_buffer[i][BATCH_SIZE:]
                if len(experience_buffer[0]) < BATCH_SIZE:
                    update_done = True
                if update_done:
                    experience_buffer = []
                    for i in range(13):
                        experience_buffer.append([])

                node_inputs_batch = torch.stack(rollouts[0], dim=0) # (batch,sample_size+2,2)
                image_inputs_batch = torch.stack(rollouts[1], dim=0)
                pos_encoding_batch = torch.stack(rollouts[2], dim=0)
                gt_value_batch = torch.stack(rollouts[3], dim=0)

                node_inputs_batch = node_inputs_batch.to(device)
                image_inputs_batch = image_inputs_batch.to(device)
                pos_encoding_batch = pos_encoding_batch.to(device)
                gt_value_batch = gt_value_batch.to(device)

                global_model.train()
                with torch.no_grad():
                    pred_value_batch = global_model(node_inputs_batch, image_inputs_batch, pos_encoding_batch)

                f = open(logs_path + '_logs.txt', 'a')
                f.write('Training the model\n')
                f.close()

                # loss = torch.mean(gt_value_batch - pred_value_batch)
                L1_loss = torch.nn.L1Loss()
                loss = L1_loss(pred_value_batch, gt_value_batch)
                loss.requires_grad_(True)
                # loss = torch.FloatTensor(loss, requires_grad = True) # Variable(xs_h.data, requires_grad=True)
                # print(loss)

                loss.backward()
                optimizer.step()

                perf_data = []
                for n in metric_name:
                    perf_data.append(np.nanmean(perf_metrics[n]))
                data = [loss.item(), *perf_data]
                trainingData.append(data)

                if len(trainingData) >= SUMMARY_WINDOW:
                    writeToTensorBoard(writer, trainingData, curr_episode)
                    trainingData = []

            jobList = []                                                                                    
            for i, meta_agent in enumerate(meta_agents):                                                    
                jobList.append(meta_agent.job.remote(weights, curr_episode))
                curr_episode += 1



    except KeyboardInterrupt:
            print("CTRL_C pressed. Terminating training loop")

if __name__ == '__main__':
    main()