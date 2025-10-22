import numpy as np
import torch
import ray
from vision_transformer import ViT
from worker import Worker
from parameters import *


class Runner(object):
    """Actor object to start running simulation on workers.
    Gradient computation is also executed on this object."""

    def __init__(self, metaAgentID):
        self.metaAgentID = metaAgentID
        self.device = torch.device('cuda') if USE_GPU else torch.device('cpu')
        self.localNetwork = ViT(dim = 768, depth = 6, num_heads = 16) #AttentionNet(INPUT_DIM, EMBEDDING_DIM)
        self.localNetwork.to(self.device)

    def get_weights(self):
        return self.localNetwork.state_dict()

    def set_weights(self, weights):
        self.localNetwork.load_state_dict(weights)

    def singleThreadedJob(self, episodeNumber):
        # 1, 30, np.array([1.0, 1.0, 1.0]), expt_name, pixnerf_weights_path
        worker = Worker(self.metaAgentID, episodeNumber, np.array(start_coord), expt_name, pixnerf_weights_path, self.device)
        worker.work(episodeNumber)

        jobResults = worker.experience
        perf_metrics = worker.perf_metrics
        return jobResults, perf_metrics

    def job(self, global_weights, episodeNumber):
        print("starting episode {} on metaAgent {}".format(episodeNumber, self.metaAgentID))
        # set the local weights to the global weight values from the master network
        self.set_weights(global_weights)

        jobResults, metrics = self.singleThreadedJob(episodeNumber)

        info = {
            "id": self.metaAgentID,
            "episode_number": episodeNumber,
        }

        f = open(logs_path + '_logs.txt', 'a')
        f.write('Episode {} done!\n'.format(episodeNumber))
        f.close()

        return jobResults, metrics, info

  
@ray.remote(num_cpus=1, num_gpus=len(CUDA_DEVICE)/NUM_META_AGENT)
class RLRunner(Runner):
    def __init__(self, metaAgentID):        
        super().__init__(metaAgentID)


if __name__=='__main__':
    ray.init()
    runner = RLRunner.remote(0)
    job_id = runner.singleThreadedJob.remote(1)
    out = ray.get(job_id)
    print(out[1])