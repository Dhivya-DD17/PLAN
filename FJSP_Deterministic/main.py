import time
import wandb
from params import configs
from common_utils import strToSuffix

#Import main functions from train and test modules
from train import train_main as train_main
from test_trained_model import test_main as test_main
import os, psutil
import numpy as np
p = psutil.Process(os.getpid())
import csv


def main():

    k=5
    g_makespan=np.zeros(k)
    g_time=np.zeros(k)
    s_makespan=np.zeros(k)
    s_time=np.zeros(k)

    for i in range(0, k):
        seed = i
        configs.seed_train = i
        configs.seed_test = i
         
        if hasattr(configs, "skip_train") and configs.skip_train:
            print("Skipping training as per configs.skip_train")
            
        elif configs.wandb_enable:
            wandb.init(

                entity=f"{configs.entity}",
                project = f"{configs.project}",
                name = f"{configs.name}_{configs.train_size}_{configs.seed_train}",
                config = vars(configs)
            )
            train_main()
            print(f"wandb name: {configs.name}")
        
        else:
            train_main()

        wandb.finish()

    for j in range (0, k):
        configs.seed_test = j
        g_makespan[j], g_time[j] = test_main(configs, False)
        s_makespan[j], s_time[j] = test_main(configs, True)
        configs.test_mode =  True

    # # compute means
    g_makespan_mean = np.mean(g_makespan)
    g_time_mean = np.mean(g_time)
    s_makespan_mean = np.mean(s_makespan)
    s_time_mean = np.mean(s_time)

    # print results
    print(f"Greedy:   makespan = {g_makespan_mean}, time = {g_time_mean}")
    print(f"Sampling: makespan = {s_makespan_mean}, time = {s_time_mean}")

    # write to CSV
    if not os.path.exists(f'./results_mb/{configs.framework}'):
            os.makedirs(f'./results_mb/{configs.framework}')
    with open(f"./results_mb/{configs.framework}/{configs.data_source}_{configs.test_data}.csv", mode="w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([ "seed", "greedy_makespan", "greedy_time", "sampling_makespan", "sampling_time" ])
        for j in range(k):
            writer.writerow([j, g_makespan[j], g_time[j], s_makespan[j], s_time[j]])
        writer.writerow(["MEAN", g_makespan_mean, g_time_mean, s_makespan_mean, s_time_mean])


if __name__ =='__main__':
    main()
