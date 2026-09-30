
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time
import wandb
from params import configs
from common_utils import strToSuffix

#Import main functions from train and test modules
from train import train_main as train_main
from test_trained_model_stochastic import test_main as test_main
import psutil
import numpy as np
p = psutil.Process(os.getpid())
import csv


def main():

    k=1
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

    num_metrics = 5  
    # Initialize arrays for all metrics
    g_metrics = np.zeros((k, num_metrics))  # greedy metrics
    g_time = np.zeros(k)
    s_metrics = np.zeros((k, num_metrics))  # sampling metrics
    s_time = np.zeros(k)
    
    for j in range(k):
        configs.seed_test = j
        
        # Greedy test
        g_result = test_main(configs, False)
        g_metrics[j, :] = g_result[:5]  
        g_time[j] = g_result[5]          
        
        # Sampling test
        s_result = test_main(configs, True)
        s_metrics[j, :] = s_result[:5]
        s_time[j] = s_result[5]
        
        print(f"\n=== Seed {j} Results ===")
        print(f"Greedy - Det: {g_metrics[j,0]:.2f}, Mean: {g_metrics[j,1]:.2f}, VaR: {g_metrics[j,2]:.2f}, Eval_Mean: {g_metrics[j,3]:.2f}, Eval_VaR: {g_metrics[j,4]:.2f}, Time: {g_time[j]:.2f}")
        print(f"Sampling - Det: {s_metrics[j,0]:.2f}, Mean: {s_metrics[j,1]:.2f}, VaR: {s_metrics[j,2]:.2f}, Eval_Mean: {s_metrics[j,3]:.2f}, Eval_VaR: {s_metrics[j,4]:.2f}, Time: {s_time[j]:.2f}")
    
    # Compute means
    g_metrics_mean = np.mean(g_metrics, axis=0)
    g_time_mean = np.mean(g_time)
    
    s_metrics_mean = np.mean(s_metrics, axis=0)
    s_time_mean = np.mean(s_time)
    
    # Print summary results
    print("\n" + "="*60)
    print("FINAL RESULTS (averaged over {} seeds)".format(k))
    print("="*60)
    
    print("\nGREEDY STRATEGY:")
    print(f"  Deterministic makespan:  {g_metrics_mean[0]:.2f}")
    print(f"  Mean makespan (in-sample):   {g_metrics_mean[1]:.2f}")
    print(f"  VaR makespan (in-sample):    {g_metrics_mean[2]:.2f}")
    print(f"  Mean makespan (out-of-sample): {g_metrics_mean[3]:.2f}")
    print(f"  VaR makespan (out-of-sample):  {g_metrics_mean[4]:.2f}")
    print(f"  Average time:              {g_time_mean:.2f}s")
    
    print("\nSAMPLING STRATEGY:")
    print(f"  Deterministic makespan:  {s_metrics_mean[0]:.2f}")
    print(f"  Mean makespan (in-sample):   {s_metrics_mean[1]:.2f}")
    print(f"  VaR makespan (in-sample):    {s_metrics_mean[2]:.2f}")
    print(f"  Mean makespan (out-of-sample): {s_metrics_mean[3]:.2f}")
    print(f"  VaR makespan (out-of-sample):  {s_metrics_mean[4]:.2f}")
    print(f"  Average time:              {s_time_mean:.2f}s")
    
    # Write to CSV with all metrics
    if not os.path.exists(f'./results/{configs.framework}'):
        os.makedirs(f'./results/{configs.framework}')
    
    if configs.SAA_attention_dim != 32:
        csv_path = f"./results/{configs.framework}/{configs.data_source}_{configs.test_data[0]}_{configs.seed_test}_{configs.SAA_attention_dim}.csv"
    else:
        csv_path = f"./results/{configs.framework}/{configs.data_source}_{configs.test_data[0]}_{configs.seed_test}.csv"

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow([
            "seed",
            "greedy_deterministic", "greedy_mean", "greedy_VaR", 
            "greedy_eval_mean", "greedy_eval_VaR", "greedy_time",
            "sampling_deterministic", "sampling_mean", "sampling_VaR",
            "sampling_eval_mean", "sampling_eval_VaR", "sampling_time"
        ])
        
        # Per-seed results
        for j in range(k):
            writer.writerow([
                j,
                g_metrics[j,0], g_metrics[j,1], g_metrics[j,2], 
                g_metrics[j,3], g_metrics[j,4], g_time[j],
                s_metrics[j,0], s_metrics[j,1], s_metrics[j,2],
                s_metrics[j,3], s_metrics[j,4], s_time[j]
            ])
        
        # Mean row
        writer.writerow([
            "MEAN",
            g_metrics_mean[0], g_metrics_mean[1], g_metrics_mean[2],
            g_metrics_mean[3], g_metrics_mean[4], g_time_mean,
            s_metrics_mean[0], s_metrics_mean[1], s_metrics_mean[2],
            s_metrics_mean[3], s_metrics_mean[4], s_time_mean
        ])
    
    print(f"\n✅ Results saved to: {csv_path}")
    

if __name__ == '__main__':
    main()