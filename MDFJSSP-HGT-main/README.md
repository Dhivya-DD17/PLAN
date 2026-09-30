# Introduciton
We adapted the Multi-faceted Dynamic FJSP from:

“[`Multi-faceted dynamic flexible job shop scheduling via heterogeneous graph transformer and deep reinforcement learning`], *Expert Systems with Applications - 303: 130532*, 2026”. (https://github.com/LiaoMengqi/MDFJSSP-HGT/tree/main)


This work introduces a novel scheduling framework that integrates multiple types of dynamic events, including job arrivals, operation time fluctuations, and machine breakdowns, to better model the complexities of real-world manufacturing systems.  

Here are the main libraries and their versions that we used, but other versions of these libraries might also work with our scripts.

```text
python 3.9.19
pytorch 2.3.0
gymnasium 0.28.1
```

## Note: "policy/PLAN.py" includes the PLAN representation learning for this problem.

### Dataset:
This folder contains dataset for the case p=0.4, sigma=1, mu=0.0001. For complete datasets from other instances kindly refer their official github (from the link provided at the top) or generate using `gen_instance.py`

# Quick start
You can quickly start training by running the `run.py` script by running the following command.
```sh
python run.py 
```
Parameter description
```text
# evironment
--iterations: number of iterations
--epochs_per_iter: number of epochs per iteration
--case_regen_iter: number of iterations to regenerate cases
--num_operation_max: maximum number of operations
--num_cases: number of cases (trajectories)
--dynamic_prop: dynamic arriving jobs proportion
--sigma_pres_time: The degree of fluctuation in operation times.
--mu_lbd: mean of the exponential distribution for the job arrival rate
--num_machine: number of machines
--num_job: number of jobs
--data_name: name of the valid dataset
--checkpoint_id: checkpoint id to save the model
# HGT policy
--num_layers: number of the HGT layers
--d_model: dimension of the model
--d_hidden: dimension of the hidden layer
--num_head: number of heads
--d_kv: dimension of the key and value
# training parameters
--weight_decay: weight decay
--max_grad_norm: maximum gradient norm
--dropout: dropout rate
--lr: learning rate
--batch_size: batch size
--warmup_step: warmup step
# PPO
--gamma_m: gamma for the moving average
--clip: clip ratio

```

# Evaluation
To evaluate the trained model, you must specify the checkpoint ID and the dataset to be used for testing. Additionally, it is essential to ensure that the parameters of the policy (HGT) remain consistent with those used during training.
```shell
python eval.py
```


