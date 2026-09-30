# Extension of FJSP-DRL using the Scenario Processing Module

We adapted the Stochastic FJSP experimentation code from:

“[Neural Combinatorial Optimization for Stochastic Flexible Job Shop Scheduling Problems](https://ojs.aaai.org/index.php/AAAI/article/view/34870)”. *Proceedings of the AAAI Conference on Artificial Intelligence*, 2025. (https://github.com/Igorsmit00/NCO-for-Stochastic-FJSP).

## Introduction
We train and test on SD3 dataset with stochastic processing times.

- `data` saves the stochastic instance files including testing instances (in the subfolder `SD3`) and validation instances (in the subfolder `data_train_vali`).
- `model` contains the implementation of the network.
- `test_results`saves the results solved by priority dispatching rules and DRL models.
- `train_log` saves the training log of models, including information of the reward and validation makespan.
- `common_utils.py` contains some useful functions (including the implementation of priority dispatching rules mentioned in the paper) .
- `data_utils.py` is used for data generation, reading and format conversion.
- `fjsp_env_same_op_nums.py` and `fjsp_env_various_op_nums.py` are implementations of fjsp environments, describing fjsp instances with the same number of operations and different number of operations, respectively. These are the environments from the original work.
- `fjsp_env_same_op_nums_torch.py` and `fjsp_env_various_op_nums_torch.py` are implementations of fjsp environments, describing fjsp instances with the same number of operations and different number of operations, respectively. These are the environments adapted to work with PyTorch to facilitate parallelization.
- `fjsp_env_same_op_nums_torch_no_feat.py` and `fjsp_env_various_op_nums_torch_no_feat.py` are implementations of fjsp environments, describing fjsp instances with the same number of operations and different number of operations, respectively. These are the environments adapted to work with PyTorch to facilitate parallelization, but without features. These are used to efficiently compute the reward values.
- `params.py` defines parameters settings.
- `test_heuristic_stoch.py` is used for solving the instances by priority dispatching rules.
- `test_trained_model_stochastic.py` is used for evaluating the models.
- `train.py` is used for training the stochastic dataset `SD3`.
- `generate_random_instances.py` and `run_generate_instances_often.py` are used for generating random instances from the deterministic instances.

## Dataset:
You can download the dataset from their official github (from the link provided at the top) or can generate using  `generate_random_instances.py` and `run_generate_instances_often.py`.

## Train and Evaluate Stochastic FJSP dataset
You can modify the instance sizes by changing `test_data`, `test_model`, `n_j`, `n_m` arguments in `params.py`
Example: 
To test 30x10 instance with a model trained on 10x5 instance:
--test data '30x10+mix' --test_model '10x5+mix' --train_size '10x5' --n_j 10 --n_m 5

## Train 
### with SPM-PLAN
```commandline
python main.py --skip_train False --framework SPM_PLAN --SAA_attention True --SAA_attention_dim 8
```
### with SPM-DAN
```commandline
python main.py --skip_train False --framework SPM_DAN --SAA_attention True --SAA_attention_dim 32
```
### with PLAN
```commandline
python main.py --skip_train False --framework PLAN --SAA_attention False --SAA_attention_dim 32
```
### with DAN
```commandline
python main.py --skip_train False --framework DAN --SAA_attention False --SAA_attention_dim 32
```

## Evaluate in Greedy mode
```commandline
python main.py --skip_train True --test_mode=False --framework SPM_PLAN --SAA_attention True --SAA_attention_dim 8
```
Adjust the framework, SAA_attention, SAA_attention_dim similar way as given for training.

## Evaluate in Sampling mode

```commandline
python main.py --skip_train True --test_mode=True --framework SPM_PLAN --SAA_attention True --SAA_attention_dim 8
```

### Running Heuristics
#### FIFO example
```commandline
python test_heuristic_stoch.py --data_source=SD3 --test_data=10x5+mix --variance=random --num_eval_realizations=1000 --test_method FIFO