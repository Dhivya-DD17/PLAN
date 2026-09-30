
# """
# server_to_arduino.py
# Runs teacher on ONE instance and prints what each Arduino receives.
# Copy-paste the output directly into Arduino test code.
# """

# import torch
# import numpy as np
# from params import configs
# from common_utils import setup_seed, greedy_select_action, strToSuffix
# from data_utils import load_data_from_files
# from model.PPO import PPO_initialize
# from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
# import os

# setup_seed(configs.seed_test)

# # ============================================
# # 1. Load Teacher
# # ============================================
# print("Loading teacher...")
# ppo = PPO_initialize()
# teacher_path = f'./trained_network/AttL/SD2/10x5+mix_{configs.seed_test}.pth'
# if not os.path.exists(teacher_path):
#     teacher_path = f'./trained_network/AttL/SD2/10x5+mix_0.pth'
# ppo.policy.load_state_dict(torch.load(teacher_path, map_location='cpu'))
# ppo.policy.eval()

# # ============================================
# # 2. Load ONE test instance
# # ============================================
# test_data_name = f'{configs.n_j}x{configs.n_m}{strToSuffix(configs.data_suffix)}'
# test_data_path = f'./data/{configs.data_source}/{test_data_name}'
# test_data = load_data_from_files(test_data_path)

# # Take first instance
# job_length = test_data[0][0]
# op_pt = test_data[1][0]

# n_j = len(job_length)
# n_m = op_pt.shape[1]

# print(f"\nInstance: {n_j} jobs × {n_m} machines")
# print(f"Job lengths: {job_length}")

# # ============================================
# # 3. Run teacher, track assignments per machine
# # ============================================
# env = FJSPEnvForSameOpNums(n_j=n_j, n_m=n_m)
# state = env.set_initial_data([job_length], [op_pt])

# # Track: machine_assignments[machine_id] = list of (job_id, op_id, pt, step)
# machine_assignments = {m: [] for m in range(n_m)}
# step = 0

# print("\n" + "="*70)
# print("TEACHER SCHEDULING (Greedy)")
# print("="*70)

# while True:
#     with torch.no_grad():
#         pi, _ = ppo.policy(
#             fea_j=state.fea_j_tensor,
#             op_mask=state.op_mask_tensor,
#             candidate=state.candidate_tensor,
#             fea_m=state.fea_m_tensor,
#             mch_mask=state.mch_mask_tensor,
#             comp_idx=state.comp_idx_tensor,
#             dynamic_pair_mask=state.dynamic_pair_mask_tensor,
#             fea_pairs=state.fea_pairs_tensor
#         )
    
#     action = greedy_select_action(pi)
#     chosen_job = (action // n_m).item()
#     chosen_machine = (action % n_m).item()
#     chosen_op = state.candidate_tensor[0, chosen_job].item()
    
#     # Get processing time (op_pt is [N, M])
#     pt = op_pt[chosen_op, chosen_machine]
    
#     machine_assignments[chosen_machine].append({
#         'job_id': chosen_job,
#         'op_id': chosen_op,
#         'pt': int(pt),
#         'step': step
#     })
    
#     print(f"Step {step:2d}: Job {chosen_job}, Op {chosen_op:2d} → Machine {chosen_machine} (PT={int(pt):3d})")
    
#     state, _, done = env.step(action.cpu().numpy())
#     step += 1
    
#     if done.all():
#         break

# makespan = env.current_makespan[0]
# print(f"\n🏁 Makespan: {makespan:.1f}")

# # ============================================
# # 4. PRINT ARDUINO-READABLE ASSIGNMENTS
# # ============================================
# print("\n" + "="*70)
# print("📤 DATA SENT TO EACH ARDUINO")
# print("="*70)

# for m in range(n_m):
#     jobs = machine_assignments[m]
    
#     print(f"\n// ============================================")
#     print(f"// ARDUINO MACHINE {m} - {len(jobs)} jobs assigned")
#     print(f"// ============================================")
    
#     # Print as C array for Arduino
#     # print(f"// Copy this into your Arduino code:")
#     print(f"#define NUM_JOBS_M{m} {len(jobs)}")
#     print(f"")
#     print(f"// Job data for Machine {m}:")
#     print(f"// Format: {{job_id, processing_time, remaining_ops, total_remaining_work, deadline, is_urgent}}")
#     print(f"static const JobAssignment machine{m}_jobs[NUM_JOBS_M{m}] = {{")
    
#     for j in jobs:
#         # Calculate remaining work for this job (simplified)
#         total_ops_for_job = job_length[j['job_id']]
#         ops_done = sum(1 for x in jobs if x['job_id'] == j['job_id']) - 1  # rough
#         remaining_ops = total_ops_for_job - (j['op_id'] % 5) - 1
#         total_remaining = j['pt'] * (remaining_ops + 1)  # rough estimate
        
#         print(f"    {{{j['job_id']}, {j['pt']:.0f}f, {max(0, remaining_ops)}, "
#               f"{total_remaining:.0f}f, {makespan:.0f}f, false}},  // Job {j['job_id']}, Op {j['op_id']}, PT={j['pt']}")
    
#     print(f"}};")
#     print(f"")

# # ============================================
# # 5. PRINT MAKESPAN REFERENCE
# # ============================================
# print("\n" + "="*70)
# print("📊 EXPECTED PERFORMANCE")
# print("="*70)
# print(f"Teacher makespan (greedy): {makespan:.1f}")
# print(f"Each Arduino just orders jobs on its own machine.")
# print(f"Total makespan = max(machine completion times)")
# print(f"")

# # Per-machine makespan
# for m in range(n_m):
#     total_pt = sum(j['pt'] for j in machine_assignments[m])
#     print(f"  Machine {m}: {len(machine_assignments[m])} jobs, Total PT = {total_pt}")






# =====================================================================================================

"""
server_to_arduino_complete.py
Complete server-side script that generates ALL data needed for Arduino:
1. Per-machine job assignments (with alternative machines)
2. Pre-computed feature vectors for each job-machine pair
3. Failure handling info (which alternative machines can run each operation)
"""

import torch
import numpy as np
from params import configs
from common_utils import setup_seed, greedy_select_action, strToSuffix
from data_utils import load_data_from_files
from model.PPO import PPO_initialize
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
import os

setup_seed(42)

# ============================================
# 1. Load Teacher
# ============================================
print("Loading teacher...")
ppo = PPO_initialize()
teacher_path = f'./trained_network/PLAN/SD2/10x5+mix_{configs.seed_test}.pth'
if not os.path.exists(teacher_path):
    teacher_path = f'./trained_network/PLAN /SD2/10x5+mix_0.pth'
ppo.policy.load_state_dict(torch.load(teacher_path, map_location='cpu'))
ppo.policy.eval()

# ============================================
# 2. Load ONE test instance
# ============================================
test_data_name = f'{configs.n_j}x{configs.n_m}{strToSuffix(configs.data_suffix)}'
test_data_path = f'./data/{configs.data_source}/{test_data_name}'
test_data = load_data_from_files(test_data_path)

job_length = test_data[0][0]
op_pt = test_data[1][0]  # Raw processing times [N, M]

n_j = len(job_length)
n_m = op_pt.shape[1]

# ============================================
# 3. Feature builder
# ============================================
def build_student_features(fea_j, fea_m, candidate, fea_pairs):
    while fea_j.dim() > 3: fea_j = fea_j.squeeze(0)
    if fea_j.dim() == 2: fea_j = fea_j.unsqueeze(0)
    while fea_m.dim() > 3: fea_m = fea_m.squeeze(0)
    if fea_m.dim() == 2: fea_m = fea_m.unsqueeze(0)
    while candidate.dim() > 2: candidate = candidate.squeeze(0)
    if candidate.dim() == 1: candidate = candidate.unsqueeze(0)
    while fea_pairs.dim() > 4: fea_pairs = fea_pairs.squeeze(0)
    if fea_pairs.dim() == 3: fea_pairs = fea_pairs.unsqueeze(0)
    
    B, M, J = fea_j.size(0), fea_m.size(1), candidate.size(1)
    d_j, d_m, d_p = fea_j.size(-1), fea_m.size(-1), fea_pairs.size(-1)
    
    candidate_idx = candidate.unsqueeze(-1).expand(-1, -1, d_j).long()
    fea_j_JC = torch.gather(fea_j, 1, candidate_idx)
    fea_j_JC_s = fea_j_JC.unsqueeze(2).expand(-1, -1, M, -1).reshape(B, M*J, d_j)
    fea_m_s = fea_m.unsqueeze(1).expand(-1, J, -1, -1).reshape(B, M*J, d_m)
    fea_j_g = fea_j.mean(dim=1, keepdim=True).expand(-1, M*J, -1)
    fea_m_g = fea_m.mean(dim=1, keepdim=True).expand(-1, M*J, -1)
    fea_pairs_f = fea_pairs.reshape(B, -1, d_p)
    
    return torch.cat([fea_j_JC_s, fea_m_s, fea_j_g, fea_m_g, fea_pairs_f], dim=-1)

# ============================================
# 4. Run teacher, track everything
# ============================================
env = FJSPEnvForSameOpNums(n_j=n_j, n_m=n_m)
state = env.set_initial_data([job_length], [op_pt])

# Track assignments per machine: machine_assignments[m] = [(job_id, op_id, pt_raw, step, features)]
machine_assignments = {m: [] for m in range(n_m)}
step = 0

print(f"\nInstance: {n_j} jobs × {n_m} machines")
print("="*70)
print("TEACHER SCHEDULING (Greedy)")
print("="*70)

while True:
    with torch.no_grad():
        pi, _ = ppo.policy(
            fea_j=state.fea_j_tensor,
            op_mask=state.op_mask_tensor,
            candidate=state.candidate_tensor,
            fea_m=state.fea_m_tensor,
            mch_mask=state.mch_mask_tensor,
            comp_idx=state.comp_idx_tensor,
            dynamic_pair_mask=state.dynamic_pair_mask_tensor,
            fea_pairs=state.fea_pairs_tensor
        )
        
        # Build all features for this step
        all_features = build_student_features(
            state.fea_j_tensor, state.fea_m_tensor,
            state.candidate_tensor, state.fea_pairs_tensor
        )  # [1, J*M, 44]
    
    action = greedy_select_action(pi)
    chosen_job = (action // n_m).item()
    chosen_machine = (action % n_m).item()
    chosen_op = state.candidate_tensor[0, chosen_job].item()
    
    # Get raw processing time
    pt_raw = int(op_pt[chosen_op, chosen_machine])
    
    # Get feature vector for this (job, machine) pair
    pair_idx = chosen_job * n_m + chosen_machine
    features = all_features[0, pair_idx].numpy()  # [44]
    
    # Find alternative machines for this operation
    alt_machines = []
    for m in range(n_m):
        if m != chosen_machine and op_pt[chosen_op, m] > 0:
            alt_idx = chosen_job * n_m + m
            alt_features = all_features[0, alt_idx].numpy()
            alt_machines.append({
                'machine': m,
                'pt': int(op_pt[chosen_op, m]),
                'features': alt_features
            })
    
    machine_assignments[chosen_machine].append({
        'job_id': chosen_job,
        'op_id': chosen_op,
        'pt': pt_raw,
        'step': step,
        'features': features,
        'alt_machines': alt_machines
    })
    
    print(f"Step {step:2d}: Job {chosen_job}, Op {chosen_op:2d} → M{chosen_machine} "
          f"(PT={pt_raw:3d}, Alts: {[a['machine'] for a in alt_machines]})")
    
    state, _, done = env.step(action.cpu().numpy())
    step += 1
    
    if done.all():
        break

makespan = env.current_makespan[0]

# ============================================
# 5. PRINT ARDUINO-READABLE DATA PER MACHINE
# ============================================
print(f"\n🏁 Makespan: {makespan:.1f}")
print("\n" + "="*70)
print("📤 COMPLETE DATA PACKET FOR EACH ARDUINO")
print("="*70)

for m in range(n_m):
    jobs = machine_assignments[m]
    
    print(f"\n{'='*70}")
    print(f"// ╔══════════════════════════════════════════╗")
    print(f"// ║   ARDUINO MACHINE {m} - {len(jobs)} jobs assigned    ║")
    print(f"// ╚══════════════════════════════════════════╝")
    print(f"{'='*70}")
    
    # Print job count
    print(f"#define NUM_JOBS_M{m} {len(jobs)}")
    print(f"")
    
    # Print job data with features and alternatives
    print(f"// Complete job data with features and alternatives:")
    print(f"static const JobData machine{m}_jobs[NUM_JOBS_M{m}] = {{")
    
    for i, j in enumerate(jobs):
        print(f"  // [{i}] Job {j['job_id']}, Op {j['op_id']}, PT={j['pt']}")
        print(f"  {{")
        print(f"    .job_id = {j['job_id']},")
        print(f"    .op_id = {j['op_id']},")
        print(f"    .processing_time = {j['pt']},")
        print(f"    .num_alternatives = {len(j['alt_machines'])},")
        
        # Features
        feat_str = ", ".join(f"{v:.6f}f" for v in j['features'])
        print(f"    .features = {{{feat_str}}},")
        
        # Alternative machines
        if len(j['alt_machines']) > 0:
            alt_ids = "{" + ", ".join(str(a['machine']) for a in j['alt_machines']) + "}"
            alt_pts = "{" + ", ".join(str(a['pt']) for a in j['alt_machines']) + "}"
            print(f"    .alt_machines = {alt_ids},")
            print(f"    .alt_pt = {alt_pts},")
            # Alternative features
            print(f"    .alt_features = {{")
            for a_idx, a in enumerate(j['alt_machines']):
                a_feat = ", ".join(f"{v:.6f}f" for v in a['features'])
                print(f"      // Alt M{a['machine']} (PT={a['pt']})")
                print(f"      {{{a_feat}}},")
            print(f"    }},")
        else:
            print(f"    .alt_machines = {{}},")
            print(f"    .alt_pt = {{}},")
        
        print(f"  }},")
    
    print(f"}};")
    print(f"")

# ============================================
# 6. PRINT ARDUINO STRUCT DEFINITION
# ============================================
print(f"\n{'='*70}")
print("// ARDUINO STRUCT DEFINITION (Copy to top of .ino file)")
print(f"{'='*70}")
print(f"""
#define MAX_JOBS 20
#define MAX_ALTERNATIVES 4
#define FEATURE_DIM 44

struct JobData {{
    uint8_t job_id;
    uint8_t op_id;
    float processing_time;
    uint8_t num_alternatives;
    float features[FEATURE_DIM];
    uint8_t alt_machines[MAX_ALTERNATIVES];
    float alt_pt[MAX_ALTERNATIVES];
    float alt_features[MAX_ALTERNATIVES][FEATURE_DIM];
}};
""")

# ============================================
# 7. SUMMARY
# ============================================
print(f"\n{'='*70}")
print("📊 SUMMARY")
print(f"{'='*70}")
print(f"Teacher makespan (greedy): {makespan:.1f}")
print(f"")
for m in range(n_m):
    jobs = machine_assignments[m]
    total_pt = sum(j['pt'] for j in jobs)
    has_alts = sum(1 for j in jobs if len(j['alt_machines']) > 0)
    print(f"  Machine {m}: {len(jobs)} jobs, Total PT={total_pt}, "
          f"{has_alts} with alternatives")

print(f"\n✅ Complete data ready for Arduino!")
print(f"   Copy the struct and data for each machine into your Arduino code.")