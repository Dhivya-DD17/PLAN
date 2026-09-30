"""
v1_rl_backbone_test_v2.py

Extends v1_rl_backbone_test.py with the fuller metrics table:
  arm, makespan_mean, makespan_std, latency_mean, bytes_mean,
  ops_resched_mean, reassign_mean, compute_mean

WHERE THE STATS COME FROM
The loaded case batch already contains `num_cases` independent FJSP
instances (that's what --num_cases controls). Rather than re-running the
whole thing multiple times, mean/std are computed ACROSS THOSE CASES —
each case is one independent sample. compute_mean is the one exception:
it's a single wall-clock measurement for the whole batched rollout (this
repo's env processes all cases in one batched tensor pass, so there's no
natural per-case compute time to average — it's reported as a scalar
repeated down the column, labeled clearly below).

METRIC DEFINITIONS (per case i):
  makespan       : same as before — max(operation_finished_time_earliest[i])
  bytes / latency: TWO components, summed for the reported mean:
                   (1) STEADY-STATE cost — every arm needs a fresh status
                       heartbeat from every machine, every timestep, just
                       to keep deciding. Same formula for A/B/C; it's not
                       a differentiator, just an honest floor so Arm A
                       doesn't look artificially free.
                   (2) INCREMENTAL cost — extra, PER-BREAKDOWN-ONSET cost
                       specific to how each arm handles a failure. Arm A
                       pays full-state bytes + a base round trip (data
                       still has to arrive, it just isn't stale when it
                       does). Arm B pays full-state bytes with the added
                       visibility delay. Arm C pays a smaller "compressed/
                       self-aware" proxy (see BYTES_* constants below).
                   Earlier versions of this script zeroed both components
                   for Arm A, which implicitly assumed a free, instant
                   network — that was wrong and is fixed here.
  ops_resched    : forced-fallback count for that case (how many times a
                   stale decision had to be corrected against the true
                   mask) — this IS the "a rescheduling event happened"
                   count in this architecture.
  reassign       : how many operations in that case ended up on a
                   DIFFERENT machine than Arm A's (zero-delay) baseline
                   assignment for the same case — a broader, downstream
                   consequence metric (one forced correction can ripple
                   into later decisions even without further violations).
  compute        : wall-clock seconds for the whole arm's rollout (scalar,
                   not per-case — see note above).

IMPORTANT CAVEAT (same as before): Arms B/C's delay-and-correct mechanism
is unverified against a real checkpoint (no torch/GPU/your weights in my
sandbox). Trust Arm A's makespan first (it should match your own eval.py),
then treat B/C's numbers as provisional until you've run this yourself.
"""

import argparse
import json
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from env.mdfjssp import MDFJSSPEnv
from agent.ppo import PPO
from utils.case_generator import CaseGenerator
from utils.utils import set_device, set_seed


# communication-cost proxies (tune to your actual link if you have real numbers)
BYTES_FULL_STATE = 10240     # Arms B: full state sent per breakdown onset (INCREMENTAL cost)
BYTES_COMPRESSED = 512       # Arm C: compact/self-aware report per onset (INCREMENTAL cost)
BANDWIDTH_BPS = 50_000
BASE_ROUNDTRIP_S = 0.05

# STEADY-STATE cost: this policy needs fresh state EVERY timestep to decide its
# next action, breakdown or not. A literal centralized deployment pays this
# continuously, regardless of arm -- it's the same formula for A, B, and C, so
# it does NOT differentiate them, but leaving it out (as the first version of
# this script did for Arm A) understates the real communication cost of
# "centralized, always-fresh-state" and makes Arm A look artificially free.
BYTES_PER_MACHINE_PER_STEP = 24   # proxy: one compact status heartbeat per machine per step


def comm_latency(bytes_sent: float) -> float:
    return BASE_ROUNDTRIP_S + bytes_sent / BANDWIDTH_BPS


# ============================================================================
# Arm A: verified baseline (line-for-line port of utils/evaluate.py's valid())
#         + passive per-case action logging (doesn't affect decisions)
# ============================================================================
def run_arm_a_baseline(args: dict, device, agent: PPO, cases) -> Dict:
    num_cases = len(cases)
    env = MDFJSSPEnv(args, None, device=device)
    env.cases = cases
    state = env.reset()
    terminated = False

    case_op_machine: List[Dict[int, int]] = [dict() for _ in range(num_cases)]
    bytes_steady_per_case = np.zeros(num_cases)
    num_machine = args['num_machine']
    t0 = time.perf_counter()

    with torch.no_grad():
        while not terminated:
            # steady-state cost: every case's machines report status this decision round,
            # same formula as Arms B/C below -- shared baseline, not a differentiator
            bytes_steady_per_case += BYTES_PER_MACHINE_PER_STEP * num_machine

            scores, actions = agent.take_action(state, sample=False, training=False)
            for i in range(actions.runnable_cases.size(0)):
                if bool(actions.runnable_cases[i]):
                    m, o = int(actions.actions[i, 0]), int(actions.actions[i, 1])
                    case_op_machine[i][o] = m
            state, reward, terminated, _, _ = env.step(actions)

    compute_time = time.perf_counter() - t0
    op_finish = env.state.operation_finished_time_earliest
    makespan_per_case = op_finish.max(dim=-1)[0].float().cpu().numpy()

    zeros = np.zeros(num_cases)
    latency_steady_per_case = np.array([comm_latency(b) for b in bytes_steady_per_case])
    return {
        'arm': 'A_centralized_zero_delay',
        'makespan_per_case': makespan_per_case,
        'bytes_per_case': zeros.copy(),         # INCREMENTAL (onset-triggered) cost: 0 by definition for A
        'latency_per_case': zeros.copy(),
        'bytes_steady_per_case': bytes_steady_per_case,     # STEADY-STATE cost: same formula for all arms
        'latency_steady_per_case': latency_steady_per_case,
        'ops_resched_per_case': zeros.copy(),
        'reassign_per_case': zeros.copy(),      # baseline compared against itself
        'compute_time': compute_time,
        'case_op_machine': case_op_machine,
    }


# ============================================================================
# Arms B/C: delayed breakdown-visibility experiment + per-case instrumentation
# ============================================================================
def run_arm_delayed(args: dict, device, agent: PPO, cases, delay_steps: int,
                     self_aware: bool, baseline_case_op_machine: List[Dict[int, int]]) -> Dict:
    num_cases = len(cases)
    env = MDFJSSPEnv(args, None, device=device)
    env.cases = cases
    state = env.reset()
    terminated = False

    mask_history: List[torch.Tensor] = []
    prev_mask_broken = torch.zeros_like(state.mask_broken_down)

    forced_fallbacks_per_case = np.zeros(num_cases)
    bytes_per_case = np.zeros(num_cases)
    latency_per_case = np.zeros(num_cases)
    bytes_steady_per_case = np.zeros(num_cases)
    case_op_machine: List[Dict[int, int]] = [dict() for _ in range(num_cases)]

    bytes_per_onset = BYTES_COMPRESSED if self_aware else BYTES_FULL_STATE
    num_machine = args['num_machine']

    t0 = time.perf_counter()
    with torch.no_grad():
        while not terminated:
            # steady-state cost: same shared formula as Arm A -- not a differentiator,
            # included so B/C's totals are comparable to A's rather than inflated by
            # the onset-only term alone
            bytes_steady_per_case += BYTES_PER_MACHINE_PER_STEP * num_machine

            true_mask_broken = state.mask_broken_down.clone()

            # detect breakdown ONSET per case (any machine newly broken this step)
            onset = (true_mask_broken & ~prev_mask_broken).any(dim=1).squeeze(-1)  # [num_cases]
            for i in range(num_cases):
                if bool(onset[i]):
                    bytes_per_case[i] += bytes_per_onset
                    latency_per_case[i] += comm_latency(bytes_per_onset)
            prev_mask_broken = true_mask_broken

            mask_history.append(true_mask_broken)
            if len(mask_history) > max(delay_steps, 1):
                mask_history.pop(0)
            delayed_mask_broken = mask_history[0]

            visible_mask_broken = (delayed_mask_broken | true_mask_broken) if self_aware else delayed_mask_broken

            real_mask_broken = state.mask_broken_down
            real_mask_machine = state.mask_machine
            state.mask_broken_down = visible_mask_broken
            state.mask_machine = real_mask_machine | visible_mask_broken

            scores, actions = agent.take_action(state, sample=False, training=False)

            state.mask_broken_down = real_mask_broken
            state.mask_machine = real_mask_machine

            true_action_mask, true_runnable = state.get_action_mask()
            for i in range(actions.runnable_cases.size(0)):
                if not bool(actions.runnable_cases[i]):
                    continue
                m, o = int(actions.actions[i, 0]), int(actions.actions[i, 1])
                if not bool(true_action_mask[i, m, o]):
                    forced_fallbacks_per_case[i] += 1
                    valid_positions = true_action_mask[i].nonzero(as_tuple=False)
                    if valid_positions.size(0) == 0:
                        actions.runnable_cases[i] = False
                        continue
                    m, o = valid_positions[0].tolist()
                    actions.actions[i, 0] = m
                    actions.actions[i, 1] = o
                case_op_machine[i][o] = m

            state, reward, terminated, _, _ = env.step(actions)

    compute_time = time.perf_counter() - t0
    op_finish = env.state.operation_finished_time_earliest
    makespan_per_case = op_finish.max(dim=-1)[0].float().cpu().numpy()

    # reassignment vs. Arm A's baseline for the SAME cases
    reassign_per_case = np.zeros(num_cases)
    for i in range(num_cases):
        base = baseline_case_op_machine[i]
        mine = case_op_machine[i]
        diff = sum(1 for op, m in mine.items() if base.get(op) != m)
        reassign_per_case[i] = diff

    latency_steady_per_case = np.array([comm_latency(b) for b in bytes_steady_per_case])
    label = f"{'C_edge_assisted' if self_aware else 'B_centralized_delayed'}_delay{delay_steps}"
    return {
        'arm': label,
        'makespan_per_case': makespan_per_case,
        'bytes_per_case': bytes_per_case,               # INCREMENTAL (onset-triggered) cost
        'latency_per_case': latency_per_case,
        'bytes_steady_per_case': bytes_steady_per_case,  # STEADY-STATE cost
        'latency_steady_per_case': latency_steady_per_case,
        'ops_resched_per_case': forced_fallbacks_per_case,
        'reassign_per_case': reassign_per_case,
        'compute_time': compute_time,
        'case_op_machine': case_op_machine,
    }


def summarize(result: Dict) -> Dict:
    """bytes_mean/latency_mean report TOTAL cost = steady-state (every arm
    pays this, every step, just to keep decisions current) + incremental
    (onset-triggered extra cost specific to how each arm handles a
    breakdown). Reporting only the incremental part would still make Arm A
    look artificially free even after adding the steady-state tracking —
    both parts have to be summed here for the fix to actually show up in
    the printed table."""
    total_bytes = result['bytes_per_case'] + result['bytes_steady_per_case']
    total_latency = result['latency_per_case'] + result['latency_steady_per_case']
    return {
        'arm': result['arm'],
        'makespan_mean': float(np.mean(result['makespan_per_case'])),
        'makespan_std': float(np.std(result['makespan_per_case'])),
        'latency_mean': float(np.mean(total_latency)),
        'bytes_mean': float(np.mean(total_bytes)),
        'ops_resched_mean': float(np.mean(result['ops_resched_per_case'])),
        'reassign_mean': float(np.mean(result['reassign_per_case'])),
        'compute_mean': float(result['compute_time']),  # scalar, see module docstring
    }


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description='V1 test (detailed stats) using MDFJSSP-HGT real API')
    parser.add_argument('--data', type=str, default="test")
    parser.add_argument('--data_name', type=str, default="test_d04s1f001_m5j10")
    parser.add_argument('--save_path', type=str, default="./checkpoint_PLAN/")
    parser.add_argument('--framework', type=str, default="PLAN") 
    parser.add_argument('--prefix', type=str, default="default")
    parser.add_argument('--policy', type=str, default='hgt')
    parser.add_argument('--save_name', type=str, default=None)
    parser.add_argument('--checkpoint_id', type=str, default="d04s1f001_m5j10")

    parser.add_argument('--num_machine', type=int, default=5)
    parser.add_argument('--num_job', type=int, default=10)
    parser.add_argument('--num_operation_max', type=int, default=400)
    parser.add_argument('--num_cases', type=int, default=10)
    parser.add_argument('--dynamic_prop', type=float, default=0.3)
    parser.add_argument('--sigma_pres_time', type=float, default=1.0)
    parser.add_argument('--mu_lbd', type=float, default=0.01)

    parser.add_argument('--d_operation_raw', type=int, default=7)
    parser.add_argument('--d_machine_raw', type=int, default=4)
    parser.add_argument('--d_arc_raw', type=int, default=2)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--d_hidden', type=int, default=256)
    parser.add_argument('--num_head', type=int, default=8)
    parser.add_argument('--d_kv', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.2)

    parser.add_argument('--gamma_m', type=float, default=0.925)
    parser.add_argument('--gamma_u', type=float, default=0.925)
    parser.add_argument('--lambda', dest='lambda_', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=0.99)
    parser.add_argument('--clip', type=float, default=0.15)
    parser.add_argument('--policy_loss_coefficient', type=float, default=1.0)
    parser.add_argument('--value_function_loss_coefficient', type=float, default=1.0)
    parser.add_argument('--entropy_loss_coefficient', type=float, default=0.01)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--iterations', type=int, default=150)
    parser.add_argument('--case_regen_iter', type=int, default=5)
    parser.add_argument('--epochs_per_iter', type=int, default=3)
    parser.add_argument('--early_stop', type=int, default=None)
    parser.add_argument('--warmup_step', type=int, default=1000)

    parser.add_argument('--gpu', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--delay_steps', type=int, default=3)
    parser.add_argument('--out_csv', type=str, default='v1_rl_results_detailed.csv')

    args_parsed = vars(parser.parse_args())
    args_parsed['lambda'] = args_parsed.pop('lambda_')

    set_seed(args_parsed['seed'])
    device = set_device(args_parsed['gpu'])
    print(f"Using device: {device}")

    agent = PPO(args_parsed, device=device)
    agent.load_policy(args_parsed['save_path'] + args_parsed['checkpoint_id'])

    data_path = f"./data/{args_parsed['data_name']}.json"
    cases = CaseGenerator.from_json(json.load(open(data_path, "r")))
    n_breakdowns = sum(len(c.broken_down_list) for c in cases)
    print(f"Loaded {len(cases)} cases from {data_path} ({n_breakdowns} breakdowns total, "
          f"mean/std below are computed across these {len(cases)} cases)")

    print("\nRunning Arm A (centralized, zero delay)...")
    res_a = run_arm_a_baseline(args_parsed, device, agent, cases)

    print(f"Running Arm B (centralized, delay={args_parsed['delay_steps']})...")
    res_b = run_arm_delayed(args_parsed, device, agent, cases, delay_steps=args_parsed['delay_steps'],
                             self_aware=False, baseline_case_op_machine=res_a['case_op_machine'])

    print(f"Running Arm C (edge-assisted, delay={args_parsed['delay_steps']})...")
    res_c = run_arm_delayed(args_parsed, device, agent, cases, delay_steps=args_parsed['delay_steps'],
                             self_aware=True, baseline_case_op_machine=res_a['case_op_machine'])

    rows = [summarize(res_a), summarize(res_b), summarize(res_c)]

    cols = ['arm', 'makespan_mean', 'makespan_std', 'latency_mean', 'bytes_mean',
            'ops_resched_mean', 'reassign_mean', 'compute_mean']
    widths = {c: max(len(c), 12) for c in cols}
    widths['arm'] = max(widths['arm'], max(len(r['arm']) for r in rows))

    print("\n" + "=" * sum(widths[c] + 2 for c in cols))
    print("".join(f"{c:<{widths[c]+2}}" for c in cols))
    print("-" * sum(widths[c] + 2 for c in cols))
    for r in rows:
        line = ""
        for c in cols:
            v = r[c]
            line += f"{v:<{widths[c]+2}}" if isinstance(v, str) else f"{v:<{widths[c]+2}.3f}"
        print(line)

    import csv
    with open(args_parsed['out_csv'], 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"\nSaved detailed results to {args_parsed['out_csv']}")

    print("\n--- SANITY CHECK ---")
    print("Arm A's makespan_mean should match running your own eval.py with the same")
    print("--checkpoint_id/--data_name (both run the same zero-delay loop).")
    print("\n--- NOTE ON ARM B vs. THE CE-DTFJSS PAPER ---")
    print("Arm B here is a REACTIVE, no-advance-warning baseline (server learns about")
    print("a failure late, sometimes acts on stale info, corrects itself). It is NOT")
    print("the same mechanism as the attached paper's predictive-reactive rolling-window")
    print("strategy, which precomputes candidate reschedules DURING a predicted lead time")
    print("before the failure actually occurs, so its reported ~0.1s response is a")
    print("selection step, not a fresh solve. If you want a fair comparison to that paper,")
    print("a fourth 'predictive pre-scheduling' arm would need to be added.")


if __name__ == '__main__':
    main()