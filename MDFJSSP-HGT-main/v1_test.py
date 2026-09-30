"""
v1_test_three_arms.py

Initial (v1) architecture test: compares makespan / latency / communication
cost of three ways to react to a machine breakdown in FJSP:

  A. full_replan     — centralized, recomputes the ENTIRE remaining schedule
  B. scoped_replan    — centralized, recomputes ONLY the disruption-scoped
                        sub-schedule (failed machine's queued ops + their
                        precedence-linked downstream ops); everything else
                        stays frozen exactly as it was
  C. edge_assisted    — same scoping as B, but: (i) low-impact disruptions
                        are handled by an instant local fallback rule with
                        NO server round trip, and (ii) when escalation is
                        needed, only a compact "semantic" failure report is
                        sent (not full state), reducing bytes/latency

IMPORTANT DESIGN CHOICE: all three arms use the *same* underlying scheduler
(a simple greedy list-scheduler, see `greedy_schedule`). This is deliberate —
per the v1 plan, we want to isolate the effect of the ARCHITECTURE (what gets
recomputed, when, and how much gets communicated) from the effect of the
SCHEDULER'S quality (which is a separate question for later, once you plug
in the pretrained HGT model).

DEFAULT TEST INSTANCE: reconstructed directly from the 10x5 example schedule
you originally posted (job/op/machine/processing-time/alternates), so results
are directly comparable to your own worked example (baseline makespan ~492).

PRETRAINED MODEL HOOK: `try_load_pretrained_scheduler()` is a template, not a
verified integration — I don't have visibility into MDFJSSP-HGT's actual
model/checkpoint-loading API (GitHub blocked fetching the model/ and env/
subfolders for me). Fill in the TODOs there using your own train.py/test.py
as reference; until you do, the script automatically falls back to the
built-in greedy heuristic so it always runs end-to-end.

Run from inside your MDFJSSP-HGT repo folder:
    python v1_test_three_arms.py
"""

import argparse
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. Instance definition — reconstructed from your posted 10x5 example
# ---------------------------------------------------------------------------
@dataclass
class Operation:
    job_id: int
    op_idx: int        # position within the job (0-based)
    op_id: int          # global id, matches your original numbering
    base_machine: int
    base_pt: int
    alt_machines: List[int]

    def candidates(self) -> Dict[int, int]:
        """machine -> processing time.
        NOTE: alt-machine processing times were not given in your source
        data (only the assigned machine's PT was shown), so this assumes
        alt machines take the same PT as the assigned one. Replace with
        real per-machine PTs if you have them — this is a simplification
        that only affects absolute makespan values, not the architecture
        comparison itself."""
        d = {self.base_machine: self.base_pt}
        for m in self.alt_machines:
            d.setdefault(m, self.base_pt)
        return d


def build_instance() -> List[List[Operation]]:
    # (job_id, op_idx, op_id, machine, pt, alt_machines)
    raw = [
        (0, 0, 0, 4, 95, [0, 1]), (0, 1, 1, 3, 23, [2]), (0, 2, 2, 1, 31, []),
        (0, 3, 3, 0, 6, [1, 2, 3, 4]), (0, 4, 4, 3, 1, [1, 2]),

        (1, 0, 5, 1, 39, [0, 2, 3, 4]), (1, 1, 6, 2, 34, [0]), (1, 2, 7, 1, 30, [2, 3, 4]),
        (1, 3, 8, 4, 44, [3]), (1, 4, 9, 1, 26, [4]),

        (2, 0, 10, 2, 13, [0, 1, 4]), (2, 1, 11, 0, 16, [2, 4]), (2, 2, 12, 2, 10, []),
        (2, 3, 13, 4, 43, [0]), (2, 4, 14, 0, 71, [2, 3, 4]),

        (3, 0, 15, 2, 1, [0, 1, 4]), (3, 1, 16, 4, 9, [3]), (3, 2, 17, 0, 82, [3]),
        (3, 3, 18, 2, 94, []), (3, 4, 19, 3, 60, []),

        (4, 0, 20, 2, 18, [0, 1, 3]), (4, 1, 21, 2, 4, [1, 3]), (4, 2, 22, 0, 17, [1, 2, 3]),
        (4, 3, 23, 2, 54, []), (4, 4, 24, 0, 16, [1, 2, 3, 4]),

        (5, 0, 25, 1, 34, []), (5, 1, 26, 1, 64, [0, 3, 4]), (5, 2, 27, 1, 5, [0, 2, 3, 4]),
        (5, 3, 28, 1, 28, [2, 3]), (5, 4, 29, 3, 25, [0, 2]),

        (6, 0, 30, 3, 24, [0, 1, 2, 4]), (6, 1, 31, 3, 99, []), (6, 2, 32, 2, 57, [0, 1, 3]),
        (6, 3, 33, 3, 90, []), (6, 4, 34, 4, 45, []),

        (7, 0, 35, 1, 20, [0, 3, 4]), (7, 1, 36, 3, 26, [2]), (7, 2, 37, 4, 75, []),
        (7, 3, 38, 3, 10, []), (7, 4, 39, 3, 57, [0, 1, 2, 4]),

        (8, 0, 40, 0, 38, [2, 4]), (8, 1, 41, 0, 80, [1, 2, 4]), (8, 2, 42, 2, 21, [0, 1, 3, 4]),
        (8, 3, 43, 4, 66, [0, 3]), (8, 4, 44, 0, 49, [1, 2, 3, 4]),

        (9, 0, 45, 1, 9, [0, 2, 3, 4]), (9, 1, 46, 2, 87, [1, 3]), (9, 2, 47, 3, 77, []),
        (9, 3, 48, 1, 40, [2, 3, 4]), (9, 4, 49, 1, 81, [0, 2, 3, 4]),
    ]
    jobs: Dict[int, List[Operation]] = {}
    for job_id, op_idx, op_id, m, pt, alts in raw:
        jobs.setdefault(job_id, []).append(Operation(job_id, op_idx, op_id, m, pt, alts))
    for j in jobs:
        jobs[j].sort(key=lambda o: o.op_idx)
    return [jobs[j] for j in sorted(jobs)]


# the exact dispatch order from your posted schedule (Step 0..49), as
# (job_id, op_idx) pairs — used to reconstruct start/finish times and to
# verify our reconstruction against your reported makespan of 492.0
ORIGINAL_STEP_ORDER: List[Tuple[int, int]] = [
    (3, 0), (9, 0), (8, 0), (6, 0), (0, 0), (2, 0), (7, 0), (4, 0), (6, 1), (5, 0),
    (4, 1), (9, 1), (2, 1), (4, 2), (1, 0), (8, 1), (3, 1), (5, 1), (7, 1), (2, 2),
    (6, 2), (2, 3), (0, 1), (3, 2), (5, 2), (5, 3), (9, 2), (7, 2), (1, 1), (0, 2),
    (8, 2), (1, 2), (0, 3), (2, 4), (4, 3), (0, 4), (6, 3), (8, 3), (9, 3), (3, 3),
    (9, 4), (4, 4), (1, 3), (8, 4), (7, 3), (5, 4), (6, 4), (7, 4), (1, 4), (3, 4),
]


def simulate_original_schedule(jobs: List[List[Operation]]):
    """Reconstructs start/finish times by following ORIGINAL_STEP_ORDER,
    respecting job precedence and machine availability. Returns
    {op_id: (machine, start, finish)} and the overall makespan."""
    job_ready = {j: 0.0 for j in range(len(jobs))}
    machine_free: Dict[int, float] = {}
    schedule: Dict[int, Tuple[int, float, float]] = {}
    for job_id, op_idx in ORIGINAL_STEP_ORDER:
        op = next(o for o in jobs[job_id] if o.op_idx == op_idx)
        m = op.base_machine
        start = max(job_ready[job_id], machine_free.get(m, 0.0))
        finish = start + op.base_pt
        schedule[op.op_id] = (m, start, finish)
        job_ready[job_id] = finish
        machine_free[m] = finish
    makespan = max(f for _, _, f in schedule.values())
    return schedule, makespan


# ---------------------------------------------------------------------------
# 2. Shared greedy scheduler — used identically by all three arms
# ---------------------------------------------------------------------------
def greedy_schedule(ops: List[Operation], job_ready: Dict[int, float],
                     machine_free: Dict[int, float]) -> Dict[int, Tuple[int, float, float]]:
    """Simple greedy list-scheduler: repeatedly takes the next unscheduled op
    per job (in op_idx order), picks whichever ready job-front op has the
    earliest ready time (ties broken by shortest candidate processing time),
    and assigns it to whichever candidate machine finishes it earliest.

    Deliberately simple — v1 is about isolating the architecture's effect,
    not scheduler quality. Swap in your pretrained model later via
    `try_load_pretrained_scheduler`."""
    by_job: Dict[int, List[Operation]] = {}
    for o in ops:
        by_job.setdefault(o.job_id, []).append(o)
    for j in by_job:
        by_job[j].sort(key=lambda o: o.op_idx)
    next_idx = {j: 0 for j in by_job}
    result: Dict[int, Tuple[int, float, float]] = {}
    jr = dict(job_ready)
    mf = dict(machine_free)
    n_left = len(ops)

    while n_left > 0:
        ready = []
        for j, lst in by_job.items():
            i = next_idx[j]
            if i < len(lst):
                ready.append(lst[i])
        ready.sort(key=lambda o: (jr.get(o.job_id, 0.0), min(o.candidates().values())))
        op = ready[0]
        best_m, best_finish, best_start = None, None, None
        for m, pt in op.candidates().items():
            start = max(jr.get(op.job_id, 0.0), mf.get(m, 0.0))
            finish = start + pt
            if best_finish is None or finish < best_finish:
                best_m, best_finish, best_start = m, finish, start
        result[op.op_id] = (best_m, best_start, best_finish)
        jr[op.job_id] = best_finish
        mf[best_m] = best_finish
        next_idx[op.job_id] += 1
        n_left -= 1
    return result


# ---------------------------------------------------------------------------
# 3. OPTIONAL: pretrained-model adapter (template — fill in and verify)
# ---------------------------------------------------------------------------
def try_load_pretrained_scheduler(args):
    """
    Hook to replace `greedy_schedule` with your pretrained HGT model.

    I could not verify MDFJSSP-HGT's actual class/function names (GitHub
    blocked fetching the model/ and env/ subfolders here), so treat this as
    a *template* based on the CLI args you shared, not a working integration.
    Check your own train.py / test.py for the real load + inference calls
    and replace the TODOs below.
    """
    try:
        import sys, os
        sys.path.insert(0, os.getcwd())  # run this script from the repo root

        # TODO: replace with your repo's real import, e.g.:
        # from model.hgt_policy import HGTPolicy
        # from utils.checkpoint import load_checkpoint

        # TODO: replace with however your repo builds/loads a checkpoint, e.g.:
        # model = HGTPolicy(...)
        # load_checkpoint(model, path=os.path.join(args.save_path, args.checkpoint_id))
        # model.eval()
        # return model

        print("[adapter] No real model-loading code filled in yet — "
              "using the built-in greedy heuristic for all three arms.")
        return None
    except Exception as e:
        print(f"[adapter] Could not load pretrained model ({e}); "
              f"falling back to the greedy heuristic.")
        return None


# ---------------------------------------------------------------------------
# 4. Failure injection helpers
# ---------------------------------------------------------------------------
@dataclass
class FailureEvent:
    machine: int
    fail_time: float
    repair_duration: float


def ops_on_machine_at_or_after(schedule, jobs, machine, fail_time):
    op_lookup = {o.op_id: o for job in jobs for o in job}
    affected = []
    for op_id, (m, start, finish) in schedule.items():
        if m == machine and finish > fail_time:
            affected.append(op_lookup[op_id])
    return affected


def downstream_closure(affected_ops, jobs):
    """All ops in the same jobs, at or after each affected op's position
    (i.e. the affected op plus everything downstream of it in that job)."""
    op_lookup = {o.op_id: o for job in jobs for o in job}
    by_job_ops = {j: sorted(job, key=lambda o: o.op_idx) for j, job in enumerate(jobs)}
    scope = set()
    for op in affected_ops:
        for o in by_job_ops[op.job_id]:
            if o.op_idx >= op.op_idx:
                scope.add(o.op_id)
    return [op_lookup[oid] for oid in scope]


def count_machine_reassignments(orig_schedule, new_schedule, restrict_ids=None):
    ids = restrict_ids if restrict_ids is not None else new_schedule.keys()
    changed = 0
    for oid in ids:
        if oid in orig_schedule and oid in new_schedule:
            if orig_schedule[oid][0] != new_schedule[oid][0]:
                changed += 1
    return changed


# communication-cost proxies (tune these to your actual link if you have real numbers)
BYTES_PER_OP_FULL = 60        # bytes to describe one operation's full state
BYTES_SEMANTIC_OVERHEAD = 40  # fixed overhead of a compact failure report
BANDWIDTH_BPS = 50_000        # proxy: 50 KB/s effective edge-server link
BASE_ROUNDTRIP_S = 0.05       # fixed round-trip latency floor


def comm_latency(bytes_sent):
    return BASE_ROUNDTRIP_S + bytes_sent / BANDWIDTH_BPS


# ---------------------------------------------------------------------------
# 5. The three arms
# ---------------------------------------------------------------------------
def arm_full_replan(jobs, schedule, fail_event):
    t0 = time.perf_counter()
    op_lookup = {o.op_id: o for job in jobs for o in job}

    frozen = {oid: v for oid, v in schedule.items() if v[2] <= fail_event.fail_time}
    to_reschedule_ids = [oid for oid in schedule if oid not in frozen]
    to_reschedule = [op_lookup[oid] for oid in to_reschedule_ids]

    job_ready = {}
    for j in range(len(jobs)):
        finishes = [f for oid, (m, s, f) in frozen.items() if op_lookup[oid].job_id == j]
        job_ready[j] = max(finishes) if finishes else 0.0
    machine_free: Dict[int, float] = {}
    for oid, (m, s, f) in frozen.items():
        machine_free[m] = max(machine_free.get(m, 0.0), f)
    machine_free[fail_event.machine] = max(machine_free.get(fail_event.machine, 0.0),
                                            fail_event.fail_time + fail_event.repair_duration)

    new_part = greedy_schedule(to_reschedule, job_ready, machine_free)
    full_schedule = {**frozen, **new_part}
    makespan = max(f for _, _, f in full_schedule.values())
    compute_time = time.perf_counter() - t0

    bytes_sent = BYTES_PER_OP_FULL * len(schedule)  # full state of ALL ops sent to the server
    reassignments = count_machine_reassignments(schedule, full_schedule, restrict_ids=to_reschedule_ids)

    return dict(arm="A_full_replan", makespan=makespan, ops_rescheduled=len(to_reschedule),
                machine_reassignments=reassignments, bytes_communicated=bytes_sent,
                decision_latency=comm_latency(bytes_sent), compute_time=compute_time)


def arm_scoped_replan(jobs, schedule, fail_event):
    t0 = time.perf_counter()
    op_lookup = {o.op_id: o for job in jobs for o in job}

    affected = ops_on_machine_at_or_after(schedule, jobs, fail_event.machine, fail_event.fail_time)
    scope_ops = downstream_closure(affected, jobs)
    scope_ids = {o.op_id for o in scope_ops}

    frozen = {oid: v for oid, v in schedule.items() if oid not in scope_ids}
    job_ready = {}
    for j in range(len(jobs)):
        finishes = [f for oid, (m, s, f) in frozen.items() if op_lookup[oid].job_id == j]
        job_ready[j] = max(finishes) if finishes else 0.0
    machine_free: Dict[int, float] = {}
    for oid, (m, s, f) in frozen.items():
        machine_free[m] = max(machine_free.get(m, 0.0), f)
    machine_free[fail_event.machine] = max(machine_free.get(fail_event.machine, 0.0),
                                            fail_event.fail_time + fail_event.repair_duration)

    new_part = greedy_schedule(scope_ops, job_ready, machine_free)
    full_schedule = {**frozen, **new_part}
    makespan = max(f for _, _, f in full_schedule.values())
    compute_time = time.perf_counter() - t0

    bytes_sent = BYTES_PER_OP_FULL * len(schedule)  # still fully centralized: full state assumed known/sent
    reassignments = count_machine_reassignments(schedule, full_schedule, restrict_ids=scope_ids)

    return dict(arm="B_scoped_replan", makespan=makespan, ops_rescheduled=len(scope_ops),
                machine_reassignments=reassignments, bytes_communicated=bytes_sent,
                decision_latency=comm_latency(bytes_sent), compute_time=compute_time)


def arm_edge_assisted(jobs, schedule, fail_event, impact_threshold=3):
    t0 = time.perf_counter()
    op_lookup = {o.op_id: o for job in jobs for o in job}

    affected = ops_on_machine_at_or_after(schedule, jobs, fail_event.machine, fail_event.fail_time)
    scope_ops = downstream_closure(affected, jobs)
    scope_ids = {o.op_id for o in scope_ops}
    impact_score = len(scope_ops)

    frozen = {oid: v for oid, v in schedule.items() if oid not in scope_ids}
    job_ready = {}
    for j in range(len(jobs)):
        finishes = [f for oid, (m, s, f) in frozen.items() if op_lookup[oid].job_id == j]
        job_ready[j] = max(finishes) if finishes else 0.0
    machine_free: Dict[int, float] = {}
    for oid, (m, s, f) in frozen.items():
        machine_free[m] = max(machine_free.get(m, 0.0), f)
    machine_free[fail_event.machine] = max(machine_free.get(fail_event.machine, 0.0),
                                            fail_event.fail_time + fail_event.repair_duration)

    if impact_score <= impact_threshold:
        # LOCAL FALLBACK — deterministic rule, no server round trip at all
        new_part = {}
        jr, mf = dict(job_ready), dict(machine_free)
        for op in sorted(scope_ops, key=lambda o: o.op_idx):
            cands = op.candidates()
            alt_cands = {m: pt for m, pt in cands.items() if m != fail_event.machine}
            use = alt_cands if alt_cands else cands
            best_m, best_finish, best_start = None, None, None
            for m, pt in use.items():
                start = max(jr[op.job_id], mf.get(m, 0.0))
                finish = start + pt
                if best_finish is None or finish < best_finish:
                    best_m, best_finish, best_start = m, finish, start
            new_part[op.op_id] = (best_m, best_start, best_finish)
            jr[op.job_id] = best_finish
            mf[best_m] = best_finish
        bytes_sent = 0
        latency = 0.001  # negligible local decision time
        mode = "local_fallback"
    else:
        new_part = greedy_schedule(scope_ops, job_ready, machine_free)
        bytes_sent = BYTES_SEMANTIC_OVERHEAD + BYTES_PER_OP_FULL * len(scope_ops)  # compact message, scope only
        latency = comm_latency(bytes_sent)
        mode = "escalated_scoped_replan"

    full_schedule = {**frozen, **new_part}
    makespan = max(f for _, _, f in full_schedule.values())
    compute_time = time.perf_counter() - t0
    reassignments = count_machine_reassignments(schedule, full_schedule, restrict_ids=scope_ids)

    return dict(arm=f"C_edge_assisted[{mode}]", makespan=makespan, ops_rescheduled=len(scope_ops),
                machine_reassignments=reassignments, bytes_communicated=bytes_sent,
                decision_latency=latency, compute_time=compute_time)


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fail_job', type=int, default=6,
                         help="job id whose operation's machine fails (default: Job 6)")
    parser.add_argument('--fail_op_idx', type=int, default=1,
                         help="op index within that job (default: Op 1 -> Step 8, M3, PT=99 in your example)")
    parser.add_argument('--repair_duration', type=float, default=80.0)
    parser.add_argument('--impact_threshold', type=int, default=3,
                         help="max ops in scope for the edge arm to use local fallback instead of escalating")
    parser.add_argument('--out_csv', type=str, default='v1_results.csv')
    parser.add_argument('--out_png', type=str, default='v1_makespan_comparison.png')
    # kept for parity with your repo's CLI; currently only used by the (optional) adapter stub
    parser.add_argument('--framework', type=str, default="HGAN")
    parser.add_argument('--policy', type=str, default='hgt')
    parser.add_argument('--save_path', type=str, default="./checkpoint_HGAN/")
    parser.add_argument('--checkpoint_id', type=str, default="d04s1f001_m5j10")
    args = parser.parse_args()

    jobs = build_instance()
    schedule, base_makespan = simulate_original_schedule(jobs)
    print(f"Reconstructed baseline schedule makespan: {base_makespan:.1f} "
          f"(reference value from your posted example: 492.0)")

    fail_op = next(o for o in jobs[args.fail_job] if o.op_idx == args.fail_op_idx)
    fail_time = schedule[fail_op.op_id][1]
    fail_event = FailureEvent(machine=fail_op.base_machine, fail_time=fail_time,
                               repair_duration=args.repair_duration)
    print(f"Injected failure: machine {fail_event.machine} fails at t={fail_time:.1f}, "
          f"repaired after {args.repair_duration:.1f} "
          f"(Job {fail_op.job_id}, Op {fail_op.op_idx})\n")

    _ = try_load_pretrained_scheduler(args)  # informational only until you fill in the TODOs

    results = [
        arm_full_replan(jobs, schedule, fail_event),
        arm_scoped_replan(jobs, schedule, fail_event),
        arm_edge_assisted(jobs, schedule, fail_event, impact_threshold=args.impact_threshold),
    ]

    df = pd.DataFrame(results)
    df["makespan_delta_vs_baseline"] = df["makespan"] - base_makespan
    print(df.to_string(index=False))
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved metrics to {args.out_csv}")

    fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    colors = ["#4c72b0", "#55a868", "#c44e52"]
    axes[0].bar(df["arm"], df["makespan"], color=colors)
    axes[0].set_title("Makespan"); axes[0].tick_params(axis='x', rotation=20)
    axes[1].bar(df["arm"], df["decision_latency"], color=colors)
    axes[1].set_title("Decision latency (s, simulated)"); axes[1].tick_params(axis='x', rotation=20)
    axes[2].bar(df["arm"], df["bytes_communicated"], color=colors)
    axes[2].set_title("Bytes communicated (proxy)"); axes[2].tick_params(axis='x', rotation=20)
    axes[3].bar(df["arm"], df["machine_reassignments"], color=colors)
    axes[3].set_title("Machine reassignments\n(schedule 'nervousness')"); axes[3].tick_params(axis='x', rotation=20)
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=150)
    print(f"Saved chart to {args.out_png}")


if __name__ == "__main__":
    main()
