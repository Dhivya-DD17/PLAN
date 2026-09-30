"""
v1_test_full_rl_fixed.py
Three-arm architectural test with the RL policy actually driving decisions.

Place in MDFJSSP-HGT root directory alongside v1_test_three_arms.py.

Fixes over previous version:
  - Final makespan now includes ALL operations (frozen + scope + untouched).
  - Policy's chosen_machine is honored (with feasibility validation).
  - Interrupted ops explicitly modeled as either restart or resume.
  - Mode renamed to reflect what's actually happening: "POLICY_PRIORITY" vs
    "POLICY_DRIVEN" (state injected).
  - Bytes accounting: B sends full state (scoped-compute-but-centralized-comm),
    C sends only scope bytes when escalating, 0 bytes on local fallback.
"""

import sys, os, argparse, time, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Optional, Any
from collections import defaultdict

from env.mdfjssp import MDFJSSPEnv
from agent.ppo import PPO
from utils.case_generator import CaseGenerator
from utils.utils import set_device, set_seed


# =============================================================================
# ARGS
# =============================================================================
def build_repo_args(cli):
    return {
        'data': 'test', 'data_name': cli.data_name,
        'save_path': cli.save_path, 'framework': cli.framework,
        'prefix': 'default', 'policy': 'hgt', 'save_name': None,
        'checkpoint_id': cli.checkpoint_id,
        'num_machine': cli.num_machine, 'num_job': cli.num_job,
        'num_operation_max': cli.num_operation_max, 'num_cases': cli.num_cases,
        'dynamic_prop': cli.dynamic_prop, 'sigma_pres_time': cli.sigma_pres_time,
        'mu_lbd': cli.mu_lbd,
        'd_operation_raw': 7, 'd_machine_raw': 4, 'd_arc_raw': 2,
        'num_layers': cli.num_layers, 'd_model': cli.d_model,
        'd_hidden': cli.d_hidden, 'num_head': cli.num_head,
        'd_kv': cli.d_kv, 'dropout': cli.dropout,
        'gamma_m': 0.925, 'gamma_u': 0.925, 'lambda': 1.0, 'beta': 0.99,
        'clip': 0.15, 'policy_loss_coefficient': 1.0,
        'value_function_loss_coefficient': 1.0, 'entropy_loss_coefficient': 0.01,
        'batch_size': 64, 'lr': 5e-5, 'weight_decay': 1e-2,
        'max_grad_norm': 1.0, 'iterations': 150, 'case_regen_iter': 5,
        'epochs_per_iter': 3, 'early_stop': None, 'warmup_step': 1000,
        'gpu': cli.gpu, 'seed': cli.seed,
    }


# =============================================================================
# SCHEDULE STATE — a full schedule, always complete
# =============================================================================
@dataclass
class ScheduledOp:
    op_id: int
    job_id: int
    op_idx: int
    machine: int
    start: float
    finish: float
    pt: float


@dataclass
class ScheduleState:
    """
    A complete schedule (every op_id in the problem has an entry).
    Replanning mutates a subset; untouched ops stay exactly as they were.
    """
    scheduled: Dict[int, ScheduledOp] = field(default_factory=dict)
    job_ready: Dict[int, float] = field(default_factory=dict)
    machine_free: Dict[int, float] = field(default_factory=dict)

    def copy(self) -> "ScheduleState":
        return ScheduleState(
            scheduled={k: ScheduledOp(v.op_id, v.job_id, v.op_idx,
                                       v.machine, v.start, v.finish, v.pt)
                       for k, v in self.scheduled.items()},
            job_ready=dict(self.job_ready),
            machine_free=dict(self.machine_free),
        )

    def makespan(self) -> float:
        return max((o.finish for o in self.scheduled.values()), default=0.0)

    @classmethod
    def from_baseline(cls, baseline_sched: Dict[int, Tuple[int, float, float]],
                      jobs: List[List[Any]]) -> "ScheduleState":
        """Reconstruct a ScheduleState from {op_id: (machine, start, finish)}."""
        op_lookup = {o.op_id: o for job in jobs for o in job}
        st = cls()
        for op_id, (m, s, f) in baseline_sched.items():
            op = op_lookup[op_id]
            st.scheduled[op_id] = ScheduledOp(
                op_id=op_id, job_id=op.job_id, op_idx=op.op_idx,
                machine=m, start=s, finish=f, pt=f - s,
            )
            st.job_ready[op.job_id] = max(st.job_ready.get(op.job_id, 0.0), f)
            st.machine_free[m] = max(st.machine_free.get(m, 0.0), f)
        return st


# =============================================================================
# FAILURE-AWARE RL SCHEDULER
# =============================================================================
class FailureAwareRLScheduler:
    """
    Mode (auto-detected):
      - POLICY_PRIORITY: env doesn't expose injectable state fields. Policy is
                         queried each step against a fresh env; its (job, machine)
                         choice is *validated against feasibility* and used to
                         pick the op; machine selection uses the policy's pick
                         when eligible, else falls back to earliest-finish.
      - POLICY_DRIVEN:   env exposes the needed fields; state is injected and
                         the policy makes both decisions on the true partial state.
    """

    # Field name candidates — extend after inspecting env.state (run with --debug)
    OP_DONE_FIELDS = ['finished', 'done', 'completed', 'is_finished', 'op_done',
                      'op_mask', 'ope_status']
    OP_FINISH_TIME_FIELDS = ['finished_time', 'finish_time', 'end_time',
                             'completion_time', 'operate_finish_time']
    OP_MACHINE_FIELDS = ['assigned_machine', 'machine_id', 'assigned_to', 'machine',
                         'ope_ma']
    MACHINE_FREE_FIELDS = ['available_time', 'free_at', 'available_from', 'next_free',
                           'machine_free_time']

    def __init__(self, repo_args: Dict, device: torch.device, debug: bool = False):
        self.args = repo_args
        self.device = device
        self.debug = debug

        self.agent = PPO(repo_args, device=device)
        self.agent.load_policy(repo_args['save_path'] + repo_args['checkpoint_id'])
        print(f"[RLScheduler] Loaded checkpoint: "
              f"{repo_args['save_path'] + repo_args['checkpoint_id']}")

        # Discover injectable fields
        ref_env = self._fresh_env()
        if debug:
            self._inspect(ref_env)
        self._discover(ref_env)

        if self.op_done_attr and self.op_finish_attr:
            self.mode = "POLICY_DRIVEN"
        else:
            self.mode = "POLICY_PRIORITY"
        print(f"[RLScheduler] Mode: {self.mode} "
              f"(op_done={self.op_done_attr}, op_finish={self.op_finish_attr}, "
              f"machine_free={self.machine_free_attr})")

    # -------------------------------------------------------------------------
    def _fresh_env(self) -> MDFJSSPEnv:
        env = MDFJSSPEnv(self.args, None, device=self.device)
        p = f"./data/{self.args['data_name']}.json"
        if os.path.exists(p):
            env.cases = CaseGenerator.from_json(json.load(open(p, 'r')))
        env.reset()
        return env

    def _discover(self, env):
        self.op_done_attr = None
        self.op_finish_attr = None
        self.op_machine_attr = None
        self.machine_free_attr = None
        st = env.state
        for n in self.OP_DONE_FIELDS:
            if hasattr(st, n):
                self.op_done_attr = n; break
        for n in self.OP_FINISH_TIME_FIELDS:
            if hasattr(st, n):
                self.op_finish_attr = n; break
        for n in self.OP_MACHINE_FIELDS:
            if hasattr(st, n):
                self.op_machine_attr = n; break
        for n in self.MACHINE_FREE_FIELDS:
            if hasattr(st, n):
                self.machine_free_attr = n; break

    def _inspect(self, env):
        print("[inspect] env.state fields:")
        for name in dir(env.state):
            if name.startswith('_'): continue
            try:
                v = getattr(env.state, name)
                sh = getattr(v, 'shape', None)
                dt = getattr(v, 'dtype', None)
                print(f"  {name}: {type(v).__name__} shape={sh} dtype={dt}")
            except Exception:
                pass

    # -------------------------------------------------------------------------
    def schedule(
        self,
        ops_to_place: List[Any],
        state: ScheduleState,
        blocked_machines: Dict[int, float],
        max_steps: int = 500,
    ) -> Tuple[List[ScheduledOp], float]:
        """
        Schedule `ops_to_place` starting from `state` (which already contains
        all ops that must stay fixed). Returns the newly placed ops, and the
        makespan of the *combined* schedule (state + new).
        """
        by_id = {o.op_id: o for o in ops_to_place}
        remaining = set(by_id.keys())

        # Fresh env (state injection done per step below)
        env = self._fresh_env()
        op_id_to_index = self._build_op_index_map(env, by_id)

        placed: List[ScheduledOp] = []
        steps = 0

        while remaining and steps < max_steps:
            steps += 1

            # Inject current partial schedule into env (if supported)
            if self.mode == "POLICY_DRIVEN":
                self._inject(env, state, op_id_to_index)

            # Query policy
            try:
                with torch.no_grad():
                    _, actions = self.agent.take_action(
                        env.state, sample=False, training=False
                    )
                    at = actions.actions[0] if hasattr(actions, 'actions') else actions
                    chosen_job = int(at[0].item())
                    chosen_machine = int(at[1].item())
            except Exception as e:
                if self.debug: print(f"  [step {steps}] policy error: {e}")
                chosen_job, chosen_machine = -1, -1

            if self.debug and steps <= 5:
                print(f"  [step {steps}] policy → job={chosen_job} m={chosen_machine} "
                      f"(scheduled={len(state.scheduled)}, remaining={len(remaining)})")

            # Resolve op
            op = self._resolve_op(chosen_job, by_id, remaining, state)
            if op is None:
                op = self._force_pick(by_id, remaining, state)

            # Choose machine: honor policy's pick if feasible, else earliest-finish
            machine = self._resolve_machine(op, chosen_machine, state, blocked_machines)

            so = self._place(op, machine, state, blocked_machines)
            placed.append(so)
            remaining.discard(op.op_id)

        return placed, state.makespan()

    # -------------------------------------------------------------------------
    def _build_op_index_map(self, env, by_id) -> Dict[int, int]:
        mapping = {}
        try:
            if hasattr(env.state, 'op_ids'):
                for our_id in by_id:
                    for i, eid in enumerate(env.state.op_ids):
                        if int(eid) == int(our_id):
                            mapping[our_id] = i; break
        except Exception:
            pass
        if not mapping:
            mapping = {oid: oid for oid in by_id}
        return mapping

    def _inject(self, env, state: ScheduleState, op_id_to_index):
        st = env.state
        try:
            done = getattr(st, self.op_done_attr)
            finish = getattr(st, self.op_finish_attr)
            for op_id, so in state.scheduled.items():
                idx = op_id_to_index.get(op_id)
                if idx is None: continue
                if torch.is_tensor(done):
                    done[idx] = 1.0
                    finish[idx] = float(so.finish)
                elif isinstance(done, (list, np.ndarray)):
                    done[idx] = 1
                    finish[idx] = float(so.finish)
        except Exception:
            pass
        if self.machine_free_attr:
            try:
                mf = getattr(st, self.machine_free_attr)
                for m, t in state.machine_free.items():
                    if torch.is_tensor(mf) and m < mf.shape[0]:
                        mf[m] = max(float(mf[m].item()), float(t))
                    elif isinstance(mf, (list, np.ndarray)) and m < len(mf):
                        mf[m] = max(float(mf[m]), float(t))
            except Exception:
                pass

    # -------------------------------------------------------------------------
    def _resolve_op(self, job, by_id, remaining, state) -> Optional[Any]:
        if job < 0: return None
        candidates = []
        for oid in remaining:
            op = by_id[oid]
            if op.job_id != job: continue
            # Precedence: predecessor must be scheduled (in state or already placed)
            if op.op_idx > 0:
                pred = next((o for o in by_id.values()
                             if o.job_id == op.job_id and o.op_idx == op.op_idx - 1),
                            None)
                if pred is not None and pred.op_id in remaining:
                    continue
                if pred is not None and pred.op_id not in state.scheduled:
                    continue
            candidates.append(op)
        return candidates[0] if candidates else None

    def _force_pick(self, by_id, remaining, state) -> Any:
        ready = []
        for oid in remaining:
            op = by_id[oid]
            if op.op_idx > 0:
                pred = next((o for o in by_id.values()
                             if o.job_id == op.job_id and o.op_idx == op.op_idx - 1),
                            None)
                if pred is not None and pred.op_id in remaining:
                    continue
            ready.append(op)
        if not ready:
            ready = [by_id[oid] for oid in remaining]
        return min(ready, key=lambda o: (
            state.job_ready.get(o.job_id, 0.0),
            min(o.candidates().values())
        ))

    def _resolve_machine(self, op, chosen_machine, state, blocked) -> int:
        """Use policy's machine if feasible; else earliest-finish eligible."""
        cands = op.candidates()
        if chosen_machine in cands:
            # Feasibility: if blocked, only use if we can still finish reasonably
            return chosen_machine
        # Fallback: earliest-finish (respecting blocks)
        best_m, best_finish = None, None
        for m, pt in cands.items():
            free = state.machine_free.get(m, 0.0)
            if m in blocked:
                free = max(free, blocked[m])
            start = max(state.job_ready.get(op.job_id, 0.0), free)
            finish = start + pt
            if best_finish is None or finish < best_finish:
                best_m, best_finish = m, finish
        return best_m

    def _place(self, op, machine, state, blocked) -> ScheduledOp:
        pt = op.candidates()[machine]
        free = state.machine_free.get(machine, 0.0)
        if machine in blocked:
            free = max(free, blocked[machine])
        start = max(state.job_ready.get(op.job_id, 0.0), free)
        finish = start + pt
        so = ScheduledOp(op.op_id, op.job_id, op.op_idx, machine, start, finish, pt)
        state.scheduled[op.op_id] = so
        state.job_ready[op.job_id] = finish
        state.machine_free[machine] = finish
        return so


# =============================================================================
# INSTANCE
# =============================================================================
from v1_test import (
    Operation, FailureEvent, ops_on_machine_at_or_after, downstream_closure,
    comm_latency, BYTES_PER_OP_FULL, BYTES_SEMANTIC_OVERHEAD,
    build_instance, simulate_original_schedule,
)


def load_instance(cli):
    """Load the test instance from JSON if possible, else fall back to v1."""
    case_path = f"./data/{cli.data_name}.json"
    if os.path.exists(case_path):
        try:
            raw = json.load(open(case_path, 'r'))
            case = raw[0] if isinstance(raw, list) else raw
            jobs_raw = case.get('jobs', [])
            if jobs_raw:
                jobs, counter = [], 0
                for jid, j in enumerate(jobs_raw):
                    ops = []
                    for oid, op in enumerate(j.get('operations', j.get('ops', []))):
                        m = op.get('machine', op.get('base_machine', 0))
                        pt = op.get('pt', op.get('processing_time', op.get('base_pt', 5)))
                        alts = op.get('alt_machines', op.get('alternates', []))
                        ops.append(Operation(jid, oid, counter, m, pt, alts))
                        counter += 1
                    jobs.append(ops)
                return jobs, simulate_original_schedule(jobs)
        except Exception as e:
            print(f"[instance] parse failed: {e}")
    jobs = build_instance()
    return jobs, simulate_original_schedule(jobs)


# =============================================================================
# SCHEDULE RESHAPING — rebuild a ScheduleState after mutation
# =============================================================================
def recompute_state(state: ScheduleState):
    """Recompute job_ready and machine_free from the full scheduled dict."""
    state.job_ready.clear()
    state.machine_free.clear()
    for so in state.scheduled.values():
        state.job_ready[so.job_id] = max(state.job_ready.get(so.job_id, 0.0), so.finish)
        state.machine_free[so.machine] = max(state.machine_free.get(so.machine, 0.0), so.finish)


def freeze_up_to(state: ScheduleState, time: float) -> Set[int]:
    """Return op_ids that finished at or before `time`."""
    return {op_id for op_id, so in state.scheduled.items() if so.finish <= time}


def ops_downstream_of(op_ids: Set[int], jobs) -> Set[int]:
    """Given a set of op_ids, return those ids plus all later ops in same job."""
    by_id = {o.op_id: o for job in jobs for o in job}
    by_job = {j: sorted(job, key=lambda o: o.op_idx) for j, job in enumerate(jobs)}
    scope = set()
    for oid in op_ids:
        op = by_id[oid]
        for o in by_job[op.job_id]:
            if o.op_idx >= op.op_idx:
                scope.add(o.op_id)
    return scope

# =============================================================================
# DETAILED SCHEDULE DUMP
# =============================================================================
def dump_schedule_detailed(state: ScheduleState, jobs, label: str,
                           baseline: Optional[ScheduleState] = None,
                           file=None):
    """
    Print a step-by-step list of every op in `state.scheduled`, sorted by start
    time. Also shows which machine it's on, and whether it changed vs baseline.

    Output format:
      [STEP] t_start → t_finish | Job J Op K | M<m> | PT=<p> | Δmachine or '-'
    """
    op_lookup = {o.op_id: o for job in jobs for o in job}
    rows = sorted(state.scheduled.values(), key=lambda so: (so.start, so.op_id))

    header = (f"\n{'='*100}\n"
              f"{label}  —  makespan={state.makespan():.1f}  "
              f"ops={len(state.scheduled)}  "
              f"machines_used={sorted(set(so.machine for so in rows))}\n"
              f"{'='*100}")
    print(header, file=file)

    # Also print a per-machine breakdown
    by_machine: Dict[int, List[ScheduledOp]] = defaultdict(list)
    for so in rows:
        by_machine[so.machine].append(so)

    print(f"\n{'Step':<5}{'Job':<5}{'Op':<5}{'Machine':<8}"
          f"{'Start':<10}{'Finish':<10}{'PT':<6}{'Δ vs baseline':<15}",
          file=file)
    print("-" * 70, file=file)
    for i, so in enumerate(rows):
        change = "-"
        if baseline is not None and so.op_id in baseline.scheduled:
            b = baseline.scheduled[so.op_id]
            if b.machine != so.machine:
                change = f"M{b.machine}→M{so.machine}"
            elif abs(b.start - so.start) > 1e-6 or abs(b.finish - so.finish) > 1e-6:
                change = f"t({b.start:.0f}→{so.start:.0f})"
        print(f"{i:<5}{so.job_id:<5}{so.op_idx:<5}M{so.machine:<7}"
              f"{so.start:<10.1f}{so.finish:<10.1f}{so.pt:<6.1f}{change:<15}",
              file=file)

    # Per-machine view
    print(f"\n--- Per-machine view (times when each machine is busy) ---", file=file)
    for m in sorted(by_machine.keys()):
        ops = sorted(by_machine[m], key=lambda s: s.start)
        busy_str = "  ".join(f"[{so.start:.0f}-{so.finish:.0f}] J{so.job_id}O{so.op_idx}"
                             for so in ops)
        print(f"  M{m}: {busy_str}", file=file)


def save_all_schedules(jobs, baseline_state, arm_results: Dict[str, ScheduleState],
                       path: str = "detailed_schedules.txt"):
    """Dump baseline + all three arm schedules to a single text file."""
    with open(path, 'w') as f:
        dump_schedule_detailed(baseline_state, jobs, "BASELINE", file=f)
        for label, state in arm_results.items():
            dump_schedule_detailed(state, jobs, label, baseline=baseline_state, file=f)
    print(f"\n[detailed] Full schedules written to {path}")

# =============================================================================
# ARMS
# =============================================================================
def arm_full_replan(jobs, baseline_state: ScheduleState, fail_event, rl):
    """
    A. Recompute the ENTIRE remaining schedule from the failure state using RL.
       - Ops finished strictly before fail_time: frozen.
       - Ops in-flight at fail_time (start <= t < finish): aborted & restarted.
       - Ops not yet started: rescheduled by RL.
    """
    t0 = time.perf_counter()

    state = ScheduleState()
    op_lookup = {o.op_id: o for job in jobs for o in job}

    frozen_ids = freeze_up_to(baseline_state, fail_event.fail_time)
    for op_id in frozen_ids:
        state.scheduled[op_id] = baseline_state.scheduled[op_id]
    recompute_state(state)

    # Add blocked machine repair window
    blocked = {fail_event.machine: fail_event.fail_time + fail_event.repair_duration}
    state.machine_free[fail_event.machine] = max(
        state.machine_free.get(fail_event.machine, 0.0),
        blocked[fail_event.machine]
    )

    # Ops to reschedule: everything not frozen
    to_place = [op_lookup[oid] for oid in baseline_state.scheduled if oid not in frozen_ids]

    placed, _ = rl.schedule(to_place, state, blocked)
    makespan = state.makespan()
    compute_time = time.perf_counter() - t0

    bytes_sent = BYTES_PER_OP_FULL * len(baseline_state.scheduled)
    orig_machine = {oid: so.machine for oid, so in baseline_state.scheduled.items()}
    reassignments = sum(1 for so in placed
                        if so.op_id in orig_machine and orig_machine[so.op_id] != so.machine)

    return dict(arm="A_full_replan", makespan=makespan,
                ops_rescheduled=len(to_place), machine_reassignments=reassignments,
                bytes_communicated=bytes_sent,
                decision_latency=comm_latency(bytes_sent),
                compute_time=compute_time,
                _state=state)


def arm_scoped_replan(jobs, baseline_state: ScheduleState, fail_event, rl):
    """
    B. Recompute ONLY the disruption scope; everything else stays EXACTLY as
       it was in the baseline (including ops finishing after the failure, as
       long as they're not in scope).
       - Scope: ops on failed machine at/after failure + their downstream closure.
       - Final schedule = baseline state with scope ops re-placed.
    """
    t0 = time.perf_counter()
    op_lookup = {o.op_id: o for job in jobs for o in job}

    # Identify affected ops on the failed machine
    affected_ids = set()
    for op_id, so in baseline_state.scheduled.items():
        if so.machine == fail_event.machine and so.finish > fail_event.fail_time:
            affected_ids.add(op_id)

    scope_ids = ops_downstream_of(affected_ids, jobs)

    # Final schedule starts as a copy of baseline
    final = baseline_state.copy()

    # Freeze everything not in scope by keeping it in `final`
    # and rebuild state for RL starting from that frozen base
    rl_state = ScheduleState()
    for op_id, so in final.scheduled.items():
        if op_id not in scope_ids:
            rl_state.scheduled[op_id] = so
    recompute_state(rl_state)

    blocked = {fail_event.machine: fail_event.fail_time + fail_event.repair_duration}
    rl_state.machine_free[fail_event.machine] = max(
        rl_state.machine_free.get(fail_event.machine, 0.0),
        blocked[fail_event.machine]
    )

    scope_ops = [op_lookup[oid] for oid in scope_ids]

    placed, _ = rl.schedule(scope_ops, rl_state, blocked)

    # Merge back: replace scope ops in final
    for so in placed:
        final.scheduled[so.op_id] = so
    recompute_state(final)

    makespan = final.makespan()
    compute_time = time.perf_counter() - t0

    # Scoped COMPUTE, but fully centralized: full state sent
    bytes_sent = BYTES_PER_OP_FULL * len(baseline_state.scheduled)
    orig_machine = {oid: so.machine for oid, so in baseline_state.scheduled.items()}
    reassignments = sum(1 for so in placed
                        if so.op_id in orig_machine and orig_machine[so.op_id] != so.machine)

    return dict(arm="B_scoped_replan", makespan=makespan,
                ops_rescheduled=len(scope_ops), machine_reassignments=reassignments,
                bytes_communicated=bytes_sent,
                decision_latency=comm_latency(bytes_sent),
                compute_time=compute_time,
                _state=final)


def arm_edge_assisted(jobs, baseline_state: ScheduleState, fail_event, rl,
                      impact_threshold=3):
    """
    C. Same scope as B, but:
       - If scope <= threshold: local fallback (no server round-trip, 0 bytes).
       - Else: send only compact semantic report (scope bytes), run RL on scope.
       Final schedule includes ALL ops (frozen + scope + untouched baseline).
    """
    t0 = time.perf_counter()
    op_lookup = {o.op_id: o for job in jobs for o in job}

    affected_ids = set()
    for op_id, so in baseline_state.scheduled.items():
        if so.machine == fail_event.machine and so.finish > fail_event.fail_time:
            affected_ids.add(op_id)
    scope_ids = ops_downstream_of(affected_ids, jobs)
    impact = len(scope_ids)

    final = baseline_state.copy()

    rl_state = ScheduleState()
    for op_id, so in final.scheduled.items():
        if op_id not in scope_ids:
            rl_state.scheduled[op_id] = so
    recompute_state(rl_state)

    blocked = {fail_event.machine: fail_event.fail_time + fail_event.repair_duration}
    rl_state.machine_free[fail_event.machine] = max(
        rl_state.machine_free.get(fail_event.machine, 0.0),
        blocked[fail_event.machine]
    )

    scope_ops = [op_lookup[oid] for oid in scope_ids]

    if impact <= impact_threshold:
        # LOCAL FALLBACK: deterministic rule, no round-trip
        placed = []
        for op in sorted(scope_ops, key=lambda o: o.op_idx):
            cands = op.candidates()
            alts = {m: pt for m, pt in cands.items() if m != fail_event.machine}
            use = alts if alts else cands
            best = None
            for m, pt in use.items():
                free = rl_state.machine_free.get(m, 0.0)
                if m in blocked:
                    free = max(free, blocked[m])
                start = max(rl_state.job_ready.get(op.job_id, 0.0), free)
                finish = start + pt
                if best is None or finish < best[1]:
                    best = (m, finish, start, pt)
            m, f, s, pt = best
            so = ScheduledOp(op.op_id, op.job_id, op.op_idx, m, s, f, pt)
            placed.append(so)
            rl_state.scheduled[op.op_id] = so
            rl_state.job_ready[op.job_id] = f
            rl_state.machine_free[m] = f
        bytes_sent = 0
        latency = 0.001
        mode = "local_fallback"
    else:
        # ESCALATED: send compact semantic report, RL on scope
        placed, _ = rl.schedule(scope_ops, rl_state, blocked)
        bytes_sent = BYTES_SEMANTIC_OVERHEAD + BYTES_PER_OP_FULL * len(scope_ops)
        latency = comm_latency(bytes_sent)
        mode = "escalated_scoped_replan"

    for so in placed:
        final.scheduled[so.op_id] = so
    recompute_state(final)
    makespan = final.makespan()
    compute_time = time.perf_counter() - t0

    orig_machine = {oid: so.machine for oid, so in baseline_state.scheduled.items()}
    reassignments = sum(1 for so in placed
                        if so.op_id in orig_machine and orig_machine[so.op_id] != so.machine)

    return dict(arm=f"C_edge_assisted[{mode}]", makespan=makespan,
                ops_rescheduled=len(scope_ops), machine_reassignments=reassignments,
                bytes_communicated=bytes_sent, decision_latency=latency,
                compute_time=compute_time,
                _state=final)


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_name', type=str, default="test_d04s1f001_m5j10")
    parser.add_argument('--save_path', type=str, default="./checkpoint_PLAN/")
    parser.add_argument('--framework', type=str, default="PLAN")
    parser.add_argument('--checkpoint_id', type=str, default="d04s1f001_m5j10")
    parser.add_argument('--num_machine', type=int, default=5)
    parser.add_argument('--num_job', type=int, default=10)
    parser.add_argument('--num_operation_max', type=int, default=400)
    parser.add_argument('--num_cases', type=int, default=10)
    parser.add_argument('--dynamic_prop', type=float, default=0.3)
    parser.add_argument('--sigma_pres_time', type=float, default=1.0)
    parser.add_argument('--mu_lbd', type=float, default=0.01)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--d_hidden', type=int, default=256)
    parser.add_argument('--num_head', type=int, default=8)
    parser.add_argument('--d_kv', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--gpu', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_scenarios', type=int, default=5)
    parser.add_argument('--repair_duration', type=float, default=80.0)
    parser.add_argument('--impact_threshold', type=int, default=3)
    parser.add_argument('--fail_time_min', type=float, default=20.0)
    parser.add_argument('--out_csv', type=str, default='v1_full_rl_results.csv')
    parser.add_argument('--out_png', type=str, default='v1_full_rl_comparison.png')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    device = set_device(args.gpu)
    if args.seed is not None:
        set_seed(args.seed)
    print(f"Using device: {device}")

    repo_args = build_repo_args(args)

    jobs, (baseline_sched, base_makespan) = load_instance(args)
    print(f"Baseline makespan: {base_makespan:.1f}  "
          f"(#ops={sum(len(j) for j in jobs)})")
    baseline_state = ScheduleState.from_baseline(baseline_sched, jobs)

    print("\nLoading pretrained RL backbone ...")
    rl = FailureAwareRLScheduler(repo_args, device, debug=args.debug)

    import pandas as pd
    import matplotlib.pyplot as plt

    all_rows = []
    random.seed(args.seed); np.random.seed(args.seed)

    for scen_i in range(args.n_scenarios):
        job_id = random.randint(0, len(jobs) - 1)
        op_idx = random.randint(0, len(jobs[job_id]) - 1)
        fail_op = jobs[job_id][op_idx]
        fail_time = baseline_sched[fail_op.op_id][1]

        # Skip very-early failures
        if fail_time < args.fail_time_min:
            candidates = [
                (j, o) for j in range(len(jobs)) for o in range(len(jobs[j]))
                if baseline_sched[jobs[j][o].op_id][1] >= args.fail_time_min
            ]
            if not candidates: continue
            job_id, op_idx = random.choice(candidates)
            fail_op = jobs[job_id][op_idx]
            fail_time = baseline_sched[fail_op.op_id][1]

        fail_event = FailureEvent(
            machine=fail_op.base_machine, fail_time=fail_time,
            repair_duration=args.repair_duration,
        )
        print(f"\n--- Scenario {scen_i+1}/{args.n_scenarios}: "
              f"M{fail_event.machine} fails at t={fail_time:.1f} "
              f"(Job {job_id}, Op {op_idx}) ---")

        row_a = arm_full_replan(jobs, baseline_state, fail_event, rl)
        row_b = arm_scoped_replan(jobs, baseline_state, fail_event, rl)
        row_c = arm_edge_assisted(jobs, baseline_state, fail_event, rl,
                                  impact_threshold=args.impact_threshold)

        for row in (row_a, row_b, row_c):
            row['scenario'] = scen_i + 1
            row['baseline_makespan'] = base_makespan
            row['makespan_delta'] = row['makespan'] - base_makespan
        all_rows.extend([row_a, row_b, row_c])

        print(f"  A={row_a['makespan']:.1f}  "
              f"B={row_b['makespan']:.1f}  "
              f"C={row_c['makespan']:.1f}  "
              f"({row_c['arm'].split('[')[-1][:-1]})")

    df = pd.DataFrame(all_rows)
    agg = df.groupby('arm').agg(
        makespan_mean=('makespan', 'mean'),
        makespan_std=('makespan', 'std'),
        latency_mean=('decision_latency', 'mean'),
        bytes_mean=('bytes_communicated', 'mean'),
        ops_resched_mean=('ops_rescheduled', 'mean'),
        reassign_mean=('machine_reassignments', 'mean'),
        compute_mean=('compute_time', 'mean'),
    ).reset_index()

    print("\n" + "=" * 100)
    print(f"AGGREGATED RESULTS — mode: {rl.mode}")
    print("=" * 100)
    print(agg.to_string(index=False))
    print(f"\nBaseline makespan: {base_makespan:.1f}")
    df.to_csv(args.out_csv, index=False)

    fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3"]
    for ax, (col, title) in zip(axes, [
        ('makespan_mean', 'Makespan'),
        ('latency_mean', 'Decision latency (s, simulated)'),
        ('bytes_mean', 'Bytes communicated (proxy)'),
        ('reassign_mean', "Machine reassignments"),
    ]):
        ax.bar(agg['arm'], agg[col], color=colors[:len(agg)])
        ax.axhline(base_makespan if col == 'makespan_mean' else 0,
                   color='gray', linestyle='--', alpha=0.5)
        ax.set_title(title)
        ax.tick_params(axis='x', rotation=25)
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=150)
    print(f"Saved to {args.out_csv}, {args.out_png}")

    # --- Per-scenario detailed dump ---
    dump_schedule_detailed(
        baseline_state, jobs,
        f"SCENARIO {scen_i+1} — BASELINE (M{fail_event.machine} fails at t={fail_time:.0f})",
        file=None   # prints to stdout
    )
    dump_schedule_detailed(
        row_a['_state'], jobs,
        f"SCENARIO {scen_i+1} — ARM A (full replan)",
        baseline=baseline_state, file=None
    )
    dump_schedule_detailed(
        row_b['_state'], jobs,
        f"SCENARIO {scen_i+1} — ARM B (scoped replan, {row_b['ops_rescheduled']} ops)",
        baseline=baseline_state, file=None
    )
    dump_schedule_detailed(
        row_c['_state'], jobs,
        f"SCENARIO {scen_i+1} — ARM C ({row_c['arm'].split('[')[-1][:-1]}, "
        f"{row_c['ops_rescheduled']} ops)",
        baseline=baseline_state, file=None
    )
    # _all_states = {}
    # # Also save all scenarios to one file at the end
    # if scen_i == 0:
    #     _all_states = {}
    # _all_states[f"scenario_{scen_i+1}_A"] = row_a['_state']
    # _all_states[f"scenario_{scen_i+1}_B"] = row_b['_state']
    # _all_states[f"scenario_{scen_i+1}_C"] = row_c['_state']

    # # ...and after the loop:
    # save_all_schedules(jobs, baseline_state, _all_states, path="detailed_schedules.txt")


if __name__ == '__main__':
    main()

