import json
import os
import threading
import time

import optuna


ENDED_TRIAL_STATES = {
    optuna.trial.TrialState.COMPLETE,
    optuna.trial.TrialState.PRUNED,
    optuna.trial.TrialState.FAIL,
}


def _now_ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


class WorkerWatchdog:
    def __init__(
        self,
        output_dir,
        worker_ids,
        study_name,
        enabled=True,
        check_interval_sec=600,
        consecutive_hits=2,
        window_per_worker=5,
    ):
        self.output_dir = output_dir.strip() if output_dir else ""
        self.worker_ids = [int(x) for x in worker_ids]
        self.study_name = study_name
        self.enabled = bool(enabled)
        self.check_interval_sec = int(check_interval_sec)
        self.consecutive_hits = int(consecutive_hits)
        self.window_per_worker = int(window_per_worker)
        self.lock = threading.Lock()
        self.stop_requested = threading.Event()
        self.watchdog_thread = None
        self.hit_count = 0
        self.triggered = False
        self.trigger_info = None

        self.worker_state_path = os.path.join(self.output_dir, "worker_state.json") if self.output_dir else ""
        self.worker_history_path = os.path.join(self.output_dir, "worker_history.jsonl") if self.output_dir else ""
        self.watchdog_event_path = os.path.join(self.output_dir, "watchdog_event.json") if self.output_dir else ""

        self.worker_state = {
            "study_name": study_name,
            "updated_at": _now_ts(),
            "workers": {
                str(worker_id): {
                    "worker_id": worker_id,
                    "gpu_id": worker_id,
                    "status": "idle",
                    "trial_id": None,
                    "trial_number": None,
                    "phase": "waiting_for_trial",
                    "last_heartbeat": _now_ts(),
                }
                for worker_id in self.worker_ids
            },
        }
        self._flush_worker_state()

    def _flush_worker_state(self):
        if not self.worker_state_path:
            return
        with self.lock:
            self.worker_state["updated_at"] = _now_ts()
            _atomic_write_json(self.worker_state_path, self.worker_state)

    def append_history(self, payload):
        if not self.worker_history_path:
            return
        event = dict(payload)
        event.setdefault("ts", _now_ts())
        with self.lock:
            os.makedirs(os.path.dirname(self.worker_history_path), exist_ok=True)
            with open(self.worker_history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _update_worker(self, worker_id, **fields):
        key = str(worker_id)
        with self.lock:
            worker = self.worker_state["workers"].setdefault(
                key,
                {
                    "worker_id": worker_id,
                    "gpu_id": worker_id,
                    "status": "idle",
                    "trial_id": None,
                    "trial_number": None,
                    "phase": "waiting_for_trial",
                    "last_heartbeat": _now_ts(),
                },
            )
            worker.update(fields)
            worker["last_heartbeat"] = _now_ts()
            self.worker_state["updated_at"] = _now_ts()
            if self.worker_state_path:
                _atomic_write_json(self.worker_state_path, self.worker_state)

    def record_trial_start(self, trial, worker_id, gpu_id):
        trial_id = getattr(trial, "_trial_id", None)
        trial.set_user_attr("worker_id", int(worker_id))
        trial.set_user_attr("gpu_id", int(gpu_id))
        trial.set_user_attr("worker_slot", int(worker_id))
        trial.set_user_attr("worker_start_time", _now_ts())
        self._update_worker(
            worker_id,
            gpu_id=int(gpu_id),
            status="running_trial",
            trial_id=trial_id,
            trial_number=int(trial.number),
            phase="trial_started",
        )
        self.append_history(
            {
                "worker_id": int(worker_id),
                "gpu_id": int(gpu_id),
                "event": "trial_started",
                "trial_id": trial_id,
                "trial_number": int(trial.number),
            }
        )

    def set_phase(self, worker_id, gpu_id, trial, phase):
        trial_id = getattr(trial, "_trial_id", None)
        self._update_worker(
            worker_id,
            gpu_id=int(gpu_id),
            status="running_trial",
            trial_id=trial_id,
            trial_number=int(trial.number),
            phase=str(phase),
        )

    def record_trial_pruned(self, trial, worker_id, gpu_id, prune_reason, phase="trial_pruned"):
        trial_id = getattr(trial, "_trial_id", None)
        trial.set_user_attr("worker_end_time", _now_ts())
        trial.set_user_attr("worker_final_state", "PRUNED")
        trial.set_user_attr("prune_reason", prune_reason)
        self._update_worker(
            worker_id,
            gpu_id=int(gpu_id),
            status="pruned",
            trial_id=trial_id,
            trial_number=int(trial.number),
            phase=str(phase),
        )
        self.append_history(
            {
                "worker_id": int(worker_id),
                "gpu_id": int(gpu_id),
                "event": "trial_pruned",
                "trial_id": trial_id,
                "trial_number": int(trial.number),
                "prune_reason": prune_reason,
                "phase": str(phase),
            }
        )

    def record_trial_completed(self, trial, worker_id, gpu_id, value):
        trial_id = getattr(trial, "_trial_id", None)
        trial.set_user_attr("worker_end_time", _now_ts())
        trial.set_user_attr("worker_final_state", "COMPLETE")
        self._update_worker(
            worker_id,
            gpu_id=int(gpu_id),
            status="completed",
            trial_id=trial_id,
            trial_number=int(trial.number),
            phase="trial_completed",
        )
        self.append_history(
            {
                "worker_id": int(worker_id),
                "gpu_id": int(gpu_id),
                "event": "trial_completed",
                "trial_id": trial_id,
                "trial_number": int(trial.number),
                "value": float(value),
            }
        )

    def record_trial_failed(self, trial, worker_id, gpu_id, message):
        trial_id = getattr(trial, "_trial_id", None)
        try:
            trial.set_user_attr("worker_end_time", _now_ts())
            trial.set_user_attr("worker_final_state", "FAIL")
        except Exception:
            pass
        self._update_worker(
            worker_id,
            gpu_id=int(gpu_id),
            status="failed",
            trial_id=trial_id,
            trial_number=int(trial.number) if trial is not None else None,
            phase="trial_failed",
        )
        self.append_history(
            {
                "worker_id": int(worker_id),
                "gpu_id": int(gpu_id),
                "event": "trial_failed",
                "trial_id": trial_id,
                "trial_number": int(trial.number) if trial is not None else None,
                "error": str(message),
            }
        )

    def record_worker_idle(self, worker_id, gpu_id):
        self._update_worker(
            worker_id,
            gpu_id=int(gpu_id),
            status="idle",
            trial_id=None,
            trial_number=None,
            phase="waiting_for_trial",
        )

    def record_event(self, event_name, payload=None):
        data = dict(payload or {})
        data["event"] = event_name
        self.append_history(data)

    def _collect_snapshot(self, study):
        grouped = {worker_id: [] for worker_id in self.worker_ids}
        for trial in study.get_trials(deepcopy=False):
            worker_id = trial.user_attrs.get("worker_id")
            if worker_id is None:
                continue
            worker_id = int(worker_id)
            if worker_id not in grouped:
                continue
            if trial.state not in ENDED_TRIAL_STATES:
                continue
            grouped[worker_id].append(trial)

        snapshot = {"workers": {}}
        all_hit = True
        for worker_id in self.worker_ids:
            trials = sorted(grouped[worker_id], key=lambda t: (getattr(t, "_trial_id", -1), t.number))
            recent = trials[-self.window_per_worker :]
            recent_items = [
                {
                    "trial_id": getattr(t, "_trial_id", None),
                    "trial_number": int(t.number),
                    "state": t.state.name,
                    "prune_reason": t.user_attrs.get("prune_reason", ""),
                }
                for t in recent
            ]
            worker_hit = (
                len(recent) == self.window_per_worker
                and all(t.state == optuna.trial.TrialState.PRUNED for t in recent)
                and all(t.user_attrs.get("prune_reason") == "duplicate_key" for t in recent)
            )
            snapshot["workers"][str(worker_id)] = {
                "worker_id": worker_id,
                "window_size": self.window_per_worker,
                "recent_ended_trials": recent_items,
                "window_ready": len(recent) == self.window_per_worker,
                "all_duplicate_key_pruned": worker_hit,
            }
            all_hit = all_hit and worker_hit
        snapshot["all_workers_duplicate_pruned"] = all_hit
        return all_hit, snapshot

    def _trigger_watchdog(self, study, snapshot):
        self.triggered = True
        self.trigger_info = {
            "study_name": self.study_name,
            "triggered_at": _now_ts(),
            "stop_reason": "watchdog_livelock",
            "hit_count": self.hit_count,
            "check_interval_sec": self.check_interval_sec,
            "window_per_worker": self.window_per_worker,
            "consecutive_hits_required": self.consecutive_hits,
            "snapshot": snapshot,
        }
        if self.watchdog_event_path:
            _atomic_write_json(self.watchdog_event_path, self.trigger_info)
        self.record_event("watchdog_triggered", self.trigger_info)
        self.stop_requested.set()
        study._stop_flag = True
        try:
            if getattr(study, "_thread_local", None) is not None:
                study._thread_local.in_optimize_loop = True
            study.stop()
        except Exception:
            pass

    def _loop(self, study):
        while not self.stop_requested.is_set():
            time.sleep(self.check_interval_sec)
            if self.stop_requested.is_set():
                break
            hit, snapshot = self._collect_snapshot(study)
            self.record_event(
                "watchdog_check",
                {
                    "hit": bool(hit),
                    "current_consecutive_hits": self.hit_count + 1 if hit else 0,
                    "snapshot": snapshot,
                },
            )
            if hit:
                self.hit_count += 1
            else:
                self.hit_count = 0
            if self.hit_count >= self.consecutive_hits:
                self._trigger_watchdog(study, snapshot)
                break

    def start(self, study):
        if not self.enabled:
            return
        self.watchdog_thread = threading.Thread(
            target=self._loop,
            args=(study,),
            name=f"watchdog-{self.study_name}",
            daemon=True,
        )
        self.watchdog_thread.start()

    def shutdown(self):
        self.stop_requested.set()
        if self.watchdog_thread is not None:
            self.watchdog_thread.join(timeout=1.0)

    def should_prune_for_stop(self):
        return self.stop_requested.is_set()

    def get_stop_reason(self, target_complete_trials=None, complete_trials=None):
        if self.triggered:
            return "watchdog_livelock"
        if (
            target_complete_trials is not None
            and complete_trials is not None
            and complete_trials >= target_complete_trials
        ):
            return "target_complete_trials"
        return ""
