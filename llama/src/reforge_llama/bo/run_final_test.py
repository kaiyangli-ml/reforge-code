"""Standalone final test for shared REFORGE BO studies."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from reforge_llama.bo import paths
from reforge_llama.bo.common import count_completed_trials
from reforge_llama.bo.core import optimizer
from reforge_llama.bo.eval.shell_runner import EvalShellRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the final REFORGE Llama test on the best merged model from a shared BO study."
    )
    parser.add_argument("--setting", choices=["reforge_free", "reforge_assisted"], required=True)
    parser.add_argument("--storage-url", type=str, required=True, help="Same Optuna storage URL as workers.")
    parser.add_argument("--study-name", type=str, required=True, help="Same Optuna study name as workers.")
    parser.add_argument("--max-global-trials", type=int, required=True)
    parser.add_argument("--watchdog-state-json", type=Path, default=None)
    parser.add_argument("--user-requested-stop", action="store_true", help="Explicit user-requested BO termination; preserve original budget in report.")
    parser.add_argument("--final-save-path", type=Path, default=None)
    parser.add_argument("--gpu-id", type=str, default="0")
    parser.add_argument("--final-test-gpu-list", type=str, default="")
    parser.add_argument("--final-test-output-json", type=Path, default=None)
    parser.add_argument("--final-test-metrics-jsonl", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final-test-wait-running-poll-sec", type=float, default=15.0)
    parser.add_argument("--final-test-wait-running-timeout-sec", type=float, default=86400.0)
    parser.add_argument("--final-test-post-quiet-sleep-sec", type=float, default=30.0)
    parser.add_argument("--final-test-skip-wait-for-running", action="store_true")
    ns = parser.parse_args()

    if ns.max_global_trials <= 0:
        raise SystemExit("--max-global-trials must be > 0")
    if not (ns.storage_url or "").strip():
        raise SystemExit("--storage-url is required")

    study = optimizer.load_persistent_study_for_final_test(
        setting=ns.setting,
        study_name=ns.study_name,
        storage_url=ns.storage_url.strip(),
        seed=ns.seed,
    )
    completed = count_completed_trials(study)
    complete_ready = completed >= ns.max_global_trials
    watchdog_livelock_ready = False
    watchdog_stop_reason = ""
    if ns.watchdog_state_json is not None and ns.watchdog_state_json.exists():
        try:
            obj = json.loads(ns.watchdog_state_json.read_text(encoding="utf-8"))
            watchdog_stop_reason = str(obj.get("stop_reason", "")).strip().lower()
            watchdog_livelock_ready = (watchdog_stop_reason == "livelock" and obj.get("study") == ns.study_name and obj.get("counts", {}).get("COMPLETE") == completed)
        except Exception:
            watchdog_stop_reason = "invalid_state_json"
    if not (complete_ready or watchdog_livelock_ready or ns.user_requested_stop):
        raise SystemExit(
            f"need COMPLETE>={ns.max_global_trials} or watchdog livelock, "
            f"got COMPLETE={completed}, watchdog_stop_reason={watchdog_stop_reason or 'none'}"
        )
    if not optimizer.study_has_complete_trials(study):
        raise SystemExit("study has no COMPLETE trials")

    placeholder_cls = optimizer.REFORGEFreeConfig if ns.setting == "reforge_free" else optimizer.REFORGEAssistedConfig
    placeholder = placeholder_cls(anchor_model_path=".")
    final_output = ns.final_test_output_json or placeholder.final_test_output_json
    final_metrics = ns.final_test_metrics_jsonl or placeholder.final_test_metrics_jsonl
    final_save_path = ns.final_save_path or placeholder.final_save_path
    model_path = optimizer.resolve_best_merged_model_dir(study, final_save_path=final_save_path)
    best_payload = optimizer.best_trial_payload_from_study(study)
    best_payload["merged_model_path"] = str(model_path)

    repo_root = paths.ensure_src_on_path()
    env_base = paths.prepend_pythonpath(os.environ.copy())
    env_base["CUDA_VISIBLE_DEVICES"] = ns.gpu_id
    env_base["PYTHONUNBUFFERED"] = "1"
    env_base["REFORGE_BO_SETTING"] = ns.setting
    shell = EvalShellRunner(repo_root)
    optimizer.execute_final_test(
        study=study,
        best_model_path=str(model_path),
        best_trial_payload=best_payload,
        completed_trials=completed,
        study_name=ns.study_name,
        final_test_output_json=final_output,
        gpu_id=ns.gpu_id,
        final_test_gpu_list=ns.final_test_gpu_list,
        env_base=env_base,
        shell=shell,
        need_quiet_before_test=not ns.final_test_skip_wait_for_running,
        final_test_wait_running_poll_sec=ns.final_test_wait_running_poll_sec,
        final_test_wait_running_timeout_sec=ns.final_test_wait_running_timeout_sec,
        final_test_post_quiet_sleep_sec=ns.final_test_post_quiet_sleep_sec,
        final_test_skip_wait_for_running=ns.final_test_skip_wait_for_running,
        setting=ns.setting,
        final_test_metrics_jsonl=final_metrics,
    )

    # Preserve the true budget and make early completion explicit to controllers.
    summary_path = Path(final_output)
    summary = json.loads(summary_path.read_text())
    summary['requested_complete_trials'] = ns.max_global_trials
    summary['early_stopping'] = ({'reason': 'user_requested_stop', 'actual_complete_trials': completed} if ns.user_requested_stop else {'reason': 'livelock', 'actual_complete_trials': completed} if watchdog_livelock_ready and not complete_ready else None)
    tmp = summary_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(summary, indent=2) + '\n')
    tmp.replace(summary_path)


if __name__ == "__main__":
    main()
