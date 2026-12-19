"""Supervise one owned Llama launcher; detect 30-minute BO stalls with repeated pruning."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import time


def snapshot(storage_url, study_name, cutoff):
    if not storage_url.startswith('sqlite:///'):
        raise ValueError('Watchdog requires a SQLite study URL')
    path = Path(storage_url[len('sqlite:///'):]).resolve()
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=10) as db:
        row = db.execute('SELECT study_id FROM studies WHERE study_name=?', (study_name,)).fetchone()
        if row is None:
            raise ValueError('Watchdog study does not exist yet')
        # Optuna stores local naive timestamps. Do not relabel them as UTC.
        since = datetime.fromtimestamp(cutoff).isoformat(sep=' ')
        rows = db.execute('SELECT state,COUNT(*),SUM(CASE WHEN datetime_complete>=? THEN 1 ELSE 0 END) FROM trials WHERE study_id=? GROUP BY state', (since, row[0])).fetchall()
    counts = {state: count for state, count, _ in rows}
    recent = {state: count for state, _, count in rows}
    return dict(counts=counts, complete_in_window=recent.get('COMPLETE', 0), pruned_in_window=recent.get('PRUNED', 0))


def is_livelock(s, elapsed, window, target):
    return (elapsed >= window and s['counts'].get('COMPLETE', 0) < target
            and s['complete_in_window'] == 0 and s['pruned_in_window'] > 0)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def stop_owned_group(process, grace=20):
    # Child is a new session; never match or kill unrelated user processes.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(.1)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def supervise(args):
    started = time.monotonic()
    state = Path(args.state)
    process = subprocess.Popen(args.command, start_new_session=True)
    print(f'[watchdog] enabled pid={process.pid} study={args.study} window={args.window}s interval={args.interval}s', flush=True)
    save(state, dict(state='monitoring', study=args.study, child_pid=process.pid, updated=time.time()))
    def interrupted(signum, frame):
        raise InterruptedError(f'signal {signum}')
    previous = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
    next_check = 0
    try:
        while process.poll() is None:
            if time.monotonic() >= next_check:
                report = dict(state='monitoring', study=args.study, child_pid=process.pid, updated=time.time())
                try:
                    s = snapshot(args.storage_url, args.study, time.time() - args.window)
                    report.update(s)
                except (sqlite3.Error, ValueError) as exc:
                    report['observation_error'] = str(exc)
                    # Observation errors are not evidence of livelock.
                else:
                    if is_livelock(s, time.monotonic()-started, args.window, args.target):
                        report.update(state='stopped', stop_reason='livelock', target_complete=args.target)
                        save(state, report)
                        save(state.with_name('event.json'), report)
                        print('[watchdog] LIVELOCK: stopping owned workers; completed results retained', flush=True)
                        stop_owned_group(process)
                        # A trial can finish between observation and termination.
                        s = snapshot(args.storage_url, args.study, time.time()-args.window)
                        report.update(s)
                        save(state, report)
                        if not args.auto_finalize or s['counts'].get('COMPLETE', 0) == 0:
                            return 75
                        report['state'] = 'final_testing'
                        save(state, report)
                        env = dict(os.environ, REFORGE_LLAMA_FINAL_AFTER_LIVELOCK=str(state))
                        process = subprocess.Popen(args.command, start_new_session=True, env=env)
                        rc = process.wait()
                        report.update(state='final_test_complete' if rc == 0 else 'final_test_failed', returncode=rc, updated=time.time())
                        save(state, report)
                        return rc if rc >= 0 else 128-rc
                save(state, report)
                next_check = time.monotonic() + args.interval
            time.sleep(min(1, args.interval))
        rc = process.returncode
        save(state, dict(state='launcher_exited', returncode=rc, study=args.study, updated=time.time()))
        return rc if rc >= 0 else 128 - rc
    except InterruptedError as exc:
        save(state, dict(state='interrupted', reason=str(exc), study=args.study, updated=time.time()))
        return 130
    finally:
        stop_owned_group(process)
        for s, handler in previous.items():
            signal.signal(s, handler)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--auto-finalize', action='store_true')
    p.add_argument('--storage-url', required=True)
    p.add_argument('--study', required=True)
    p.add_argument('--target', required=True, type=int)
    p.add_argument('--state', required=True)
    p.add_argument('--window', type=float, default=1800)
    p.add_argument('--interval', type=float, default=600)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.command[:1] == ['--']: a.command.pop(0)
    if not a.command or a.window <= 0 or a.interval <= 0 or a.target <= 0:
        p.error('command and positive watchdog settings required')
    if not a.storage_url.startswith('sqlite:///'):
        p.error('watchdog requires SQLite storage; refusing an unmonitored launch')
    raise SystemExit(supervise(a))

if __name__ == '__main__':
    main()
