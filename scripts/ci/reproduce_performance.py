#!/usr/bin/env python3
"""Reproduce run 47365470946 without changing its application or assertions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import yaml

from cache_test_models import prepare_models
from run_runtime_shard import ROOT, collect_logs, scope_for_tasks
from tests.utils.test_scope import discover_scope


def monitor(stop, path):
    """Collect counters and process names; avoid recording process arguments."""
    with path.open('w') as output:
        while not stop.is_set():
            sample = {'unix_time': time.time(), 'monotonic': time.monotonic()}
            for filename in ('/proc/stat', '/proc/loadavg', '/proc/meminfo',
                             '/proc/net/snmp', '/proc/net/udp', '/proc/net/udp6'):
                try:
                    sample[filename] = Path(filename).read_text()
                except OSError as error:
                    sample[filename] = str(error)
            for pattern in ('/sys/devices/system/cpu/cpufreq/policy*/*cur_freq',
                            '/sys/devices/system/cpu/cpufreq/policy*/scaling_governor',
                            '/sys/class/thermal/thermal_zone*/temp'):
                import glob
                for filename in glob.glob(pattern):
                    try:
                        sample[filename] = Path(filename).read_text().strip()
                    except OSError:
                        pass
            sample['processes'] = subprocess.run(
                ['ps', '-eLo', 'pid,tid,ppid,psr,pcpu,pmem,stat,comm'],
                capture_output=True, text=True, timeout=5).stdout
            # Per-process cumulative CPU/I/O counters allow interval deltas.
            sample['process_counters'] = {}
            for process in Path('/proc').glob('[0-9]*'):
                try:
                    sample['process_counters'][process.name] = {
                        name: (process / name).read_text() for name in ('stat', 'io')}
                except OSError:
                    pass
            output.write(json.dumps(sample) + '\n')
            output.flush()
            stop.wait(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', required=True)
    parser.add_argument('--task', required=True)
    args = parser.parse_args()
    runtime = Path('_vulcan-test/apps_runtime_dir.txt').read_text().strip()
    runtime = Path(runtime)
    results = ROOT / '_runtime-results'
    results.mkdir(exist_ok=True)
    original_sha = os.environ['ORIGINAL_APPS_SHA']
    plan = json.loads((ROOT / '_vulcan-test/runtime-shard-plan.json').read_text())
    if plan['sha'] != original_sha:
        raise ValueError('Downloaded plan does not match the original application commit')
    # GitHub reserves GITHUB_SHA. Validate the replayed sources before setting
    # the original identity for the existing shard harness in this process.
    subprocess.run(['git', 'diff', '--exit-code', original_sha, 'HEAD', '--',
                    'examples', 'support', 'deps', 'tests/utils', 'tests/harness',
                    'tests/test.sh', 'tests/pytest.ini',
                    'scripts/ci/run_runtime_shard.py', 'scripts/ci/cache_test_models.py',
                    'scripts/ci/model_cache_storage.py', 'scripts/ci/plan_runtime_shards.py'],
                   cwd=ROOT, check=True)
    (results / 'context.json').write_text(json.dumps({
        'workflow_sha': os.environ.get('GITHUB_SHA'), 'application_sha': original_sha,
        'runner': os.environ.get('RUNNER_NAME')}, indent=2) + '\n')
    os.environ['GITHUB_SHA'] = original_sha
    records = []
    # Print captured summaries after successful tests, outside their timed windows.
    os.environ['PYTEST_ADDOPTS'] = '-rP'

    def execute(name, command, env=None, monitored=False):
        stop = threading.Event()
        worker = None
        if monitored:
            worker = threading.Thread(target=monitor, args=(stop, results / f'{name}-system.jsonl'))
            worker.start()
        started = time.monotonic()
        try:
            with (results / f'{name}.log').open('w') as log:
                process = subprocess.Popen(command, cwd=runtime, env=env,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True)
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                    code = process.wait()
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
            records.append({'name': name, 'returncode': code,
                            'seconds': time.monotonic() - started, 'monitored': monitored})
            (results / 'repetitions.json').write_text(json.dumps(records, indent=2) + '\n')
            collect_logs(runtime, results / name)
            return code
        finally:
            stop.set()
            if worker:
                worker.join(timeout=10)

    execute('original-shard', [sys.executable, str(ROOT / 'scripts/ci/run_runtime_shard.py'),
            '--plan', str(ROOT / '_vulcan-test/runtime-shard-plan.json'), '--shard', args.shard,
            '--runtime', str(runtime), '--result', str(results / 'original-shard.json')])
    scope = scope_for_tasks(discover_scope(ROOT / 'examples', ROOT), [args.task])
    scope_file = runtime / 'tests/performance-repeat-scope.yaml'
    scope_file.write_text(yaml.safe_dump(scope))
    prepare_models(runtime, scope, scope_file, runtime / 'models',
                   Path('/media/nvme/kerrigan/neat-apps-model-cache/v1'))
    language, kind, _ = args.task.split(':', 2)
    env = {**os.environ, 'SIMANEAT_APPS_TEST_SCOPE_FILE': str(scope_file),
           'SIMANEAT_APPS_TEST_MODELS_DIR': str(runtime / 'models'),
           'NEAT_APPS_SKIP_MODEL_DOWNLOAD': '1', 'SIMANEAT_APPS_TEST_RUN_HARNESS': '0'}
    command = ['bash', 'tests/test.sh', f'--{language}', f'--{kind}', '--strict']
    for iteration in range(1, 6):
        execute(f'repeat-{iteration}', command, env=env)
    # If it remains elusive, capture CPU/process evidence on an extra repetition.
    if all(record['returncode'] == 0 for record in records[1:]):
        execute('monitored-repeat', command, env=env, monitored=True)
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a') as output:
            output.write(f"Runner: `{os.environ['RUNNER_NAME']}`; original SHA: `{os.environ['GITHUB_SHA']}`\n\n")
            output.write('| Attempt | Exit | Seconds | Monitored |\n|---|---:|---:|---|\n')
            for record in records:
                output.write(f"| {record['name']} | {record['returncode']} | {record['seconds']:.1f} | {record['monitored']} |\n")
    return int(any(record['returncode'] != 0 for record in records))


if __name__ == '__main__':
    raise SystemExit(main())
