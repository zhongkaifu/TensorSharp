#!/usr/bin/env python3
"""Serialize builds, tests and benchmarks that share one accelerator (Unix).

Use the same --lock path for every participant. The direct child inherits the
lock while it runs. Commands that start servers must shut down and join their
own workers before exiting. Unrelated applications are not controlled.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if not command:
        parser.error('a command is required after --')
    args.lock.parent.mkdir(parents=True, exist_ok=True)
    with args.lock.open('a+') as lock:
        print(f'Waiting for {args.lock}: {args.label}', file=sys.stderr, flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        lock.truncate()
        json.dump({'label': args.label, 'owner_pid': os.getpid(),
                   'started_unix': time.time(), 'command': command}, lock)
        lock.flush()
        print(f'Acquired: {args.label}', file=sys.stderr, flush=True)
        child = subprocess.Popen(command, start_new_session=True, pass_fds=(lock.fileno(),))

        def forward(signum, _frame):
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, forward)
        code = child.wait()
        # Build tools may leave idle compiler daemons alive with inherited FDs.
        # Unlock explicitly once the foreground job has completed.
        fcntl.flock(lock, fcntl.LOCK_UN)
        print(f'Released: {args.label} (exit {code})', file=sys.stderr, flush=True)
        return code if code >= 0 else 128 - code


if __name__ == '__main__':
    sys.exit(main())
