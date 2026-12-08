"""Bound and cancel one owned client process group inside the service container."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[19], fields[0]
    except FileNotFoundError:
        return None

def stop(path, token):
    if not path.exists(): return
    lease = json.loads(path.read_text())
    if lease['token'] != token: raise RuntimeError('Client ownership token mismatch')
    pid = lease['pid']
    current = identity(pid)
    if current is None or current[0] != lease['start'] or current[1] == 'Z': return
    try:
        if os.getpgid(pid) != pid: raise RuntimeError('Client is not its own process-group leader')
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic()+120
    while time.monotonic() < deadline:
        current = identity(pid)
        if current is None or current[0] != lease['start'] or current[1] == 'Z': return
        time.sleep(0.1)
    raise RuntimeError('Client did not stop after TERM; inspect the retained lease')

mode, filename, token = sys.argv[1:4]
path = Path(filename)
if mode == 'stop':
    stop(path, token)
elif mode == 'run':
    seconds = float(sys.argv[4])
    if path.exists(): raise RuntimeError('Refusing to replace an existing client lease')
    process = subprocess.Popen(sys.argv[5:], start_new_session=True)
    current = identity(process.pid)
    if current is not None:
        path.write_text(json.dumps(dict(token=token, pid=process.pid, start=current[0]))+'\n')
    def cancel(signum, frame):
        stop(path, token)
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    try:
        code = process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        stop(path, token)
        process.wait(timeout=5)
        code = 124
    raise SystemExit(code if code >= 0 else 128-code)
else:
    raise SystemExit('Expected run or stop')
