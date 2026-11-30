# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os
import signal
import subprocess
import sys
import time
import urllib.request

NLA_EXP = os.environ.get("NLA_EXP", "work")


def _healthy(port):
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def launch_sglang_dp(hf_dir, port, dp_size):
    """dp_size replicas, one GPU each. Returns None if the server did not come up."""
    if _healthy(port):   # the health check below could not tell that server from the one launched here
        print(f"  [sglang] another server is already on :{port}; not launching", flush=True)
        return None
    logdir = os.path.join(NLA_EXP, "logs")
    os.makedirs(logdir, exist_ok=True)
    log = os.path.join(logdir, f"sglang_dp{dp_size}_{port}_{int(time.time())}.log")
    print(f"  [sglang] launching dp_size={dp_size} port={port} (log: {log})", flush=True)
    f = open(log, "w")
    # --disable-radix-cache is required for input_embeds requests
    p = subprocess.Popen(
        [sys.executable, "-m", "sglang.launch_server",
         "--model-path", str(hf_dir), "--port", str(port),
         "--dtype", "bfloat16", "--disable-radix-cache",
         "--mem-fraction-static", "0.85", "--trust-remote-code",
         "--skip-server-warmup", "--weight-loader-disable-mmap",
         "--dp-size", str(dp_size)],
        stdout=f, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
    )
    timeout = int(os.environ.get("SGLANG_LAUNCH_TIMEOUT", "2700"))
    for i in range(timeout):
        if p.poll() is not None:
            print(f"  [sglang] server exited with code {p.returncode} (see {log})", flush=True)
            return None
        if _healthy(port):
            print(f"  [sglang] ready after {i+1}s", flush=True)
            return p
        if (i + 1) % 60 == 0:
            print(f"  [sglang] waiting at {i+1}s/{timeout}s", flush=True)
        time.sleep(1)
    print(f"  [sglang] TIMEOUT after {timeout}s — killing process group {p.pid}", flush=True)
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        time.sleep(10)
        if p.poll() is None:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception as e:
        print(f"  [sglang] kill failed: {e}", flush=True)
    return None


def kill_sglang(p):
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        p.wait(timeout=20)
    except Exception:
        pass
