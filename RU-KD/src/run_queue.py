#!/usr/bin/env python
"""
Run a list of training commands with N jobs in parallel on one GPU.
Safe to re-run after a Colab disconnect: finished runs are skipped and interrupted
runs continue from their last epoch (every command is executed with --resume).

    python run_queue.py queues/tier1_pilot.txt --jobs 4 --log_dir logs
"""
import argparse, os, shlex, subprocess, sys, time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("queue")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    os.makedirs(a.log_dir, exist_ok=True)
    cmds = [l.strip() for l in open(a.queue) if l.strip() and not l.strip().startswith("#")]
    cmds = [c if "--resume" in c else c + " --resume" for c in cmds]
    # drop commands that resolve to the same run (they would collide in one folder)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rukd_train as R
    seen, uniq = set(), []
    for c in cmds:
        try:
            ra = R.get_args(shlex.split(c)[2:])
            k = (os.path.abspath(ra.out_dir), ra.run_name or R.default_run_name(ra))
        except SystemExit:
            k = c
        if k not in seen:
            seen.add(k); uniq.append(c)
        else:
            print("duplicate run skipped:", k[1])
    cmds = uniq
    print(f"{len(cmds)} commands, {a.jobs} in parallel")
    if a.dry:
        print("\n".join(cmds)); return
    running, i, t0 = [], 0, time.time()
    while i < len(cmds) or running:
        while i < len(cmds) and len(running) < a.jobs:
            c = cmds[i]; i += 1
            name = f"job{i:03d}"
            if "--run_name" in c:
                name = shlex.split(c)[shlex.split(c).index("--run_name") + 1]
            log = open(os.path.join(a.log_dir, os.path.basename(a.queue) + f".{i:03d}.log"), "a")
            pr = subprocess.Popen(shlex.split(c), stdout=log, stderr=subprocess.STDOUT)
            running.append((pr, c, log, i))
            print(f"[start {i}/{len(cmds)}] {c[:160]}", flush=True)
        time.sleep(10)
        for item in running[:]:
            pr, c, log, k = item
            if pr.poll() is not None:
                log.close(); running.remove(item)
                status = "ok" if pr.returncode == 0 else f"FAILED (code {pr.returncode}) - see log {k:03d}"
                print(f"[done {k}] {status}  elapsed {(time.time()-t0)/3600:.2f} h", flush=True)
    print("queue finished")


if __name__ == "__main__":
    main()
