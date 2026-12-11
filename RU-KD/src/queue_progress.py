#!/usr/bin/env python
"""
Progress of every queue (or the ones named) without opening run folders by hand.

    python queue_progress.py --root ROOT                 # all queues
    python queue_progress.py --root ROOT pilot3 -v       # one queue, list every run
"""
import argparse, glob, json, os, shlex, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rukd_train as R


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("queues", nargs="*")
    p.add_argument("-v", action="store_true")
    a = p.parse_args()
    files = [os.path.join(a.root, "queues", q + ".txt") for q in a.queues] if a.queues else \
        sorted(glob.glob(os.path.join(a.root, "queues", "*.txt")))
    for f in files:
        done = run = wait = 0
        lines = []
        for l in open(f):
            if not l.strip() or l.startswith("#"):
                continue
            ar = R.get_args(shlex.split(l)[2:])
            name = ar.run_name or R.default_run_name(ar)
            d = os.path.join(ar.out_dir, name)
            if os.path.exists(os.path.join(d, "summary.json")):
                done += 1
                lines.append(f"  DONE {json.load(open(os.path.join(d, 'summary.json')))['final_test_acc']:6.2f}  {name}")
            elif os.path.exists(os.path.join(d, "history.json")):
                run += 1
                h = json.load(open(os.path.join(d, "history.json")))
                lines.append(f"  ep {len(h):3d}/{ar.epochs:<3d} {h[-1]['test_acc']:6.2f}  {name}")
            else:
                wait += 1
                lines.append(f"  waiting      {name}")
        tot = done + run + wait
        print(f"{os.path.basename(f)[:-4]:32s} done {done:4d} / {tot:<4d}  in progress {run:3d}  waiting {wait:4d}")
        if a.v:
            print("\n".join(lines))


if __name__ == "__main__":
    main()
