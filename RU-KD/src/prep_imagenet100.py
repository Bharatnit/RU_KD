#!/usr/bin/env python
"""
One-off: copy ImageNet-100 (train.X1..train.X4, val.X) to local disk with the shorter side
resized to 256 px. Decoding small JPEGs is ~5x faster, which is what limits ImageNet-100
training speed on machines with few CPU cores (e.g. Colab). Training then uses RandomResizedCrop(224) and
evaluation Resize(256)+CenterCrop(224), as in the standard protocol.

    python prep_imagenet100.py --src ./ImageNet100_raw --dst ./data/imagenet100_256
"""
import argparse, os
from multiprocessing import Pool
from PIL import Image


def work(job):
    src, dst, size = job
    if os.path.exists(dst):
        return 0
    try:
        im = Image.open(src).convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        if s < 1:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im.save(dst, "JPEG", quality=90)
        return 1
    except Exception as e:  # corrupted file
        print("skip", src, e); return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    jobs = []
    for split in sorted(os.listdir(a.src)):
        sp = os.path.join(a.src, split)
        if not os.path.isdir(sp) or not (split.startswith("train") or split.startswith("val")):
            continue
        for c in sorted(os.listdir(sp)):
            cp = os.path.join(sp, c)
            if not os.path.isdir(cp):
                continue
            for f in os.listdir(cp):
                jobs.append((os.path.join(cp, f), os.path.join(a.dst, split, c, os.path.splitext(f)[0] + ".JPEG"),
                             a.size))
    print(len(jobs), "images")
    with Pool(a.workers) as pool:
        n = sum(pool.imap_unordered(work, jobs, chunksize=256))
    print("written", n)


if __name__ == "__main__":
    main()
