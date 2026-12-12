import glob
import os
import subprocess
import sys
import time

import common as cm

PY = sys.executable
TIMING_FIRST, TIMING_LAST = (int(v) for v in os.environ.get("TIMING_RANGE", "1-3").split("-"))
HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, log):
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    with open(os.path.join(cm.RESULTS, log), "w", encoding="utf-8") as f:
        subprocess.run(cmd, check=True, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    print("  %.1f s" % (time.time() - t0), flush=True)


def torchrun(p, script, *args, extra=None):
    base = [PY, "-X", "utf8", "launch.py"]
    base += extra if extra else ["--standalone", f"--nproc_per_node={p}"]
    return base + [script, *args]


def out(name):
    return os.path.join("results", name + ".json")


def clean(tag):
    for f in glob.glob(os.path.join(cm.RESULTS, tag + "_log.jsonl")) + glob.glob(os.path.join(cm.CKPT_DIR, tag + ".*")):
        os.remove(f)


def main():
    steps = sys.argv[1:] or ["equiv", "timing", "train", "fail"]
    b_half = cm.B // cm.P_MAX
    if "equiv" in steps:
        run(torchrun(cm.P_MAX, "equiv.py"), "equiv.log")
    if "timing" in steps:
        for i in range(TIMING_FIRST, TIMING_LAST + 1):
            run([PY, "-X", "utf8", "bench.py", "--sync", "none", "--b", str(cm.B), "--out", out(f"single_b{cm.B}_r{i}")], f"single_b{cm.B}_r{i}.log")
            for sync, tag in (("manual", "manual"), ("ddp", "ddp"), ("ddp_nosync", "ns")):
                n = f"p2_{tag}_r{i}"
                run(torchrun(2, "bench.py", "--sync", sync, "--b", str(b_half), "--out", out(n)), n + ".log")
            for b in (cm.B, b_half):
                for sync, tag in (("ddp", "ddp"), ("ddp_nosync", "ns")):
                    n = f"p1_b{b}_{tag}_r{i}"
                    run(torchrun(1, "bench.py", "--sync", sync, "--b", str(b), "--out", out(n)), n + ".log")
    if "train" in steps:
        clean("s1_single")
        run([PY, "-X", "utf8", "train.py", "--b", str(cm.B), "--tag", "s1_single"], "s1_single.log")
        clean("s2_ddp")
        run(torchrun(2, "train.py", "--b", str(b_half), "--tag", "s2_ddp"), "s2_ddp.log")
        clean("w_p1")
        run([PY, "-X", "utf8", "train.py", "--b", str(b_half), "--tag", "w_p1"], "w_p1.log")
        clean("w_p2_lin")
        run(torchrun(2, "train.py", "--b", str(b_half), "--lr", str(cm.LR0 * cm.P_MAX), "--tag", "w_p2_lin"), "w_p2_lin.log")
    if "fail" in steps:
        clean("f5")
        extra = ["--nnodes=1", "--nproc_per_node=2", "--max-restarts=1", "--rdzv-backend=static", "--master-addr=127.0.0.1", "--master-port=29500", "--node-rank=0"]
        run(torchrun(2, "train.py", "--b", str(b_half), "--ckpt-interval", str(cm.K_C), "--fail-step", str(cm.S_F), "--tag", "f5", extra=extra), "f5.log")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
