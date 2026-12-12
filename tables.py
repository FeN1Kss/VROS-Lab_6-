import glob
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import common as cm

R = cm.RESULTS


def runs(prefix):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(R, prefix + "_r[0-9].json")))]


def med(prefix, key):
    vals = [r[key] for r in runs(prefix)]
    return statistics.median(vals), vals


def load(tag):
    return json.load(open(os.path.join(R, tag + ".json"), encoding="utf-8"))


def read_log(tag):
    return [json.loads(l) for l in open(os.path.join(R, tag + "_log.jsonl"), encoding="utf-8")]


def main():
    out = []
    n_params = cm.n_params_formula(cm.C, cm.C1, cm.C2, cm.H, cm.K)
    out.append("## Таблиця 1")
    out.append(f"n_params={n_params}, M={4 * n_params / 2 ** 20:.2f} МіБ, torch={torch.__version__}, n_th={cm.N_TH}, C_phys={cm.C_PHYS}")

    B, b = cm.B, cm.B // cm.P_MAX
    t1, t1v = med(f"single_b{B}", "t_step_ms")
    x1, x1v = med(f"single_b{B}", "X")
    man_t, man_tv = med("p2_manual", "t_step_ms")
    man_s, man_sv = med("p2_manual", "t_sync_ms")
    man_x, _ = med("p2_manual", "X")
    ddp_t, ddp_tv = med("p2_ddp", "t_step_ms")
    ddp_x, ddp_xv = med("p2_ddp", "X")
    ns_t, ns_tv = med("p2_ns", "t_step_ms")
    ns_x, _ = med("p2_ns", "X")
    comm = ddp_t - ns_t
    out.append("## Таблиця 2")
    out.append(f"1 процес B: t_step {t1:.1f} ({[round(v, 1) for v in t1v]}), X {x1:.0f}")
    out.append(f"manual P=2: t_step {man_t:.1f} ({[round(v, 1) for v in man_tv]}), t_sync {man_s:.1f} ({[round(v, 1) for v in man_sv]}), c {man_s / man_t:.3f}, X {man_x:.0f}")
    out.append(f"DDP P=2: t_step {ddp_t:.1f} ({[round(v, 1) for v in ddp_tv]}), comm {comm:.1f}, c {comm / ddp_t:.3f}, X {ddp_x:.0f} ({[round(v) for v in ddp_xv]})")
    out.append(f"no_sync P=2: t_step {ns_t:.1f} ({[round(v, 1) for v in ns_tv]}), X {ns_x:.0f}")
    eq = json.load(open(os.path.join(R, "equiv.json"), encoding="utf-8"))
    out.append(f"equiv: max ratio per tensor {eq['max_ratio_per_tensor']:.3e}, global {eq['max_ratio_global']:.3e}, weight sums {eq['weight_sums']}, diff {eq['weight_sum_diff']}")
    s1, s2 = load("s1_single"), load("s2_ddp")
    out.append(f"ACC/AUC 1 proc: {s1['acc']:.4f} {s1['auc']:.4f} steps {s1['total_steps']}; DDP: {s2['acc']:.4f} {s2['auc']:.4f} steps {s2['total_steps']}")

    out.append("## Таблиця 3 (strong, B=192)")
    p1_t, p1_tv = med(f"p1_b{B}_ddp", "t_step_ms")
    p1_ns, p1_nsv = med(f"p1_b{B}_ns", "t_step_ms")
    p1_x, p1_xv = med(f"p1_b{B}_ddp", "X")
    rows = []
    for P, bb, t, tns, x in ((1, B, p1_t, p1_ns, p1_x), (2, b, ddp_t, ns_t, ddp_x)):
        S = x / p1_x
        E = S / P
        e = None if P == 1 else (1 / S - 1 / P) / (1 - 1 / P)
        c = (t - tns) / t
        rows.append((P, bb, t, tns, x, S, E, e, c))
        out.append(f"| {P} | {bb} | {t:.1f} | {tns:.1f} | {x:.0f} | {S:.3f} | {E:.3f} | {'−' if e is None else f'{e:.3f}'} | {c:.3f} |")
    out.append(f"P=1 повтори t_step {[round(v, 1) for v in p1_tv]}, ns {[round(v, 1) for v in p1_nsv]}, X {[round(v) for v in p1_xv]}")

    out.append("## Таблиця 4 (weak, b=96)")
    w1_t, w1_tv = med(f"p1_b{b}_ddp", "t_step_ms")
    w1_ns, _ = med(f"p1_b{b}_ns", "t_step_ms")
    w1_x, w1_xv = med(f"p1_b{b}_ddp", "X")
    wrows = []
    for P, t, x in ((1, w1_t, w1_x), (2, ddp_t, ddp_x)):
        Sw = x / w1_x
        wrows.append((P, P * b, t, x, Sw, Sw / P))
        out.append(f"| {P} | {P * b} | {t:.1f} | {x:.0f} | {Sw:.3f} | {Sw / P:.3f} |")
    out.append(f"P=1 b=96: ns {w1_ns:.1f}, повтори t {[round(v, 1) for v in w1_tv]}, X {[round(v) for v in w1_xv]}")

    out.append("## Таблиця 5")
    for tag, label in (("w_p1", "P=1, b, η0"), ("s2_ddp", "P=2, B, η0"), ("w_p2_lin", "P=2, B, ηP")):
        r = load(tag)
        out.append(f"| {label} | {r['B']} | {r['lr']} | {r['total_steps']} | {r['acc']:.4f} | {r['auc']:.4f} | {r['max_loss_last_epoch']:.4f} | final {r['final_loss']:.4f} | diverged {r['diverged']} |")

    out.append("## Таблиця 6")
    log = read_log("f5")
    marker = float(open(os.path.join(cm.CKPT_DIR, "f5.fail")).read())
    ckpts0 = [r for r in log if r["event"] == "ckpt" and r["attempt"] == 0]
    last_ckpt = max(ckpts0, key=lambda r: r["step"])
    steps0 = [r for r in log if r["event"] == "step" and r["attempt"] == 0]
    steps1 = [r for r in log if r["event"] == "step" and r["attempt"] == 1]
    max0 = max(r["step"] for r in steps0)
    first1 = min(steps1, key=lambda r: r["step"])
    t_lost = (marker - last_ckpt["t"]) + (first1["t"] - marker)
    starts = [r for r in log if r["event"] == "start"]
    out.append(f"K_c={cm.K_C}, s_f={cm.S_F}, ckpt step {last_ckpt['step']}, steps before failure {max0}, redone {max0 - last_ckpt['step']}, t_lost {t_lost:.2f} с")
    out.append(f"t_f-t_c {marker - last_ckpt['t']:.2f}, t_r {first1['t'] - marker:.2f}; resumed_step attempt1 {starts[-1]['resumed_step']}; first step after resume {first1['step']}")
    f5 = load("f5")
    base = s2 = load("s2_ddp")
    final = {}
    for r in log:
        if r["event"] == "step":
            final[r["step"]] = r["loss"]
    first_att = {r["step"]: r["loss"] for r in steps0}
    for s in range(cm.S_F - 2, cm.S_F + 3):
        out.append(f"step {s}: fail-run {final[s]:.6f} (attempt0 {first_att.get(s, float('nan')):.6f}) baseline {base['loss_by_step'][str(s)]:.6f}")
    diffs = [abs(final[s] - base["loss_by_step"][str(s)]) for s in final]
    out.append(f"max |Δloss| over all steps {max(diffs):.3e}; after resume (step>{last_ckpt['step']}) {max(abs(final[s] - base['loss_by_step'][str(s)]) for s in final if s > last_ckpt['step']):.3e}")
    redone_diff = [abs(first_att[s] - final[s]) for s in first_att if s > last_ckpt["step"]]
    out.append(f"redo vs original attempt0 steps {last_ckpt['step'] + 1}..{max0}: max Δ {max(redone_diff):.3e}")
    out.append(f"ACC fail {f5['acc']:.4f} vs base {base['acc']:.4f}; AUC {f5['auc']:.4f} vs {base['auc']:.4f}; steps {f5['total_steps']} vs {base['total_steps']}")

    text = "\n".join(out)
    open(os.path.join(R, "tables.md"), "w", encoding="utf-8").write(text)
    print(text)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.plot([1, 2], [r[4] for r in rows], "o-", label="виміряно")
    ax.plot([1, 2], [p1_x, 2 * p1_x], "k--", label="ідеально P·X(1)")
    ax.set_title("Strong scaling, B = 192")
    ax.set_xlabel("P")
    ax.set_ylabel("X, прикл./с")
    ax.set_xticks([1, 2])
    ax.legend()
    ax = axes[1]
    ax.plot([1, 2], [r[3] for r in wrows], "o-", label="виміряно")
    ax.plot([1, 2], [w1_x, 2 * w1_x], "k--", label="ідеально P·X(1)")
    ax.set_title("Weak scaling, b = 96")
    ax.set_xlabel("P")
    ax.set_ylabel("X, прикл./с")
    ax.set_xticks([1, 2])
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(R), "report", "img", "scaling.png"), dpi=140)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for tag, label in (("w_p1", "P=1, b=96, η=0,02"), ("s2_ddp", "P=2, B=192, η=0,02"), ("w_p2_lin", "P=2, B=192, η=0,04")):
        r = load(tag)
        steps = sorted(int(k) for k in r["loss_by_step"])
        ax.plot([s * r["B"] / cm.N_TRAIN for s in steps], [r["loss_by_step"][str(s)] for s in steps], label=label)
    ax.set_xlabel("Епохи (кроки × B / N)")
    ax.set_ylabel("Втрата на кроці")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(R), "report", "img", "loss.png"), dpi=140)


if __name__ == "__main__":
    main()
