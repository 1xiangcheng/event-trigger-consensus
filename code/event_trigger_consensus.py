# -*- coding: utf-8 -*-
"""
量测噪声突变下多智能体事件触发一致性的 Q 学习阈值选择仿真。

论文题目：量测噪声变化下基于 Q 学习自适应事件触发的多智能体一致性控制

对象：N 个一阶积分器智能体，无向连通图，离散采样周期 h。
通信：智能体仅在本地“量测新息 + 邻域协调项”超过混合阈值时广播，
      邻居控制器使用最近一次广播状态（零阶保持）。
阈值：触发条件
          |y_i(k)-b_i(k)| > sigma*|q_i(k)| + c_a
      其中相对项 sigma 固定，绝对死区 c_a 由 Q 学习按当前量测噪声档位选择。
训练：离线窗口式 Q 学习，集中训练（使用全局一致性误差与触发数构造奖励），
      在线仅依据噪声档位选择死区档位；参数在所有智能体间共享。
基线：周期广播、小/中/大三档固定死区事件触发、时间衰减阈值事件触发。
评估：50 个未参与训练的随机初始方向种子，配对 Wilcoxon 检验。

运行：python event_trigger_consensus.py
依赖：numpy, scipy, matplotlib
输出：../data 下的 CSV/JSON，../figures 下的 6 张图。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# 实验参数
# ---------------------------------------------------------------------------
N_AGENTS = 6
DT = 0.02                 # 采样周期 h / s
K_STEPS = 1500            # 30 s
SWITCH_STEP = 400         # 第 8 s 量测噪声由低变高
NOISE_LOW = 0.001
NOISE_HIGH = 0.05
NOISE_EDGE = 0.01         # 噪声档位判定阈值（传感器自检档位的仿真实现）

SIGMA_REL = 0.06          # 固定相对阈值系数
C_GEARS = np.array([0.005, 0.030, 0.080])  # Q 可选绝对死区档位
WINDOW = 10               # 决策窗口（步）

LAMBDA_TRIG = 0.005       # 奖励中单次触发（按智能体平均）的权重
LR = 0.15
GAMMA = 0.90
EPS_START, EPS_END, EPS_DECAY = 0.90, 0.05, 0.995
N_TRAIN = 400
N_TEST = 50
SEED_TRAIN = 0
SEED_TEST = 2000

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
FIG_DIR = HERE.parent / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_graph():
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)]
    a = np.zeros((N_AGENTS, N_AGENTS))
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    lap = np.diag(a.sum(axis=1)) - a
    return a, lap, np.linalg.eigvalsh(lap)


ADJ, LAP, EIG = build_graph()
Q_SCALE = float(np.sqrt(np.sum(EIG ** 2) / N_AGENTS))


def rms_error(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - x.mean()) ** 2)))


def normalized_initial_state(rng: np.random.Generator) -> np.ndarray:
    """初始状态方向随机、但初始 RMS 误差统一为 1，降低种子间尺度差异。"""
    x = rng.standard_normal(N_AGENTS)
    x -= x.mean()
    x *= np.sqrt(N_AGENTS) / np.linalg.norm(x)
    return x


def noise_level(k: int, switch_step: int) -> tuple[float, int]:
    nv = NOISE_LOW if k < switch_step else NOISE_HIGH
    return nv, (0 if nv < NOISE_EDGE else 1)


def simulate(seed: int, method: str, c_fixed: float | None = None,
             q_table: np.ndarray | None = None, train: bool = False,
             switch_step: int = SWITCH_STEP, return_series: bool = False):
    """
    运行单个回合。

    method: periodic / fixed / time / ql
    返回指标字典；return_series=True 时附带误差曲线、事件时刻、死区选择曲线。
    """
    rng = np.random.default_rng(seed)
    x = normalized_initial_state(rng)
    y = x.copy()
    b = y.copy()                       # 最近广播量测值

    events = [[] for _ in range(N_AGENTS)]
    e_curve = np.zeros(K_STEPS)
    c_curve = np.zeros((K_STEPS, N_AGENTS))
    trig_low = trig_high = 0
    energy_acc = 0.0
    low_phase_errors = []

    # Q 学习窗口量
    q_state = None
    q_action = None
    win_error_sum = 0.0
    win_triggers = 0
    epsilon = EPS_START if train else 0.0

    # 时间衰减基线阈值：c(k)=C_TIME*exp(-ALPHA*t)
    c_time0 = 0.05
    alpha_time = 0.6

    for k in range(K_STEPS):
        nv, nbin = noise_level(k, switch_step)
        y = x + rng.normal(0.0, nv, N_AGENTS)
        q_broadcast = -LAP @ b

        # 窗口边界：Q 学习更新与动作选择（状态仅为噪声档位）
        if method == "ql" and k % WINDOW == 0:
            state = np.full(N_AGENTS, nbin, dtype=int)
            if train and k > 0 and q_state is not None:
                reward = -(DT * win_error_sum
                           + LAMBDA_TRIG * win_triggers / N_AGENTS)
                for i in range(N_AGENTS):
                    s0, a0 = q_state[i], q_action[i]
                    target = reward + GAMMA * np.max(q_table[nbin])
                    q_table[s0, a0] += LR * (target - q_table[s0, a0])
            if train and rng.random() < epsilon:
                action = rng.integers(0, len(C_GEARS), size=N_AGENTS)
            else:
                action = np.argmax(q_table[nbin]) * np.ones(N_AGENTS, dtype=int)
            q_state = state
            q_action = action
            win_error_sum = 0.0
            win_triggers = 0
            epsilon = max(EPS_END, epsilon * EPS_DECAY)

        # 触发判定（k=0 不重复计初始广播）
        if k == 0:
            mask = np.zeros(N_AGENTS, dtype=bool)
        elif method == "periodic":
            mask = np.ones(N_AGENTS, dtype=bool)
        else:
            innovation = np.abs(y - b)
            rel_term = SIGMA_REL * np.abs(q_broadcast)
            if method == "fixed":
                c = c_fixed if c_fixed is not None else C_GEARS[1]
                deadzone = np.full(N_AGENTS, c)
            elif method == "time":
                deadzone = np.full(N_AGENTS,
                                   c_time0 * np.exp(-alpha_time * k * DT))
            elif method == "ql":
                deadzone = C_GEARS[q_action]
                c_curve[k] = deadzone
            else:
                raise ValueError(method)
            mask = innovation > rel_term + deadzone

        idx = np.where(mask)[0]
        t_now = k * DT
        for i in idx:
            events[i].append(t_now)
        if k > 0:
            if k < switch_step:
                trig_low += int(mask.sum())
            else:
                trig_high += int(mask.sum())
            win_triggers += int(mask.sum())
        b[idx] = y[idx]

        q_after = -LAP @ b
        x = x + DT * q_after
        energy_acc += DT * float(np.sum(q_after ** 2))

        e = rms_error(x)
        e_curve[k] = e
        win_error_sum += e
        if switch_step - int(2.0 / DT) <= k < switch_step:
            low_phase_errors.append(e)

    metrics = {
        "triggers": trig_low + trig_high,
        "trig_low": trig_low,
        "trig_high": trig_high,
        "iae": float(DT * np.sum(e_curve)),
        "final_error": float(e_curve[-1]),
        "low_phase_error": float(np.mean(low_phase_errors)) if low_phase_errors else np.nan,
        "energy": energy_acc,
        "avg_interval": K_STEPS * DT * N_AGENTS / max(trig_low + trig_high, 1),
    }
    if return_series:
        return metrics, e_curve, events, c_curve
    return metrics


def train_q_table(switch_step: int | None = None):
    q_table = np.zeros((2, len(C_GEARS)))
    returns = []
    rng_master = np.random.default_rng(SEED_TRAIN)
    for ep_idx in range(N_TRAIN):
        # 随机化噪声突变时刻，避免 Q 表只记住固定时间
        sw = int(rng_master.integers(300, 700)) if switch_step is None else switch_step
        m = simulate(SEED_TRAIN + ep_idx, "ql", q_table=q_table,
                     train=True, switch_step=sw)
        returns.append(-(m["iae"] + LAMBDA_TRIG * m["triggers"] / N_AGENTS))
    return q_table, np.array(returns)


def evaluate(q_table: np.ndarray):
    methods = [
        ("周期广播", "periodic", {}),
        ("小死区事件触发", "fixed", {"c_fixed": C_GEARS[0]}),
        ("中死区事件触发", "fixed", {"c_fixed": C_GEARS[1]}),
        ("大死区事件触发", "fixed", {"c_fixed": C_GEARS[2]}),
        ("时间衰减阈值", "time", {}),
        ("Q学习自适应", "ql", {"q_table": q_table}),
    ]
    rows = []
    curves, events_rep, c_rep = {}, {}, {}
    for seed in range(SEED_TEST, SEED_TEST + N_TEST):
        for name, mtype, kw in methods:
            if seed == SEED_TEST:
                m, curve, ev, cc = simulate(seed, mtype, return_series=True, **kw)
                curves[name] = curve
                events_rep[name] = ev
                c_rep[name] = cc
            else:
                m = simulate(seed, mtype, **kw)
            m.update({"seed": seed, "method": name})
            rows.append(m)
    return rows, curves, events_rep, c_rep, [m[0] for m in methods]


def summarize(rows, names):
    test = rows
    summary = {}
    for name in names:
        rs = [r for r in test if r["method"] == name]
        summary[name] = {
            key: {"mean": float(np.mean([r[key] for r in rs])),
                  "std": float(np.std([r[key] for r in rs], ddof=1))}
            for key in ["triggers", "trig_low", "trig_high", "iae",
                        "final_error", "low_phase_error", "energy", "avg_interval"]
        }
    ql = {r["seed"]: r for r in test if r["method"] == "Q学习自适应"}
    seeds = sorted(ql)
    tests = {}
    for name in names:
        if name == "Q学习自适应":
            continue
        base = {r["seed"]: r for r in test if r["method"] == name}
        for metric in ["triggers", "iae", "low_phase_error"]:
            a = np.array([ql[s][metric] for s in seeds])
            b = np.array([base[s][metric] for s in seeds])
            try:
                p = 1.0 if np.allclose(a - b, 0) else float(stats.wilcoxon(a, b).pvalue)
            except Exception:
                p = None
            tests[f"{name}|{metric}"] = {
                "ql_mean": float(a.mean()), "base_mean": float(b.mean()),
                "median_diff": float(np.median(a - b)), "p": p}

    fields = ["seed", "method", "triggers", "trig_low", "trig_high", "iae",
              "final_error", "low_phase_error", "energy", "avg_interval"]
    with (DATA_DIR / "seed_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    (DATA_DIR / "summary.json").write_text(
        json.dumps({"summary": summary, "wilcoxon": tests,
                    "q_gears": C_GEARS.tolist(), "sigma_rel": SIGMA_REL,
                    "noise": [NOISE_LOW, NOISE_HIGH], "switch_step": SWITCH_STEP,
                    "eigenvalues": EIG.tolist(), "q_scale": Q_SCALE},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, tests


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
def plot_topology():
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    theta = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, N_AGENTS, endpoint=False)
    pos = np.c_[np.cos(theta), np.sin(theta)]
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)]:
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color="#888", lw=1.6)
    ax.scatter(pos[:, 0], pos[:, 1], s=420, color="#4C78A8", zorder=2)
    for i, (x, y) in enumerate(pos):
        ax.text(x, y, str(i + 1), ha="center", va="center", color="white", fontsize=11)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("仿真网络拓扑（6 节点无向图）")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig1_topology.png", dpi=200); plt.close(fig)


def plot_learning(returns):
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    w = 20
    smooth = np.convolve(returns, np.ones(w) / w, mode="valid")
    ax.plot(returns, color="#CCC", lw=0.8, label="单回合回报")
    ax.plot(range(w - 1, len(returns)), smooth, color="#D62728", lw=2,
            label=f"{w} 回合滑动平均")
    ax.set_xlabel("训练回合"); ax.set_ylabel("回合回报")
    ax.set_title("Q 学习训练曲线"); ax.legend(frameon=False); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_learning_curve.png", dpi=200); plt.close(fig)
    np.savetxt(DATA_DIR / "training_returns.csv", returns, delimiter=",")


def plot_errors(curves):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    t = np.arange(K_STEPS) * DT
    styles = {
        "周期广播": ("#4C78A8", "-", 1.3),
        "中死区事件触发": ("#F58518", "--", 1.6),
        "时间衰减阈值": ("#54A24B", "-.", 1.6),
        "Q学习自适应": ("#E45756", "-", 2.0),
    }
    for name, (c, ls, lw) in styles.items():
        if name in curves:
            ax.semilogy(t, np.maximum(curves[name], 1e-4), color=c, ls=ls, lw=lw, label=name)
    ax.axvline(SWITCH_STEP * DT, color="black", ls=":", lw=1.2)
    ax.text(SWITCH_STEP * DT + 0.3, 0.5, "量测噪声增强", fontsize=9)
    ax.set_xlabel("时间 t / s"); ax.set_ylabel("一致性误差 E(k)")
    ax.set_title("噪声突变下各方法误差曲线（测试种子 2000）")
    ax.legend(frameon=False); ax.grid(alpha=.25, which="both")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_error_curves.png", dpi=200); plt.close(fig)
    with (DATA_DIR / "representative_error.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wtr = csv.writer(f); names = list(curves.keys())
        wtr.writerow(["time_s"] + names)
        for k in range(K_STEPS):
            wtr.writerow([k * DT] + [curves[n][k] for n in names])


def plot_raster(events_rep):
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True)
    for ax, name, color in zip(axes, ["小死区事件触发", "Q学习自适应"], ["#F58518", "#E45756"]):
        for i, ts in enumerate(events_rep.get(name, [])):
            ax.vlines(ts, i + .6, i + 1.4, color=color, lw=.7)
        ax.axvline(SWITCH_STEP * DT, color="black", ls=":", lw=1.1)
        ax.set_yticks(range(1, N_AGENTS + 1)); ax.set_ylabel("智能体")
        ax.set_title(f"{name}的事件触发时刻"); ax.grid(alpha=.2, axis="x")
    axes[-1].set_xlabel("时间 t / s")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_event_raster.png", dpi=200); plt.close(fig)


def plot_bars(summary, names):
    show = [n for n in ["周期广播", "小死区事件触发", "中死区事件触发",
                        "大死区事件触发", "时间衰减阈值", "Q学习自适应"] if n in names]
    colors = ["#9AA0A6", "#F58518", "#F58518", "#F58518", "#54A24B", "#E45756"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    for ax, key, title, ylabel in [
            (axes[0], "triggers", "总触发次数（50 个测试种子）", "触发次数"),
            (axes[1], "iae", "累计一致性误差 IAE（50 个测试种子）", "IAE / s")]:
        m = [summary[n][key]["mean"] for n in show]
        s = [summary[n][key]["std"] for n in show]
        ax.bar(range(len(show)), m, yerr=s, capsize=3, color=colors[:len(show)], alpha=.92)
        ax.set_xticks(range(len(show)))
        ax.set_xticklabels([n.replace("事件触发", "\n事件触发").replace("阈值", "\n阈值")
                            for n in show], fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_metrics_bars.png", dpi=200); plt.close(fig)


def plot_policy(q_table, c_rep):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    im = axes[0].imshow(q_table, aspect="auto", cmap="Blues")
    axes[0].set_xticks(range(len(C_GEARS)))
    axes[0].set_xticklabels([f"{c:.3f}" for c in C_GEARS])
    axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["低噪声", "高噪声"])
    axes[0].set_xlabel("死区档位 c"); axes[0].set_title("训练得到的 Q 表")
    for i in range(2):
        for j in range(len(C_GEARS)):
            axes[0].text(j, i, f"{q_table[i, j]:.3f}", ha="center", va="center",
                         fontsize=9, color="black")
    fig.colorbar(im, ax=axes[0], fraction=.046)

    cc = c_rep.get("Q学习自适应")
    if cc is not None:
        axes[1].plot(np.arange(K_STEPS) * DT, cc.mean(axis=1), color="#E45756", lw=1.8)
        axes[1].axvline(SWITCH_STEP * DT, color="black", ls=":", lw=1.1)
        axes[1].set_xlabel("时间 t / s"); axes[1].set_ylabel("平均死区 c")
        axes[1].set_title("代表回合死区档位随噪声档位切换")
        axes[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig6_policy.png", dpi=200); plt.close(fig)


def main():
    print("拉普拉斯特征值:", np.round(EIG, 4), " q_scale =", round(Q_SCALE, 4))
    print("训练 Q 表 ...")
    q_table, returns = train_q_table()
    print(q_table)
    rows, curves, events_rep, c_rep, names = evaluate(q_table)
    summary, tests = summarize(rows, names)
    for n in names:
        s = summary[n]
        print(f"{n:12s} trig={s['triggers']['mean']:7.0f}±{s['triggers']['std']:5.0f}"
              f" (低噪 {s['trig_low']['mean']:5.0f}/高噪 {s['trig_high']['mean']:5.0f})"
              f" IAE={s['iae']['mean']:.3f}±{s['iae']['std']:.3f}"
              f" 低噪末E={s['low_phase_error']['mean']:.4f}"
              f" 末E={s['final_error']['mean']:.4f}")
    print("配对检验（QL 中位数差 / p）:")
    for k, v in tests.items():
        print(f"  {k}: diff={v['median_diff']:.4g}, p={v['p']:.3g}")
    plot_topology(); plot_learning(returns); plot_errors(curves)
    plot_raster(events_rep); plot_bars(summary, names); plot_policy(q_table, c_rep)
    print("图片 ->", FIG_DIR)
    print("数据 ->", DATA_DIR)


if __name__ == "__main__":
    main()
