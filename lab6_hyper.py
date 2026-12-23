from __future__ import annotations


import argparse
import csv
import json
import math
import os
import sys
import time


import numpy as np


BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, BASE)
from qopt import load_instance, oracle
from qopt.fitness import evaluate
from lab2_meta import Env as EnvL2, mean_improvement
from lab3_ga import GA


RESULTS, PLOTS = "results", "plots"
MASTER_SEED = 42
MODULES = ["жадный", "tabu", "отжиг", "ГА", "локальное уточнение"]


class Budget:
    def __init__(self, n):
        self.total = int(n)
        self.used = 0
    @property
    def left(self):
        return self.total - self.used
    def spend(self, k):
        k = min(k, self.left)
        self.used += k
        return k


class Env6(EnvL2):
    def delta_move(self, i, j_arr):
        return np.array([self.move_delta(i, int(j)) for j in np.asarray(j_arr)])
    def apply(self, i, j, delta=None):
        if delta is None:
            delta = self.move_delta(i, int(j))
        return EnvL2.apply(self, i, int(j), delta)


def _fresh_env(inst, seed):
    env = Env6(inst)
    env.init_random(np.random.default_rng(seed))
    if not np.isfinite(env.best_f) or env.best_f < env.cur_f:
        env.best_f = float(env.cur_f)
        env.best_x = env.x.copy()
    return env


def _owners_fitting(env, bud):
    return [int(i) for i in env.active
            if len(env.inst.admissible[i]) + 1 <= bud.left]


def module_greedy(env, rng, bud, state):
    gain = 0.0
    while True:
        fits = _owners_fitting(env, bud)
        if not fits:
            break
        i = int(fits[rng.integers(len(fits))])
        cand = np.append(env.inst.admissible[i], -1)
        d = np.array([env.move_delta(i, int(j)) for j in cand])
        bud.spend(len(cand))
        k = int(np.argmax(d))
        if d[k] > 1e-9:
            env.apply(i, int(cand[k]), float(d[k]))
            gain += float(d[k])
    return gain


def module_tabu(env, rng, bud, state, tabu_len=10):
    tabu = state.setdefault("tabu", {})
    t = state.setdefault("tabu_t", 0)
    gain = 0.0
    while True:
        fits = _owners_fitting(env, bud)
        if not fits:
            break
        i = int(fits[rng.integers(len(fits))])
        cand = np.append(env.inst.admissible[i], -1)
        d = np.array([env.move_delta(i, int(j)) for j in cand])
        bud.spend(len(cand))
        order = np.argsort(-d)
        chosen, dch = None, -np.inf
        for k in order:
            j = int(cand[k])
            if j == env.x[i]:
                continue
            tabooed = tabu.get(i, -10**9) > t
            if tabooed and not (env.cur_f + d[k] > env.best_f):
                continue
            chosen, dch = j, float(d[k])
            break
        if chosen is None:
            bud.spend(1)
        else:
            env.apply(i, chosen, dch)
            tabu[i] = t + tabu_len
            gain += dch
        t += 1
    state["tabu_t"] = t
    return gain


def module_anneal(env, rng, bud, state, K=100.0, alpha=0.995):
    if "T" not in state:
        if bud.left <= 0:
            state["T"], state["T0"] = 100.0, 100.0
            return 0.0
        n_cal = min(1000, max(1, bud.left))
        snap = env.snapshot()
        delta_bar = mean_improvement(env, rng, n_cal)
        env.restore(snap)
        bud.spend(n_cal)
        delta_bar = max(float(delta_bar), 1e-6)
        state["T"] = state["T0"] = K * delta_bar
    T = state["T"]
    gain = 0.0
    while bud.left > 0:
        i = int(env.active[rng.integers(len(env.active))])
        j = env.propose(i, rng)
        d = env.move_delta(i, j)
        bud.spend(1)
        if d >= 0 or rng.random() < math.exp(min(0.0, d) / max(T, 1e-12)):
            env.apply(i, j, float(d))
            gain += float(d)
        T *= alpha
        if T < state["T0"] * 1e-3:
            T = state["T0"] * 0.5
    state["T"] = T
    return gain


def module_ga(env, rng, bud, state, pop=10):
    inst = env.inst
    if "ga3" not in state:
        if bud.left < pop:
            return 0.0
        ga = GA(inst, pop=pop, pm=0.10, pc=0.9, elitism_pct=10.0,
                self_adapt=False, adaptive_pen=False, repair=True, rng=rng)
        P = ga.init_pop()
        P[0] = env.x.copy()
        F = np.array([env.cur_f] + [evaluate(P[k], inst) for k in range(1, pop)])
        bud.spend(pop - 1)
        state["ga3"], state["P"], state["F"] = ga, P, F
    ga, P, F = state["ga3"], state["P"], state["F"]
    n_el = min(ga.elitism_n, pop)
    f_before = env.best_f
    while bud.left >= pop:
        elite_idx = np.argpartition(-F, n_el)[:n_el]
        elites = P[elite_idx].copy()
        cand = ga.rng.integers(0, pop, size=(pop, 3))
        winners = cand[np.arange(pop), np.argmax(F[cand], axis=1)]
        parents = P[winners]
        children = parents.copy()
        for k in range(0, pop - 1, 2):
            if ga.rng.random() < ga.pc:
                children[k] = ga.crossover(parents[k], parents[k + 1])
                children[k + 1] = ga.crossover(parents[k + 1], parents[k])
        children = ga.mutate(children)
        children = ga.repair(children)
        children[:n_el] = elites[:n_el]
        P = children
        F = np.array([evaluate(P[k], inst) for k in range(pop)])
        bud.spend(pop)
        w = int(np.argmin(F))
        if env.cur_f > F[w]:
            P[w] = env.x.copy()
            F[w] = env.cur_f
        bi = int(np.argmax(F))
        if F[bi] > env.best_f + 1e-9:
            env.x = P[bi].copy()
            env.recount()
            env.cur_f = float(F[bi])
            env.set_f(float(F[bi]))
    state["P"], state["F"] = P, F
    return float(env.best_f - f_before)


def module_local(env, rng, bud, state):
    gain = 0.0
    while True:
        fits = _owners_fitting(env, bud)
        if not fits:
            break
        i = int(fits[rng.integers(len(fits))])
        cand = np.append(env.inst.admissible[i], -1)
        d = np.array([env.move_delta(i, int(j)) for j in cand])
        bud.spend(len(cand))
        ok = np.flatnonzero(d > 1e-9)
        if ok.size:
            k = int(ok[rng.integers(len(ok))])
            env.apply(i, int(cand[k]), float(d[k]))
            gain += float(d[k])
    return gain


HEURS = {"жадный": module_greedy, "tabu": module_tabu, "отжиг": module_anneal,
         "ГА": module_ga, "локальное уточнение": module_local}


def verify_deltas(inst, n_moves=100, seed=7):
    rng = np.random.default_rng(seed)
    env = Env6(inst)
    env.init_random(rng)
    owners = [i for i in range(inst.n_owners) if len(inst.admissible[i]) > 0]
    max_err = 0.0
    for _ in range(n_moves):
        i = int(rng.choice(owners))
        adm = inst.admissible[i]
        j = -1 if rng.random() < (1.0 / 3.0) else int(adm[rng.integers(len(adm))])
        d = float(env.move_delta(i, j))
        env.apply(i, j, d)
        f_full = env.full_f()
        max_err = max(max_err, abs(env.cur_f - f_full))
        env.cur_f = f_full
    return max_err


def run_hyper(inst, budget_evals, policy="ucb", seed=MASTER_SEED, step_budget=50):
    rng = np.random.default_rng(seed)
    env = _fresh_env(inst, seed)
    f_start = float(env.cur_f)
    bud = Budget(budget_evals)
    state = {}
    pulls = np.zeros(len(MODULES))
    rewards = np.zeros(len(MODULES))
    spent = np.zeros(len(MODULES))
    stats = {m: {"steps": 0, "budget": 0, "gain": 0.0} for m in MODULES}
    log, steps = [], 0
    drift_max, n_steps_est = 0.0, max(1, budget_evals // step_budget)
    drift_every = max(1, n_steps_est // 4)
    def take(idx):
        nonlocal steps, drift_max
        f_best_before = env.best_f
        sub = Budget(min(step_budget, bud.left))
        HEURS[MODULES[idx]](env, rng, sub, state)
        bud.used += sub.used
        pulls[idx] += 1
        spent[idx] += sub.used
        g = env.best_f - f_best_before
        rewards[idx] += g
        stats[MODULES[idx]]["steps"] += 1
        stats[MODULES[idx]]["budget"] += sub.used
        stats[MODULES[idx]]["gain"] += g
        log.append({"step": steps, "module": MODULES[idx], "gain_best": float(g),
                    "budget_used": sub.used, "f_best": float(env.best_f)})
        steps += 1
        if steps % drift_every == 0 and bud.left > 0:
            bud.spend(1)
            f_full = env.full_f()
            drift_max = max(drift_max, abs(env.cur_f - f_full))
            env.cur_f = f_full
    stalled = 0
    while bud.left > 0:
        if (pulls == 0).any():
            idx = int(np.flatnonzero(pulls == 0)[0])
        elif policy == "ucb":
            mean = rewards / pulls
            idx = int(np.argmax(mean + np.sqrt(2.0 * np.log(pulls.sum() + 1.0) / pulls)))
        else:
            if rng.random() < 0.10:
                idx = int(rng.integers(len(MODULES)))
            else:
                idx = int(np.argmax(rewards / np.maximum(spent, 1e-9)))
        prev_left = bud.left
        take(idx)
        if bud.left == prev_left:
            stalled += 1
            if stalled >= len(MODULES):
                break
        else:
            stalled = 0
    return env.best_x.copy(), env.best_f, log, drift_max, stats, f_start


def run_single(inst, budget_evals, module_name, seed=MASTER_SEED):
    env = _fresh_env(inst, seed)
    bud = Budget(budget_evals)
    state = {}
    HEURS[module_name](env, np.random.default_rng(seed), bud, state)
    bud.spend(1)
    f_full = env.full_f()
    drift = abs(env.cur_f - f_full)
    env.cur_f = f_full
    return env.best_x.copy(), env.best_f, drift


def print_budget_table(stats, f_start, f_end, label):
    print(f"    таблица бюджета ({label}):")
    print("      модуль                  шагов  бюджет  прирост f")
    tot_s, tot_b, tot_g = 0, 0, 0.0
    for m in MODULES:
        s = stats[m]
        tot_s += s["steps"]
        tot_b += s["budget"]
        tot_g += s["gain"]
        print(f"      {m:<22s} {s['steps']:>6d} {s['budget']:>7d} {s['gain']:>+9.2f}")
    print(f"      {'СУММА':<22s} {tot_s:>6d} {tot_b:>7d} {tot_g:>+9.2f}   "
          f"(f: {f_start:.2f} -> {f_end:.2f})")


def plot_results(singles, hyper, log, policy, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.30, wspace=0.20)
    ax_f = fig.add_subplot(gs[0, 0])
    ax_cmp = fig.add_subplot(gs[0, 1])
    ax_sel = fig.add_subplot(gs[1, :])
    names = list(singles.keys()) + list(hyper.keys())
    vals = [singles[k] for k in singles] + [hyper[k] for k in hyper]
    colors = ["#999999"] * len(singles) + ["#d62728", "#1f77b4"]
    if log:
        ax_f.plot([e["step"] for e in log], [e["f_best"] for e in log], color="#1f77b4")
    ax_f.set_xlabel("шаг арбитра")
    ax_f.set_ylabel("лучшее f")
    ax_f.set_title("Рост лучшего f по шагам арбитра")
    bars = ax_cmp.bar(range(len(names)), vals, color=colors)
    ax_cmp.set_xticks(range(len(names)))
    ax_cmp.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax_cmp.set_ylabel("лучший f за бюджет")
    lo, hi = min(vals), max(vals)
    pad = 0.10 * (hi - lo if hi > lo else max(abs(hi), 1.0))
    ax_cmp.set_ylim(lo - pad, hi + pad)
    for rect, v in zip(bars, vals):
        if v >= 0:
            ax_cmp.text(rect.get_x() + rect.get_width() / 2, v + pad * 0.08,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        else:
            ax_cmp.text(rect.get_x() + rect.get_width() / 2, v - pad * 0.08,
                        f"{v:.2f}", ha="center", va="top", fontsize=8)
    ax_cmp.set_title("Гиперэвристика vs одиночные методы (одинаковый бюджет)")
    cmap = plt.get_cmap("tab10")
    for k, m in enumerate(MODULES):
        st = [e["step"] for e in log if e["module"] == m]
        ax_sel.scatter(st, [k] * len(st), s=14, color=cmap(k), label=m)
    ax_sel.set_yticks(range(len(MODULES)))
    ax_sel.set_yticklabels(MODULES, fontsize=9)
    ax_sel.set_xlabel("шаг арбитра")
    ax_sel.set_title(f"Выборы модулей по шагам ({policy})")
    ax_sel.legend(fontsize=8, loc="lower right", ncols=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="мастер-seed")
    ap.add_argument("--fast", action="store_true", help="бюджет 5000 оценок")
    ap.add_argument("--seeds", type=int, default=5,
                    help="число прогонов на метод (seed MASTER_SEED..MASTER_SEED+n-1)")
    args = ap.parse_args()
    master_seed = args.seed
    budget = 5000 if args.fast else 20000
    step_budget = 50
    n_seeds = max(1, int(args.seeds))
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)
    inst = load_instance()
    print(
        f"инстанс: {inst.n_flats} ячеек, {inst.n_owners} владельцев;"
        f" бюджет {budget} оценок f, прогонов на метод: {n_seeds}")
    print(f"шаг арбитра: {step_budget} оценок f - "
          f"ожидается ~{budget // step_budget} шагов переоценки")
    max_err = verify_deltas(inst, 100, master_seed + 1)
    print(f"verify_deltas (100 ходов): max_err = {max_err:.2e}")
    env0 = _fresh_env(inst, master_seed)
    o0 = oracle(env0.x, inst)
    no_adm = sum(1 for i in range(inst.n_owners) if len(inst.admissible[i]) == 0)
    print(f"  старт (seed {master_seed}): f = {env0.cur_f:.2f}, "
          f"нарушений {o0['violations']}; "
          f"владельцев без допустимых квартир: {no_adm}")
    methods = [("одиночный", m) for m in MODULES] + [("гипер", p) for p in ("ucb", "скорость")]
    rows = []
    agg = {key: {"f": [], "viol": [], "area": [], "time": 0.0} for key in methods}
    best_overall = None
    best_run = {key: (None, -np.inf) for key in methods}
    for run, seed in enumerate(range(master_seed, master_seed + n_seeds)):
        for m in MODULES:
            t0 = time.perf_counter()
            x, f, drift = run_single(inst, budget, m, seed=seed)
            dt = time.perf_counter() - t0
            o = oracle(x, inst)
            rows.append({"method": f"одиночный: {m}", "run": run + 1, "seed": seed,
                         "best_f": round(f, 4),
                         "assigned": o["assigned"], "satisfied": o["satisfied_wishes"],
                         "violations": o["violations"],
                         "area_over_m2": round(o["area_over_m2"], 2),
                         "drift": f"{drift:.1e}", "time_s": round(dt, 2)})
            agg[("одиночный", m)]["f"].append(f)
            agg[("одиночный", m)]["viol"].append(o["violations"])
            agg[("одиночный", m)]["area"].append(o["area_over_m2"])
            agg[("одиночный", m)]["time"] += dt
            print(f"  прогон {run + 1}/{n_seeds} одиночный {m:20s} "
                  f"f = {f:8.2f}, нарушений {o['violations']}, дрейф {drift:.1e}")
            if f > best_run[("одиночный", m)][1]:
                best_run[("одиночный", m)] = (run, f)
            if best_overall is None or f > best_overall[1]:
                best_overall = (f"одиночный:{m}", f, x)
        for policy in ("ucb", "скорость"):
            t0 = time.perf_counter()
            x, f, log, drift, stats, f_start = run_hyper(
                inst, budget, policy=policy, seed=seed, step_budget=step_budget)
            dt = time.perf_counter() - t0
            o = oracle(x, inst)
            rows.append({"method": f"гипер: {policy}", "run": run + 1, "seed": seed,
                         "best_f": round(f, 4),
                         "assigned": o["assigned"], "satisfied": o["satisfied_wishes"],
                         "violations": o["violations"],
                         "area_over_m2": round(o["area_over_m2"], 2),
                         "drift": f"{drift:.1e}", "time_s": round(dt, 2)})
            agg[("гипер", policy)]["f"].append(f)
            agg[("гипер", policy)]["viol"].append(o["violations"])
            agg[("гипер", policy)]["area"].append(o["area_over_m2"])
            agg[("гипер", policy)]["time"] += dt
            print(f"  прогон {run + 1}/{n_seeds} гиперэвристика ({policy:8s}) "
                  f"f = {f:8.2f}, нарушений {o['violations']}, дрейф {drift:.1e}")
            if f > best_run[("гипер", policy)][1]:
                best_run[("гипер", policy)] = (run, f, stats, f_start, log)
            if best_overall is None or f > best_overall[1]:
                best_overall = (f"гипер:{policy}", f, x)
    with open(os.path.join(RESULTS, "lab6_hyper.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "run", "seed", "best_f",
                                           "assigned", "satisfied", "violations",
                                           "area_over_m2", "drift", "time_s"])
        w.writeheader()
        w.writerows(rows)
    print("\nсводка (среднее f ± ст.откл., нарушения, откл. от квот, суммарное время):")
    for key in methods:
        kind, name = key
        d = agg[key]
        f_ = np.array(d["f"])
        v_ = np.array(d["viol"])
        ar = np.array(d["area"])
        label = f"одиночный {name}" if kind == "одиночный" else f"гипер {name}"
        print(f"  {label:<34} {f_.mean():8.2f} ± {f_.std(ddof=1) if len(f_) > 1 else 0.0:6.2f}"
              f"   best {f_.max():8.2f}   наруш. {v_.mean():6.2f}"
              f"   откл.квот {ar.mean():7.1f} м2   время {d['time']:7.1f} с")
    if best_overall is not None:
        np.save(os.path.join(RESULTS, "lab6_best.npy"), best_overall[2])
        print(f"лучшее решение сохранено: {best_overall[0]} (f = {best_overall[1]:.2f}) "
              f"-> {RESULTS}/lab6_best.npy")
    with open(os.path.join(RESULTS, "lab6_session.jsonl"), "w", encoding="utf-8") as fh:
        def wj(obj):
            fh.write(json.dumps(obj, ensure_ascii=False, default=float) + "\n")
        wj({"kind": "session", "n_flats": inst.n_flats, "n_owners": inst.n_owners,
            "budget": budget, "step_budget": step_budget, "n_runs": n_seeds,
            "master_seed": master_seed})
        for r in rows:
            wj({"kind": "run", **r})
        for policy in ("ucb", "скорость"):
            br = best_run[("гипер", policy)]
            if br[0] is None:
                continue
            wj({"kind": "budget_table", "policy": policy, "run": br[0] + 1,
                "seed": master_seed + br[0],
                "f_start": round(br[3], 4), "f_end": round(br[1], 4),
                "modules": [{"module": m, "steps": br[2][m]["steps"],
                             "budget": br[2][m]["budget"],
                             "gain": round(br[2][m]["gain"], 4)} for m in MODULES]})
        if best_overall is not None:
            wj({"kind": "best", "method": best_overall[0],
                "f": round(best_overall[1], 4)})
    print(f"протокол сессии: {os.path.join(RESULTS, 'lab6_session.jsonl')}")
    hyper_mean = {p: np.mean(agg[("гипер", p)]["f"]) for p in ("ucb", "скорость")
                  if agg[("гипер", p)]["f"]}
    best_policy = max(hyper_mean, key=hyper_mean.get) if hyper_mean else "ucb"
    with open(os.path.join(RESULTS, "lab6_log.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["policy", "step", "module", "gain_best",
                                           "budget_used", "f_best"])
        w.writeheader()
        for policy in ("ucb", "скорость"):
            br = best_run[("гипер", policy)]
            if br[0] is None:
                continue
            print_budget_table(br[2], br[3], br[1],
                               f"{policy} (прогон {br[0] + 1}, seed {master_seed + br[0]})")
            for e in br[4]:
                w.writerow({"policy": f"{policy}:{br[0] + 1}",
                            **{k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in e.items()}})
    print(f"журнал шагов: {os.path.join(RESULTS, 'lab6_log.csv')}")
    singles_best = {k: best_run[("одиночный", k)][1] for k in MODULES
                    if best_run[("одиночный", k)][0] is not None}
    hyper_best = {p: best_run[("гипер", p)][1] for p in ("ucb", "скорость")
                  if best_run[("гипер", p)][0] is not None}
    log_plot = best_run[("гипер", best_policy)][4] if best_policy in hyper_best else []
    if singles_best and hyper_best:
        plot_results(singles_best, hyper_best, log_plot, best_policy,
                     os.path.join(PLOTS, "lab6_choice.png"))
        print(f"график выбора: {os.path.join(PLOTS, 'lab6_choice.png')}")
    best_single = max(singles_best.values()) if singles_best else float("-inf")
    ucb_s = f"{hyper_best['ucb']:.2f}" if "ucb" in hyper_best else "нет"
    speed_s = f"{hyper_best['скорость']:.2f}" if "скорость" in hyper_best else "нет"
    print(f"\nлучший одиночный: {best_single:.2f}; гиперэвристика: "
          f"{ucb_s} (ucb), {speed_s} (скорость)")


if __name__ == "__main__":
    main()
