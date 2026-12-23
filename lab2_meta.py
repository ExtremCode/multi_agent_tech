import argparse
import csv
import math
import os
import sys
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from qopt.instance import load_instance, truncate_instance
from qopt.fitness import oracle
from qopt.greedy import run_greedy

RESULTS, PLOTS = "results", "plots"
BUILDINGS_TRUNC = (1, 2, 4)
N_INST_TRUNC = 5
MASTER_SEED = 42


class Env:
    """Предвычисленное состояние: счетчики, инкрементальные дельты"""

    def __init__(self, inst):
        self.inst = inst
        self.N, self.M = inst.n_owners, inst.n_flats
        self.x = np.full(self.N, -1, dtype=int)
        self.cnt = np.zeros(self.M, dtype=int)
        self.n_i = np.zeros(inst.n_inst, dtype=int)
        self.spent = np.zeros(inst.n_inst)
        self.cur_f = 0.0
        self.best_x = None
        self.best_f = -np.inf
        self.active = np.array([i for i in range(self.N)
                                if len(inst.admissible[i]) > 0], dtype=int)
        self.K = max((len(inst.admissible[i]) for i in self.active), default=1)
        self.adm_pad = np.full((self.N, self.K), -1, dtype=int)
        for i in self.active:
            a = inst.admissible[i]
            self.adm_pad[i, :len(a)] = a

    def init_random(self, rng):
        for i in self.active:
            self.x[i] = int(rng.choice(self.inst.admissible[i]))
        self.recount()
        self.cur_f = self.full_f()
        self.set_f(self.cur_f)
        return self.x

    def recount(self):
        mask = self.x >= 0
        self.cnt = np.bincount(self.x[mask], minlength=self.M)
        self.n_i = np.bincount(self.inst.inst_of[mask], minlength=self.inst.n_inst)
        self.spent = np.zeros(self.inst.n_inst)
        np.add.at(self.spent, self.inst.inst_of[mask],
                  self.inst.areas[self.x[mask]])

    def over_delta(self, g, dspent):
        """Изменение перерасхода площади квоты института"""
        qa = self.inst.quota_area[g]
        return (max(0.0, self.spent[g] + dspent - qa)
                - max(0.0, self.spent[g] - qa))

    def full_f(self):
        from qopt.fitness import evaluate
        return evaluate(self.x, self.inst)

    def set_f(self, f):
        if f > self.best_f:
            self.best_f = float(f)
            self.best_x = self.x.copy()

    def snapshot(self):
        return (self.x.copy(), self.cnt.copy(), self.n_i.copy(), self.spent.copy(),
                self.cur_f, None if self.best_x is None else self.best_x.copy(),
                self.best_f)

    def restore(self, s):
        self.x[:], self.cnt[:], self.n_i[:], self.spent[:] = s[0], s[1], s[2], s[3]
        self.cur_f = s[4]
        self.best_x = None if s[5] is None else s[5].copy()
        self.best_f = s[6]

    def move_delta(self, i, j):
        inst = self.inst
        pen_q, pen_d = inst.penalty_quota, inst.penalty_dup
        a = self.x[i]
        if j >= 0 and a >= 0 and j == a:
            return 0.0
        g = inst.inst_of[i]
        if j < 0:
            if a < 0:
                return 0.0
            d = -inst.V0[i, a]
            if self.cnt[a] >= 2:
                d += pen_d
            d -= pen_q * self.over_delta(g, -inst.areas[a])
            return d
        d = inst.V0[i, j]
        if a >= 0:
            d -= inst.V0[i, a]
            if self.cnt[a] >= 2:
                d += pen_d
            d -= pen_q * self.over_delta(g, inst.areas[j] - inst.areas[a])
        else:
            d -= pen_q * self.over_delta(g, inst.areas[j])
        if self.cnt[j] >= 1:
            d -= pen_d
        return d

    def delta_all(self):
        """Матрица дельт"""
        inst = self.inst
        act = self.active
        if act.size == 0:
            return np.empty((0, self.K + 1)), np.full((0, self.K + 1), -1), act
        A = self.adm_pad[act]
        valid = A >= 0
        Acl = np.where(valid, A, 0)
        xi = self.x[act]
        xi_safe = np.where(xi >= 0, xi, 0)
        cur = np.where(xi >= 0, inst.V0[act, xi_safe], 0.0)
        V_in = inst.V0[act[:, None], Acl]
        dp = np.where(valid, V_in - cur[:, None], -np.inf)
        dup_in = inst.penalty_dup * (self.cnt[Acl] >= 1)
        dp = dp - np.where(valid, dup_in, 0.0)
        dup_out = inst.penalty_dup * ((xi >= 0) & (self.cnt[xi_safe] >= 2))
        dp = dp + dup_out[:, None]
        g = inst.inst_of[act]
        areas = inst.areas
        qa = inst.quota_area[g]
        spent_g = self.spent[g]
        over_old = np.maximum(0.0, spent_g - qa)
        dspent = np.where(valid, areas[Acl], 0.0)
        dspent = dspent - np.where((xi >= 0)[:, None],
                                   areas[xi_safe][:, None], 0.0)
        over_new = np.maximum(0.0, spent_g[:, None] + dspent - qa[:, None])
        dp = dp - np.where(valid,
                           inst.penalty_quota * (over_new - over_old[:, None]),
                           0.0)
        same = valid & (A == xi_safe[:, None]) & (xi >= 0)[:, None]
        dp[same] = -np.inf
        can_leave = xi >= 0
        dup_out_col = inst.penalty_dup * (can_leave & (self.cnt[xi_safe] >= 2))
        dspent_out = -np.where(can_leave, areas[xi_safe], 0.0)
        over_new_out = np.maximum(0.0, spent_g + dspent_out - qa)
        leave = -cur + dup_out_col \
            - inst.penalty_quota * (over_new_out - over_old)
        leave = np.where(can_leave, leave, -np.inf)
        js = np.hstack([A, np.full((act.size, 1), -1, dtype=int)])
        dp = np.column_stack([dp, leave])
        return dp, js, act

    def apply(self, i, j, delta):
        inst = self.inst
        a = self.x[i]
        if a >= 0:
            self.cnt[a] -= 1
            self.spent[inst.inst_of[i]] -= inst.areas[a]
        if j >= 0:
            self.cnt[j] += 1
            self.spent[inst.inst_of[i]] += inst.areas[j]
        if (a < 0) and (j >= 0):
            self.n_i[inst.inst_of[i]] += 1
        elif (a >= 0) and (j < 0):
            self.n_i[inst.inst_of[i]] -= 1
        self.x[i] = j
        self.cur_f += delta
        self.set_f(self.cur_f)

    def propose(self, i, rng):
        """Случайный ход владельца i: другая допустимая квартира или
        снять с квартиры (j = -1); None - ходов нет"""
        adm = np.asarray(self.inst.admissible[i])
        a = self.x[i]
        if a >= 0:
            cand = np.concatenate([adm[adm != a], [-1]])
        else:
            cand = adm
        if cand.size == 0:
            return None
        return int(rng.choice(cand))


def verify_deltas(inst, seed=7, n_checks=500):
    """Сверка инкрементальных дельт с полной f и матрицы delta_all с move_delta"""
    env = Env(inst)
    env.init_random(np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 1)
    max_err = 0.0
    for _ in range(n_checks):
        i = int(env.active[rng.integers(len(env.active))])
        adm = env.inst.admissible[i]
        j = int(rng.choice(np.concatenate([adm, [-1]])))
        d = env.move_delta(i, j)
        f0 = env.cur_f
        env.apply(i, j, d)
        f_full = env.full_f()
        max_err = max(max_err, abs((f0 + d) - f_full))
        env.cur_f = f_full
    max_pair = 0.0
    for _ in range(100):
        dp, js, act = env.delta_all()
        last = dp.shape[1] - 1
        for row, i in enumerate(act):
            for col, j in enumerate(js[row]):
                if j == env.x[i]:
                    continue
                if j < 0 and col != last:
                    continue
                max_pair = max(max_pair,
                               abs(env.move_delta(int(i), int(j)) - dp[row, col]))
        i = int(env.active[rng.integers(len(env.active))])
        j = int(rng.choice(np.concatenate([env.inst.admissible[i], [-1]])))
        env.apply(i, j, env.move_delta(i, j))
        env.cur_f = env.full_f()
    return max_err, max_pair


def run_tabu(env, rng, iters=10000, tabu_len=10):
    """Tabu search: запрет на возврат владельца на только что покинутую квартиру"""
    tabu = deque(maxlen=tabu_len)
    hist = np.empty(iters)
    hist_cur = np.empty(iters)
    for t in range(iters):
        deltas, js, act = env.delta_all()
        na = len(act)
        if na == 0:
            hist[t] = env.best_f
            hist_cur[t] = env.cur_f
            continue
        forbid = np.zeros_like(deltas, dtype=bool)
        for oi, pf in tabu:
            pos = np.flatnonzero(act == oi)
            if pos.size:
                forbid[pos[0]] |= (js[pos[0]] == pf)
        dp = np.where(forbid, -np.inf, deltas)
        o = int(np.argmax(dp.max(axis=1)))
        if not np.isfinite(dp[o].max()):
            cand = np.argwhere(np.isfinite(dp))
            if cand.size == 0:
                cand = np.argwhere(np.isfinite(deltas))
            pick = cand[int(rng.integers(len(cand)))]
            o, d_best = int(pick[0]), float(deltas[pick[0], pick[1]])
            j_best = int(js[pick[0], pick[1]])
        else:
            d_best = float(dp[o].max())
            j_best = int(js[o, int(np.argmax(dp[o]))])
            if forbid.any():
                c_o, c_c = np.where(forbid)
                vals = deltas[c_o, c_c]
                m = int(np.argmax(vals))
                if vals[m] > d_best and env.cur_f + vals[m] > env.best_f:
                    o, d_best = int(c_o[m]), float(vals[m])
                    j_best = int(js[o, c_c[m]])
        prev = int(env.x[int(act[o])])
        env.apply(int(act[o]), j_best, d_best)
        tabu.append((int(act[o]), prev))
        hist[t] = env.best_f
        hist_cur[t] = env.cur_f
    return env.best_x.copy(), env.best_f, hist, hist_cur


def mean_improvement(env, rng, n_steps=1000):
    """Среднее улучшение на случайном блуждании;
    при отсутствии улучшающих ходов - средний модуль дельт"""
    snap = env.snapshot()
    ds = np.empty(n_steps)
    for t in range(n_steps):
        i = int(env.active[rng.integers(len(env.active))])
        j = env.propose(i, rng)
        if j is None:
            ds[t] = 0.0
            continue
        ds[t] = env.move_delta(i, j)
        env.apply(i, j, ds[t])
    env.restore(snap)
    dpos = ds[ds > 0]
    if dpos.size == 0:
        return float(np.abs(ds).mean())
    return float(dpos.mean())


def run_sa(env, rng, iters=10000, T0=100.0, alpha=0.95):
    """Имитация отжига"""
    T = float(T0)
    hist = np.empty(iters)
    hist_cur = np.empty(iters)
    for t in range(iters):
        i = int(env.active[rng.integers(len(env.active))])
        j = env.propose(i, rng)
        if j is not None:
            d = env.move_delta(i, j)
            if d >= 0 or rng.random() < math.exp(min(0.0, d) / max(T, 1e-12)):
                env.apply(i, j, d)
        T *= alpha
        hist[t] = env.best_f
        hist_cur[t] = env.cur_f
    return env.best_x.copy(), env.best_f, hist, hist_cur


def _greedy_fallback(inst):
    x = np.full(inst.n_owners, -1, dtype=int)
    used = np.zeros(inst.n_flats, dtype=bool)
    n_i = np.zeros(inst.n_inst, dtype=int)
    pending = [i for i in range(inst.n_owners) if len(inst.admissible[i]) > 0]
    while pending:
        avail = [sum(1 for a in inst.admissible[i] if not used[a]) for i in pending]
        order = sorted(range(len(pending)),
                       key=lambda k: (-inst.weight[pending[k]], avail[k]))
        i = pending[order[0]]
        g = inst.inst_of[i]
        adm = [a for a in inst.admissible[i] if not used[a]]
        if not adm or n_i[g] >= inst.quota_flats[g]:
            pending.remove(i)
            continue
        best = max(adm, key=lambda a: inst.V0[i, a])
        x[i] = int(best)
        used[best] = True
        n_i[g] += 1
        pending.remove(i)
    return x


def greedy_assign(inst):
    try:
        return run_greedy(inst)
    except Exception:
        print("внимание: run_greedy из qopt недоступен, "
              "используется встроенный fallback")
        return _greedy_fallback(inst)


def _mean_ci(H):
    n = H.shape[0]
    m = H.mean(axis=0)
    ci = 1.96 * H.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(m)
    return m, ci


def plot_curves(curves, greedy_f, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)

    tabu_style = {20: ("tab:green", "-", 2.2),
                  10: ("tab:orange", "--", 1.8),
                  5: ("tab:blue", ":", 1.5)}
    for k in (20, 10, 5):
        runs_h = curves.get(("tabu", k))
        if not runs_h:
            continue
        H = np.vstack(runs_h)
        t = np.arange(1, H.shape[1] + 1)
        m, ci = _mean_ci(H)
        color, ls, lw = tabu_style[k]
        ax.plot(t, m, color=color, ls=ls, lw=lw, label=f"tabu, k={k}")
        ax.fill_between(t, m - ci, m + ci, color=color, alpha=0.15, lw=0)

    sa_colors = {10.0: "tab:red", 100.0: "tab:purple", 1000.0: "tab:brown"}
    sa_styles = {0.90: ":", 0.95: "--", 0.99: "-"}
    for K in (10.0, 100.0, 1000.0):
        for alpha in (0.90, 0.95, 0.99):
            runs_h = curves.get(("sa", K, alpha))
            if not runs_h:
                continue
            H = np.vstack(runs_h)
            t = np.arange(1, H.shape[1] + 1)
            m, ci = _mean_ci(H)
            ax.plot(t, m, color=sa_colors[K], ls=sa_styles[alpha], lw=1.6,
                    label=f"T0={K:g}·Δ, α={alpha:.2f}")
            ax.fill_between(t, m - ci, m + ci, color=sa_colors[K], alpha=0.07, lw=0)

    if greedy_f is not None:
        ax.axhline(greedy_f, color="black", ls="--", lw=1.3,
                   label=f"жадный (база), f = {greedy_f:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("итерации, шт.")
    ax.set_ylabel("лучшая f за прогон, усл. ед.")
    ax.set_title("Сходимость методов по числу итераций: среднее по прогонам ± 95% ДИ")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cur_curves(curves_cur, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    tabu_style = {20: ("tab:green", "-", 2.2),
                  10: ("tab:orange", "--", 1.8),
                  5: ("tab:blue", ":", 1.5)}
    for k in (20, 10, 5):
        runs_h = curves_cur.get(k)
        if not runs_h:
            continue
        H = np.vstack(runs_h)
        t = np.arange(1, H.shape[1] + 1)
        m, ci = _mean_ci(H)
        color, ls, lw = tabu_style[k]
        ax.plot(t, m, color=color, ls=ls, lw=lw, label=f"tabu, k={k}")
        ax.fill_between(t, m - ci, m + ci, color=color, alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("итерации, шт.")
    ax.set_ylabel("текущая f, усл. ед.")
    ax.set_title("Текущее значение f в tabu search: рост и спад "
                 "(среднее по прогонам ± 95% ДИ)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="мастер-seed")
    ap.add_argument("--fast", action="store_true", help="3 прогона, 2000 итераций")
    ap.add_argument("--trunc", action="store_true",
                    help="прогон на усечённом фонде; "
                         "по умолчанию полный фонд")
    args = ap.parse_args()
    MASTER_SEED = args.seed
    runs = 3 if args.fast else 10
    iters = 2000 if args.fast else 10000
    CALIB_SEED = MASTER_SEED + runs
    suffix = "_trunc" if args.trunc else ""

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)
    inst = load_instance()
    if not args.trunc:
        work = inst
        print(f"полный фонд: {work.n_flats} ячеек, владельцев: {work.n_owners}, "
              f"институтов: {work.n_inst}, квоты (квартир): {list(work.quota_flats)}")
    else:
        work = truncate_instance(inst, buildings=BUILDINGS_TRUNC,
                                 n_inst=N_INST_TRUNC)
        print(f"усечённый фонд: {work.n_flats} ячеек, владельцев: {work.n_owners}, "
              f"институтов: {work.n_inst}, квоты (квартир): {list(work.quota_flats)}, "
              f"квоты (м2): {[round(v, 1) for v in work.quota_area]}")

    err, err_pair = verify_deltas(work)
    print(f"verify_deltas (500 ходов): max_err = {err:.2e}, "
          f"delta_all vs move_delta = {err_pair:.2e}")
    if err > 1e-6 or err_pair > 1e-6:
        print("дельты расходятся с полной f - инкрементация некорректна!")
        return

    rows, curves, curves_cur = [], {}, {}
    best_global = (None, -np.inf, None)

    gx0 = greedy_assign(work)
    go0 = oracle(gx0, work)
    greedy_f = go0["f"]

    env_cal = Env(work)
    env_cal.init_random(np.random.default_rng(CALIB_SEED))
    delta_bar = mean_improvement(env_cal, np.random.default_rng(CALIB_SEED + 1))
    print(f"delta (среднее улучшение на случайном блуждании) = {delta_bar:.2f}; "
          f"сетка T0 = 10/100/1000 в единицах delta")

    for run in range(runs):
        seed = MASTER_SEED + run

        def fresh_env():
            e = Env(work)
            e.init_random(np.random.default_rng(seed))
            return e

        for k in (5, 10, 20):
            env = fresh_env()
            t0 = time.perf_counter()
            bx, bf, hist, hist_cur = run_tabu(env, np.random.default_rng(seed), iters, k)
            dt = time.perf_counter() - t0
            o = oracle(bx, work)
            rows.append({"algo": "tabu", "config": f"k={k}", "run": run, "seed": seed,
                         "best_f": round(o["f"], 4), "satisfied": o["satisfied_wishes"],
                         "violations": o["violations"],
                         "area_over_m2": round(o["area_over_m2"], 2),
                         "time_s": round(dt, 2)})
            curves.setdefault(("tabu", k), []).append(hist)
            curves_cur.setdefault(k, []).append(hist_cur)
            if o["f"] > best_global[1]:
                best_global = (f"tabu k={k}", o["f"], bx)
            drift = abs(env.cur_f - env.full_f())
            if drift > 1e-6:
                print(f"дрейф cur_f = {drift:.2e} (tabu k={k}, прогон {run})")

        for t0_cfg in (10.0, 100.0, 1000.0):
            for alpha in (0.90, 0.95, 0.99):
                env = fresh_env()
                t0 = time.perf_counter()
                bx, bf, hist, hist_cur = run_sa(env, np.random.default_rng(seed),
                                                iters, T0=t0_cfg * delta_bar, alpha=alpha)
                dt = time.perf_counter() - t0
                o = oracle(bx, work)
                cfg = f"T0={t0_cfg:g}D,a={alpha}"
                rows.append({"algo": "sa", "config": cfg, "run": run, "seed": seed,
                             "best_f": round(o["f"], 4), "satisfied": o["satisfied_wishes"],
                             "violations": o["violations"],
                             "area_over_m2": round(o["area_over_m2"], 2),
                             "time_s": round(dt, 2)})
                curves.setdefault(("sa", t0_cfg, alpha), []).append(hist)
                if o["f"] > best_global[1]:
                    best_global = (cfg, o["f"], bx)
                drift = abs(env.cur_f - env.full_f())
                if drift > 1e-6:
                    print(f"дрейф cur_f = {drift:.2e} ({cfg}, прогон {run})")

        if run == 0:
            rows.append({"algo": "greedy", "config": "-", "run": 0, "seed": seed,
                         "best_f": round(greedy_f, 4), "satisfied": go0["satisfied_wishes"],
                         "violations": go0["violations"],
                         "area_over_m2": round(go0["area_over_m2"], 2),
                         "time_s": 0.0})
        print(f"прогон {run + 1}/{runs} завершён")

    with open(os.path.join(RESULTS, f"lab2_grid{suffix}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["algo", "config", "run", "seed",
                                           "best_f", "satisfied", "violations",
                                           "area_over_m2", "time_s"], restval="")
        w.writeheader()
        w.writerows(rows)

    if best_global[2] is not None:
        np.save(os.path.join(RESULTS, f"lab2_best{suffix}.npy"), best_global[2])
    plot_curves(curves, greedy_f, os.path.join(PLOTS, f"lab2_convergence{suffix}.png"))
    if curves_cur:
        plot_cur_curves(curves_cur, os.path.join(PLOTS, f"lab2_tabu_cur{suffix}.png"))

    best_known = max([r["best_f"] for r in rows] + [greedy_f])
    print("\nсводка (среднее / медиана / ст.откл. лучшего f за прогон, "
          "доля прогонов с лучшим известным результатом):")
    agg, agg_area = {}, {}
    for r in rows:
        agg.setdefault((r["algo"], r["config"]), []).append(r["best_f"])
        agg_area.setdefault((r["algo"], r["config"]), []).append(r["area_over_m2"])
    for (algo, cfg), fs in sorted(agg.items()):
        a = np.array(fs)
        ar = np.array(agg_area[(algo, cfg)])
        hit = float(np.mean(a >= best_known - 1e-6))
        print(f"  {algo:6s} {cfg:16s} {a.mean():8.2f} / {np.median(a):8.2f} / "
              f"{a.std(ddof=1) if len(a) > 1 else 0.0:5.2f}   hit {hit:4.2f}   "
              f"откл.квот {ar.mean():7.1f} м2")
    if best_global[0]:
        print(f"\nлучшее решение: {best_global[0]}, f = {best_global[1]:.2f}, "
              f"лучшее известное: {best_known:.2f} -> results/lab2_best{suffix}.npy")


if __name__ == "__main__":
    main()
