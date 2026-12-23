from __future__ import annotations

import argparse
import csv
import inspect
import os
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, BASE)
from qopt import load_instance, oracle
from qopt.fitness import evaluate


RESULTS, PLOTS = "results", "plots"
MASTER_SEED = 42
DATA_PATH = os.path.join(BASE, "data", "var2.json")


class LocalEnv:
    """Состояние решения + инкрементальные дельты ходов (переезд и обмен)"""

    def __init__(self, inst, x):
        self.inst = inst
        self.N, self.M = inst.n_owners, inst.n_flats
        self.x = np.asarray(x, dtype=int).copy()
        mask = self.x >= 0
        self.cnt = np.bincount(self.x[mask], minlength=self.M)
        self.areas = np.asarray(inst.areas, dtype=float)
        self.quota_area = np.asarray(inst.quota_area, dtype=float)
        w = self.areas[self.x[mask]]
        self.spent = np.bincount(inst.inst_of[mask], weights=w,
                                 minlength=inst.n_inst)
        self.adm_mask = np.zeros((self.N, self.M), dtype=bool)
        for i in range(self.N):
            self.adm_mask[i, inst.admissible[i]] = True
        self.same_inst = [np.flatnonzero(inst.inst_of == t)
                          for t in range(inst.n_inst)]
        self.f = evaluate(self.x, inst)

    def delta_moves(self, i):
        inst = self.inst
        a = self.x[i]
        adm = np.sort(np.asarray(inst.admissible[i], dtype=int))
        if len(adm) == 0:
            return np.empty(0, dtype=int), np.empty(0)
        if a < 0:
            cand = adm
        else:
            idx = np.flatnonzero(adm == a)
            pos = int(idx[0]) if len(idx) else int(np.searchsorted(adm, a))
            nb = []
            if pos - 1 >= 0:
                nb.append(int(adm[pos - 1]))
            if len(idx):
                if pos + 1 < len(adm):
                    nb.append(int(adm[pos + 1]))
            elif pos < len(adm):
                nb.append(int(adm[pos]))
            cand = np.array([j for j in nb if j != a], dtype=int)
        if len(cand) == 0:
            return np.empty(0, dtype=int), np.empty(0)
        t = inst.inst_of[i]
        v_from = inst.V0[i, a] if a >= 0 else 0.0
        a_from = self.areas[a] if a >= 0 else 0.0
        dup_out = inst.penalty_dup * (self.cnt[a] >= 2) if a >= 0 else 0.0
        d = inst.V0[i, cand] - v_from
        d = d - inst.penalty_dup * (self.cnt[cand] >= 1) + dup_out
        over0 = max(0.0, self.spent[t] - self.quota_area[t])
        over1 = np.maximum(0.0,
                           self.spent[t] + self.areas[cand] - a_from
                           - self.quota_area[t])
        d = d - inst.penalty_quota * (over1 - over0)
        return cand, d

    def delta_swaps(self, i):
        inst = self.inst
        a = self.x[i]
        partners = self.same_inst[inst.inst_of[i]]
        partners = partners[partners != i]
        if a < 0 or len(partners) == 0:
            return partners, np.full(len(partners), -np.inf)
        b = self.x[partners]
        ok = (b >= 0) & (self.adm_mask[i, b]) & (self.adm_mask[partners, a]) \
            & (b != a)
        d = inst.V0[i, b] + inst.V0[partners, a] - inst.V0[i, a] \
            - inst.V0[partners, b]
        d = np.where(ok, d, -np.inf)
        return partners, d

    def apply_move(self, i, j):
        inst = self.inst
        a = self.x[i]
        t = inst.inst_of[i]
        if a >= 0:
            self.cnt[a] -= 1
            self.spent[t] -= self.areas[a]
        if j >= 0:
            self.cnt[j] += 1
            self.spent[t] += self.areas[j]
        self.x[i] = j

    def apply_swap(self, i, j):
        self.x[i], self.x[j] = self.x[j], self.x[i]


def greedy_descent(env, max_steps=5000):
    """Жадный спуск: полный перебор соседей, шаг к лучшему; возврат - число улучшений"""
    improvements = 0
    while improvements < max_steps:
        best_gain, best_move = 1e-9, None
        for i in range(env.N):
            cand, d = env.delta_moves(i)
            if len(d):
                k = int(np.argmax(d))
                if d[k] > best_gain:
                    best_gain, best_move = float(d[k]), ("move", i, int(cand[k]))
            pr, d = env.delta_swaps(i)
            if len(d):
                k = int(np.argmax(d))
                if d[k] > best_gain:
                    best_gain, best_move = float(d[k]), ("swap", i, int(pr[k]))
        if best_move is None:
            break
        kind, i, j = best_move
        (env.apply_move if kind == "move" else env.apply_swap)(i, j)
        env.f += best_gain
        improvements += 1
    return improvements


def first_improvement(env, rng, max_passes=50):
    """Первый улучшающий сосед"""
    improvements, passes = 0, 0
    while passes < max_passes:
        improved_any = False
        for i in rng.permutation(env.N):
            owner_improved = False
            cand, d = env.delta_moves(i)
            if len(d):
                for k in rng.permutation(len(d)):
                    if d[k] > 1e-9:
                        env.apply_move(i, int(cand[k]))
                        env.f += d[k]
                        improvements += 1
                        owner_improved = True
                        break
            if not owner_improved:
                pr, d = env.delta_swaps(i)
                if len(d):
                    for k in rng.permutation(len(d)):
                        if d[k] > 1e-9:
                            env.apply_swap(i, int(pr[k]))
                            env.f += d[k]
                            improvements += 1
                            owner_improved = True
                            break
            improved_any = improved_any or owner_improved
        passes = 0 if improved_any else passes + 1
    return improvements


def stochastic_descent(env, rng, max_steps=20000, patience=2000):
    """Стохастический спуск: случайный сосед, принимается, если строго лучше;
    останавливается после patience шагов без улучшения"""
    improvements, stale = 0, 0
    for _ in range(max_steps):
        if stale >= patience:
            break
        i = int(rng.integers(env.N))
        moved = False
        if rng.random() < 0.7:
            cand, d = env.delta_moves(i)
            if len(d):
                k = int(rng.integers(len(d)))
                if d[k] > 1e-9:
                    env.apply_move(i, int(cand[k]))
                    env.f += d[k]
                    improvements += 1
                    moved = True
        else:
            pr, d = env.delta_swaps(i)
            if len(d):
                k = int(rng.integers(len(d)))
                if d[k] > 1e-9:
                    env.apply_swap(i, int(pr[k]))
                    env.f += d[k]
                    improvements += 1
                    moved = True
        stale = 0 if moved else stale + 1
    return improvements


MECHS = ("жадный", "первый лучший", "стохастический")


def refine(x0, inst, mech, seed=42):
    """Уточнение решения x0 механизмом mech; f0 и f1 - по оракулу"""
    env = LocalEnv(inst, x0)
    f0 = oracle(x0, inst)["f"]
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    if mech == "жадный":
        n_imp = greedy_descent(env)
    elif mech == "первый лучший":
        n_imp = first_improvement(env, rng)
    elif mech == "стохастический":
        n_imp = stochastic_descent(env, rng)
    else:
        raise ValueError(f"неизвестный механизм: {mech}")
    dt = time.perf_counter() - t0
    o1 = oracle(env.x, inst)
    worse = int(o1["f"] < f0 - 1e-9)
    return f0, o1, n_imp, worse, env.x.copy(), dt


def verify_deltas(inst, n_moves=300, seed=7):
    """Самопроверка окрестности: инкрементальные дельты против полной f"""
    rng = np.random.default_rng(seed)
    x0 = np.full(inst.n_owners, -1, dtype=int)
    for i in range(inst.n_owners):
        adm = inst.admissible[i]
        if len(adm) and rng.random() < 0.9:
            x0[i] = int(rng.choice(np.asarray(adm)))
    env = LocalEnv(inst, x0)
    max_err = 0.0
    for _ in range(n_moves):
        i = int(rng.integers(env.N))
        if rng.random() < 0.7:
            cand, d = env.delta_moves(i)
            if not len(d):
                continue
            k = int(rng.integers(len(d)))
            gain, j = float(d[k]), int(cand[k])
            env.apply_move(i, j)
        else:
            pr, d = env.delta_swaps(i)
            if not len(d):
                continue
            k = int(rng.integers(len(d)))
            if not np.isfinite(d[k]):
                continue
            gain, j = float(d[k]), int(pr[k])
            env.apply_swap(i, j)
        f_true = evaluate(env.x, inst)
        max_err = max(max_err, abs((env.f + gain) - f_true))
        env.f = f_true
    return max_err


def _memetic_run_loop(solver, refine_fn, refine_every, iters):
    """Цикл поколений GA.run + локальное уточнение каждые refine_every
    поколений"""
    P = solver.init_pop()
    mu = solver.mu
    F, viol = solver.fitness(P, mu)
    T = iters + 1
    hist_best = np.empty(T)
    hist_mean = np.empty(T)
    hist_std = np.empty(T)
    hist_mu = np.empty(T)
    k0 = int(np.argmax(F))
    best_x = P[k0].copy()
    best_f = float(evaluate(best_x, solver.inst))
    hist_best[0] = best_f
    hist_mean[0], hist_std[0], hist_mu[0] = F.mean(), F.std(), mu
    conv_gen = -1
    stagnation = 0
    for t in range(iters):
        elite_idx = np.argpartition(-F, solver.elitism_n)[:solver.elitism_n]
        elites = P[elite_idx].copy()
        cand = solver.rng.integers(0, solver.pop, size=(solver.pop, 3))
        winners = cand[np.arange(solver.pop), np.argmax(F[cand], axis=1)]
        parents = P[winners]
        parents = parents[solver.rng.permutation(solver.pop)]
        children = parents.copy()
        for k in range(0, solver.pop - 1, 2):
            if solver.rng.random() < solver.pc:
                children[k] = solver.crossover(parents[k], parents[k + 1])
                children[k + 1] = solver.crossover(parents[k + 1], parents[k])
        children = solver.mutate(children)
        if solver.repair_on:
            children = solver.repair(children)
        n_el = min(solver.elitism_n, solver.pop)
        if solver.memory and n_el < solver.pop:
            slots = solver.rng.permutation(np.arange(n_el, solver.pop))
            slots = slots[:min(solver.memory, solver.pop - n_el)]
            for slot, (_, c_) in zip(slots.tolist(), solver.pool):
                children[slot] = c_.copy()
        if n_el:
            children[:n_el] = elites[:n_el]
        P = children
        F, viol = solver.fitness(P, mu)
        if refine_fn is not None and refine_every > 0 \
                and (t + 1) % refine_every == 0:
            x_ref = refine_fn(best_x.copy())
            if x_ref is not None and np.asarray(x_ref).shape[0] == solver.N:
                f_ref = float(evaluate(x_ref, solver.inst))
                if f_ref > best_f:
                    best_f = f_ref
                    best_x = np.asarray(x_ref, dtype=int).copy()
                    slot = (int(solver.rng.integers(n_el, solver.pop))
                            if solver.pop > n_el else int(np.argmin(F)))
                    P[slot] = best_x.copy()
                    F, viol = solver.fitness(P, mu)
        k = int(np.argmax(F))
        f_eval = float(evaluate(P[k], solver.inst))
        if f_eval > best_f:
            best_f, best_x = f_eval, P[k].copy()
        hist_best[t + 1] = best_f
        hist_mean[t + 1] = F.mean()
        hist_std[t + 1] = F.std()
        hist_mu[t + 1] = mu
        if conv_gen < 0 and abs(hist_best[t]) > 1e-12:
            if hist_best[t + 1] - hist_best[t] < 0.01 * abs(hist_best[t]):
                conv_gen = t + 1
        if solver.adaptive:
            solver.mu = (min(solver.mu * 1.1, solver.mu_max) if (viol > 0).any()
                         else max(solver.mu / 1.1, solver.mu_min))
            mu = solver.mu
        if solver.memory:
            if viol[k] == 0 and (len(solver.pool) < solver.memory
                                 or f_eval > solver.pool[-1][0]):
                solver.pool.append((f_eval, P[k].copy()))
                solver.pool.sort(key=lambda z: -z[0])
                del solver.pool[solver.memory:]
        if solver.self_adapt:
            if hist_best[t + 1] - hist_best[t] < 1e-9:
                stagnation += 1
            else:
                stagnation = 0
            if stagnation >= 20:
                solver.pm = min(solver.pm * 1.2, 0.5)
                stagnation = 0
    if refine_fn is not None and refine_every > 0 and iters % refine_every != 0:
        x_ref = refine_fn(best_x.copy())
        if x_ref is not None and np.asarray(x_ref).shape[0] == solver.N:
            f_ref = float(evaluate(x_ref, solver.inst))
            if f_ref > best_f:
                best_f = f_ref
                best_x = np.asarray(x_ref, dtype=int).copy()
    return (best_x, best_f, hist_best, hist_mean, hist_std, hist_mu,
            int((viol == 0).sum()), conv_gen)


def memetic_attempt(inst, refine_fn, seed, iters=1000, refine_every=100,
                    pop=60, pm=0.01, pc=0.6):
    """Memetic-прогон"""
    try:
        import lab3_ga as ga
    except Exception as exc:
        print(f"memetic: lab3_ga недоступен ({exc}) - схема пропущена")
        return None, "lab3_ga недоступен"

    base_cls = getattr(ga, "GA", None)
    if refine_every > 0 and base_cls is not None and all(
            hasattr(base_cls, m) for m in ("fitness", "crossover", "mutate",
                                           "init_pop", "repair")):
        try:
            solver = base_cls(inst, pop=pop, pm=pm, pc=pc,
                              rng=np.random.default_rng(seed))
        except TypeError:
            solver = base_cls(inst, rng=np.random.default_rng(seed))
        try:
            res = _memetic_run_loop(solver, refine_fn, refine_every, iters)
        except Exception as exc:
            print(f"memetic: ошибка прогона {base_cls.__name__} + уточнение: {exc}")
            return None, "ошибка прогона"
        return res, f"каждые {refine_every} поколений (встроено)"

    classes = [c for c in vars(ga).values()
               if isinstance(c, type) and hasattr(c, "run")
               and getattr(c, "__module__", "") == "lab3_ga"]
    for cls in classes:
        solver = None
        for ctor_kwargs in ({"seed": seed}, {"rng": np.random.default_rng(seed)}, {}):
            try:
                solver = cls(inst, pop=pop, pm=pm, pc=pc, **ctor_kwargs) \
                    if _accepts(cls.__init__, ("pop", "pm", "pc")) \
                    else cls(inst, **ctor_kwargs)
                break
            except TypeError:
                continue
            except Exception as exc:
                print(f"memetic: {cls.__name__} не удалось создать ({exc})")
        if solver is None:
            continue
        try:
            sig = inspect.signature(solver.run)
            params = sig.parameters
        except (TypeError, ValueError):
            params = {}
        kw = {}
        if "iters" in params:
            kw["iters"] = iters
        elif "gens" in params:
            kw["gens"] = iters
        mode = "уточнение в конце"
        if refine_every > 0:
            print(f"  {cls.__name__}.run не принимает local_refine - "
                  f"режим 'уточнение только в конце'")
        if "local_refine" in params and refine_fn is not None:
            kw["local_refine"] = refine_fn
            if "refine_every" in params:
                kw["refine_every"] = refine_every
            mode = f"каждые {refine_every} поколений (встроено)"
        try:
            res = solver.run(**kw)
        except Exception as exc:
            print(f"memetic: ошибка прогона {cls.__name__}: {exc}")
            return None, "ошибка прогона"
        if "local_refine" not in params:
            x = extract_best(res)
            if x is not None and np.asarray(x).shape[0] == inst.n_owners:
                x_ref = refine_fn(np.asarray(x, dtype=int))
                if x_ref is not None:
                    return np.asarray(x_ref, dtype=int), mode
        return res, mode
    print("memetic: в lab3_ga не найден класс с run - схема пропущена")
    return None, "нет класса с run"


def _accepts(func, names):
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return any(n in params for n in names) or any(
        p.kind == p.VAR_KEYWORD for p in params.values())


def extract_best(res):
    if res is None:
        return None
    if isinstance(res, np.ndarray):
        return res
    if isinstance(res, tuple):
        for r in res:
            if isinstance(r, np.ndarray) and r.ndim == 1 and r.dtype.kind in "iu":
                return r
        return None
    if isinstance(res, dict):
        for key in ("best_x", "x", "solution"):
            if key in res:
                return np.asarray(res[key])
    return None


def ga_baseline_summary(params_tag="pm=0.01,pc=0.6"):
    """Метрики обычного ГА (3A-2)"""
    p = os.path.join(RESULTS, "lab3_experiments.csv")
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            all_rows = list(csv.DictReader(fh))
    except Exception:
        return None
    rws = [r for r in all_rows if str(r.get("exp", "")).strip() == "3A-2"]
    if not rws:
        return None
    tag = None
    if params_tag is not None:
        same = [r for r in rws
                if str(r.get("params", "")).strip() == params_tag]
        if same:
            rws, tag = same, params_tag
        else:
            tag = "(все конфигурации 3A-2)"

    def col(rows, key):
        vals = []
        for r in rows:
            try:
                vals.append(float(str(r[key]).replace(",", ".")))
            except (KeyError, ValueError, TypeError):
                pass
        return np.array(vals) if vals else None

    f = col(rws, "f_oracle")
    t = col(rws, "time_s")
    if f is None or len(f) == 0:
        return None
    s = float(f.std(ddof=1)) if len(f) > 1 else 0.0
    return (float(f.mean()), s, float(t.mean()) if t is not None else None,
            len(f), tag if tag is not None else "3A-2")


def plot_results(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sources = []
    for r in rows:
        if r["source"] not in sources:
            sources.append(r["source"])
    fig, axes = plt.subplots(1, len(sources),
                             figsize=(5.5 * len(sources), 5), squeeze=False)
    for ax, src in zip(axes[0], sources):
        rs = [r for r in rows if r["source"] == src]
        base = ["жадный", "первый лучший", "стохастический"]
        present = [m for m in base if any(r["mechanism"] == m for r in rs)]
        if not present:
            present = list(dict.fromkeys(r["mechanism"] for r in rs))
        best_after = [max(r["f_after"] for r in rs if r["mechanism"] == m)
                      for m in present]
        if len(present) > 1 and src.startswith("memetic") \
                and max(best_after) - min(best_after) < 1e-6:
            present, best_after = ["все механизмы"], [max(best_after)]
        xs = np.arange(len(present))
        f0 = rs[0]["f_before"]
        if f0 is not None:
            ax.bar([0], [f0], color="#999999", label="до уточнения")
            ax.bar(xs + 1, best_after, color="#1f77b4",
                   label="после (лучший из прогонов)")
            ticks, names = [0] + list(xs + 1), ["исходное"] + present
        else:
            ax.bar(xs, best_after, color="#1f77b4", label="лучший результат")
            ticks, names = list(xs), present
        ax.set_xticks(ticks)
        ax.set_xticklabels(names, rotation=15, fontsize=8)
        ax.set_title(src, fontsize=9)
        ax.set_ylabel("f")
        for cont in ax.containers:
            for rect in cont:
                h = rect.get_height()
                if h and np.isfinite(h):
                    ax.text(rect.get_x() + rect.get_width() / 2, h, f"{h:.2f}",
                            ha="center", va="bottom" if h >= 0 else "top",
                            fontsize=7)
        heights = [rect.get_height() for cont in ax.containers for rect in cont
                   if np.isfinite(rect.get_height())]
        if not heights:
            continue
        ymax, ymin = max(heights), min(0.0, min(heights))
        top = ymax * 1.10 if ymax > 0 else 0.0
        ax.set_ylim(ymin, top)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"график: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="мастер-seed")
    ap.add_argument("--fast", action="store_true",
                    help="сокращённый прогон: 1 запуск каждого механизма, без memetic")
    ap.add_argument("--trunc", action="store_true",
                    help="усеченный фонд: решение берётся из "
                         "results/lab2_best_trunc.npy (запустите сначала "
                         "python lab2_meta.py --trunc); "
                         "результаты - с суффиксом _trunc")
    args = ap.parse_args()
    MASTER_SEED = args.seed
    suffix = "_trunc" if args.trunc else ""
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        print(f"ОШИБКА: файл инстанса не найден: {DATA_PATH}")
        return
    try:
        inst = load_instance(DATA_PATH)
    except TypeError:
        print("ВНИМАНИЕ: load_instance() не принял путь")
        inst = load_instance()

    max_err = verify_deltas(inst)
    print(f"verify_deltas (полный фонд, случайный старт, 300 ходов): "
          f"max_err = {max_err:.2e}")
    if max_err > 1e-6:
        print("  ВНИМАНИЕ: дельты расходятся с evaluate - модель штрафов в "
              "qopt.fitness отличается от предполагаемой")

    inst_t = None
    if args.trunc:
        if make_truncated is not None:
            try:
                inst_t = make_truncated(inst)
            except Exception as exc:
                print(f"ВНИМАНИЕ: make_truncated не удалось: {exc}")
            else:
                err_t = verify_deltas(inst_t)
                print(f"verify_deltas (усечённый фонд): max_err = {err_t:.2e}")
        else:
            print("ВНИМАНИЕ: make_truncated недоступен - усечённый режим пропущен")

    n_first = 5 if not args.fast else 1
    n_stoch = 5 if not args.fast else 1

    sources = []
    if args.trunc:
        p2 = os.path.join(RESULTS, "lab2_best_trunc.npy")
        inst2 = inst_t
        label2 = "лаб. 2 (усечённый фонд)"
        if inst2 is not None and os.path.exists(p2):
            sources.append((label2, np.load(p2), inst2))
        else:
            print("лаб. 2: нет results/lab2_best_trunc.npy или "
                  "make_truncated - источник пропущен")
    else:
        p2 = os.path.join(RESULTS, "lab2_best.npy")
        if os.path.exists(p2):
            sources.append(("лаб. 2 (полный фонд)", np.load(p2), inst))
        else:
            print("лаб. 2: нет results/lab2_best.npy - запустите сначала "
                  "python lab2_meta.py; источник лаб. 2 пропущен")
    if not args.trunc:
        p3 = os.path.join(RESULTS, "lab3_best.npy")
        if os.path.exists(p3):
            sources.append(("лаб. 3 (полный фонд)", np.load(p3), inst))
        else:
            print("лаб. 3: нет results/lab3_best.npy - источник пропущен")
        sources.append(("memetic (ГА + локальный поиск)", None, inst))

    rows = []
    best_by_src = {}

    for label, x0, use in sources:
        if x0 is None:
            continue
        if np.asarray(x0).shape[0] != use.n_owners:
            print(f"{label}: размер решения не совпадает с фондом - источник пропущен")
            continue
        o0 = oracle(x0, use)
        print(f"\n{label}: f_исходное = {o0['f']:.2f}, нарушений {o0['violations']}")
        plan = [("жадный", 1), ("первый лучший", n_first), ("стохастический", n_stoch)]
        src_best = (-np.inf, None, None, None)
        for mech, n_runs in plan:
            for run in range(n_runs):
                f0, o1, n_imp, worse, x1, dt = refine(x0, use, mech,
                                                      MASTER_SEED + run)
                rows.append({"source": label, "mechanism": mech, "run": run,
                             "f_before": round(f0, 4),
                             "f_after": round(o1["f"], 4),
                             "gain": round(o1["f"] - f0, 4),
                             "satisfied_before": o0["satisfied_wishes"],
                             "satisfied_after": o1["satisfied_wishes"],
                             "area_before_m2": round(o0["area_over_m2"], 2),
                             "area_after_m2": round(o1["area_over_m2"], 2),
                             "violations_after": o1["violations"],
                             "worse": worse, "improvements": n_imp,
                             "refine_calls": None, "refine_time_s": None,
                             "refine_mode": None, "time_s": round(dt, 2)})
                print(f"  {mech:<15} f {f0:8.2f} -> {o1['f']:8.2f} "
                      f"(прирост {o1['f'] - f0:+6.2f}, улучшений {n_imp}, "
                      f"нарушений {o1['violations']}, {dt:.1f} с)")
                if o1["f"] > src_best[0]:
                    src_best = (o1["f"], x1, mech, run)
        if src_best[1] is not None:
            best_by_src[label] = src_best

    for label, (f_best, x_best, mech, run) in best_by_src.items():
        name = "lab5_refined_lab2" if label.startswith("лаб. 2") else "lab5_refined_lab3"
        np.save(os.path.join(RESULTS, f"{name}{suffix}.npy"), x_best)
        print(f"лучший прогон {label}: {mech} (run {run}), f = {f_best:.2f} "
              f"-> results/{name}{suffix}.npy")

    if not args.fast and not args.trunc:
        mem_label = "memetic (ГА + локальный поиск)"
        ME_BASE = dict(iters=1000, pop=60, pm=0.01, pc=0.6)
        use = inst
        modes = (("уточнение в конце", dict(ME_BASE, refine_every=0)),
                 ("каждые 100 поколений", dict(ME_BASE, refine_every=100)))
        mode_stats = []
        for mode_label, ME in modes:
            mem_mech = f"ГА + {mode_label}"
            mem_f, mem_t, mem_v = [], [], []
            best_x_mem, best_f_mem = None, -np.inf
            print(f"\n{mem_label}: режим «{mode_label}», {ME}, "
                  f"seed {MASTER_SEED}..{MASTER_SEED + 4}")
            for run, seed in enumerate(range(MASTER_SEED, MASTER_SEED + 5)):
                stats = {"calls": 0, "impr": 0, "t": 0.0, "worse": 0}

                def refine_fn(xx, seed=seed):
                    f0, o1, n_imp, worse, x1, dt = refine(xx, use, "первый лучший",
                                                          seed)
                    stats["calls"] += 1
                    stats["impr"] += n_imp
                    stats["t"] += dt
                    stats["worse"] += worse
                    return x1

                t0_mem = time.perf_counter()
                res, mode = memetic_attempt(use, refine_fn, seed, **ME)
                t_mem = time.perf_counter() - t0_mem
                x_mem = extract_best(res)
                if x_mem is None or x_mem.shape[0] != use.n_owners:
                    print(f"  seed {seed}: memetic не дал решения ({mode}) - "
                          f"прогон пропущен")
                    continue
                o_mem = oracle(x_mem, use)
                f_mem_, viol = o_mem["f"], o_mem["violations"]
                mem_f.append(f_mem_)
                mem_t.append(t_mem)
                mem_v.append(viol)
                if f_mem_ > best_f_mem:
                    best_f_mem, best_x_mem = f_mem_, x_mem
                rows.append({"source": mem_label, "mechanism": mem_mech, "run": run,
                             "f_before": None, "f_after": round(f_mem_, 4), "gain": None,
                             "satisfied_before": None,
                             "satisfied_after": o_mem["satisfied_wishes"],
                             "area_before_m2": None,
                             "area_after_m2": round(o_mem["area_over_m2"], 2),
                             "violations_after": viol, "worse": stats["worse"],
                             "improvements": stats["impr"],
                             "refine_calls": stats["calls"],
                             "refine_time_s": round(stats["t"], 2),
                             "refine_mode": mode, "time_s": round(t_mem, 2)})
                print(f"  seed {seed}: f = {f_mem_:8.2f}, нарушений {viol}, "
                      f"{t_mem:5.1f} с (уточнение {stats['t']:.1f} с, "
                      f"улучшений {stats['impr']}, вызовов {stats['calls']}, "
                      f"ухудшений {stats['worse']})")
            if mem_f:
                np.save(os.path.join(RESULTS, f"lab5_memetic_best_r{ME['refine_every']}.npy"),
                        best_x_mem)
                std_f = float(np.std(mem_f, ddof=1)) if len(mem_f) > 1 else 0.0
                print(f"\nmemetic ({mode_label}): среднее f = {np.mean(mem_f):.2f} "
                      f"(+/- {std_f:.2f}), min {min(mem_f):.2f}, max {max(mem_f):.2f}, "
                      f"нарушений всего {sum(mem_v)}")
                print(f"memetic ({mode_label}): среднее время = {np.mean(mem_t):.1f} "
                      f"с/прогон, суммарно {sum(mem_t):.0f} с "
                      f"(~{sum(mem_t) / 60:.0f} мин)")
                mode_stats.append((mode_label, float(np.mean(mem_f)), std_f,
                                   float(np.mean(mem_t))))
        if mode_stats:
            base = ga_baseline_summary("pm=0.01,pc=0.6")
            print("сравнение (полный фонд):")
            if base:
                m, s, t, n, tag = base
                tt = f", ~{t:.1f} с/прогон" if t is not None else ""
                print(f"  обычный ГА 3A-2 [{tag}]: среднее f_oracle {m:.1f} "
                      f"(+/- {s:.2f}) по {n} прогонам{tt} (lab3_experiments.csv)")
            else:
                print("  обычный ГА 3A-2: нет results/lab3_experiments.csv или строк "
                      "с exp=3A-2 - запустите python lab3_ga.py")
            for mode_label, mf, ms, mt in mode_stats:
                print(f"  memetic ({mode_label})    среднее {mf:.1f} (+/- {ms:.2f}), "
                      f"{mt:.1f} с/прогон")

    if not rows:
        print("\nОШИБКА: нет ни одной строки результатов - CSV и график не записаны")
        return
    fieldnames = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(os.path.join(RESULTS, f"lab5_local{suffix}.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nрезультаты: results/lab5_local{suffix}.csv")

    summary = {}
    for r in rows:
        key = (r["source"], r["mechanism"])
        summary.setdefault(key, {"f": [], "area": [], "worse": 0, "n": 0})
        summary[key]["f"].append(r["f_after"])
        if r["area_after_m2"] is not None:
            summary[key]["area"].append(r["area_after_m2"])
        summary[key]["worse"] += r.get("worse") or 0
        summary[key]["n"] += 1
    print("\nсводка (среднее ± ст.откл. f_after, лучший, откл. от квот, доля ухудшений):")
    for (srcl, mech), d in sorted(summary.items(), key=lambda kv: -max(kv[1]["f"])):
        f_ = np.array(d["f"], dtype=float)
        line = (f"  {srcl:<36} {mech:<26} "
                f"{f_.mean():8.2f} ± {f_.std(ddof=1) if len(f_) > 1 else 0.0:5.2f}"
                f"   best {f_.max():8.2f}")
        if d["area"]:
            ar = np.array(d["area"], dtype=float)
            line += f"   откл.квот {ar.mean():7.1f} м2"
        line += f"   ухудшений {d['worse']}/{d['n']}"
        print(line)

    plot_results(rows, os.path.join(PLOTS, f"lab5_comparison{suffix}.png"))


if __name__ == "__main__":
    main()
