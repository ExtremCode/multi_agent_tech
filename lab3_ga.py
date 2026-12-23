import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from qopt import load_instance, oracle, run_greedy, evaluate

RESULTS, PLOTS = "results", "plots"
MASTER_SEED = 42


def check_penalty_scale(inst):
    g_max = 2.0 * float(inst.V0.max())
    avg_area = float(inst.areas.mean())
    pen_q = float(inst.penalty_quota) * avg_area
    for name, pen in (("penalty_quota", pen_q), ("penalty_dup", inst.penalty_dup)):
        assert pen > g_max, (
            f"{name}={pen:.2f} (в единицах выигрыша одной квартиры) не превышает "
            f"максимальный выигрыш одного изменения ({g_max:.2f})")
    return g_max


class GA:
    def __init__(self, inst, pop=60, pm=0.05, pc=0.9, elitism_pct=1.0,
                 memory=0, rng=None, self_adapt=False, adaptive_pen=False,
                 repair=True):
        self.inst = inst
        self.N, self.M, self.I = inst.n_owners, inst.n_flats, inst.n_inst
        self.pop = pop
        self.pm = pm
        self.pm0 = pm
        self.pc = pc
        self.self_adapt = self_adapt
        self.adaptive = adaptive_pen
        self.repair_on = repair
        self.mu = 1.0
        self.mu_min, self.mu_max = 1.0, 10.0
        self.elitism_n = (max(1, int(elitism_pct * pop / 100 + 0.5))
                          if elitism_pct > 0 else 0)
        self.memory = memory
        self.rng = rng
        self.adm_max = max(len(a) for a in inst.admissible)
        self.adm = np.full((self.N, self.adm_max), -1, dtype=int)
        for i, a in enumerate(inst.admissible):
            self.adm[i, :len(a)] = a
        self.adm_len = np.array([len(a) for a in inst.admissible])
        self.adm_py = [self.adm[i, :self.adm_len[i]].tolist()
                       for i in range(self.N)]
        self.inst_of_py = np.asarray(inst.inst_of).tolist()
        self.quota_py = np.asarray(self.inst.quota_flats).tolist()
        self.inst_of = inst.inst_of
        self.pool = []
        self._arange = np.arange(self.N)
        self._buildings = np.asarray(inst.buildings)
        self._areas = np.asarray(inst.areas, dtype=float)
        rooms = getattr(inst, "rooms", getattr(inst, "room_of", None))
        self.rooms = np.asarray(rooms) if rooms is not None else None
        self._n_rooms = (int(self.rooms.max()) + 1
                         if self.rooms is not None else 0)
        self._INF_HOUSE = 10**6

    def init_pop(self):
        P = np.full((self.pop, self.N), -1, dtype=int)
        for k in range(self.pop):
            used = np.zeros(self.M, dtype=bool)
            n_i = np.zeros(self.I, dtype=int)
            order = self.rng.permutation(self.N)
            for i in order:
                L = self.adm_len[i]
                if L == 0:
                    continue
                flats = self.adm[i, :L]
                g = self.inst_of[i]
                ok = (~used[flats]) & (n_i[g] < self.inst.quota_flats[g])
                if not ok.any():
                    continue
                a = int(flats[ok][self.rng.integers(int(ok.sum()))])
                P[k, i] = a
                used[a] = True
                n_i[g] += 1
        return P

    def fitness(self, P, mu=1.0):
        n = P.shape[0]
        mask = P >= 0
        idx = np.where(mask, P, 0)
        score = (self.inst.V0[self._arange[None, :], idx] * mask).sum(axis=1)

        k_flat, i_flat = np.nonzero(mask)
        flat_ids = P[k_flat, i_flat]

        combined_flat = k_flat * self.M + flat_ids
        counts_flat = np.bincount(combined_flat, minlength=n * self.M).reshape(n, self.M)
        dups = np.maximum(0, counts_flat - 1).sum(axis=1)

        combined_inst = k_flat * self.I + self.inst_of[i_flat]
        w = self._areas[flat_ids]
        spent_area = np.bincount(combined_inst, weights=w,
                                 minlength=n * self.I).reshape(n, self.I)
        over_area = np.maximum(0, spent_area - self.inst.quota_area[None, :]).sum(axis=1)
        over_flats = np.maximum(
            0, np.bincount(combined_inst, minlength=n * self.I)
            .reshape(n, self.I) - self.inst.quota_flats[None, :]).sum(axis=1)

        viol = over_flats + dups + (spent_area > self.inst.quota_area[None, :] + 1e-9).sum(axis=1)
        Fs = score - mu * (self.inst.penalty_quota * over_area
                           + self.inst.penalty_dup * dups)
        return Fs, viol

    def viol_split(self, P):
        n = P.shape[0]
        mask = P >= 0
        k_flat, i_flat = np.nonzero(mask)
        flat_ids = P[k_flat, i_flat]

        counts_flat = np.bincount(k_flat * self.M + flat_ids,
                                  minlength=n * self.M).reshape(n, self.M)
        dups = np.maximum(0, counts_flat - 1).sum(axis=1)

        counts_inst = np.bincount(k_flat * self.I + self.inst_of[i_flat],
                                  minlength=n * self.I).reshape(n, self.I)
        over = np.maximum(0, counts_inst - self.inst.quota_flats[None, :]).sum(axis=1)
        return over, dups

    def crossover(self, p1, p2):
        key = np.where(p1 < 0, self.M + 1, p1)
        order = np.argsort(key, kind="stable")

        sp1 = p1[order]
        flats = np.where(sp1 < 0, 0, sp1)
        if self.rooms is not None:
            grp = np.where(sp1 < 0, self._INF_HOUSE,
                           self._buildings[flats] * self._n_rooms + self.rooms[flats])
            diff = grp[1:] != grp[:-1]
        else:
            houses = np.where(sp1 < 0, self._INF_HOUSE, self._buildings[flats])
            diff = houses[1:] != houses[:-1]

        half = len(order) // 2
        idx = np.flatnonzero(diff)
        if idx.size:
            cut = int(idx[np.argmin(np.abs(idx - (half - 1)))] + 1)
        else:
            cut = half

        child = p1.copy()
        child[order[cut:]] = p2[order[cut:]]
        return child

    def mutate(self, P):
        P = P.copy()
        pop, N = P.shape
        for k in range(pop):
            if self.rng.random() >= self.pm:
                continue
            cand = np.flatnonzero(self.adm_len > 0)
            if cand.size == 0:
                continue
            i = int(cand[self.rng.integers(cand.size)])
            cur = P[k, i]
            cands = [a for a in self.adm_py[i] if a != cur]
            if not cands:
                continue
            P[k, i] = cands[self.rng.integers(len(cands))]
        return P

    def repair(self, P):
        n = P.shape[0]
        mask = P >= 0
        k_flat, i_flat = np.nonzero(mask)
        flat_ids = P[k_flat, i_flat]

        counts_flat = np.bincount(k_flat * self.M + flat_ids,
                                  minlength=n * self.M).reshape(n, self.M)
        has_dups = (counts_flat > 1).any(axis=1)

        counts_inst = np.bincount(k_flat * self.I + self.inst_of[i_flat],
                                  minlength=n * self.I).reshape(n, self.I)
        has_over = (counts_inst > self.inst.quota_flats[None, :]).any(axis=1)

        w = self._areas[flat_ids]
        spent_area = np.bincount(k_flat * self.I + self.inst_of[i_flat],
                                 weights=w, minlength=n * self.I).reshape(n, self.I)
        has_over |= (spent_area > self.inst.quota_area[None, :] + 1e-9).any(axis=1)

        for k in np.flatnonzero(has_dups | has_over):
            self._repair_row(P[k])
        return P

    def _repair_row(self, row):
        m_idx = np.flatnonzero(row >= 0)
        if m_idx.size == 0:
            return
        cnt = np.bincount(row[m_idx], minlength=self.M).tolist()

        dup_flats = [j for j, c in enumerate(cnt) if c > 1]
        if dup_flats:
            vals_sorted = row[m_idx]
            order = np.argsort(vals_sorted, kind="stable")
            sv = vals_sorted[order]
            starts = np.searchsorted(sv, dup_flats)
            ends = np.searchsorted(sv, dup_flats, side="right")
            adm_len = self.adm_len
            for s, e, j in zip(starts.tolist(), ends.tolist(), dup_flats):
                holders = m_idx[order][s:e]
                if holders.size > 1:
                    hv = self.inst.V0[holders, j]
                    holders = holders[np.argsort(-hv, kind="stable")]
                for i in holders[1:].tolist():
                    L = int(adm_len[i])
                    if L == 0:
                        row[i] = -1
                        cnt[j] -= 1
                        continue
                    free = [a for a in self.adm_py[i] if cnt[a] == 0]
                    if free:
                        a = int(free[self.rng.integers(len(free))])
                        row[i] = a
                        cnt[a] += 1
                        cnt[j] -= 1
                    else:
                        row[i] = -1
                        cnt[j] -= 1

        m2 = np.flatnonzero(row >= 0)
        if m2.size == 0:
            return
        n_i = [0] * self.I
        spent = [0.0] * self.I
        for i in m2.tolist():
            g = self.inst_of_py[i]
            n_i[g] += 1
            spent[g] += float(self._areas[row[i]])
        for g in range(self.I):
            holders = [i for i in m2.tolist()
                       if row[i] >= 0 and self.inst_of_py[i] == g]
            over = n_i[g] - self.quota_py[g]
            if over > 0:
                drop = self.rng.choice(np.array(holders, dtype=int),
                                       size=over, replace=False)
                for i in drop.tolist():
                    spent[g] -= float(self._areas[row[i]])
                    cnt[row[i]] -= 1
                    row[i] = -1
                    n_i[g] -= 1
                holders = [i for i in holders if i not in set(drop.tolist())]
            while spent[g] > float(self.inst.quota_area[g]) + 1e-9 and holders:
                vals = [float(self.inst.V0[i, row[i]]) for i in holders]
                worst = holders[int(np.argmin(vals))]
                spent[g] -= float(self._areas[row[worst]])
                cnt[row[worst]] -= 1
                row[worst] = -1
                holders.remove(worst)
                n_i[g] -= 1

    def run(self, iters=1000):
        P = self.init_pop()
        mu = self.mu
        F, viol = self.fitness(P, mu)
        T = iters + 1
        hist_best = np.empty(T)
        hist_mean = np.empty(T)
        hist_std = np.empty(T)
        hist_mu = np.empty(T)
        k0 = int(np.argmax(F))
        best_x = P[k0].copy()
        best_f = float(evaluate(best_x, self.inst))
        hist_best[0] = best_f
        hist_mean[0], hist_std[0], hist_mu[0] = F.mean(), F.std(), mu
        conv_gen = -1
        stagnation = 0
        for t in range(iters):
            elite_idx = np.argpartition(-F, self.elitism_n)[:self.elitism_n]
            elites = P[elite_idx].copy()
            cand = self.rng.integers(0, self.pop, size=(self.pop, 3))
            winners = cand[np.arange(self.pop), np.argmax(F[cand], axis=1)]
            parents = P[winners]
            parents = parents[self.rng.permutation(self.pop)]
            children = parents.copy()
            for k in range(0, self.pop - 1, 2):
                if self.rng.random() < self.pc:
                    children[k] = self.crossover(parents[k], parents[k + 1])
                    children[k + 1] = self.crossover(parents[k + 1], parents[k])
            children = self.mutate(children)
            if self.repair_on:
                children = self.repair(children)
            n_el = min(self.elitism_n, self.pop)
            if self.memory and n_el < self.pop:
                slots = self.rng.permutation(np.arange(n_el, self.pop))
                slots = slots[:min(self.memory, self.pop - n_el)]
                for slot, (_, c_) in zip(slots.tolist(), self.pool):
                    children[slot] = c_.copy()
            if n_el:
                children[:n_el] = elites[:n_el]
            P = children
            F, viol = self.fitness(P, mu)
            k = int(np.argmax(F))
            f_eval = float(evaluate(P[k], self.inst))
            if f_eval > best_f:
                best_f, best_x = f_eval, P[k].copy()
            hist_best[t + 1] = best_f
            hist_mean[t + 1] = F.mean()
            hist_std[t + 1] = F.std()
            hist_mu[t + 1] = mu
            if conv_gen < 0 and abs(hist_best[t]) > 1e-12:
                if hist_best[t + 1] - hist_best[t] < 0.01 * abs(hist_best[t]):
                    conv_gen = t + 1
            if self.adaptive:
                self.mu = (min(self.mu * 1.1, self.mu_max) if (viol > 0).any()
                           else max(self.mu / 1.1, self.mu_min))
                mu = self.mu
            if self.memory:
                if viol[k] == 0 and (len(self.pool) < self.memory
                                     or f_eval > self.pool[-1][0]):
                    self.pool.append((f_eval, P[k].copy()))
                    self.pool.sort(key=lambda z: -z[0])
                    del self.pool[self.memory:]
            if self.self_adapt:
                if hist_best[t + 1] - hist_best[t] < 1e-9:
                    stagnation += 1
                else:
                    stagnation = 0
                if stagnation >= 20:
                    self.pm = min(self.pm * 1.2, 0.5)
                    stagnation = 0
        return (best_x, best_f, hist_best, hist_mean, hist_std, hist_mu,
                int((viol == 0).sum()), conv_gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="мастер-seed")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    master_seed = args.seed if args.seed is not None else MASTER_SEED
    runs = 3 if args.fast else 5
    iters = 150 if args.fast else 1000

    inst = load_instance()
    check_penalty_scale(inst)
    xg = run_greedy(inst)
    og = oracle(xg, inst)
    print(f"жадный (базовая линия): f={og['f']:.1f}, уд. хотелок {og['satisfied_wishes']}, "
          f"нарушений {og['violations']}")

    experiments = {
        "3A-1": [dict(pop=p) for p in (30, 60, 120, 240)],
        "3A-2": [dict(pm=pm, pc=pc) for pm in (0.01, 0.05, 0.15) for pc in (0.6, 0.9)],
        "3A-3": [dict(elitism_pct=e) for e in (0.0, 1.0, 5.0)],
        "3A-4": [dict(memory=m) for m in (0, 10)],
        "3A-5": [dict(self_adapt=s) for s in (False, True)],
        "3A-6": [dict(adaptive_pen=False), dict(adaptive_pen=True),
                 dict(adaptive_pen=True, repair=False)],
        "3A-7": [dict(repair=False), dict(repair=True)],
    }
    base = dict(pop=60, pm=0.05, pc=0.9, elitism_pct=1.0, memory=0,
                self_adapt=False, adaptive_pen=False, repair=True)

    rows, curves = [], {}
    best_x_all, best_f_all = None, -np.inf
    t_all = time.process_time()
    for exp, variants in experiments.items():
        t_exp = time.process_time()
        for v in variants:
            params = dict(base)
            params.update(v)
            tag = ",".join(f"{k}={v_}" for k, v_ in v.items())
            for r in range(runs):
                seed = master_seed + r
                ga = GA(inst, pop=params["pop"], pm=params["pm"], pc=params["pc"],
                        elitism_pct=params["elitism_pct"], memory=params["memory"],
                        self_adapt=params["self_adapt"],
                        adaptive_pen=params["adaptive_pen"],
                        repair=params["repair"],
                        rng=np.random.default_rng(seed))
                t0 = time.process_time()
                xb, bf, hb, hm, hs, hmu, vfinal, conv = ga.run(iters=iters)
                dt = time.process_time() - t0
                f_or = float(evaluate(xb, inst))
                if f_or > best_f_all:
                    best_f_all, best_x_all = f_or, xb.copy()
                over_b, dups_b = ga.viol_split(xb[None, :])
                nq, nd = int(over_b[0]), int(dups_b[0])
                o = oracle(xb, inst)
                rows.append({"exp": exp, "params": tag, "run": r, "seed": seed,
                             "best_f": round(bf, 2), "f_oracle": round(f_or, 2),
                             "satisfied": o["satisfied_wishes"],
                             "violations": o["violations"],
                             "viol_quota": nq, "viol_dups": nd,
                             "area_over_m2": round(o["area_over_m2"], 2),
                             "valid_final": vfinal,
                             "conv_gen": conv,
                             "mu_final": round(ga.mu, 3),
                             "pm_final": round(ga.pm, 4),
                             "time_s": round(dt, 2)})
                print(f"  [{exp} {tag}] прогон {r + 1}/{runs}: "
                      f"f_oracle={f_or:.2f}, наруш. квоты={nq}, повторы={nd}, "
                      f"сходимость={conv}, время {dt:.1f} с")
                curves.setdefault((exp, tag), []).append((hb, hm, hs, hmu))
        print(f"завершен эксперимент {exp} "
              f"({time.process_time() - t_exp:.1f} с, суммарно "
              f"{time.process_time() - t_all:.1f} с)")

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)
    cols = ["exp", "params", "run", "seed", "best_f", "f_oracle", "satisfied",
            "violations", "viol_quota", "viol_dups", "area_over_m2",
            "valid_final", "conv_gen", "mu_final", "pm_final", "time_s"]
    with open(os.path.join(RESULTS, "lab3_experiments.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"суммарное время всех прогонов: {time.process_time() - t_all:.1f} с")

    if best_x_all is not None:
        np.save(os.path.join(RESULTS, "lab3_best.npy"), best_x_all)
        print(f"лучшая хромосома сохранена: f_oracle = {best_f_all:.2f}")

    print(f"\n{'эксп.':<6}{'параметры':<32}{'среднее f':>11}{'ст.откл':>9}"
          f"{'наруш.':>8}{'допуст.':>8}{'откл.м2':>9}{'сход.,пок':>10}{'время,с':>10}")
    summary = {}
    for r_ in rows:
        summary.setdefault((r_["exp"], r_["params"]), []).append(r_)
    for (exp, params), rs in summary.items():
        fs = np.array([r_["f_oracle"] for r_ in rs])
        ts = np.array([r_["time_s"] for r_ in rs])
        ar = np.array([r_["area_over_m2"] for r_ in rs])
        cg = [r_["conv_gen"] for r_ in rs if r_["conv_gen"] > 0]
        conv_str = str(int(np.median(cg))) if cg else "-"
        print(f"{exp:<6}{params:<32}{fs.mean():>11.1f}{fs.std():>9.1f}"
              f"{int(np.median([r_['violations'] for r_ in rs])):>8}"
              f"{int(np.median([r_['valid_final'] for r_ in rs])):>8}"
              f"{ar.mean():>9.1f}"
              f"{conv_str:>10}"
              f"{ts.mean():>10.1f}")

    mean_f = {k: float(np.mean([r_["f_oracle"] for r_ in rs]))
              for k, rs in summary.items()}
    (b_exp, b_params), b_mean = max(mean_f.items(), key=lambda kv: kv[1])
    print(f"жадный (базовая линия):       f={og['f']:.1f}")
    print(f"лучшая конфигурация (по среднему за {runs} прогонов): "
          f"exp={b_exp}, params={b_params}, среднее f_oracle={b_mean:.1f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        exp_show = ["3A-1"]
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
        x = np.arange(iters + 1)
        for (e, tag), rr in curves.items():
            if e not in exp_show:
                continue
            HB = np.array([q[0] for q in rr])
            HM = np.array([q[1] for q in rr])
            HS = np.array([q[2] for q in rr])
            for AX, H, ttl in ((axes[0], HB, "лучшая особь (best-so-far)"),
                               (axes[1], HM, "средняя по популяции"),
                               (axes[2], HS, "разнообразие: ст. откл. f")):
                m_, s_ = H.mean(axis=0), H.std(axis=0)
                ci = 1.96 * s_ / np.sqrt(max(len(rr), 1))
                AX.plot(x, m_, lw=1.8, label=tag)
                AX.fill_between(x, m_ - ci, m_ + ci, alpha=0.18)
                AX.set_title(ttl)
                AX.set_xlabel("поколения, шт.")
        axes[0].set_ylabel("f, усл. ед.")
        axes[1].set_ylabel("f, усл. ед.")
        axes[2].set_ylabel("ст. откл. f, усл. ед.")
        for ax in axes[:2]:
            ax.axhline(og["f"], ls="--", color="k", lw=1.2,
                       label=f"жадный: {og['f']:.1f}")
        for ax in axes:
            ax.legend(fontsize=7)
        fig.suptitle(
            f"ЛР3: эксп. {exp_show[0]}, runs={runs}, "
            f"iters={iters}, seed={master_seed}..{master_seed + runs - 1}"
        )
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS, "lab3_ga_curves.png"), dpi=150)
        print("график: plots/lab3_ga_curves.png")

        fig2, ax2 = plt.subplots(figsize=(7, 4))
        for (e, tag), rr in curves.items():
            if e != "3A-6":
                continue
            MU = np.array([q[3] for q in rr])
            ax2.plot(x, MU.mean(axis=0), lw=1.8, label=tag)
        ax2.set_xlabel("поколения, шт.")
        ax2.set_ylabel("множитель штрафа mu")
        ax2.set_title("3A-6: адаптивный штраф")
        ax2.legend(fontsize=8)
        fig2.tight_layout()
        fig2.savefig(os.path.join(PLOTS, "lab3_mu.png"), dpi=150)
        print("график: plots/lab3_mu.png")
    except Exception as e:
        print(f"(график не построен: {e})")


if __name__ == "__main__":
    main()
