"""Жадное назначение по приоритету и его параметрическое ядро"""
from __future__ import annotations

import numpy as np

from .instance import Instance


def greedy_theta(inst: Instance, lam: float = np.inf, mu: float = np.inf,
                 s: float = 1.0) -> np.ndarray:
    """Жадное назначение с множителями свёртки theta=(lam, mu, s)"""
    N, M, I = inst.n_owners, inst.n_flats, inst.n_inst
    x = np.full(N, -1, dtype=int)
    used = np.zeros(M, dtype=bool)
    n_i = np.zeros(I, dtype=int)
    spent = np.zeros(I)
    adm_free = inst.adm_bool.copy()
    dead = np.zeros(N, dtype=bool)

    while True:
        cand = np.flatnonzero((x < 0) & ~dead)
        if cand.size == 0:
            break
        ok = n_i[inst.inst_of[cand]] < inst.quota_flats[inst.inst_of[cand]]
        cand = cand[ok]
        if cand.size == 0:
            break
        cnt_adm = adm_free[cand].sum(axis=1)
        order = np.lexsort((cnt_adm, -s * inst.weight[cand]))
        i = int(cand[order[0]])
        inst_id = inst.inst_of[i]
        fr = np.flatnonzero(~used)
        if fr.size == 0:
            break
        d_area = (np.maximum(0.0, spent[inst_id] + inst.areas[fr]
                             - inst.quota_area[inst_id])
                  - np.maximum(0.0, spent[inst_id] - inst.quota_area[inst_id]))
        not_adm = (~inst.adm_bool[i, fr]).astype(float)
        q_pen = np.where(d_area > 0.0, lam, 0.0)
        a_pen = np.where(not_adm > 0.0, mu, 0.0)
        gain = s * inst.V0[i, fr] - inst.penalty_quota * q_pen * d_area - a_pen
        b = int(np.argmax(gain))
        if not np.isfinite(gain[b]) or gain[b] <= 0.0:
            dead[i] = True
            continue
        a = int(fr[b])
        x[i] = a
        used[a] = True
        adm_free[:, a] = False
        n_i[inst_id] += 1
        spent[inst_id] += inst.areas[a]
    return x


def run_greedy(inst: Instance) -> np.ndarray:
    """Жадный решатель: жёсткий предел параметрического ядра"""
    return greedy_theta(inst, lam=np.inf, mu=np.inf, s=1.0)
