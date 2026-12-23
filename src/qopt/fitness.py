"""Целевая функция с штрафами и оракул (проверка допустимости)"""
from __future__ import annotations

import numpy as np

from .instance import Instance


def evaluate(x: np.ndarray, inst: Instance, penalty_adm: float = 0.0) -> float:
    """Скалярная целевая функция (максимизируется)"""
    assigned = x >= 0
    if not assigned.any():
        return 0.0
    score = float(inst.V0[assigned, x[assigned]].sum())
    spent = np.zeros(inst.n_inst)
    np.add.at(spent, inst.inst_of[assigned], inst.areas[x[assigned]])
    over_area = float(np.maximum(0, spent - inst.quota_area).sum())
    cnt = np.bincount(x[assigned], minlength=inst.n_flats)
    dups = float(np.maximum(0, cnt - 1).sum())
    adm_bad = float((~inst.adm_bool[assigned, x[assigned]]).sum())
    return (score - inst.penalty_quota * over_area
            - inst.penalty_dup * dups - penalty_adm * adm_bad)


def score_only(x: np.ndarray, inst: Instance) -> float:
    """Сумма приоритетов без штрафов (для сравнения методов)"""
    assigned = x >= 0
    if not assigned.any():
        return 0.0
    return float(inst.V0[assigned, x[assigned]].sum())


def oracle(x: np.ndarray, inst: Instance, penalty_adm: float = 0.0) -> dict:
    """Проверка решения: нарушения (квоты, дубликаты) и удовлетворённые хотелки"""
    assigned = x >= 0
    n_assigned = int(assigned.sum())
    if n_assigned:
        n_i = np.bincount(inst.inst_of[assigned], minlength=inst.n_inst)
        cnt = np.bincount(x[assigned], minlength=inst.n_flats)
    else:
        n_i = np.zeros(inst.n_inst, int)
        cnt = np.zeros(inst.n_flats, int)
    over_i = np.maximum(0, n_i - inst.quota_flats)
    dup_flats = int(np.maximum(0, cnt - 1).sum())
    idx = np.flatnonzero(assigned)
    a = x[idx]
    rooms_ok = (inst.rooms[a] == inst.rooms_wanted[idx])
    floor_ok = ((inst.floors[a] >= inst.floor_lo[idx]) &
                (inst.floors[a] <= inst.floor_hi[idx])) | inst.floor_any[idx]
    satisfied = int(rooms_ok.sum() + floor_ok.sum())

    if n_assigned:
        adm_ok = inst.adm_bool[idx, a]
    else:
        adm_ok = np.ones(0, dtype=bool)
    hard_viol = int((~adm_ok).sum())

    spent = spent_area_of_inst(inst, x)
    area_over = float(np.maximum(0.0, spent - inst.quota_area).sum())

    flats_viol = n_i > inst.quota_flats
    area_viol = spent > inst.quota_area + 1e-9

    return {
        "assigned": n_assigned,
        "satisfied_wishes": satisfied,
        "score": score_only(x, inst),
        "f": evaluate(x, inst, penalty_adm),
        "quota_over_flats": int(over_i.sum()),
        "quota_violating_inst": int(flats_viol.sum()),
        "duplicate_flats": dup_flats,
        "hard_violations": hard_viol,
        "area_over_m2": area_over,
        "area_violating_inst": int(area_viol.sum()),
        "violations": int((flats_viol | area_viol).sum()) + dup_flats + hard_viol,
    }


def spent_area_of_inst(inst: Instance, x: np.ndarray) -> np.ndarray:
    """Израсходованная площадь каждого института (для страха перерасхода в ставке)"""
    assigned = x >= 0
    spent = np.zeros(inst.n_inst)
    if assigned.any():
        np.add.at(spent, inst.inst_of[assigned], inst.areas[x[assigned]])
    return spent


def bid_value(i: int, flat: int, inst: Instance, spent: np.ndarray) -> float:
    """Ставка"""
    insurance = inst.lambda_ins * max(0.0, spent[inst.inst_of[i]] + inst.areas[flat]
                                      - inst.quota_area[inst.inst_of[i]])
    return float(inst.V0[i, flat] - insurance)
