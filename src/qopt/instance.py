"""Экземпляр задачи: фонд, владельцы, квоты; матрицы ценности и допустимости"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "var2.json")


@dataclass
class Instance:
    areas: np.ndarray # площади квартир
    rooms: np.ndarray # число комнат
    buildings: np.ndarray # номер дома
    floors: np.ndarray # этаж
    columns: np.ndarray # столбец (для нумерации/отчёта)
    cell_ids: np.ndarray # номер ячейки полного фонда a
    inst_of: np.ndarray # институт владельца
    weight: np.ndarray # вес статуса владельца
    rooms_wanted: np.ndarray
    floor_lo: np.ndarray # нижняя граница этажа (или 2 при «любой»)
    floor_hi: np.ndarray
    floor_any: np.ndarray
    bld_allowed: np.ndarray # допустимые дома
    adm_bool: np.ndarray # жёсткая допустимость квартиры
    admissible: list # индексы допустимых квартир
    quota_area: np.ndarray # квота института, площадь
    quota_flats: np.ndarray # квота института, квартир
    inst_weight: np.ndarray # веса институтов m_i
    lambda_ins: float # лямбда страха перерасхода (в ставке)
    penalty_quota: float
    penalty_dup: float
    match_floor_penalty: float # штраф за "не тот этаж"
    V0: np.ndarray = None

    @property
    def n_owners(self) -> int:
        return self.inst_of.shape[0]

    @property
    def n_flats(self) -> int:
        return self.areas.shape[0]

    @property
    def n_inst(self) -> int:
        return self.quota_area.shape[0]


def build_instance(payload: dict) -> Instance:
    """Собирает матрицы из JSON-набора данных"""
    cfg = payload["config"]
    fund = payload["fund"]
    owners = payload["owners"]
    insts = payload["institutions"]
    ev = cfg["evaluation"]

    M, N = len(fund), len(owners)
    areas = np.array([c["area"] for c in fund], dtype=float)
    rooms = np.array([c["rooms"] for c in fund], dtype=int)
    blds = np.array([c["building"] for c in fund], dtype=int)
    flrs = np.array([c["floor"] for c in fund], dtype=int)
    cols = np.array([c["column"] for c in fund], dtype=int)
    cids = np.array([c["a"] for c in fund], dtype=int)

    inst_of = np.array([o["institute"] for o in owners], dtype=int)
    weight = np.array([o["weight"] for o in owners], dtype=float)
    rooms_w = np.array([o["rooms_wanted"] for o in owners], dtype=int)
    floor_any = np.array([o["floors_wish"]["any"] for o in owners], dtype=bool)
    floor_lo = np.array([o["floors_wish"]["lo"] for o in owners], dtype=int)
    floor_hi = np.array([o["floors_wish"]["hi"] for o in owners], dtype=int)

    bld_allowed = np.zeros((N, M), dtype=bool)
    for i, o in enumerate(owners):
        bld_allowed[i] = np.isin(blds, np.array(o["allowed_buildings"], dtype=int))

    rooms_ok = rooms[None, :] == rooms_w[:, None]
    adm_bool = bld_allowed & rooms_ok

    fp = float(ev.get("match_floor_penalty", 0.5))
    floor_ok = (flrs[None, :] >= floor_lo[:, None]) & (flrs[None, :] <= floor_hi[:, None])
    floor_ok |= floor_any[:, None]
    match = np.where(floor_ok, 1.0, fp)
    V0 = weight[:, None] * match

    admissible = [np.flatnonzero(adm_bool[i]) for i in range(N)]

    quota_area = np.array([t["quota_area"] for t in insts], dtype=float)
    quota_flats = np.array([t["quota_flats"] for t in insts], dtype=int)
    inst_weight = np.array([t["m"] for t in insts], dtype=float)

    inst_ = Instance(
        areas=areas, rooms=rooms, buildings=blds, floors=flrs, columns=cols,
        cell_ids=cids, inst_of=inst_of, weight=weight, rooms_wanted=rooms_w,
        floor_lo=floor_lo, floor_hi=floor_hi, floor_any=floor_any,
        bld_allowed=bld_allowed, adm_bool=adm_bool, admissible=admissible,
        quota_area=quota_area, quota_flats=quota_flats, inst_weight=inst_weight,
        lambda_ins=float(ev["lambda"]), penalty_quota=float(ev["penalty_quota"]),
        penalty_dup=float(ev["penalty_dup"]), match_floor_penalty=fp, V0=V0,
    )
    return sort_owners_by_status(inst_)


def sort_owners_by_status(inst: Instance) -> Instance:
    """Фиксированный порядок владельцев по статусу: выше вес - выше позиция"""
    order = np.argsort(-inst.weight, kind="stable")
    if np.array_equal(order, np.arange(inst.n_owners)):
        return inst
    return Instance(
        areas=inst.areas, rooms=inst.rooms, buildings=inst.buildings,
        floors=inst.floors, columns=inst.columns, cell_ids=inst.cell_ids,
        inst_of=inst.inst_of[order], weight=inst.weight[order],
        rooms_wanted=inst.rooms_wanted[order],
        floor_lo=inst.floor_lo[order], floor_hi=inst.floor_hi[order],
        floor_any=inst.floor_any[order],
        bld_allowed=inst.bld_allowed[order], adm_bool=inst.adm_bool[order],
        admissible=[inst.admissible[i] for i in order.tolist()],
        quota_area=inst.quota_area, quota_flats=inst.quota_flats,
        inst_weight=inst.inst_weight,
        lambda_ins=inst.lambda_ins, penalty_quota=inst.penalty_quota,
        penalty_dup=inst.penalty_dup,
        match_floor_penalty=inst.match_floor_penalty,
        V0=inst.V0[order],
    )


def load_instance(path: str|None = None) -> Instance:
    path = path or DATA_PATH
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return build_instance(payload)


def truncate_instance(inst: Instance, buildings=(1, 2, 4), n_inst: int = 5) -> Instance:
    """Усечённый фонд"""
    mask_f = np.isin(inst.buildings, np.asarray(buildings, dtype=int))
    idx_f = np.flatnonzero(mask_f)
    areas = inst.areas[idx_f]
    rooms = inst.rooms[idx_f]
    blds = inst.buildings[idx_f]
    flrs = inst.floors[idx_f]
    cols = inst.columns[idx_f]
    cids = inst.cell_ids[idx_f]

    mask_o = inst.inst_of < n_inst
    idx_o = np.flatnonzero(mask_o)
    inst_of = inst.inst_of[idx_o]
    weight = inst.weight[idx_o]
    rooms_w = inst.rooms_wanted[idx_o]
    floor_lo = inst.floor_lo[idx_o]
    floor_hi = inst.floor_hi[idx_o]
    floor_any = inst.floor_any[idx_o]

    M, N = len(idx_f), len(idx_o)
    bld_allowed = inst.bld_allowed[idx_o][:, idx_f]
    rooms_ok = rooms[None, :] == rooms_w[:, None]
    adm_bool = bld_allowed & rooms_ok
    floor_ok = (flrs[None, :] >= floor_lo[:, None]) & (flrs[None, :] <= floor_hi[:, None])
    floor_ok |= floor_any[:, None]
    match = np.where(floor_ok, 1.0, inst.match_floor_penalty)
    V0 = weight[:, None] * match
    admissible = [np.flatnonzero(adm_bool[i]) for i in range(N)]

    n_i = np.bincount(inst_of, minlength=n_inst)
    area_t = float(areas.sum())
    quota_area = area_t * n_i / n_i.sum()
    avg = area_t / M
    quota_flats = np.array([math.ceil(qa / avg) for qa in quota_area], dtype=int)

    return Instance(
        areas=areas, rooms=rooms, buildings=blds, floors=flrs, columns=cols,
        cell_ids=cids, inst_of=inst_of, weight=weight, rooms_wanted=rooms_w,
        floor_lo=floor_lo, floor_hi=floor_hi, floor_any=floor_any,
        bld_allowed=bld_allowed, adm_bool=adm_bool, admissible=admissible,
        quota_area=quota_area, quota_flats=quota_flats,
        inst_weight=inst.inst_weight[:n_inst].copy(),
        lambda_ins=inst.lambda_ins, penalty_quota=inst.penalty_quota,
        penalty_dup=inst.penalty_dup, match_floor_penalty=inst.match_floor_penalty,
        V0=V0,
    )
