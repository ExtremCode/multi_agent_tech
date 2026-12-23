"""Генератор данных"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np

from .config import load_config

STATUS_NAMES = ("доктор наук", "кандидат", "директор", "сотрудник")


@dataclass
class GeneratedData:
    config: dict
    fund: list
    institutions: list
    owners: list
    meta: dict


def cell_id(building: int, floor: int, column: int) -> int:
    return (building - 1) * 55 + (floor - 2) * 5 + (column - 1)


def cell_area(btype: str, col: int, cfg: dict) -> float:
    f = cfg["fund"]
    area = (f["area_ordinary"] if btype == "ordinary" else f["area_elite"])[col - 1]
    if f["corner_upgrade"] and btype == "elite" and col == 1:
        area = 140
    return float(area)


def rooms_for(btype: str, col: int, cfg: dict) -> int:
    if cfg["fund"]["corner_upgrade"] and btype == "elite" and col == 1:
        return 4
    return int(cfg["fund"]["rooms_columns"][col - 1])


def full_fund_cells(cfg: dict) -> list:
    """Все ячейки полного фонда"""
    f = cfg["fund"]
    floor_min = f["floors_technical"] + 1
    cells = []
    for b in range(1, f["buildings_total"] + 1):
        btype = "ordinary" if b <= f["ordinary_buildings"] else "elite"
        for floor in range(floor_min, f["floors"] + 1):
            for col in range(1, f["columns"] + 1):
                cells.append({
                    "a": cell_id(b, floor, col),
                    "building": b,
                    "type": btype,
                    "floor": floor,
                    "column": col,
                    "rooms": rooms_for(btype, col, cfg),
                    "area": cell_area(btype, col, cfg),
                })
    cells.sort(key=lambda c: c["a"])
    return cells


def build_fund(cfg: dict) -> list:
    cells = full_fund_cells(cfg)
    R = cfg["fund"]["total_area"]
    if not cfg["fund"].get("part_of_fund", False):
        assert sum(c["area"] for c in cells) <= R, "полный фонд превышает R"
        return cells
    fund, total = [], 0.0
    for c in cells:
        if total + c["area"] <= R:
            fund.append(c)
            total += c["area"]
        else:
            break
    return fund


def _allocate(total: int, props: np.ndarray) -> np.ndarray:
    """Детерминированное распределение total по пропорциям (метод крупнейших остатков)"""
    raw = total * np.asarray(props, dtype=float)
    counts = np.floor(raw).astype(int)
    rem = total - int(counts.sum())
    for k in np.argsort(-(raw - counts))[:rem]:
        counts[k] += 1
    out = []
    for k, n in enumerate(counts):
        out.extend([k] * int(n))
    return np.array(out, dtype=int)


def build_institutions(cfg: dict, rng: np.random.Generator) -> list:
    """Число научных ставок институтов"""
    q = cfg["quotas"]
    I = q["institutions"]
    m = rng.uniform(q["m_min"], q["m_max"], size=I)
    return [{"id": i, "m": float(m[i])} for i in range(I)]


def assign_quotas(cfg: dict, insts: list, fund: list) -> None:
    """Квоты института пропорционально числу научных ставок"""
    R = cfg["fund"]["total_area"]
    avg = sum(c["area"] for c in fund) / len(fund)
    m_total = sum(t["m"] for t in insts)
    for t in insts:
        t["quota_area"] = float(R * t["m"] / m_total)
        t["quota_flats"] = int(math.ceil(t["quota_area"] / avg))


def _fund_max_floor(fund: list) -> dict:
    max_floor = {}
    for c in fund:
        b = c["building"]
        if c["floor"] > max_floor.get(b, 0):
            max_floor[b] = c["floor"]
    return max_floor


def build_owners(
        cfg: dict, rng: np.random.Generator, n_inst: int, m: np.ndarray,
        fund: list | None = None,
) -> list:
    o = cfg["owners"]
    f = cfg["fund"]
    N = o["count"]
    inst_of = _allocate(N, m / m.sum())
    status = rng.choice(len(o["status_mix"]), size=N, p=o["status_mix"])
    weights = np.array(o["status_weights"], dtype=float)[status]
    assert len(o["status_mix"]) == len(o["status_weights"]) == len(STATUS_NAMES), \
        "status_mix/status_weights должны идти в порядке STATUS_NAMES"
    target = np.array(o["rooms_dist"], dtype=float) / sum(o["rooms_dist"])
    rooms_w = rng.choice((1, 2, 3), size=N, p=target)
    any_floor = rng.random(N) < o["p_any_floor"]
    prior_b = rng.random(N) < o["p_priority_buildings"]
    if fund is None:
        max_floor = {b: f["floors"] for b in range(1, f["buildings_total"] + 1)}
    else:
        max_floor = _fund_max_floor(fund)
    fmin, fmax = o["floor_range_min"], o["floor_range_max"]
    top = max(max_floor.values())
    w_len = rng.integers(fmin, fmax + 1, size=N)
    lo = rng.integers(fmin, np.maximum(fmin + 1, top - w_len + 2), size=N)
    hi = lo + w_len - 1
    present = sorted(max_floor)
    n_prior = min(o["n_priority_buildings"], len(present))
    owners = []
    for i in range(N):
        if prior_b[i]:
            allowed = sorted(int(b) for b in rng.choice(present, size=n_prior, replace=False))
        else:
            allowed = list(range(1, f["buildings_total"] + 1))
        caps = [max_floor[b] for b in allowed if b in max_floor]
        cap = min(caps) if caps else top
        if any_floor[i]:
            w_lo, w_hi = fmin, cap
        else:
            w_hi = min(int(hi[i]), cap)
            w_lo = max(fmin, min(int(lo[i]), w_hi - 1))
        owners.append({
            "id": i,
            "institute": int(inst_of[i]),
            "status": STATUS_NAMES[status[i]],
            "weight": float(weights[i]),
            "rooms_wanted": int(rooms_w[i]),
            "floors_wish": {
                "any": bool(any_floor[i]),
                "lo": int(w_lo) if not any_floor[i] else fmin,
                "hi": int(w_hi),
            },
            "allowed_buildings": allowed,
        })
    return owners


def generate_data(cfg: dict | None = None, seed: int | None = None) -> GeneratedData:
    if cfg is None:
        cfg = load_config()
    if seed is None:
        seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    fund = build_fund(cfg)
    o = cfg["owners"]
    r_lo = min(c["rooms"] for c in fund)
    r_hi = max(c["rooms"] for c in fund)
    assert r_lo >= o["min_rooms"] and r_hi <= o["max_rooms"], \
        f"комнатность фонда [{r_lo}, {r_hi}] вне [{o['min_rooms']}, {o['max_rooms']}]"
    insts = build_institutions(cfg, rng)
    owners = build_owners(cfg, rng, len(insts), np.array([t["m"] for t in insts]), fund=fund)
    assign_quotas(cfg, insts, fund)
    return GeneratedData(config=cfg, fund=fund, institutions=insts,
                         owners=owners, meta={"seed": int(seed), "version": 5})


def save_json(data: GeneratedData, path: str) -> str:
    payload = {
        "config": data.config,
        "fund": data.fund,
        "institutions": data.institutions,
        "owners": data.owners,
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    h = hashlib.sha256(blob).hexdigest()
    payload["meta"] = dict(data.meta)
    payload["meta"]["sha256_content"] = h
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    return h


def sha256_of_file(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()
