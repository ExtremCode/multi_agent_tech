import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from qopt import load_instance, oracle
from qopt.greedy import run_greedy

RESULTS = "results"
AUCTIONS = ("english", "dutch", "sealed_first", "vickrey")
STEP_FRAC = 0.05

CSV_COLS = ["method", "seed", "assigned", "satisfied_wishes", "score",
            "f", "quota_over_flats", "quota_violating_inst", "duplicate_flats",
            "hard_violations", "area_over_m2", "violations", "paid_priority",
            "revenue", "rounds", "messages", "time_s"]


def _bids(cand, flat, inst, spent):
    """Ставки кандидатов"""
    over = np.maximum(0.0, spent[inst.inst_of[cand]] + inst.areas[flat]
                      - inst.quota_area[inst.inst_of[cand]])
    return inst.V0[cand, flat] - inst.lambda_ins * over


def _eligible(inst, x, flat):
    idx = np.flatnonzero((x < 0) & inst.adm_bool[:, flat])
    if idx.size == 0:
        return idx
    assigned = x >= 0
    n_i = np.bincount(inst.inst_of[assigned], minlength=inst.n_inst)
    ok = n_i[inst.inst_of[idx]] < inst.quota_flats[inst.inst_of[idx]]
    return idx[ok]


def _english(cand, vals):
    """Английский аукцион: цена = tick * r, без накопления float-дрейфа"""
    vmax = float(vals.max())
    tick = STEP_FRAC * max(vmax, 0.0)
    if not tick > 0:
        return -1, 0.0, 1, int(cand.size)
    mask = np.ones(cand.size, dtype=bool)
    r, m = 0, 0
    prev = mask.copy()
    for _ in range(100000):
        if int(mask.sum()) <= 1:
            break
        r += 1
        prev = mask.copy()
        mask = mask & (vals >= tick * r)
        m += int(mask.sum())
    if int(mask.sum()) == 1:
        w = int(np.flatnonzero(mask)[0])
        price = min(max(tick * r, 0.0), float(vals[w]))
    else:
        sub = np.flatnonzero(prev)
        w = int(sub[int(np.argmax(vals[sub]))])
        price = min(max(tick * (r - 1), 0.0), float(vals[w]))
    return int(cand[w]), price, r, m


def _dutch(cand, vals):
    """Голландский аукцион: цена снижается до первого принятия"""
    vmax = float(vals.max())
    if not vmax > 0:
        return -1, 0.0, 1, int(cand.size)
    tick = max(STEP_FRAC * vmax, 1e-9)
    r, m = 0, 0
    p = vmax + tick
    for _ in range(100000):
        p -= tick
        r += 1
        m += int(cand.size)
        acc = np.flatnonzero(vals >= p - 1e-12)
        if acc.size > 0:
            w = int(acc[int(np.argmax(vals[acc]))])
            return int(cand[w]), max(p, 0.0), r, m
    w = int(np.argmax(vals))
    return int(cand[w]), 0.0, r, m


def run_auction(inst, kind, seed, detail=False):
    """Один прогон аукциона

    'english' - повышение цены,
    'dutch' - понижение цены до первого принятия,
    'sealed_first' - скрытые ставки, победитель платит свою ставку,
    'vickrey' - победа по первой ставке, оплата по второй.
    Единственный кандидат: все методы назначают его ставку.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(inst.n_flats)
    x = np.full(inst.n_owners, -1, dtype=int)
    spent = np.zeros(inst.n_inst, dtype=float)
    rounds = messages = 0
    revenue = 0.0
    log_rounds = []
    for flat in order:
        cand = _eligible(inst, x, flat)
        if cand.size == 0:
            continue
        vals = _bids(cand, flat, inst, spent)
        if float(vals.max()) <= 0:
            continue
        if cand.size == 1:
            winner, price, r, m = int(cand[0]), max(float(vals[0]), 0.0), 1, 1
        elif kind == "english":
            winner, price, r, m = _english(cand, vals)
        elif kind == "dutch":
            winner, price, r, m = _dutch(cand, vals)
        elif kind == "sealed_first":
            r, m = 1, int(cand.size)
            winner = int(cand[int(np.argmax(vals))])
            price = max(float(vals.max()), 0.0)
        else:
            r, m = 1, int(cand.size)
            winner = int(cand[int(np.argmax(vals))])
            price = max(float(np.sort(vals)[-2]), 0.0)
        if winner < 0:
            continue
        x[winner] = flat
        spent[inst.inst_of[winner]] += inst.areas[flat]
        rounds += r
        messages += m
        revenue += float(price)
        if detail:
            log_rounds.append({"method": kind, "seed": seed, "flat": int(flat),
                               "n_candidates": int(cand.size),
                               "winner": int(winner), "price": round(price, 3),
                               "revenue": round(revenue, 3)})
    return x, rounds, messages, log_rounds, revenue


def _greedy_revenue(x, inst):
    """Выручка жадного"""
    spent = np.zeros(inst.n_inst)
    rev = 0.0
    owners = np.flatnonzero(x >= 0)
    for o in owners[np.argsort(inst.cell_ids[x[owners]])]:
        flat = int(x[o])
        over = max(0.0, spent[inst.inst_of[o]] + inst.areas[flat]
                   - inst.quota_area[inst.inst_of[o]])
        rev += max(0.0, float(inst.V0[o, flat] - inst.lambda_ins * over))
        spent[inst.inst_of[o]] += inst.areas[flat]
    return rev


def _paid_priority(x, inst):
    return float(np.sum(inst.weight[x >= 0]))


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["method"], []).append(r)
    MAX_COLS = {"hard_violations", "quota_over_flats", "quota_violating_inst",
                "duplicate_flats", "violations"}
    NUM_COLS = [c for c in CSV_COLS if c not in ("method", "seed")]
    out = []
    for method, rs in sorted(groups.items()):
        item = {"method": method, "n": len(rs)}
        for c in NUM_COLS:
            vs = [float(r[c]) for r in rs]
            if c in MAX_COLS:
                item[c] = f"{max(vs):g}"
            elif len(vs) > 1:
                mu, sd = float(np.mean(vs)), float(np.std(vs, ddof=1))
                item[c] = f"{mu:.2f} ± {sd:.2f}"
            else:
                item[c] = f"{vs[0]:.2f}"
        out.append(item)
    return out, NUM_COLS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="мастер-seed")
    ap.add_argument("--seeds", type=int, default=3, help="число прогонов на метод")
    args = ap.parse_args()

    inst = load_instance()
    rows = []
    log = {"note": "журнал раундов пишется только для первого seed",
           "seeds": args.seeds, "rounds": []}

    for k in range(args.seeds):
        seed = args.seed + k
        for kind in AUCTIONS:
            t0 = time.perf_counter()
            x, rounds, messages, lr, revenue = run_auction(
                inst, kind, seed, detail=(k == 0))
            m = oracle(x, inst)
            m.update({"method": kind, "seed": seed,
                      "rounds": rounds, "messages": messages,
                      "revenue": round(revenue, 4),
                      "time_s": round(time.perf_counter() - t0, 4)})
            if "paid_priority" not in m:
                m["paid_priority"] = _paid_priority(x, inst)
            rows.append({c: m.get(c, "") for c in CSV_COLS})
            log["rounds"].extend(lr)

    t0 = time.perf_counter()
    xg = run_greedy(inst)
    mg = oracle(xg, inst)
    mg.update({"method": "greedy", "seed": args.seed,
               "rounds": 0, "messages": 0,
               "revenue": round(_greedy_revenue(xg, inst), 4),
               "time_s": round(time.perf_counter() - t0, 4)})
    if "paid_priority" not in mg:
        mg["paid_priority"] = _paid_priority(xg, inst)
    rows.append({c: mg.get(c, "") for c in CSV_COLS})

    os.makedirs(RESULTS, exist_ok=True)
    csv_path = os.path.join(RESULTS, "lab1_auction.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)

    summary, num_cols = summarize(rows)
    sum_path = os.path.join(RESULTS, "lab1_auction_summary.csv")
    with open(sum_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "n"] + num_cols)
        w.writeheader()
        w.writerows(summary)

    log_path = os.path.join(RESULTS, "lab1_log.json")
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(log, fh, ensure_ascii=False, indent=1)

    print(f"=== Лаб. 1: аукционы (сиды {args.seed}..{args.seed + args.seeds - 1}) ===")
    head = f"{'method':<13}{'n':>3}  " + "".join(f"{c[:11]:>13}" for c in num_cols)
    print(head)
    for it in summary:
        print(f"{it['method']:<13}{it['n']:>3}  "
              + "".join(f"{str(it[c])[:13]:>13}" for c in num_cols))
    print(f"\nCSV:   {csv_path}\nсводка: {sum_path}\nжурнал: {log_path}")


if __name__ == "__main__":
    main()
