import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from qopt import load_instance, load_config
from qopt import sha256_of_file


R = 15000.0

inst = load_instance()
M, N, I = inst.n_flats, inst.n_owners, inst.n_inst
areas = np.asarray(inst.areas, dtype=float)
S = float(areas.sum())
s_bar = S / M
n_owners_i = np.bincount(inst.inst_of, minlength=I)
q_area = np.asarray(inst.quota_area, dtype=float)
q_flats = np.asarray(inst.quota_flats, dtype=int)
commission = np.array([math.ceil(q_area[t] / s_bar) for t in range(I)])
fund = load_config()["fund"]

print("=== Проверка генерации (вариант 2, seed 42) ===")
print(f"Владельцев N                 = {N}")
print(f"Институтов I                 = {I}")
print(f"Ячеек полного фонда          = {7 * (fund["floors"] - fund["floors_technical"]) * 5}")
print(f"Число квартир в розыгрыше M  = {M}")
print(f"Площадь фонда S = Sum s(a)   = {S:.0f} м2  (R = {R:.0f}, "
      f"недобор {R - S:.0f} м2 < s_min = {areas.min():.0f})")
print(f"Средняя площадь s            = {s_bar:.2f} м2")
print(f"Сумма квот Sum q_i           = {q_area.sum():.0f} м2 = {q_area.sum() / R:.3f}*R")
print(f"Сумма комиссий Sum[q_i/s]    = {int(commission.sum())} квартир")
print(f"Sum квот в ячейках (q_flats) = {int(q_flats.sum())} квартир")
print()
print(f"{'инст':>4}{'владельцев':>12}{'q_i, м2':>10}{'[q_i/s]':>10}{'q_flats':>9}")
for t in range(I):
    print(f"{t:>4}{n_owners_i[t]:>12}{q_area[t]:>10.0f}{commission[t]:>10}{q_flats[t]:>9}")
print()

ok = True
def check(name, cond, detail):
    global ok
    print(("OK  " if cond else "FAIL") + f" {name}: {detail}")
    ok = ok and cond

s_min = float(areas.min())
check("Проверка sha256", 
      sha256_of_file("data/var2.json") == "6c321227472d28f9af06cd8fae3e7fa921ce701f81c93b86ff2680caaca41cee",
      f"искомый хэш {sha256_of_file('data/var2.json')}")
check("S >= R - s_min (недобор меньше минимальной квартиры)",
      S >= R - s_min + 1e-6, f"S = {S:.0f}, R - s_min = {R - s_min:.0f}")
check("S <= R (строгий кап лимита)", S <= R + 1e-6, f"S = {S:.0f}")
check("Sum q_flats <= N (квоты не превосходят числа владельцев)",
      int(q_flats.sum()) <= N + 1e-9,
      f"Sum q_flats = {int(q_flats.sum())}, N = {N}: каждый институт может набрать свою квоту")
check("Sum комиссий > M (дефицит фонда)", commission.sum() > M,
      f"{int(commission.sum())} > {M}: часть владельцев без квартиры по построению")
print("\nитог:", "все проверки пройдены" if ok else "ЕСТЬ НАРУШЕНИЯ")
