import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from qopt.config import load_config
from qopt.generate import generate_data, save_json, sha256_of_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--seed", type=int, default=None,
        help="мастер-seed"
    )
    ap.add_argument("--out", default=os.path.join("data", "var2.json"))
    args = ap.parse_args()

    cfg = load_config()
    data = generate_data(cfg, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_json(data, args.out)
    print(f"вариант: {cfg['variant']} (R = {cfg['fund']['total_area']} м2, "
          f"угловой столбец: {'да' if cfg['fund']['corner_upgrade'] else 'нет'}, "
          f"институтов: {cfg['quotas']['institutions']}, часть фонда)")
    print(f"ячеек в фонде: {len(data.fund)}")
    print(f"суммарная площадь: {sum(c['area'] for c in data.fund)}"
          f" м2 (R = {cfg['fund']['total_area']})"
    )
    print(f"владельцев: {len(data.owners)}")
    print(f"институтов: {len(data.institutions)} "
          f"(квоты, квартир: {[t['quota_flats'] for t in data.institutions]})")
    print(f"sha256 файла data/var2.json: {sha256_of_file(args.out)}")
    print(f"файл: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
