import subprocess
import sys
import time

SCRIPTS = [
    "generate_data.py",
    "lab1_auction.py",
    "lab2_meta.py",
    "lab3_ga.py",
    "lab4_swarm.py",
    "lab5_local.py",
    "lab6_hyper.py",
]


def run_all() -> None:
    for script in SCRIPTS:
        start = time.monotonic()
        print(f"=== Запуск: {script} ===", flush=True)

        result = subprocess.run(
            ["uv", "run", "python", script],
            check=False,
        )

        elapsed = time.monotonic() - start
        print(f"=== Готово за {elapsed:.1f} с ===", flush=True)

        if result.returncode != 0:
            sys.exit(f"Скрипт {script} завершился с кодом {result.returncode}")


if __name__ == "__main__":
    run_all()
