# Лабораторные работы 1–6, трек А, вариант 2 (задача о квартирах)

## Воспроизводимость

- данные генерируются один раз скриптом `generate_data.py` и добавляются в `data/var2.json`
- версии: `requirements-frozen.txt`

## Как запустить

```bash
# запуск каждого файла
python generate_data.py
python check_generation.py
python lab1_auction.py
python lab2_meta.py # --fast для быстрой проверки
python lab3_ga.py # --fast для быстрой проверки
python lab4_swarm.py # --fast для быстрой проверки
python lab5_local.py # --fast для быстрой проверки
python lab6_hyper.py # --fast для быстрой проверки

# запуск всех файлов
python run.py
```

У некоторых скриптов есть `--fast` – укороченный прогон для проверки кода (меньше прогонов и итераций).

## Структура

```
configs/var2.json        параметры варианта 2 (R, институты, статусы, штрафы)
generate_data.py         генератор данных, печатает sha256
check_generation.py      проверка генерации данных
data/var2.json           сгенерированные данные
src/qopt/                общий код: фонд, владельцы, квоты, целевая функция, оракул
lab1_auction.py          аукционы и сравнение с жадным назначением
lab2_meta.py             tabu search и имитация отжига
lab3_ga.py               ГА с позиционным кодированием
lab4_swarm.py            PSO, ACO, GWO, GSA
lab5_local.py            механизмы локального поиска
lab6_hyper.py            гиперэвристика, UCB-арбитр
results/                 таблицы csv, лучшие решения (npy)
plots/                   графики сходимости и сравнений
requirements-frozen.txt  версии необходимых библиотек
run.py                   запуск всех лаб. работ сразу
Мошкин-ЛС-otchet.pdf     файл отчета
```
