"""Загрузка конфигурации варианта (configs/var2.json)"""
import json
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "var2.json")


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
