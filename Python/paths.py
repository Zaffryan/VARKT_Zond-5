"""Пути к исходной телеметрии и папке с готовыми графиками."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "Zond5_data_исправленный.xlsx"
GRAPHS_DIR = ROOT / "graphs"
GRAPHS_DIR.mkdir(exist_ok=True)


def graph(name):
    return str(GRAPHS_DIR / name)
