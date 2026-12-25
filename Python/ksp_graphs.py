"""
Загрузка и подготовка телеметрии KSP для сравнения участка выведения.
"""
import datetime as dt
import numpy as np
import pandas as pd


def date_candidates(v):
    """Возможные исходные числа для ячейки, которую Excel превратил в дату."""
    d, m, y = v.day, v.month, v.year

    def variants(base):
        return [base + m / 10, base + m / 100] if m < 10 else [base + m / 100]

    if y != 2026:
        return variants(y) + [m + y / 10000]
    return variants(d) + (variants(2026) + [m + 2026 / 10000] if d == 1 else [])


def load_clean(path):
    """Читает телеметрию и восстанавливает числовые ячейки, преобразованные Excel в даты."""
    df = pd.read_excel(path)
    text_cols = {"phase", "body", "situation"}

    for c in df.columns:
        if c in text_cols:
            continue

        is_date = df[c].map(lambda v: isinstance(v, (dt.datetime, pd.Timestamp)))
        values = pd.to_numeric(df[c].where(~is_date), errors="coerce").to_numpy(float).copy()

        for i in np.where(is_date)[0]:
            candidates = date_candidates(df[c].iloc[i])
            j, k = i - 1, i + 1
            while j >= 0 and is_date.iloc[j]:
                j -= 1
            while k < len(values) and is_date.iloc[k]:
                k += 1

            neighbors = [
                values[x] for x in (j, k)
                if 0 <= x < len(values) and not np.isnan(values[x])
            ]
            reference = np.mean(neighbors) if neighbors else candidates[0]
            values[i] = min(candidates, key=lambda x: abs(x - reference))

        df[c] = pd.Series(values).interpolate(limit_direction="both")

    return df


def ascent_part(df):
    """Выделяет телеметрию выведения: от схода со стартовых опор до достижения целевого перицентра."""
    launched = df[df.situation != "pre_launch"]
    t0 = launched.ut_s.iloc[0]
    end = launched[launched.periapsis_m >= 85_000].index[0]
    ascent = df.loc[launched.index[0]:end].copy()
    ascent["t"] = ascent.ut_s - t0
    return ascent
