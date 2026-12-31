from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

STATE_FILE = Path("matrix_state.json")

STEP_MAP = {"З": 1, "К": -1, "Ч": 0}
CYRILLIC_NORM = str.maketrans({"з": "З", "к": "К", "ч": "Ч"})

HT_FILTERS_R2 = {"КЗЧ", "ЗКЧ"}
HT_FILTERS_C1 = {"ЗЗЧ"}

ODDS = {
    "TB25": 1.8,
    "OZ_YES": 1.7,
    "HT_TB15": 2.3,
    "TB35": 3.0,
}


@dataclass
class BucketStats:
    total: int = 0
    tb25: int = 0
    oz_yes: int = 0
    ht_tb15: int = 0

    def add(self, is_tb25: bool, is_oz: bool, is_ht15: bool) -> None:
        self.total += 1
        self.tb25 += int(is_tb25)
        self.oz_yes += int(is_oz)
        self.ht_tb15 += int(is_ht15)

    def pct(self, field_name: str) -> float:
        if self.total == 0:
            return 0.0
        return getattr(self, field_name) / self.total * 100.0


@dataclass
class RoiLine:
    bets: int = 0
    wins: int = 0

    def record(self, won: bool) -> None:
        self.bets += 1
        self.wins += int(won)

    def profit(self, odd: float) -> float:
        return round(self.wins * odd - self.bets, 2)

    def roi_pct(self, odd: float) -> float:
        if self.bets == 0:
            return 0.0
        return self.profit(odd) / self.bets * 100.0


@dataclass
class PredictorState:
    base: BucketStats = field(default_factory=lambda: BucketStats(266, 140, 145, 98))
    by_final_sum: Dict[str, BucketStats] = field(
        default_factory=lambda: {
            "-2": BucketStats(1, 1, 1, 1),
            "-1": BucketStats(21, 10, 10, 7),
            "0": BucketStats(100, 47, 50, 35),
            "1": BucketStats(121, 68, 69, 45),
            "2": BucketStats(19, 12, 13, 8),
            "3": BucketStats(4, 2, 2, 2),
        }
    )
    by_asym_rows: Dict[str, BucketStats] = field(
        default_factory=lambda: {
            "0": BucketStats(2, 0, 0, 0),
            "1": BucketStats(66, 35, 34, 23),
            "2": BucketStats(116, 52, 64, 38),
            "3": BucketStats(82, 53, 47, 37),
        }
    )
    roi: Dict[str, RoiLine] = field(
        default_factory=lambda: {
            "TB25": RoiLine(4, 2),
            "OZ_YES": RoiLine(10, 6),
            "HT_TB15": RoiLine(1, 1),
            "TB35": RoiLine(0, 0),
        }
    )

    def save(self, path: Path = STATE_FILE) -> None:
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path = STATE_FILE) -> "PredictorState":
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        state = cls()
        state.base = BucketStats(**raw["base"])
        state.by_final_sum = {
            k: BucketStats(**v) for k, v in raw["by_final_sum"].items()
        }
        state.by_asym_rows = {
            k: BucketStats(**v) for k, v in raw["by_asym_rows"].items()
        }
        state.roi = {k: RoiLine(**v) for k, v in raw["roi"].items()}
        return state


def parse_matrix(text: str) -> Tuple[str, str, str]:
    cleaned = text.strip().translate(CYRILLIC_NORM)
    for sep in ("/", ",", ";", "|"):
        cleaned = cleaned.replace(sep, " ")
    parts = [p.strip() for p in cleaned.split() if p.strip()]
    if len(parts) == 1 and len(parts[0]) == 9:
        parts = [parts[0][:3], parts[0][3:6], parts[0][6:9]]
    if len(parts) != 3 or any(len(p) != 3 or set(p) - set(STEP_MAP) for p in parts):
        raise ValueError("Нужны 3 строки по 3 символа из набора З, К, Ч (например: ЧЧЗ / КЧЧ / ЗЧЧ).")
    return parts[0], parts[1], parts[2]


def analyze_matrix(rows: Tuple[str, str, str]) -> dict:
    r1, r2, r3 = rows
    cols = (
        r1[0] + r2[0] + r3[0],
        r1[1] + r2[1] + r3[1],
        r1[2] + r2[2] + r3[2],
    )
    ribbon = r3 + r2 + r1
    trajectory: List[int] = []
    acc = 0
    for ch in ribbon:
        acc += STEP_MAP[ch]
        trajectory.append(acc)

    def row_edge_type(row: str) -> str:
        left, right = row[0], row[2]
        if (left, right) in (("К", "З"), ("З", "К")):
            return "зеркало"
        if (left == "Ч") != (right == "Ч"):
            return "асимметрия"
        return "нейтраль"

    edge_types = [row_edge_type(r1), row_edge_type(r2), row_edge_type(r3)]
    asym_count = edge_types.count("асимметрия")

    return {
        "rows": rows,
        "cols": cols,
        "trajectory": trajectory,
        "final_sum": trajectory[-1],
        "min_val": min(trajectory),
        "max_val": max(trajectory),
        "edge_types": edge_types,
        "asym_count": asym_count,
        "ht_filter": (r2 in HT_FILTERS_R2) or (cols[0] in HT_FILTERS_C1),
    }


def predict(state: PredictorState, info: dict) -> dict:
    key_sum = str(info["final_sum"])
    key_asym = str(info["asym_count"])
    sum_bucket = state.by_final_sum.get(key_sum)
    asym_bucket = state.by_asym_rows.get(key_asym)

    base_tb25_pct = state.base.pct("tb25")
    base_oz_pct = state.base.pct("oz_yes")

    if info["final_sum"] in (-1, 0):
        pick_tb25 = "ТМ 2.5"
    elif info["final_sum"] in (1, 2):
        pick_tb25 = "ТБ 2.5"
    else:
        pick_tb25 = "ТБ 2.5" if base_tb25_pct >= 50.0 else "ТМ 2.5"

    if info["final_sum"] == -1:
        pick_oz = "ОЗ: Нет"
    elif info["final_sum"] in (1, 2):
        pick_oz = "ОЗ: Да"
    else:
        pick_oz = "ОЗ: Да" if base_oz_pct >= 50.0 else "ОЗ: Нет"

    pick_ht15 = "Да" if info["ht_filter"] else "Нет"

    sum_note = (
        f"по итогу {info['final_sum']:+d} — "
        f"{sum_bucket.tb25 if pick_tb25 == 'ТБ 2.5' else sum_bucket.total - sum_bucket.tb25}"
        f"/{sum_bucket.total}, "
        f"{(sum_bucket.pct('tb25') if pick_tb25 == 'ТБ 2.5' else 100.0 - sum_bucket.pct('tb25')):.1f}%"
        if sum_bucket and sum_bucket.total > 0
        else f"по фону базы {base_tb25_pct:.1f}%"
    )
    asym_note = (
        f"; при {info['asym_count']} асимметричных строках — "
        f"{asym_bucket.tb25}/{asym_bucket.total}, {asym_bucket.pct('tb25'):.1f}%"
        if asym_bucket and asym_bucket.total > 0
        else ""
    )
    oz_note = (
        f"по итогу {info['final_sum']:+d} — "
        f"{sum_bucket.oz_yes if pick_oz == 'ОЗ: Да' else sum_bucket.total - sum_bucket.oz_yes}"
        f"/{sum_bucket.total}, "
        f"{(sum_bucket.pct('oz_yes') if pick_oz == 'ОЗ: Да' else 100.0 - sum_bucket.pct('oz_yes')):.1f}%"
        if sum_bucket and sum_bucket.total > 0
        else f"по фону базы {base_oz_pct:.1f}%"
    )
    ht_note = (
        "по активному фильтру 1Т"
        if info["ht_filter"]
        else (
            f"по итогу {info['final_sum']:+d} — {sum_bucket.ht_tb15}/{sum_bucket.total}, "
            f"{sum_bucket.pct('ht_tb15'):.1f}%"
            if sum_bucket and sum_bucket.total > 0
            else f"по фону базы {state.base.pct('ht_tb15'):.1f}%"
        )
    )

    return {
        "pick_tb25": pick_tb25,
        "pick_oz": pick_oz,
        "pick_ht15": pick_ht15,
        "lines": [
            f"• Тотал 2.5: {pick_tb25} ({sum_note}{asym_note})",
            f"• Обе забьют: {pick_oz} ({oz_note})",
            f"• Тотал 1 тайм: ТБ 1.5 — {pick_ht15} ({ht_note})",
        ],
    }


def parse_score(text: str) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    cleaned = text.strip().replace("/", ",").replace(" ", ",")
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError("Формат счёта: 1Т, Итог (например: 2-0,2-2 или 1:0 / 2:1).")

    def split_goals(token: str) -> Tuple[int, int]:
        norm = token.replace(":", "-")
        g1, g2 = norm.split("-")
        return int(g1), int(g2)

    return split_goals(parts[0]), split_goals(parts[1])


def update_state(
    state: PredictorState,
    info: dict,
    pred: dict,
    score: Tuple[Tuple[int, int], Tuple[int, int]],
) -> None:
    (ht1, ht2), (ft1, ft2) = score
    is_tb25 = (ft1 + ft2) >= 3
    is_oz = ft1 > 0 and ft2 > 0
    is_ht15 = (ht1 + ht2) >= 2

    state.base.add(is_tb25, is_oz, is_ht15)

    k_sum = str(info["final_sum"])
    state.by_final_sum.setdefault(k_sum, BucketStats()).add(is_tb25, is_oz, is_ht15)

    k_asym = str(info["asym_count"])
    state.by_asym_rows.setdefault(k_asym, BucketStats()).add(is_tb25, is_oz, is_ht15)

    if pred["pick_tb25"] == "ТБ 2.5":
        state.roi["TB25"].record(is_tb25)
    if pred["pick_oz"] == "ОЗ: Да":
        state.roi["OZ_YES"].record(is_oz)
    if pred["pick_ht15"] == "Да":
        state.roi["HT_TB15"].record(is_ht15)

    state.save()


def print_roi(state: PredictorState) -> None:
    print("\nROI по выданным прогнозам (флэт 1 номинал):")
    for key, title in (
        ("TB25", "ТБ 2.5"),
        ("OZ_YES", "ОЗ: Да"),
        ("HT_TB15", "1Т ТБ 1.5"),
        ("TB35", "ТБ 3.5"),
    ):
        line = state.roi[key]
        odd = ODDS[key]
        print(
            f"  {title:<9} | кэф {odd:.1f} | {line.wins}/{line.bets} "
            f"| прибыль {line.profit(odd):+.2f} | ROI {line.roi_pct(odd):+.2f}%"
        )


def main() -> None:
    state = PredictorState.load()
    print(f"База загружена: {state.base.total} закрытых матчей. Команды: roi, exit.")
    while True:
        raw = input("\nМатрица (Р1 / Р2 / Р3): ").strip()
        if raw.lower() in {"exit", "quit", "выход"}:
            break
        if raw.lower() == "roi":
            print_roi(state)
            continue
        if "/" not in raw and "," not in raw and len(raw.replace(" ", "")) == 3:
            r2_in = input("Р2: ").strip()
            r3_in = input("Р3: ").strip()
            raw = f"{raw} / {r2_in} / {r3_in}"

        try:
            rows = parse_matrix(raw)
        except ValueError as err:
            print(err)
            continue

        info = analyze_matrix(rows)
        pred = predict(state, info)
        print(
            f"\n{' / '.join(info['rows'])} "
            f"(столбцы {' / '.join(info['cols'])}; "
            f"лента Р3→Р2→Р1: {', '.join(map(str, info['trajectory']))}, "
            f"итог {info['final_sum']:+d}, мин {info['min_val']} / макс {info['max_val']}; "
            f"асимметричных строк: {info['asym_count']}):\n"
        )
        for line in pred["lines"]:
            print(line)
        score_raw: Optional[str] = input("\nИтог (1Т, Итог или Enter для пропуска): ").strip()
        if score_raw:
            try:
                score = parse_score(score_raw)
                update_state(state, info, pred, score)
                print(f"Сохранено. Закрытых матчей в базе: {state.base.total}.")
            except ValueError as err:
                print(err)


if __name__ == "__main__":
    main()
