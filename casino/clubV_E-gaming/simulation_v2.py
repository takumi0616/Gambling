"""ルーレット戦略シミュレーター v2（ユーザー要件特化）

目的
----
ユーザー指定の条件で、

* 初期資金：$50 / $100
* 目標金額：$150 / $200 / $300 / $500
* ルーレット：シングルゼロ（0あり）
* ベット構成（固定）
  1) 赤 or 黒（Outside even-money）に $13
  2) 4数字（コーナー）×3 を合計 $1.5（各 $0.5）
  3) 4数字×3（合計 $1.5） + 2数字（スプリット）×2（合計 $1.0）= 合計 $2.5
  4) コーナー×3 + スプリット×3（計$3.0）
  5) コーナー×3 + スプリット×4（計$3.5）
     ※(2)(3)(4)(5) は「数字の被りなし」「数字セットは固定」
* 進行（手法） 6種
  - Grand Martingale / Martingale / Paroli / Flat /
    D'Alembert / Reverse D'Alembert
* 試行バリエーション 9種（適用可能なもののみ）
  - 1: 毎回賭ける
  - 2,3,6,7: 赤黒の「同色N連」トリガー系（N=3/4）
  - 4,5,8,9: 数字の「外れN連」トリガー系（N=3/4）

上記の「全ての通り（全組合せ）」を用意し、各条件を同じ試行回数だけ回して、
目標到達確率（=勝つ確率）を比較・ランキングします。

注意（重要）
------------
* ルーレットは期待値（EV）がマイナスのゲームです。
  どの手法も長期的な期待値をプラスにすることはできません。
  ここでの「勝つ確率」は、"初期資金→目標金額" の到達確率（短期・有限回の勝ち逃げ）です。

実行例
------
### 1) まずはファイル先頭の配列を編集して実行（推奨）
`DEFAULT_INITIALS / DEFAULT_TARGETS / DEFAULT_SCHEME_IDS ...` を変えて、
そのまま実行します。

```bash
# ※進捗バーが表示されます（デフォルト）

nohup python simulation_v2.py --md report.md > simulation_v2.log 2>&1 &

```

### 2) どうしてもコマンドで上書きしたい場合（任意）
```bash
python src/Gambling/casino/clubV_E-gaming/simulation_v2.py \
  --trials-per-combo 2000 --seed 42 --md report.md
```

補足：
* 目標金額が初期資金以下（target <= initial）の組合せは、
  解析上あまり意味がないため **シミュレーションから除外**します。

設計メモ
--------
* 1スピンで「Outside/コーナー/スプリット」を同時に賭ける場合があるため、
  そのスピンの損益(net profit)は各ベットの損益合計として扱います。
* 進行法（マーチン等）の勝敗判定は、原則「そのスピンの合計損益が + なら勝ち、- なら負け」。
  （複数ベットで部分的に当たる可能性があるため）
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm


# ============================
# ここを編集すると「デフォルトの実験条件」を簡単に変更できます
# ============================
# ユーザー要望：
# - コマンド引数で都度指定するより、ファイル先頭の配列を入れ替えて実行したい
#
# 使い方：
#   1) 下の配列を好みの値に変える
#   2) そのまま `python simulation_v2.py` を実行

# 初期資金（候補）
DEFAULT_INITIALS: List[float] = [50.0, 100.0, 200.0]

# 目標金額（候補）
DEFAULT_TARGETS: List[float] = [150.0, 200.0, 300.0, 500.0]

# ベット構成ID（1..5）
DEFAULT_SCHEME_IDS: List[int] = [1, 2, 3, 4, 5]

# 試行バリエーションID（1..9）
# None にすると「構成に応じて適用可能なものだけを自動採用」
DEFAULT_VARIANT_IDS: Optional[List[int]] = None

# 進行法（名前指定）
# None にすると全て
DEFAULT_PROGRESSION_NAMES: Optional[List[str]] = None

# 1コンボあたり試行回数（デフォルト）
DEFAULT_TRIALS_PER_COMBO: int = 10000

# 1試行の最大スピン数（観察込み）2分で1回転。3時間で約90回転、100と近似
DEFAULT_MAX_STEPS: int = 300

# ============================
# (2)(3) 数字セット（固定）
# ============================
# ユーザー要件：
# - 2,3の「数字は常に固定」
# - かつ「同じ被りの数字はない」
#
# ただし、このリポジトリへの入力では具体的な数字が未提示だったため、
# ここでは “被りなし” を満たすデフォルト例を置いています。
# 実際の固定数字が分かっている場合は、この定数を置き換えてください。

DEFAULT_CORNERS: List[Tuple[int, int, int, int]] = [
    (1, 2, 4, 5),
    (7, 8, 10, 11),
    (13, 14, 16, 17),
]

DEFAULT_SPLITS: List[Tuple[int, int]] = [
    (19, 22),
    (25, 28),
    (31, 34),
    (33, 36),
]


def print_variant_guide() -> None:
    """V1..V9 が何を意味するか、実行開始時に分かるように表示する。"""

    variants = build_variants()
    print("\n[バリエーション一覧（V番号の意味）]")
    for v in variants:
        print(f"  V{v.vid}: {v.name}")


def print_scheme_guide() -> None:
    schemes = build_default_schemes()
    print("\n[ベット構成一覧（IDの意味）]")
    for i, s in enumerate(schemes, start=1):
        nums = s.desired_numbers
        if nums:
            nums_s = ",".join(map(str, nums))
            print(f"  {i}: {s.name} / 狙い数字={nums_s}")
        else:
            print(f"  {i}: {s.name} / Outside(赤黒)")


def print_progression_guide() -> None:
    ps = build_progression_specs()
    print("\n[進行法一覧]")
    for p in ps:
        print(f"  - {p.name}")


# ============================
# データ構造（集計）
# ============================


@dataclass(frozen=True)
class TrialResult:
    combo_name: str
    success: bool
    bankrupt: bool
    final_bankroll: float
    steps: int
    roi: float  # (final-initial)/initial


@dataclass
class Stats:
    name: str
    trials: int = 0
    success_count: int = 0
    bankrupt_count: int = 0
    total_final: float = 0.0
    total_roi: float = 0.0
    total_steps: int = 0

    def add(self, r: TrialResult) -> None:
        self.trials += 1
        self.success_count += int(r.success)
        self.bankrupt_count += int(r.bankrupt)
        self.total_final += r.final_bankroll
        self.total_roi += r.roi
        self.total_steps += r.steps

    @property
    def success_rate(self) -> float:
        return 0.0 if self.trials == 0 else self.success_count / self.trials

    @property
    def bankrupt_rate(self) -> float:
        return 0.0 if self.trials == 0 else self.bankrupt_count / self.trials

    @property
    def avg_final(self) -> float:
        return 0.0 if self.trials == 0 else self.total_final / self.trials

    @property
    def avg_roi(self) -> float:
        return 0.0 if self.trials == 0 else self.total_roi / self.trials

    @property
    def avg_steps(self) -> float:
        return 0.0 if self.trials == 0 else self.total_steps / self.trials


def wilson_score_interval(success: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """成功率のWilsonスコア区間（95%CIならz=1.96）。"""

    if n <= 0:
        return 0.0, 0.0
    phat = success / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    return max(0.0, center - margin), min(1.0, center + margin)


# ============================
# ルーレット（シングルゼロ）
# ============================


class Roulette:
    """ヨーロピアン（0のみ）ルーレット。"""

    # ヨーロピアン標準の赤
    RED = {1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36}

    def __init__(self, la_partage: bool = False):
        self.la_partage = la_partage

    def spin(self, rng: random.Random) -> int:
        return rng.randrange(37)

    @classmethod
    def color(cls, n: int) -> Optional[str]:
        """'R'/'B'/None(0)"""

        if n == 0:
            return None
        return "R" if n in cls.RED else "B"

    def payoff_outside_color(self, n: int, bet: float, color: str) -> float:
        """赤/黒の等倍賭けの損益（純損益）。"""

        if n == 0:
            return -bet / 2.0 if self.la_partage else -bet
        return +bet if self.color(n) == color else -bet

    @staticmethod
    def payoff_corner(n: int, bet: float, nums: Sequence[int]) -> float:
        """コーナー(4数字)は当たると 8:1（純利益8倍）。"""

        return +8.0 * bet if n in nums else -bet

    @staticmethod
    def payoff_split(n: int, bet: float, nums: Sequence[int]) -> float:
        """スプリット(2数字)は当たると 17:1（純利益17倍）。"""

        return +17.0 * bet if n in nums else -bet


def round_to_chip(amount: float, chip: float) -> float:
    """チップ刻み（この案件は $0.5）に丸める。"""

    if chip <= 0:
        return amount
    units = math.floor(amount / chip + 1e-9)
    return round(units * chip, 10)


# ============================
# ベット構成（固定）
# ============================


@dataclass(frozen=True)
class BetComponent:
    kind: str  # 'outside' | 'corner' | 'split'
    base_bet: float
    nums: Tuple[int, ...] = ()


class BetScheme:
    """スピン1回あたりの「賭けの構造」を表す。

    - numbers系は「数字セット固定」
    - outside系は色が可変（バリエーションで逆張りするため）
    """

    def __init__(self, name: str, components: List[BetComponent]):
        self.name = name
        self.components = components

        if not components:
            raise ValueError("components must not be empty")
        if any(c.base_bet <= 0 for c in components):
            raise ValueError("base_bet must be > 0")

    @property
    def base_total(self) -> float:
        return sum(c.base_bet for c in self.components)

    @property
    def desired_numbers(self) -> Tuple[int, ...]:
        s = set()
        for c in self.components:
            if c.kind in ("corner", "split"):
                s.update(c.nums)
        return tuple(sorted(s))

    def check_no_overlap(self) -> None:
        """ユーザー要件：数字の被り無し"""

        seen = set()
        for c in self.components:
            if c.kind not in ("corner", "split"):
                continue
            for n in c.nums:
                if n in seen:
                    raise ValueError(f"numbers overlap in scheme '{self.name}': {n}")
                seen.add(n)


def build_default_schemes() -> List[BetScheme]:
    """(2)(3) の数字は『固定』だが、ユーザーから具体値が提示されていないため
    デフォルトを置く。必要ならCLIで差し替えできるようにする（将来拡張用）。
    """

    # (2)(3)の数字はユーザー環境では「固定」だが、具体値はまだ未提示。
    # そのため **デフォルト例** を置き、CLIで上書きできるようにする。
    # 要件「被りなし」を満たすため、セット間で disjoint な例にしてある。
    corners_disjoint = DEFAULT_CORNERS
    splits_disjoint = DEFAULT_SPLITS

    scheme1 = BetScheme(
        name="(1) 赤黒 $13",
        components=[BetComponent(kind="outside", base_bet=13.0)],
    )
    scheme2 = BetScheme(
        name="(2) コーナー4数字×3（各$0.5=計$1.5）",
        components=[
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[0])),
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[1])),
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[2])),
        ],
    )
    scheme3 = BetScheme(
        name="(3) コーナー×3 + スプリット×2（計$2.5）",
        components=[
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[0])),
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[1])),
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[2])),
            BetComponent(kind="split", base_bet=0.5, nums=tuple(splits_disjoint[0])),
            BetComponent(kind="split", base_bet=0.5, nums=tuple(splits_disjoint[1])),
        ],
    )

    scheme4 = BetScheme(
        name="(4) コーナー×3 + スプリット×3（計$3.0）",
        components=[
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[0])),
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[1])),
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[2])),
            BetComponent(kind="split", base_bet=0.5, nums=tuple(splits_disjoint[0])),
            BetComponent(kind="split", base_bet=0.5, nums=tuple(splits_disjoint[1])),
            BetComponent(kind="split", base_bet=0.5, nums=tuple(splits_disjoint[2])),
        ],
    )

    scheme5 = BetScheme(
        name="(5) コーナー×3 + スプリット×4（計$3.5）",
        components=[
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[0])),
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[1])),
            BetComponent(kind="corner", base_bet=0.5, nums=tuple(corners_disjoint[2])),
            BetComponent(kind="split", base_bet=0.5, nums=tuple(splits_disjoint[0])),
            BetComponent(kind="split", base_bet=0.5, nums=tuple(splits_disjoint[1])),
            BetComponent(kind="split", base_bet=0.5, nums=tuple(splits_disjoint[2])),
            BetComponent(kind="split", base_bet=0.5, nums=tuple(splits_disjoint[3])),
        ],
    )

    scheme2.check_no_overlap()
    scheme3.check_no_overlap()

    scheme4.check_no_overlap()
    scheme5.check_no_overlap()

    return [scheme1, scheme2, scheme3, scheme4, scheme5]


# ============================
# 進行（手法）8種
# ============================


class Progression:
    name: str

    def reset(self) -> None:
        raise NotImplementedError

    def next_total_bet(self, base_total: float, bankroll: float) -> float:
        raise NotImplementedError

    def on_outcome(self, net_profit: float) -> None:
        raise NotImplementedError


class Flat(Progression):
    name = "Flat（フラット）"

    def reset(self) -> None:
        pass

    def next_total_bet(self, base_total: float, bankroll: float) -> float:
        return min(base_total, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        pass


class Martingale(Progression):
    name = "Martingale（マーチンゲール）"

    def __init__(self, max_losing_streak: int = 12):
        self.max_losing_streak = max_losing_streak
        self.k = 0

    def reset(self) -> None:
        self.k = 0

    def next_total_bet(self, base_total: float, bankroll: float) -> float:
        bet = base_total * (2**self.k)
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self.k = 0
        elif net_profit < 0:
            self.k = min(self.k + 1, self.max_losing_streak)


class GrandMartingale(Progression):
    name = "Grand Martingale（グランドマーチン）"

    def __init__(self, max_losing_streak: int = 12, alpha_units: int = 1):
        self.max_losing_streak = max_losing_streak
        self.alpha_units = alpha_units
        self.k = 0

    def reset(self) -> None:
        self.k = 0

    def next_total_bet(self, base_total: float, bankroll: float) -> float:
        bet = base_total * (2**self.k) + base_total * self.alpha_units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self.k = 0
        elif net_profit < 0:
            self.k = min(self.k + 1, self.max_losing_streak)


class Paroli(Progression):
    name = "Paroli（パロリ）"

    def __init__(self, max_winning_streak: int = 3):
        self.max_winning_streak = max_winning_streak
        self.k = 0

    def reset(self) -> None:
        self.k = 0

    def next_total_bet(self, base_total: float, bankroll: float) -> float:
        bet = base_total * (2**self.k)
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self.k += 1
            if self.k >= self.max_winning_streak:
                self.k = 0
        elif net_profit < 0:
            self.k = 0


class DAlembert(Progression):
    name = "D'Alembert（ダランベール）"

    def __init__(self, max_units: int = 200):
        self.max_units = max_units
        self.units = 1

    def reset(self) -> None:
        self.units = 1

    def next_total_bet(self, base_total: float, bankroll: float) -> float:
        bet = base_total * self.units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self.units = max(1, self.units - 1)
        elif net_profit < 0:
            self.units = min(self.max_units, self.units + 1)


class ReverseDAlembert(Progression):
    name = "Reverse D'Alembert（逆ダランベール）"

    def __init__(self, max_units: int = 200):
        self.max_units = max_units
        self.units = 1

    def reset(self) -> None:
        self.units = 1

    def next_total_bet(self, base_total: float, bankroll: float) -> float:
        bet = base_total * self.units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self.units = min(self.max_units, self.units + 1)
        elif net_profit < 0:
            self.units = max(1, self.units - 1)


class AllBet(Progression):
    name = "All Bet（オールベッド/オールイン）"

    def reset(self) -> None:
        pass

    def next_total_bet(self, base_total: float, bankroll: float) -> float:
        return bankroll

    def on_outcome(self, net_profit: float) -> None:
        pass


class HalfIn(Progression):
    name = "Half-In（ハーフイン：毎回資金の50%）"

    def reset(self) -> None:
        pass

    def next_total_bet(self, base_total: float, bankroll: float) -> float:
        return min(bankroll, max(base_total, bankroll * 0.5))

    def on_outcome(self, net_profit: float) -> None:
        pass


def build_progressions() -> List[Progression]:
    # 戦略間で状態が混ざらないよう、呼び出し側で毎回 new する
    # ユーザー要望：All Bet / Half-In は使わないため除外
    return [
        GrandMartingale(),
        Martingale(),
        Paroli(),
        Flat(),
        DAlembert(),
        ReverseDAlembert(),
    ]


@dataclass(frozen=True)
class ProgressionSpec:
    """Progression は内部状態(k, units等)を持つため、
    trialごとに新インスタンスを作れるように spec（factory）で扱う。
    """

    name: str
    make: Callable[[], Progression]


def build_progression_specs() -> List[ProgressionSpec]:
    # ユーザー要望：All Bet / Half-In は使わないため除外
    return [
        ProgressionSpec(GrandMartingale.name, lambda: GrandMartingale()),
        ProgressionSpec(Martingale.name, lambda: Martingale()),
        ProgressionSpec(Paroli.name, lambda: Paroli()),
        ProgressionSpec(Flat.name, lambda: Flat()),
        ProgressionSpec(DAlembert.name, lambda: DAlembert()),
        ProgressionSpec(ReverseDAlembert.name, lambda: ReverseDAlembert()),
    ]


# ============================
# 試行バリエーション（トリガー/スルー）
# ============================


@dataclass(frozen=True)
class Variant:
    """賭けるタイミング制御。

    - kind: 'always' | 'outside_streak' | 'number_miss'
    - N: 3 or 4
    - chase: True なら「負けたら当たるまで（/条件解除まで）追う」
             False なら「負けたらまたトリガー待ち」
    """

    vid: int
    name: str
    kind: str
    n: int = 0
    chase: bool = False


def build_variants() -> List[Variant]:
    return [
        Variant(1, "(1) 毎回賭ける", kind="always"),
        Variant(2, "(2) 赤黒：同色3連→逆張り / 負けたら元色が出るまで追う", kind="outside_streak", n=3, chase=True),
        Variant(3, "(3) 赤黒：同色4連→逆張り / 負けたら元色が出るまで追う", kind="outside_streak", n=4, chase=True),
        Variant(4, "(4) 数字：外れ3連→賭ける / 外れたら当たるまで追う", kind="number_miss", n=3, chase=True),
        Variant(5, "(5) 数字：外れ4連→賭ける / 外れたら当たるまで追う", kind="number_miss", n=4, chase=True),
        Variant(6, "(6) 赤黒：同色3連→逆張り / 負けたら次の同色3連までスルー", kind="outside_streak", n=3, chase=False),
        Variant(7, "(7) 赤黒：同色4連→逆張り / 負けたら次の同色4連までスルー", kind="outside_streak", n=4, chase=False),
        Variant(8, "(8) 数字：外れ3連→賭ける / 外れたら次の外れ3連までスルー", kind="number_miss", n=3, chase=False),
        Variant(9, "(9) 数字：外れ4連→賭ける / 外れたら次の外れ4連までスルー", kind="number_miss", n=4, chase=False),
    ]


# ============================
# 1試行（1コンボ）
# ============================


@dataclass(frozen=True)
class Combo:
    initial_bankroll: float
    target_bankroll: float
    scheme_name: str
    progression_name: str
    variant_id: int
    variant_name: str

    @property
    def name(self) -> str:
        return (
            f"初期${self.initial_bankroll:g}→目標${self.target_bankroll:g} / {self.scheme_name} / "
            f"{self.progression_name} / V{self.variant_id}"
        )


def allocate_component_bets(
    scheme: BetScheme,
    total_bet: float,
    chip: float,
    bankroll: float,
) -> Optional[List[float]]:
    """合計賭け金 total_bet を、固定比率（base_betの比）で各コンポーネントへ配分。

    * 各ベットは $0.5 刻みに丸める
    * 丸めの結果、合計が bankroll を超える場合は縮小して調整
    * いずれかが 0 になってしまう場合（=構成が崩れる）は None
    """

    if bankroll < scheme.base_total:
        return None

    total_bet = min(total_bet, bankroll)
    ratio = [c.base_bet / scheme.base_total for c in scheme.components]
    bets = [round_to_chip(total_bet * r, chip) for r in ratio]

    # 0になったら構成維持できない
    if any(b <= 0 for b in bets):
        return None

    # 合計が大きくなったらスケールダウン（単純）
    s = sum(bets)
    if s > bankroll:
        scale = bankroll / s
        bets = [round_to_chip(b * scale, chip) for b in bets]
        if any(b <= 0 for b in bets):
            return None
        s = sum(bets)

    # 端数調整：まだ bankroll を超えていたら最後から削る
    while s > bankroll + 1e-9:
        for i in reversed(range(len(bets))):
            if bets[i] - chip > 0:
                bets[i] = round_to_chip(bets[i] - chip, chip)
                break
        s = sum(bets)

    return bets


def run_one_trial(
    rng: random.Random,
    roulette: Roulette,
    combo: Combo,
    scheme: BetScheme,
    progression: Progression,
    variant: Variant,
    chip: float,
    max_steps: int,
    default_outside_color: str = "B",
) -> TrialResult:
    bankroll = combo.initial_bankroll
    progression.reset()

    # outside streak 用の内部状態
    last_color: Optional[str] = None
    color_streak = 0
    mode = "observe"  # 'observe' or 'bet'
    trigger_color: Optional[str] = None
    chasing = False

    # number miss 用
    desired = set(scheme.desired_numbers)
    miss_streak = 0

    steps = 0
    while True:
        # stop
        if bankroll >= combo.target_bankroll:
            return TrialResult(combo.name, True, False, bankroll, steps, (bankroll - combo.initial_bankroll) / combo.initial_bankroll)
        if bankroll <= 0:
            return TrialResult(combo.name, False, True, bankroll, steps, (bankroll - combo.initial_bankroll) / combo.initial_bankroll)
        if steps >= max_steps:
            # 長すぎる観察が発生する可能性があるので安全装置
            return TrialResult(combo.name, bankroll >= combo.target_bankroll, bankroll <= 0, bankroll, steps, (bankroll - combo.initial_bankroll) / combo.initial_bankroll)

        # バリエーション別に「このスピンで賭けるか？」を決める
        will_bet = False
        outside_color = default_outside_color

        if variant.kind == "always":
            will_bet = True

        elif variant.kind == "outside_streak":
            if scheme.name.startswith("(1)") is False:
                # outside専用のバリエーションを numbers に誤適用しないための保険
                # （この関数が呼ばれる前に組合せ生成で除外している想定）
                will_bet = False
            else:
                if mode == "observe":
                    n = roulette.spin(rng)
                    c = roulette.color(n)
                    # 0は streak をリセット
                    if c is None:
                        last_color = None
                        color_streak = 0
                    else:
                        if c == last_color:
                            color_streak += 1
                        else:
                            last_color = c
                            color_streak = 1
                        if color_streak >= variant.n:
                            trigger_color = last_color
                            mode = "bet"
                            chasing = False
                    steps += 1
                    continue

                # bet mode
                assert trigger_color in ("R", "B")
                outside_color = "B" if trigger_color == "R" else "R"  # 逆張り
                will_bet = True

        elif variant.kind == "number_miss":
            if scheme.name.startswith("(1)"):
                will_bet = False
            else:
                if mode == "observe":
                    n = roulette.spin(rng)
                    if n in desired:
                        miss_streak = 0
                    else:
                        miss_streak += 1
                        if miss_streak >= variant.n:
                            mode = "bet"
                            chasing = False
                    steps += 1
                    continue
                will_bet = True
        else:
            raise ValueError(f"unknown variant kind: {variant.kind}")

        # 賭けるフェーズ
        if will_bet:
            # ベット額（合計）
            total_bet = progression.next_total_bet(scheme.base_total, bankroll)
            total_bet = round_to_chip(total_bet, chip)
            if total_bet < scheme.base_total - 1e-9:
                # ルール上、指定構成を維持できない
                return TrialResult(combo.name, False, False, bankroll, steps, (bankroll - combo.initial_bankroll) / combo.initial_bankroll)

            bets = allocate_component_bets(scheme, total_bet=total_bet, chip=chip, bankroll=bankroll)
            if bets is None:
                return TrialResult(combo.name, False, False, bankroll, steps, (bankroll - combo.initial_bankroll) / combo.initial_bankroll)

            n = roulette.spin(rng)
            net = 0.0
            for comp, b in zip(scheme.components, bets):
                if comp.kind == "outside":
                    net += roulette.payoff_outside_color(n, b, outside_color)
                elif comp.kind == "corner":
                    net += roulette.payoff_corner(n, b, comp.nums)
                elif comp.kind == "split":
                    net += roulette.payoff_split(n, b, comp.nums)
                else:
                    raise ValueError(f"unknown component kind: {comp.kind}")

            bankroll += net
            steps += 1
            progression.on_outcome(net)

            # バリエーションの状態遷移（賭けた後）
            if variant.kind == "outside_streak":
                out_c = roulette.color(n)
                if out_c is None:
                    # 0は色なし：観察へ戻す
                    mode = "observe"
                    last_color = None
                    color_streak = 0
                    trigger_color = None
                    chasing = False
                    continue

                if variant.chase:
                    # 解釈：
                    # - 勝ったら即観察へ
                    # - 負けたら「元色(trigger_color)が出るまで」逆張りを継続
                    if net > 0:
                        mode = "observe"
                        last_color = out_c
                        color_streak = 1
                        trigger_color = None
                        chasing = False
                    else:
                        chasing = True
                        if out_c == trigger_color:
                            # 元色が出たので終了
                            mode = "observe"
                            last_color = out_c
                            color_streak = 1
                            trigger_color = None
                            chasing = False
                        else:
                            # まだ元色が出てないので継続
                            mode = "bet"
                else:
                    # chaseしない：1回賭けたら必ず観察へ戻す
                    mode = "observe"
                    last_color = out_c
                    color_streak = 1
                    trigger_color = None
                    chasing = False

            elif variant.kind == "number_miss":
                if n in desired:
                    # 当たった
                    mode = "observe"
                    miss_streak = 0
                else:
                    # 外れた
                    if variant.chase:
                        mode = "bet"  # 当たるまで
                    else:
                        mode = "observe"
                        miss_streak = 1  # 直近が外れなので1から再開


# ============================
# 全組合せ生成と実行
# ============================


def applicable_variants(scheme: BetScheme, variants: List[Variant]) -> List[Variant]:
    if scheme.name.startswith("(1)"):
        allow = {1, 2, 3, 6, 7}
    else:
        allow = {1, 4, 5, 8, 9}
    return [v for v in variants if v.vid in allow]


def build_combos(
    initials: Sequence[float],
    targets: Sequence[float],
    schemes: List[BetScheme],
    progressions: List[ProgressionSpec],
    variants: List[Variant],
) -> List[Tuple[Combo, BetScheme, ProgressionSpec, Variant]]:
    combos: List[Tuple[Combo, BetScheme, ProgressionSpec, Variant]] = []
    for init in initials:
        for target in targets:
            # ユーザー要望：目標 <= 初期 の組合せはシミュレーションしない
            if float(target) <= float(init):
                continue
            for scheme in schemes:
                for v in applicable_variants(scheme, variants):
                    for p in progressions:
                        combo = Combo(
                            initial_bankroll=float(init),
                            target_bankroll=float(target),
                            scheme_name=scheme.name,
                            progression_name=p.name,
                            variant_id=v.vid,
                            variant_name=v.name,
                        )
                        combos.append((combo, scheme, p, v))
    return combos


def run_all(
    seed: int,
    trials_per_combo: int,
    max_steps: int,
    la_partage: bool,
    no_progress: bool,
    initials: Sequence[float],
    targets: Sequence[float],
    scheme_ids: Sequence[int],
    variant_ids: Optional[Sequence[int]],
    progression_names: Optional[Sequence[str]],
) -> Dict[str, Stats]:
    rng = random.Random(seed)
    roulette = Roulette(la_partage=la_partage)

    schemes = build_default_schemes()
    progression_specs = build_progression_specs()
    variants = build_variants()

    # フィルタ
    if scheme_ids:
        schemes = [s for i, s in enumerate(schemes, start=1) if i in set(scheme_ids)]
    if variant_ids is not None:
        variants = [v for v in variants if v.vid in set(variant_ids)]
    if progression_names is not None:
        allow = set(progression_names)
        progression_specs = [p for p in progression_specs if p.name in allow]

    combos = build_combos(
        initials=initials,
        targets=targets,
        schemes=schemes,
        progressions=progression_specs,
        variants=variants,
    )

    combo_by_name: Dict[str, Combo] = {c.name: c for (c, _, _, _) in combos}

    print(f"実行コンボ数: {len(combos)}")
    print(f"総試行数: {len(combos) * trials_per_combo:,}（= コンボ数 × 1コンボあたり試行回数）")

    stats: Dict[str, Stats] = {c.name: Stats(c.name) for (c, _, _, _) in combos}

    total = len(combos) * trials_per_combo
    bar = None if no_progress else tqdm(total=total, desc="試行中", unit="trial")

    # 公平性のため「コンボごとに同じ回数」回す。
    # ただし順序偏りを避けるため、各ラウンドでシャッフル。
    idxs = list(range(len(combos)))
    for _round in range(trials_per_combo):
        rng.shuffle(idxs)
        for i in idxs:
            combo, scheme, p_spec, v = combos[i]
            p_inst = p_spec.make()

            r = run_one_trial(
                rng=rng,
                roulette=roulette,
                combo=combo,
                scheme=scheme,
                progression=p_inst,
                variant=v,
                chip=0.5,
                max_steps=max_steps,
            )
            stats[r.combo_name].add(r)
            if bar is not None:
                bar.update(1)

    if bar is not None:
        bar.close()
    # combo_by_name は出力・CSVで使うため main() 側で別途参照する
    # （戻り値を変えずに互換性維持したいので、ここでは stats のみ返す）
    run_all.combo_by_name = combo_by_name  # type: ignore[attr-defined]
    return stats


def _sort_key(s: Stats) -> Tuple[float, float, float]:
    # 目的：到達率最大化（同率なら破産率が低い方、さらに平均ROIが高い方）
    return (s.success_rate, -s.bankrupt_rate, s.avg_roi)


def print_ranking(stats: Dict[str, Stats], top_k: int) -> None:
    rows = list(stats.values())
    rows.sort(key=_sort_key, reverse=True)

    print("\n" + "=" * 110)
    print("【ランキング：目標到達率（勝つ確率）が高い順】")
    print("=" * 110)
    header = (
        f"{'順位':>4}  {'コンボ':<70}  {'試行':>8}  {'到達率':>8}  {'(95%CI)':>17}  {'破産率':>8}  {'平均ROI':>9}  {'平均回転':>9}"
    )
    print(header)
    print("-" * len(header))
    for i, s in enumerate(rows[:top_k], start=1):
        lo, hi = wilson_score_interval(s.success_count, s.trials)
        print(
            f"{i:>4}  "
            f"{s.name[:70]:<70}  "
            f"{s.trials:>8d}  "
            f"{s.success_rate*100:>7.3f}%  "
            f"[{lo*100:>6.2f}%,{hi*100:>6.2f}%]  "
            f"{s.bankrupt_rate*100:>7.3f}%  "
            f"{s.avg_roi*100:>8.3f}%  "
            f"{s.avg_steps:>9.1f}"
        )


def print_rankings_by_initial_target(
    stats: Dict[str, Stats],
    combo_by_name: Dict[str, Combo],
    initials: Sequence[float],
    targets: Sequence[float],
    top_k: int,
) -> None:
    """(初期資金, 目標) ごとにランキングを分けて表示する。"""

    initials_sorted = sorted(set(float(x) for x in initials))
    targets_sorted = sorted(set(float(x) for x in targets))

    for init in initials_sorted:
        for target in targets_sorted:
            sub: List[Stats] = []
            for name, st in stats.items():
                c = combo_by_name.get(name)
                if c is None:
                    continue
                if c.initial_bankroll == init and c.target_bankroll == target:
                    sub.append(st)

            if not sub:
                continue

            sub.sort(key=_sort_key, reverse=True)

            print("\n" + "=" * 120)
            print(f"【初期${init:g}→目標${target:g}：ランキング Top{top_k}】")
            print("=" * 120)
            header = (
                f"{'順位':>4}  {'戦略（構成/進行/V）':<55}  {'試行':>8}  {'到達率':>8}  {'(95%CI)':>17}  {'破産率':>8}  {'平均ROI':>9}  {'平均回転':>9}"
            )
            print(header)
            print("-" * len(header))

            for i, s in enumerate(sub[:top_k], start=1):
                c = combo_by_name[s.name]
                lo, hi = wilson_score_interval(s.success_count, s.trials)
                # 末尾が切れて V番号が見えない問題を避けるため、V番号を先頭へ
                strategy_label = f"V{c.variant_id} / {c.scheme_name} / {c.progression_name}"
                print(
                    f"{i:>4}  "
                    f"{strategy_label[:55]:<55}  "
                    f"{s.trials:>8d}  "
                    f"{s.success_rate*100:>7.3f}%  "
                    f"[{lo*100:>6.2f}%,{hi*100:>6.2f}%]  "
                    f"{s.bankrupt_rate*100:>7.3f}%  "
                    f"{s.avg_roi*100:>8.3f}%  "
                    f"{s.avg_steps:>9.1f}"
                )


def write_csv(stats: Dict[str, Stats], combo_by_name: Dict[str, Combo], path: str) -> None:
    rows = list(stats.values())
    rows.sort(key=_sort_key, reverse=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "initial",
                "target",
                "scheme",
                "progression",
                "variant_id",
                "variant_name",
                "combo",
                "trials",
                "success_rate",
                "ci_low",
                "ci_high",
                "bankrupt_rate",
                "avg_final",
                "avg_roi",
                "avg_steps",
            ]
        )
        for s in rows:
            lo, hi = wilson_score_interval(s.success_count, s.trials)
            c = combo_by_name.get(s.name)
            w.writerow(
                [
                    "" if c is None else c.initial_bankroll,
                    "" if c is None else c.target_bankroll,
                    "" if c is None else c.scheme_name,
                    "" if c is None else c.progression_name,
                    "" if c is None else c.variant_id,
                    "" if c is None else c.variant_name,
                    s.name,
                    s.trials,
                    s.success_rate,
                    lo,
                    hi,
                    s.bankrupt_rate,
                    s.avg_final,
                    s.avg_roi,
                    s.avg_steps,
                ]
            )


def write_markdown_report(
    path: str,
    stats: Dict[str, Stats],
    combo_by_name: Dict[str, Combo],
    initials: Sequence[float],
    targets: Sequence[float],
    trials_per_combo: int,
    max_steps: int,
    la_partage: bool,
    top_overall: int,
    top_each: int,
    elapsed_sec: float,
) -> None:
    """結果をMarkdownで保存する（CSVの代替）。"""

    rows = list(stats.values())
    rows.sort(key=_sort_key, reverse=True)

    def fmt_pct(x: float) -> str:
        return f"{x*100:.3f}%"

    def md_table_header(cols: List[str]) -> str:
        return "| " + " | ".join(cols) + " |\n" + "|" + "|".join(["---"] * len(cols)) + "|\n"

    def md_row(cols: List[str]) -> str:
        return "| " + " | ".join(cols) + " |\n"

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# ルーレット戦略シミュレーション v2 レポート\n\n")
        f.write(f"生成日時: {now}\n\n")

        f.write("## 前提（モデル）\n")
        f.write("- ルーレット: シングルゼロ(0)\n")
        f.write("- チップ刻み: $0.5\n")
        f.write(f"- 0の救済（La Partage/En Prison）: {'有効' if la_partage else '無効'}\n")
        f.write("- 配当（純利益）:\n")
        f.write("  - 赤/黒（等倍）: +1x / -1x\n")
        f.write("  - コーナー(4数字): +8x / -1x\n")
        f.write("  - スプリット(2数字): +17x / -1x\n\n")

        f.write("## 実験条件\n")
        f.write(f"- 初期資金候補: {list(initials)}\n")
        f.write(f"- 目標候補: {list(targets)}\n")
        f.write("- 備考: target <= initial の組合せはシミュレーション対象外\n")
        f.write(f"- 1コンボあたり試行回数: {trials_per_combo:,}\n")
        f.write(f"- 1試行あたり最大スピン数（観察込み）: {max_steps:,}\n")
        f.write(f"- 計測時間（概算）: {elapsed_sec:.1f} sec\n\n")

        f.write("## ベット構成（ID）\n")
        schemes = build_default_schemes()
        for i, s in enumerate(schemes, start=1):
            if s.desired_numbers:
                f.write(f"- {i}: {s.name}（狙い数字={','.join(map(str, s.desired_numbers))}）\n")
            else:
                f.write(f"- {i}: {s.name}\n")
        f.write("\n")

        f.write("## 進行法\n")
        for p in build_progression_specs():
            f.write(f"- {p.name}\n")
        f.write("\n")

        f.write("## バリエーション（V番号の意味）\n")
        for v in build_variants():
            f.write(f"- V{v.vid}: {v.name}\n")
        f.write("\n")

        # 全体ランキング
        f.write(f"## 全体ランキング Top{top_overall}\n")
        f.write("（到達率が高い順。同率は破産率が低い方、さらに平均ROIが高い方を上位）\n\n")
        cols = ["rank", "combo", "trials", "success", "CI95%", "bankrupt", "avg_roi", "avg_steps"]
        f.write(md_table_header(cols))
        for i, s in enumerate(rows[:top_overall], start=1):
            lo, hi = wilson_score_interval(s.success_count, s.trials)
            f.write(
                md_row(
                    [
                        str(i),
                        s.name,
                        str(s.trials),
                        fmt_pct(s.success_rate),
                        f"[{fmt_pct(lo)},{fmt_pct(hi)}]",
                        fmt_pct(s.bankrupt_rate),
                        fmt_pct(s.avg_roi),
                        f"{s.avg_steps:.1f}",
                    ]
                )
            )
        f.write("\n")

        # 初期→目標別
        f.write(f"## 初期資金→目標ごとのランキング Top{top_each}\n\n")
        initials_sorted = sorted(set(float(x) for x in initials))
        targets_sorted = sorted(set(float(x) for x in targets))

        for init in initials_sorted:
            for target in targets_sorted:
                if target <= init:
                    continue

                sub: List[Stats] = []
                for name, st in stats.items():
                    c = combo_by_name.get(name)
                    if c is None:
                        continue
                    if c.initial_bankroll == init and c.target_bankroll == target:
                        sub.append(st)
                if not sub:
                    continue
                sub.sort(key=_sort_key, reverse=True)

                f.write(f"### 初期${init:g} → 目標${target:g}\n\n")
                cols2 = ["rank", "strategy", "trials", "success", "CI95%", "bankrupt", "avg_roi", "avg_steps"]
                f.write(md_table_header(cols2))
                for r, s in enumerate(sub[:top_each], start=1):
                    c = combo_by_name[s.name]
                    lo, hi = wilson_score_interval(s.success_count, s.trials)
                    label = f"V{c.variant_id} / {c.scheme_name} / {c.progression_name}"
                    f.write(
                        md_row(
                            [
                                str(r),
                                label,
                                str(s.trials),
                                fmt_pct(s.success_rate),
                                f"[{fmt_pct(lo)},{fmt_pct(hi)}]",
                                fmt_pct(s.bankrupt_rate),
                                fmt_pct(s.avg_roi),
                                f"{s.avg_steps:.1f}",
                            ]
                        )
                    )
                f.write("\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ルーレット戦略シミュレーター v2（全組合せを公平比較）")
    p.add_argument("--trials-per-combo", type=int, default=DEFAULT_TRIALS_PER_COMBO, help="1コンボあたりの試行回数")
    p.add_argument("--seed", type=int, default=42, help="乱数シード")
    p.add_argument("--top", type=int, default=10, help="ランキング表示件数")
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="1試行の最大スピン数（観察込み）")
    p.add_argument(
        "--roulette-la-partage",
        action="store_true",
        help="0が出た時に半額返る（La Partage/En Prison相当）を有効化",
    )
    p.add_argument("--no-progress", action="store_true", help="進捗バーを出さない")
    # CSVは残すが、主出力はMarkdownに寄せる
    p.add_argument("--csv", type=str, default=None, help="(任意) 結果をCSV出力（例: out.csv）")
    p.add_argument("--md", type=str, default="report.md", help="結果レポートをMarkdownで出力（例: report.md）")

    # 速度・探索用のフィルタ（全部回すと非常に時間がかかるため）
    p.add_argument(
        "--initials",
        type=str,
        default=",".join(str(x).rstrip("0").rstrip(".") for x in DEFAULT_INITIALS),
        help="初期資金の候補（カンマ区切り。例: '50,100' または '50'）",
    )
    p.add_argument(
        "--targets",
        type=str,
        default=",".join(str(x).rstrip("0").rstrip(".") for x in DEFAULT_TARGETS),
        help="目標金額の候補（カンマ区切り。例: '150,200'）",
    )
    p.add_argument(
        "--schemes",
        type=str,
        default=",".join(str(x) for x in DEFAULT_SCHEME_IDS),
        help="ベット構成ID（1..5）をカンマ区切りで指定（例: '1'）",
    )
    p.add_argument(
        "--variants",
        type=str,
        default=None if DEFAULT_VARIANT_IDS is None else ",".join(str(x) for x in DEFAULT_VARIANT_IDS),
        help="試行バリエーションID（1..9）をカンマ区切りで指定（未指定なら適用可能なもの全て）",
    )
    p.add_argument(
        "--progressions",
        type=str,
        default=None if DEFAULT_PROGRESSION_NAMES is None else ",".join(DEFAULT_PROGRESSION_NAMES),
        help="進行法名をカンマ区切りで指定（例: 'Flat（フラット）,Martingale（マーチンゲール）'）。未指定なら全て。",
    )
    return p.parse_args()


def _parse_csv_floats(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _parse_csv_ints(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_csv_strings(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def main() -> None:
    args = parse_args()

    t0 = datetime.now()

    initials = _parse_csv_floats(args.initials)
    targets = _parse_csv_floats(args.targets)
    schemes = _parse_csv_ints(args.schemes)
    variants = None if args.variants is None else _parse_csv_ints(args.variants)
    progressions = None if args.progressions is None else _parse_csv_strings(args.progressions)

    print("\n" + "=" * 90)
    print("ルーレット戦略シミュレーション v2")
    print("=" * 90)
    print("前提：シングルゼロ(0) / チップ刻み$0.5 / (1)(2)(3)の固定ベット構成")
    print(f"初期資金候補: {initials}  / 目標候補: {targets}")
    print(f"La Partage: {'有効' if args.roulette_la_partage else '無効'}")
    print(f"1コンボあたり試行回数: {args.trials_per_combo:,}")
    print(f"max_steps: {args.max_steps:,}（観察スピンもカウント）")
    print(f"構成ID: {schemes} / variants: {variants if variants is not None else 'auto'}")

    # 目標<=初期 の組合せは build_combos で除外する（ユーザー要望）

    # 実行前ガイド（V番号が何か分からない問題の解消）
    print_scheme_guide()
    print_progression_guide()
    print_variant_guide()

    # 進捗バーはデフォルト表示（ユーザー要望）
    # ただし明示的に --no-progress なら非表示
    stats = run_all(
        seed=args.seed,
        trials_per_combo=args.trials_per_combo,
        max_steps=args.max_steps,
        la_partage=args.roulette_la_partage,
        no_progress=args.no_progress,
        initials=initials,
        targets=targets,
        scheme_ids=schemes,
        variant_ids=variants,
        progression_names=progressions,
    )

    # 全体ランキング（参考）
    print_ranking(stats, top_k=args.top)

    # (初期資金, 目標) ごとに Top10（ユーザー要望）
    combo_by_name: Dict[str, Combo] = getattr(run_all, "combo_by_name")  # type: ignore[attr-defined]
    print_rankings_by_initial_target(
        stats=stats,
        combo_by_name=combo_by_name,
        initials=initials,
        targets=targets,
        top_k=10,
    )

    if args.csv:
        write_csv(stats, combo_by_name=combo_by_name, path=args.csv)
        print(f"\nCSVを書き出しました: {args.csv}")

    # Markdownレポート（ユーザー要望：CSVではなくmd）
    t1 = datetime.now()
    elapsed = (t1 - t0).total_seconds()
    if args.md:
        write_markdown_report(
            path=args.md,
            stats=stats,
            combo_by_name=combo_by_name,
            initials=initials,
            targets=targets,
            trials_per_combo=args.trials_per_combo,
            max_steps=args.max_steps,
            la_partage=args.roulette_la_partage,
            top_overall=args.top,
            top_each=10,
            elapsed_sec=elapsed,
        )
        print(f"\nMarkdownレポートを書き出しました: {args.md}")

    print("\n補足：")
    print("- 期待値は全手法でマイナスです（ルーレットの構造上）。")
    print("- ただし『短期で目標に到達する確率』は、進行法・トリガー待ちで変わります。")
    print("- 到達率が高い＝安全とは限りません（破産率/平均ROIも合わせて見てください）。")


if __name__ == "__main__":
    main()
