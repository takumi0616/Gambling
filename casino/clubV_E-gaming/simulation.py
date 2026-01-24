
"""Club V E-gaming（ホーチミン想定）バカラ/ルーレットの戦略シミュレーション

要件（ユーザー指定）
------------------
* 入店先：Club V E-gaming を想定
* 対象ゲーム：バカラ or ルーレットのみ
* 初期資金：$100
* 目標：$200 到達
* 破産：$0 到達
* 戦略：少なくとも「計画書の15種類」を全部実装 + 大胆手法（オールイン/ハーフ等）も追加
* 1試行ごとに戦略をランダム選択して実施し、十分回して最適を探索
* 進捗バー表示（tqdm）
* 結果は上位10戦略をランキングで表示
* コメント/出力は日本語中心

注意（重要）
------------
このプログラムは「勝ちやすい戦略」を保証するものではなく、
与えたゲーム条件・最低ベット・ストップ条件に基づくモンテカルロシミュレーションです。

Club V の情報を反映した主な前提
-------------------------------
* バカラ：Super 6 を想定
    - Player 勝ちの配当は 1:1
    - Banker 勝ちの配当は、通常 1:1 ではなく「勝っても半額(=0.5倍)」とする（Super 6の代表的ルール）
    - Tie（引き分け）配当やサイドベットはハウスエッジが極端に高いので、
      基本は評価対象から外しつつ、"悪手"として一部戦略にのみ含める
    - 牌/カードの枚数依存は無視（無限シュー近似）
* ルーレット：シングルゼロ（0）を想定（ヨーロピアン）
    - Outside（赤/黒・偶/奇）は 18/37 の勝率、勝てば 1:1
    - 0 が出た時の救済（La Partage/En Prison）は「不明」なのでデフォルト無効
      ※有効化したい場合は CLI で --roulette-la-partage を指定
* 最低ベット：
    - バカラ：$20（Club V テーブル表より）
    - ルーレット：Outside を $13（計画書の例：赤/黒/偶奇が $13~）
      ただし「2x2（コーナー）を$0.50で賭けられる場所が3箇所固定」という制約を再現するため、
      コーナー（4数字）に関する戦略は “安い3箇所” のみを使えるものとして実装する

実行例
------
python src/Gambling/casino/clubV_E-gaming/simulation.py --trials-per-strategy 10000 --seed 42 --estimate

特定の手法を除外/絞り込みしたい場合
--------------------------------
* 戦略名一覧を表示（除外パターンを考えるのに便利）
  python src/Gambling/casino/clubV_E-gaming/simulation.py --list-strategies

* 除外（正規表現、複数指定OK）
  # 例：Tie関連と All-In を除外
  python src/Gambling/casino/clubV_E-gaming/simulation.py --exclude 'Tie|T \+' --exclude 'All-In'

* 絞り込み
  python src/Gambling/casino/clubV_E-gaming/simulation.py --trials-per-strategy 10000 --exclude 'All-In'

python src/Gambling/casino/clubV_E-gaming/simulation.py \
  --include 'バカラSuper6】P' \
  --exclude 'All-In'

python src/Gambling/casino/clubV_E-gaming/simulation.py \
  --include 'ルーレット0' \
  --trials-per-strategy 10000 \
  --exclude 'All-In' \
  --seed 42 \
  --estimate

* ルーレット「空回りなし」の連続回数ベース戦略（新規追加）だけを見たい場合
  # 例：マンシュリアン風（観察あり）を除外し、連続系（"連続" を含む戦略名）だけ
  python src/Gambling/casino/clubV_E-gaming/simulation.py \
    --include 'ルーレット0' \
    --include '連続' \
    --exclude 'マンシュリアン風' \
    --trials-per-strategy 10000 \
    --seed 42 \
    --estimate
"""

from __future__ import annotations

import argparse
import math
import random
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol, Tuple

from tqdm import tqdm


# ============================
# 共通：データ構造
# ============================


@dataclass(frozen=True)
class TrialResult:
    """1試行の結果"""

    strategy_name: str
    success: bool
    final_bankroll: float
    steps: int
    roi: float  # (final - initial) / initial
    bankrupt: bool


@dataclass
class StrategyStats:
    """戦略ごとの集計"""

    name: str
    trials: int = 0
    success_count: int = 0
    bankrupt_count: int = 0
    total_roi: float = 0.0
    total_steps: int = 0

    def add(self, r: TrialResult) -> None:
        self.trials += 1
        self.success_count += int(r.success)
        self.bankrupt_count += int(r.bankrupt)
        self.total_roi += r.roi
        self.total_steps += r.steps

    @property
    def success_rate(self) -> float:
        return 0.0 if self.trials == 0 else self.success_count / self.trials

    @property
    def bankrupt_rate(self) -> float:
        return 0.0 if self.trials == 0 else self.bankrupt_count / self.trials

    @property
    def avg_roi(self) -> float:
        return 0.0 if self.trials == 0 else self.total_roi / self.trials

    @property
    def avg_steps(self) -> float:
        return 0.0 if self.trials == 0 else self.total_steps / self.trials


@dataclass(frozen=True)
class Config:
    initial_bankroll: float = 100.0
    target_bankroll: float = 200.0
    stop_win: Optional[float] = None  # None の場合 target_bankroll と同じ
    stop_loss: Optional[float] = None  # None の場合 0

    # ルーレット設定
    roulette_la_partage: bool = False
    roulette_outside_min_bet: float = 13.0
    roulette_chip: float = 0.50  # ユーザー指定：ルーレットは50セント刻み

    # Club V テーブル情報（推定）
    baccarat_min_bet: float = 20.0
    baccarat_chip: float = 10.0  # ユーザー指定：バカラは10ドル刻み

    # 上限：無限に回さないための安全装置（1試行あたりの最大ベット回数）
    max_steps_per_trial: int = 50_000


class Strategy(Protocol):
    """戦略インタフェース"""

    name: str

    def run(self, rng: random.Random, cfg: Config) -> TrialResult:
        ...


# ============================
# ゲームモデル
# ============================


class Roulette:
    """ヨーロピアン（0のみ）ルーレットモデル"""

    # 便宜上、赤/黒の勝率は 18/37 とする（0 は負け扱い）
    P_OUTSIDE_WIN = 18.0 / 37.0

    def __init__(self, la_partage: bool):
        self.la_partage = la_partage

    def spin_outside_even_money(self, rng: random.Random, bet: float) -> float:
        """赤/黒・偶/奇などの等倍賭け。戻り値は損益（+bet, -bet, または0で半額返還など）"""

        # 0 が出る確率 1/37。0で救済がある場合は半額返る（= -bet/2）。
        u = rng.random()
        if u < 1.0 / 37.0:
            return -bet / 2.0 if self.la_partage else -bet
        # 残りは 36/37 で赤/黒が決まる。outside勝率は 18/37。
        # ただし上で 0 を分岐済みなので、ここでは 36/37 の中で 18/36。
        # しかし簡潔にするため、先に0を切った後に 0.5 で決めてもOK。
        # 結果は同じなのでここは 0.5 とする。
        if rng.random() < 0.5:
            return +bet
        return -bet

    def bet_color(self, rng: random.Random, bet: float, color: str) -> float:
        """赤/黒に賭ける（実際の出目0〜36で判定する）。

        * color: 'R' or 'B'
        * 0 が出た場合は負け扱い（La Partage が有効なら半額返還）
        """
        if color not in ("R", "B"):
            raise ValueError("color must be 'R' or 'B'")

        n = self.spin_number(rng)
        if n == 0:
            return -bet / 2.0 if self.la_partage else -bet

        win = self.is_red(n) if color == "R" else self.is_black(n)
        return +bet if win else -bet

    def spin_number(self, rng: random.Random) -> int:
        """0〜36 の出目（整数）を返す。"""
        return rng.randrange(37)

    @staticmethod
    def is_red(n: int) -> bool:
        """赤/黒の定義（ヨーロピアン標準）。0は赤黒なし扱い。"""
        if n == 0:
            return False
        red = {1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36}
        return n in red

    @staticmethod
    def is_black(n: int) -> bool:
        if n == 0:
            return False
        return not Roulette.is_red(n)

    @staticmethod
    def is_even(n: int) -> bool:
        return n != 0 and (n % 2 == 0)

    @staticmethod
    def is_odd(n: int) -> bool:
        return n != 0 and (n % 2 == 1)

    # 「2x2（コーナー）」を $0.50 で賭けられる固定3箇所
    CHEAP_CORNERS = (
        (1, 2, 4, 5),
        (2, 3, 5, 6),
        (4, 5, 7, 8),
    )

    def spin_corner(self, rng: random.Random, bet: float) -> float:
        """コーナー（4数字）賭け。勝てば 8:1（賭け金含めると 9倍払い）。

        ルーレットの一般的な配当は「8倍の純利益」なので、損益として +8*bet。
        """

        # 4/37で当たり
        if rng.random() < 4.0 / 37.0:
            return +8.0 * bet
        return -bet


class BaccaratSuper6:
    """Super 6 バカラ（無限シュー近似）"""

    # ここでは「一般的な8デックバカラ」の勝率近似を使う。
    # 正確性よりも戦略比較の相対性を優先。
    # よく知られた近似（通常バカラ）
    #   P(Player) ~ 0.4462
    #   P(Banker) ~ 0.4586
    #   P(Tie)    ~ 0.0952
    # Super6 でも勝率自体は大きくは変わらないとして流用する。
    P_PLAYER = 0.4462
    P_BANKER = 0.4586
    P_TIE = 0.0952

    def deal(self, rng: random.Random) -> str:
        """結果 'P' 'B' 'T' を返す"""
        u = rng.random()
        if u < self.P_PLAYER:
            return "P"
        if u < self.P_PLAYER + self.P_BANKER:
            return "B"
        return "T"

    def bet_player(self, rng: random.Random, bet: float) -> float:
        """Player賭け：勝てば +bet、負ければ -bet、Tieは押し（0）"""
        r = self.deal(rng)
        if r == "P":
            return +bet
        if r == "B":
            return -bet
        return 0.0

    def bet_banker_super6(self, rng: random.Random, bet: float) -> float:
        """Super6のBanker賭け。

        代表的ルール：Bankerが勝ったら「半額払い（0.5倍）」
        （= 純利益 +0.5*bet）
        """
        r = self.deal(rng)
        if r == "B":
            return +0.5 * bet
        if r == "P":
            return -bet
        return 0.0

    def bet_tie(self, rng: random.Random, bet: float) -> float:
        """Tie賭け（超不利）。当たると8:1を仮定（損益+8*bet）。"""
        r = self.deal(rng)
        if r == "T":
            return +8.0 * bet
        return -bet


# ============================
# ベット進行（15種 + 追加）
# ============================


class Progression(Protocol):
    """賭け金進行（負けた/勝った/押しで次の賭け額をどうするか）"""

    name: str

    def reset(self) -> None:
        ...

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        ...

    def on_outcome(self, net_profit: float) -> None:
        ...


class FlatBet:
    name = "Flat Bet（フラット：常に最低ベット）"

    def reset(self) -> None:
        pass

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        return min(base_bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        pass


class Martingale:
    name = "Martingale（マーチンゲール：負けたら倍）"

    def __init__(self, max_losing_streak: int = 6):
        self.max_losing_streak = max_losing_streak
        self._k = 0

    def reset(self) -> None:
        self._k = 0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * (2**self._k)
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._k = 0
        elif net_profit < 0:
            self._k = min(self._k + 1, self.max_losing_streak)


class GrandMartingale:
    name = "Grand Martingale（グランドマーチン：負けたら倍+α）"

    def __init__(self, max_losing_streak: int = 6, alpha_units: int = 1):
        self.max_losing_streak = max_losing_streak
        self.alpha_units = alpha_units
        self._k = 0

    def reset(self) -> None:
        self._k = 0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * (2**self._k) + base_bet * self.alpha_units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._k = 0
        elif net_profit < 0:
            self._k = min(self._k + 1, self.max_losing_streak)


class Paroli:
    name = "Paroli（パロリ：勝ったら倍／3連勝でリセット）"

    def __init__(self, max_winning_streak: int = 3):
        self.max_winning_streak = max_winning_streak
        self._k = 0

    def reset(self) -> None:
        self._k = 0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * (2**self._k)
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._k += 1
            if self._k >= self.max_winning_streak:
                self._k = 0
        elif net_profit < 0:
            self._k = 0


class Fibonacci:
    name = "Fibonacci（フィボナッチ）"

    def __init__(self, max_index: int = 12):
        self.max_index = max_index
        self._i = 0
        self._fib = [1, 1]
        for _ in range(2, max_index + 1):
            self._fib.append(self._fib[-1] + self._fib[-2])

    def reset(self) -> None:
        self._i = 0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * self._fib[self._i]
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._i = max(0, self._i - 2)
        elif net_profit < 0:
            self._i = min(self.max_index, self._i + 1)


class ReverseFibonacci:
    name = "Rev. Fibonacci（逆フィボナッチ：勝つと進む）"

    def __init__(self, max_index: int = 12):
        self.max_index = max_index
        self._i = 0
        self._fib = [1, 1]
        for _ in range(2, max_index + 1):
            self._fib.append(self._fib[-1] + self._fib[-2])

    def reset(self) -> None:
        self._i = 0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * self._fib[self._i]
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._i = min(self.max_index, self._i + 1)
        elif net_profit < 0:
            self._i = max(0, self._i - 2)


class DAlembert:
    name = "D'Alembert（ダランベール：負けたら+1u、勝ったら-1u）"

    def __init__(self, max_units: int = 50):
        self.max_units = max_units
        self._units = 1

    def reset(self) -> None:
        self._units = 1

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * self._units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._units = max(1, self._units - 1)
        elif net_profit < 0:
            self._units = min(self.max_units, self._units + 1)


class RevDAlembert:
    name = "Rev. D'Alembert（逆ダランベール：勝ったら+1u）"

    def __init__(self, max_units: int = 50):
        self.max_units = max_units
        self._units = 1

    def reset(self) -> None:
        self._units = 1

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * self._units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._units = min(self.max_units, self._units + 1)
        elif net_profit < 0:
            self._units = max(1, self._units - 1)


class OscarsGrind:
    name = "Oscar's Grind（オスカーグラインド）"

    def __init__(self, max_units: int = 50):
        self.max_units = max_units
        self._target_profit_units = 1
        self._profit_units = 0
        self._bet_units = 1

    def reset(self) -> None:
        self._target_profit_units = 1
        self._profit_units = 0
        self._bet_units = 1

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * self._bet_units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._profit_units += 1
            if self._profit_units >= self._target_profit_units:
                # 1ユニット利益達成でセッションをリセット
                self._profit_units = 0
                self._bet_units = 1
            else:
                self._bet_units = min(self.max_units, self._bet_units + 1)
        elif net_profit < 0:
            # 負けたらベットは据え置き
            self._bet_units = max(1, self._bet_units - 1)


class LabouchereSimplified:
    name = "Labouchere（ラブーシェール：簡易）"

    def __init__(self, sequence: Optional[List[int]] = None, max_len: int = 20):
        self._init_seq = sequence or [1, 2, 3, 4]
        self.max_len = max_len
        self._seq: List[int] = []

    def reset(self) -> None:
        self._seq = list(self._init_seq)

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        if not self._seq:
            self._seq = list(self._init_seq)
        if len(self._seq) == 1:
            units = self._seq[0]
        else:
            units = self._seq[0] + self._seq[-1]
        bet = base_bet * units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if not self._seq:
            self._seq = list(self._init_seq)
        if net_profit > 0:
            # 先頭と末尾を消す
            if len(self._seq) >= 2:
                self._seq = self._seq[1:-1]
            else:
                self._seq = []
        elif net_profit < 0:
            # 直前のベットユニットを末尾に追加（簡易：先頭+末尾 or 先頭）
            if len(self._seq) == 1:
                units = self._seq[0]
            else:
                units = self._seq[0] + self._seq[-1]
            self._seq.append(units)
            if len(self._seq) > self.max_len:
                # 長くなりすぎたらリセット
                self._seq = list(self._init_seq)


class ReverseLabouchereSimplified:
    name = "Reverse Labouchere（逆ラブーシェール：簡易）"

    def __init__(self, sequence: Optional[List[int]] = None, max_len: int = 20):
        self._init_seq = sequence or [1, 2, 3, 4]
        self.max_len = max_len
        self._seq: List[int] = []

    def reset(self) -> None:
        self._seq = list(self._init_seq)

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        if not self._seq:
            self._seq = list(self._init_seq)
        if len(self._seq) == 1:
            units = self._seq[0]
        else:
            units = self._seq[0] + self._seq[-1]
        bet = base_bet * units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            # 勝ったらベットユニットを末尾に追加
            if len(self._seq) == 1:
                units = self._seq[0]
            else:
                units = self._seq[0] + self._seq[-1]
            self._seq.append(units)
            if len(self._seq) > self.max_len:
                self._seq = list(self._init_seq)
        elif net_profit < 0:
            # 負けたら先頭と末尾を消す
            if len(self._seq) >= 2:
                self._seq = self._seq[1:-1]
            else:
                self._seq = []


class MonteCarloSimplified:
    name = "Monte Carlo（モンテカルロ：簡易）"

    def __init__(self, sequence: Optional[List[int]] = None, max_len: int = 30):
        self._init_seq = sequence or [1, 2, 3]
        self.max_len = max_len
        self._seq: List[int] = []

    def reset(self) -> None:
        self._seq = list(self._init_seq)

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        if not self._seq:
            self._seq = list(self._init_seq)
        units = self._seq[0] + self._seq[-1] if len(self._seq) >= 2 else self._seq[0]
        bet = base_bet * units
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if not self._seq:
            self._seq = list(self._init_seq)
        if net_profit > 0:
            # 勝ったら先頭と末尾を消す
            if len(self._seq) >= 2:
                self._seq = self._seq[1:-1]
            else:
                self._seq = []
        elif net_profit < 0:
            # 負けたら末尾に先頭+末尾を追加
            units = self._seq[0] + self._seq[-1] if len(self._seq) >= 2 else self._seq[0]
            self._seq.append(units)
            if len(self._seq) > self.max_len:
                self._seq = list(self._init_seq)


class OneThreeTwoSix:
    name = "1-3-2-6 System（ワンスリー・ツー・シックス）"

    def __init__(self):
        self._seq = [1, 3, 2, 6]
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * self._seq[self._i]
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._i += 1
            if self._i >= len(self._seq):
                self._i = 0
        elif net_profit < 0:
            self._i = 0


class ProportionalTenPercent:
    name = "Proportional（資金の10%を賭ける）"

    def reset(self) -> None:
        pass

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = bankroll * 0.10
        bet = max(base_bet, bet)
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        pass


class Goodman1235:
    name = "Goodman（1235：簡易）"

    def __init__(self):
        self._seq = [1, 2, 3, 5]
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * self._seq[self._i]
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._i = 0
        elif net_profit < 0:
            self._i = min(len(self._seq) - 1, self._i + 1)


class JamesBond:
    name = "James Bond（ジェームズボンド：1-2-4想定）"

    def __init__(self):
        # 本来は分散賭け等だが、ここでは簡易に「損失時に 1,2,4 と増やす」
        self._seq = [1, 2, 4]
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * self._seq[self._i]
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._i = 0
        elif net_profit < 0:
            self._i = min(len(self._seq) - 1, self._i + 1)


class SixSixSix:
    name = "666 Strategy（6-6-6：簡易）"

    def __init__(self):
        self._seq = [6, 6, 6]
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = base_bet * self._seq[self._i]
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        if net_profit > 0:
            self._i = 0
        elif net_profit < 0:
            self._i = (self._i + 1) % len(self._seq)


# 追加（大胆手法）
class AllIn:
    name = "All-In（オールイン：毎回全額）"

    def reset(self) -> None:
        pass

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        return bankroll

    def on_outcome(self, net_profit: float) -> None:
        pass


class HalfIn:
    name = "Half-In（ハーフ：毎回資金の50%）"

    def reset(self) -> None:
        pass

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        bet = bankroll * 0.50
        bet = max(base_bet, bet)
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        pass


# ============================
# オッズ（配当倍率）に合わせた進行法の補正
# ============================


class ProfitTargetProgressionAdapter:
    """進行法を「純利益倍率（odds）」に合わせて補正するアダプタ。

    背景：
    - マーチン等の多くは『等倍(1:1)』を前提に設計される
    - コーナー(8:1)のような高配当や、Banker半額のような低配当では
      "倍にすれば回収" が成立しない

    ここでは「次の勝ちで (累積損失 + 目標利益) を回収する」方針で補正する。
    - odds = 1.0 なら通常のマーチン（+1単位利益回収）に近い
    - odds = 8.0 なら必要ベットが小さくなる
    """

    name: str

    def __init__(self, inner: Progression, odds: float):
        if odds <= 0:
            raise ValueError("odds must be > 0")
        self.inner = inner
        self.odds = odds
        self.name = f"{inner.name}（オッズ補正{odds:g}x）"
        self._loss_accum: float = 0.0  # 累積損失（ドル）

    def reset(self) -> None:
        self.inner.reset()
        self._loss_accum = 0.0

    def next_bet(self, base_bet: float, bankroll: float) -> float:
        raw = self.inner.next_bet(base_bet, bankroll)

        # innerが提案するbetより小さくはしない（innerの思想を尊重）
        # ただし odds を考慮した「回収に必要なベット」よりは大きくする。
        target_profit = base_bet  # 1勝で得たい利益（=最低ベット1回分）
        needed = (self._loss_accum + target_profit) / self.odds

        bet = max(raw, needed, base_bet)
        return min(bet, bankroll)

    def on_outcome(self, net_profit: float) -> None:
        self.inner.on_outcome(net_profit)
        if net_profit < 0:
            self._loss_accum += (-net_profit)
        elif net_profit > 0:
            # 勝てたら累積損失を減らす（回収した分）
            self._loss_accum = max(0.0, self._loss_accum - net_profit)


# ============================
# 戦略（ゲーム x 進行）
# ============================


def _round_to_chip(amount: float, chip: float) -> float:
    """カジノのチップ刻みに丸める（刻みの倍数にする）。"""
    if chip <= 0:
        return amount
    # 小数誤差対策でround
    units = math.floor(amount / chip + 1e-9)
    return round(units * chip, 10)


def _stop_thresholds(cfg: Config) -> Tuple[float, float]:
    stop_win = cfg.stop_win if cfg.stop_win is not None else cfg.target_bankroll
    stop_loss = cfg.stop_loss if cfg.stop_loss is not None else 0.0
    return stop_win, stop_loss


class BaccaratStrategy:
    """Super6バカラで「Player or Banker or Tie」に賭け続ける戦略"""

    def __init__(self, bet_side: str, progression: Progression):
        assert bet_side in ("P", "B", "T")
        self.bet_side = bet_side
        self.progression = progression
        self.name = f"【バカラSuper6】{bet_side} + {progression.name}"

    def run(self, rng: random.Random, cfg: Config) -> TrialResult:
        game = BaccaratSuper6()
        bankroll = cfg.initial_bankroll
        stop_win, stop_loss = _stop_thresholds(cfg)
        steps = 0

        self.progression.reset()

        while True:
            if bankroll >= stop_win:
                return TrialResult(self.name, True, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, False)
            if bankroll <= stop_loss or bankroll <= 0:
                return TrialResult(self.name, False, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, True)
            if steps >= cfg.max_steps_per_trial:
                # 打ち切り（長期戦になりすぎた場合）
                return TrialResult(self.name, bankroll >= cfg.target_bankroll, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, bankroll <= 0)

            if bankroll < cfg.baccarat_min_bet:
                # そもそも最低ベットを満たさない（カジノ側の制約でプレイ不可）
                return TrialResult(
                    self.name,
                    False,
                    bankroll,
                    steps,
                    (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll,
                    False,
                )

            bet = self.progression.next_bet(cfg.baccarat_min_bet, bankroll)
            bet = _round_to_chip(min(bet, bankroll), cfg.baccarat_chip)
            bet = max(cfg.baccarat_min_bet, bet)
            bet = min(bet, bankroll)

            if self.bet_side == "P":
                pnl = game.bet_player(rng, bet)
            elif self.bet_side == "B":
                pnl = game.bet_banker_super6(rng, bet)
            else:
                pnl = game.bet_tie(rng, bet)

            bankroll += pnl
            steps += 1
            self.progression.on_outcome(pnl)


class RouletteOutsideStrategy:
    """ルーレット等倍賭け（赤/黒など）"""

    def __init__(self, progression: Progression):
        self.progression = progression
        self.name = f"【ルーレット0】Outside（赤黒等） + {progression.name}"

    def run(self, rng: random.Random, cfg: Config) -> TrialResult:
        game = Roulette(cfg.roulette_la_partage)
        bankroll = cfg.initial_bankroll
        stop_win, stop_loss = _stop_thresholds(cfg)
        steps = 0

        self.progression.reset()

        while True:
            if bankroll >= stop_win:
                return TrialResult(self.name, True, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, False)
            if bankroll <= stop_loss or bankroll <= 0:
                return TrialResult(self.name, False, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, True)
            if steps >= cfg.max_steps_per_trial:
                return TrialResult(self.name, bankroll >= cfg.target_bankroll, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, bankroll <= 0)

            if bankroll < cfg.roulette_outside_min_bet:
                # 最低ベット未満でプレイ不可
                return TrialResult(
                    self.name,
                    False,
                    bankroll,
                    steps,
                    (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll,
                    False,
                )

            bet = self.progression.next_bet(cfg.roulette_outside_min_bet, bankroll)
            bet = _round_to_chip(min(bet, bankroll), cfg.roulette_chip)
            bet = max(cfg.roulette_outside_min_bet, bet)
            bet = min(bet, bankroll)

            # 実盤面を使って判定（色は固定で黒に賭ける：期待値は赤でも同じ）
            pnl = game.bet_color(rng, bet, color="B")
            bankroll += pnl
            steps += 1
            self.progression.on_outcome(pnl)


class RouletteCornerCheapStrategy:
    """固定3箇所の安いコーナー（2x2）だけを使う戦略。

    * 50セントで打てる固定3箇所があるという注意点を尊重する。
    * ここでは「どのコーナーが当たるか」は運なので、場所は関係ない（4/37）
      ただしベット単価が安いという点だけを活用する。
    """

    def __init__(self, progression: Progression, cheap_corner_bet: float = 0.50):
        self.progression = progression
        self.cheap_corner_bet = cheap_corner_bet
        self.name = f"【ルーレット0】固定3箇所コーナー($0.50) + {progression.name}"

    def run(self, rng: random.Random, cfg: Config) -> TrialResult:
        game = Roulette(cfg.roulette_la_partage)
        bankroll = cfg.initial_bankroll
        stop_win, stop_loss = _stop_thresholds(cfg)
        steps = 0
        self.progression.reset()

        # コーナーの最低ベットは $0.50 とする（ただし資金がそれ未満なら打てない）
        base_bet = self.cheap_corner_bet

        while True:
            if bankroll >= stop_win:
                return TrialResult(self.name, True, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, False)
            if bankroll <= stop_loss or bankroll <= 0:
                return TrialResult(self.name, False, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, True)
            if steps >= cfg.max_steps_per_trial:
                return TrialResult(self.name, bankroll >= cfg.target_bankroll, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, bankroll <= 0)

            if bankroll < base_bet:
                return TrialResult(
                    self.name,
                    False,
                    bankroll,
                    steps,
                    (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll,
                    False,
                )

            bet = self.progression.next_bet(base_bet, bankroll)
            bet = _round_to_chip(min(bet, bankroll), cfg.roulette_chip)
            bet = max(base_bet, bet)
            bet = min(bet, bankroll)

            pnl = game.spin_corner(rng, bet)
            bankroll += pnl
            steps += 1
            self.progression.on_outcome(pnl)


# 「マンシュリアン法」的なもの：
# ここでは "から回し→条件成立でoutsideに入る" を簡易モデル化する。
class RouletteManchurianLike:
    """マンシュリアン法（簡易）：
    * ベットせずに様子見（観察）
    * ある条件が成立したら outside（赤/黒）を一定回数打つ

    本来は盤面の並びに依存するが、ここでは outside の勝ち負けのみを利用。
    """

    def __init__(self, progression: Progression, observe_until_same: int = 3, bet_rounds: int = 3):
        self.progression = progression
        self.observe_until_same = observe_until_same
        self.bet_rounds = bet_rounds
        self.name = f"【ルーレット0】マンシュリアン風(観察{observe_until_same}→{bet_rounds}回) + {progression.name}"

    def run(self, rng: random.Random, cfg: Config) -> TrialResult:
        game = Roulette(cfg.roulette_la_partage)
        bankroll = cfg.initial_bankroll
        stop_win, stop_loss = _stop_thresholds(cfg)
        steps = 0

        self.progression.reset()

        # 直近outside結果（実際の出目0〜36から赤黒を判定）
        last = None
        streak = 0
        mode = "observe"  # or "bet"
        remaining_bets = 0

        while True:
            if bankroll >= stop_win:
                return TrialResult(self.name, True, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, False)
            if bankroll <= stop_loss or bankroll <= 0:
                return TrialResult(self.name, False, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, True)
            if steps >= cfg.max_steps_per_trial:
                return TrialResult(self.name, bankroll >= cfg.target_bankroll, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, bankroll <= 0)

            if mode == "observe":
                n = game.spin_number(rng)
                if n == 0:
                    cur = "0"
                else:
                    cur = "R" if game.is_red(n) else "B"

                if cur == last:
                    streak += 1
                else:
                    streak = 1
                    last = cur

                # 3回同じ（例：赤が3連）なら逆側に賭けに入る
                if streak >= self.observe_until_same and last in ("R", "B"):
                    mode = "bet"
                    remaining_bets = self.bet_rounds
                steps += 1  # 観察も1スピンとしてカウント
                continue

            # bet mode
            if bankroll < cfg.roulette_outside_min_bet:
                return TrialResult(
                    self.name,
                    False,
                    bankroll,
                    steps,
                    (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll,
                    False,
                )

            bet = self.progression.next_bet(cfg.roulette_outside_min_bet, bankroll)
            bet = _round_to_chip(min(bet, bankroll), cfg.roulette_chip)
            bet = max(cfg.roulette_outside_min_bet, bet)
            bet = min(bet, bankroll)

            # 直近の連続色の反対側に賭ける
            # 例：赤が3連なら黒に賭ける
            target = "B" if last == "R" else "R"
            pnl = game.bet_color(rng, bet, color=target)
            bankroll += pnl
            steps += 1
            self.progression.on_outcome(pnl)

            remaining_bets -= 1
            if remaining_bets <= 0:
                mode = "observe"
                last = None
                streak = 0


class RouletteStreakSwitchStrategy:
    """空回り（観察）なしの「連続回数ベース」戦略。

    ユーザー要望の例：
      - 同じ事象が2回続いたら「逆」に賭ける（逆張り）
      - 3回/4回/5回でも同様
      - さらに同じ事象が続いたら（例：6連以上）「その事象」に賭ける（順張り）

    ここでの「事象」は赤/黒の2値とし、0は例外（赤黒なし）として扱う。
    * 0 が出た時点で streak をリセットし、次はデフォルト色へ
    * 常にベットは行う（空回りなし）

    実装方針：
    - 直近の色（R/B）と、その連続回数 streak を保持
    - 次のスピンでどちらに賭けるかを決める
      - streak < contrarian_from: デフォルト色
      - contrarian_from <= streak <= contrarian_to: 逆張り（反対色）
      - streak > contrarian_to: 順張り（同じ色）
    """

    def __init__(
        self,
        progression: Progression,
        contrarian_from: int = 2,
        contrarian_to: int = 5,
        default_color: str = "B",
    ):
        if contrarian_from < 1:
            raise ValueError("contrarian_from must be >= 1")
        if contrarian_to < contrarian_from:
            raise ValueError("contrarian_to must be >= contrarian_from")
        if default_color not in ("R", "B"):
            raise ValueError("default_color must be 'R' or 'B'")

        self.progression = progression
        self.contrarian_from = contrarian_from
        self.contrarian_to = contrarian_to
        self.default_color = default_color

        # 例：2〜5連は逆張り、6連以上は順張り
        self.name = (
            f"【ルーレット0】連続{contrarian_from}〜{contrarian_to}回→逆張り、{contrarian_to+1}回以上→順張り + {progression.name}"
        )

    def run(self, rng: random.Random, cfg: Config) -> TrialResult:
        game = Roulette(cfg.roulette_la_partage)
        bankroll = cfg.initial_bankroll
        stop_win, stop_loss = _stop_thresholds(cfg)
        steps = 0

        self.progression.reset()

        last_color: Optional[str] = None  # 'R' or 'B'
        streak = 0

        while True:
            if bankroll >= stop_win:
                return TrialResult(self.name, True, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, False)
            if bankroll <= stop_loss or bankroll <= 0:
                return TrialResult(self.name, False, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, True)
            if steps >= cfg.max_steps_per_trial:
                return TrialResult(self.name, bankroll >= cfg.target_bankroll, bankroll, steps, (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll, bankroll <= 0)

            if bankroll < cfg.roulette_outside_min_bet:
                return TrialResult(
                    self.name,
                    False,
                    bankroll,
                    steps,
                    (bankroll - cfg.initial_bankroll) / cfg.initial_bankroll,
                    False,
                )

            # 次に賭ける色を決める（常に賭ける）
            if last_color is None:
                target = self.default_color
            else:
                if streak < self.contrarian_from:
                    target = self.default_color
                elif streak <= self.contrarian_to:
                    target = "B" if last_color == "R" else "R"  # 逆張り
                else:
                    target = last_color  # 順張り

            bet = self.progression.next_bet(cfg.roulette_outside_min_bet, bankroll)
            bet = _round_to_chip(min(bet, bankroll), cfg.roulette_chip)
            bet = max(cfg.roulette_outside_min_bet, bet)
            bet = min(bet, bankroll)

            # スピン結果を取得し、勝敗判定
            n = game.spin_number(rng)
            if n == 0:
                pnl = -bet / 2.0 if cfg.roulette_la_partage else -bet
                # 0は赤黒なし：連続判定はリセット
                last_color = None
                streak = 0
            else:
                outcome_color = "R" if game.is_red(n) else "B"
                win = outcome_color == target
                pnl = +bet if win else -bet

                if outcome_color == last_color:
                    streak += 1
                else:
                    last_color = outcome_color
                    streak = 1

            bankroll += pnl
            steps += 1
            self.progression.on_outcome(pnl)


# ============================
# 実験：戦略生成
# ============================


def build_strategies() -> List[Strategy]:
    """少なくとも15種 + 追加の戦略を返す。

    注意：Progression は内部状態（連敗数など）を持つため、
    **戦略ごとに別インスタンス**を作る（インスタンス共有による状態混入を避ける）。
    """

    progression_factories: List[Callable[[], Progression]] = [
        lambda: GrandMartingale(),
        lambda: Martingale(),
        lambda: LabouchereSimplified(),
        lambda: Fibonacci(),
        lambda: ReverseLabouchereSimplified(),
        lambda: OscarsGrind(),
        lambda: DAlembert(),
        lambda: Paroli(),
        lambda: RevDAlembert(),
        lambda: SixSixSix(),
        lambda: MonteCarloSimplified(),
        lambda: OneThreeTwoSix(),
        lambda: JamesBond(),
        lambda: Goodman1235(),
        lambda: FlatBet(),
        lambda: ReverseFibonacci(),
        lambda: ProportionalTenPercent(),
        lambda: AllIn(),
        lambda: HalfIn(),
    ]

    # バカラ：基本は Player（推定で有利）と Banker（Super6で不利）を両方試す
    baccarat_sides = ["P", "B", "T"]

    # ルーレット（Outside）での「空回りなし・連続回数で賭け方を変える」バリエーション
    # 例：
    #   (2,2): 2連続で逆張り、3連続以上は順張り
    #   (2,5): 2〜5連続で逆張り、6連続以上は順張り
    streak_variants: List[Tuple[int, int]] = [
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (2, 5),
    ]

    strategies: List[Strategy] = []

    for make_p in progression_factories:
        # Progression は状態を持つため、戦略ごとにインスタンスを分ける
        # さらに、オッズ補正アダプタを噛ませて「等倍以外」でも進行法が破綻しにくいようにする
        strategies.append(RouletteOutsideStrategy(ProfitTargetProgressionAdapter(make_p(), odds=1.0)))
        strategies.append(RouletteCornerCheapStrategy(ProfitTargetProgressionAdapter(make_p(), odds=8.0)))
        strategies.append(RouletteManchurianLike(ProfitTargetProgressionAdapter(make_p(), odds=1.0)))

        # 空回りなしの連続回数バリエーション
        for c_from, c_to in streak_variants:
            strategies.append(
                RouletteStreakSwitchStrategy(
                    ProfitTargetProgressionAdapter(make_p(), odds=1.0),
                    contrarian_from=c_from,
                    contrarian_to=c_to,
                    default_color="B",
                )
            )

        for s in baccarat_sides:
            # Tieは明確に悪いが、比較のため入れる
            if s == "P":
                odds = 1.0
            elif s == "B":
                odds = 0.5  # 現状モデルではBanker勝ちが常に半額払い
            else:
                odds = 8.0  # tie 8:1（純利益8倍）
            strategies.append(BaccaratStrategy(s, ProfitTargetProgressionAdapter(make_p(), odds=odds)))

    # 重複名が出るのを防ぐ
    seen = set()
    uniq: List[Strategy] = []
    for st in strategies:
        if st.name in seen:
            continue
        seen.add(st.name)
        uniq.append(st)
    return uniq


# ============================
# 実験：実行
# ============================


def run_trials_per_strategy(
    rng: random.Random,
    strategies: List[Strategy],
    cfg: Config,
    trials_per_strategy: int,
    show_progress: bool = True,
) -> Dict[str, StrategyStats]:
    """各戦略を同じ回数だけ試行し、結果を比較できるようにする。

    ユーザー要望：
      "最適な手法の探索なら、全手法を一定回数試行して平均し、その結果を比較すべき"

    * 戦略の評価が公平になる（戦略間で試行回数が同一）
    * 試行順はシャッフルして、偏り（同一戦略が連続し続ける等）を軽減
    """

    if trials_per_strategy <= 0:
        raise ValueError("trials_per_strategy must be >= 1")

    stats: Dict[str, StrategyStats] = {s.name: StrategyStats(s.name) for s in strategies}

    total_trials = len(strategies) * trials_per_strategy
    progress = tqdm(total=total_trials, desc="試行中", unit="trial") if show_progress else None

    # 1ラウンド＝全戦略を1回ずつ
    indices = list(range(len(strategies)))
    for _round in range(trials_per_strategy):
        rng.shuffle(indices)
        for idx in indices:
            st = strategies[idx]
            r = st.run(rng, cfg)
            stats[r.strategy_name].add(r)
            if progress is not None:
                progress.update(1)

    if progress is not None:
        progress.close()

    return stats


def print_ranking(stats: Dict[str, StrategyStats], top_k: int = 10) -> None:
    rows = list(stats.values())

    # 目的：$200到達確率最大化
    # ただし試行回数が極端に少ない戦略（ランダム選択の偏り）でのブレを避けるため、
    # trials が少ないものは後ろに回る補助キーを入れる
    rows.sort(key=lambda s: (s.success_rate, -s.bankrupt_rate, s.avg_roi, s.trials), reverse=True)

    print("\n" + "=" * 80)
    print("【ランキング：$100→$200 到達確率が高い順（上位のみ表示）】")
    print("=" * 80)
    header = (
        f"{'順位':>4}  {'戦略名':<60}  {'試行':>8}  {'成功率':>8}  {'(95%CI)':>17}  {'破産率':>8}  {'平均ROI':>9}  {'平均手数':>9}"
    )
    print(header)
    print("-" * len(header))

    for i, s in enumerate(rows[:top_k], start=1):
        ci_low, ci_high = wilson_score_interval(s.success_count, s.trials, z=1.96)
        print(
            f"{i:>4}  "
            f"{s.name[:60]:<60}  "
            f"{s.trials:>8d}  "
            f"{s.success_rate*100:>7.3f}%  "
            f"[{ci_low*100:>6.2f}%,{ci_high*100:>6.2f}%]  "
            f"{s.bankrupt_rate*100:>7.3f}%  "
            f"{s.avg_roi*100:>8.3f}%  "
            f"{s.avg_steps:>9.1f}"
        )

    # 参考：試行が少ない戦略一覧（ランダム選択の偏りチェック）
    min_trials = min(s.trials for s in rows) if rows else 0
    if min_trials == 0:
        zeros = [s.name for s in rows if s.trials == 0]
        if zeros:
            print("\n[注意] 一度も選ばれなかった戦略があります（試行回数を増やすと改善します）")
            for n in zeros[:10]:
                print(" -", n)


def estimate_time_per_trial(rng: random.Random, strategies: List[Strategy], cfg: Config, warmup: int = 2000) -> float:
    """1 trial あたりのおおよその秒数を雑に推定する（環境依存なので目安）。"""
    t0 = time.perf_counter()
    for _ in range(warmup):
        st = rng.choice(strategies)
        st.run(rng, cfg)
    t1 = time.perf_counter()
    return (t1 - t0) / warmup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Club V E-gaming バカラ/ルーレット戦略シミュレーター")
    p.add_argument(
        "--trials-per-strategy",
        type=int,
        default=10_000,
        help=(
            "1戦略あたりの試行回数。\n"
            "全戦略を同じ回数だけ試して平均し、比較できるようにします（公平比較）。"
        ),
    )
    p.add_argument("--seed", type=int, default=42, help="乱数シード（再現性）")
    p.add_argument("--top", type=int, default=10, help="ランキング表示件数")
    p.add_argument(
        "--exclude",
        action="append",
        default=[],
        help=(
            "特定の手法（戦略名）を除外するための正規表現（複数指定可）。\n"
            "例: --exclude 'Tie' --exclude 'All-In'\n"
            "※Pythonの正規表現（re）を使います。"
        ),
    )
    p.add_argument(
        "--include",
        action="append",
        default=[],
        help=(
            "特定の手法（戦略名）だけを残すための正規表現（複数指定可）。\n"
            "指定した場合、いずれかにマッチする戦略のみを実行します。\n"
            "例: --include 'バカラSuper6' --include 'ルーレット0'"
        ),
    )
    p.add_argument(
        "--list-strategies",
        action="store_true",
        help="現在の候補戦略名一覧を表示して終了（除外/絞り込みの確認用）",
    )
    p.add_argument(
        "--roulette-la-partage",
        action="store_true",
        help="ルーレットで0が出た時に半額返る（La Partage/En Prison相当）を有効化",
    )
    p.add_argument("--stop-win", type=float, default=None, help="勝ち逃げライン（未指定なら目標$200）")
    p.add_argument("--stop-loss", type=float, default=None, help="損切りライン（未指定なら$0）")
    p.add_argument("--max-steps", type=int, default=50_000, help="1試行の最大スピン/ハンド数（暴走防止）")
    p.add_argument("--no-progress", action="store_true", help="進捗バーを出さない")
    p.add_argument("--estimate", action="store_true", help="実行前に計算時間の目安を表示")
    return p.parse_args()


def filter_strategies(
    strategies: List[Strategy],
    include_patterns: List[str],
    exclude_patterns: List[str],
) -> List[Strategy]:
    """戦略一覧を include/exclude でフィルタする。

    - include が空なら「全許可」
    - include が1つ以上あるなら「いずれかにマッチしたものだけ許可」
    - exclude は「いずれかにマッチしたら除外」
    """

    compiled_includes = [re.compile(p) for p in include_patterns]
    compiled_excludes = [re.compile(p) for p in exclude_patterns]

    def is_included(name: str) -> bool:
        if compiled_includes and not any(r.search(name) for r in compiled_includes):
            return False
        if compiled_excludes and any(r.search(name) for r in compiled_excludes):
            return False
        return True

    return [s for s in strategies if is_included(s.name)]


def wilson_score_interval(success: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """成功率のWilsonスコア区間（95%CIならz=1.96）。

    正規近似より安定し、成功数が少ない場合にも使いやすい。
    """
    if n <= 0:
        return 0.0, 0.0
    phat = success / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return low, high


def main() -> None:
    args = parse_args()

    cfg = Config(
        initial_bankroll=100.0,
        target_bankroll=200.0,
        stop_win=args.stop_win,
        stop_loss=args.stop_loss,
        roulette_la_partage=args.roulette_la_partage,
        max_steps_per_trial=args.max_steps,
    )

    rng = random.Random(args.seed)
    strategies = build_strategies()

    # 戦略の除外/絞り込み
    strategies = filter_strategies(strategies, include_patterns=args.include, exclude_patterns=args.exclude)
    if not strategies:
        raise SystemExit("フィルタ後の戦略が0件になりました。--include/--exclude を見直してください。")

    if args.list_strategies:
        print("\n候補戦略一覧（フィルタ後）")
        print("=" * 80)
        for s in strategies:
            print(s.name)
        return

    print("\n" + "=" * 80)
    print("Club V E-gaming 想定：戦略シミュレーション")
    print("=" * 80)
    print(f"初期資金: ${cfg.initial_bankroll:.2f} / 目標: ${cfg.target_bankroll:.2f}")
    print(f"最低ベット（バカラ）: ${cfg.baccarat_min_bet:.2f}")
    print(f"最低ベット（ルーレットOutside）: ${cfg.roulette_outside_min_bet:.2f}")
    print(f"チップ刻み（バカラ）: ${cfg.baccarat_chip:.2f}")
    print(f"チップ刻み（ルーレット）: ${cfg.roulette_chip:.2f}")
    print(f"ルーレット救済（La Partage/En Prison）: {'有効' if cfg.roulette_la_partage else '無効'}")
    print(f"候補戦略数: {len(strategies)}（フィルタ後）")
    total_trials = len(strategies) * args.trials_per_strategy
    print(f"1戦略あたり試行回数: {args.trials_per_strategy:,}")
    print(f"総試行回数: {total_trials:,}（= 戦略数×1戦略あたり試行回数）")

    if args.estimate:
        # 目安計測（短いwarmupで概算）
        warm_rng = random.Random(args.seed + 999)
        sec_per_trial = estimate_time_per_trial(warm_rng, strategies, cfg, warmup=2000)
        est_total = sec_per_trial * total_trials
        print("\n[時間見積もり]")
        print(f"  1 trial あたり: {sec_per_trial*1000:.3f} ms（概算）")
        print(f"  合計: {est_total:.1f} 秒（概算）")

    stats = run_trials_per_strategy(
        rng=rng,
        strategies=strategies,
        cfg=cfg,
        trials_per_strategy=args.trials_per_strategy,
        show_progress=not args.no_progress,
    )

    print_ranking(stats, top_k=args.top)


if __name__ == "__main__":
    main()
