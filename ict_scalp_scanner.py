"""
ICT Scalping Analyst — Blofin 5m OHLCV Scanner
Pairs: SOL-USDT, ETH-USDT, LINK-USDT
Concepts: Killzones, Order Blocks, FVGs, Liquidity Sweeps, MSS/BOS, Premium/Discount
Outputs: Slack alert to #crypto-scalp-alerts (or a "no setup" notice)

Usage:
    SLACK_BOT_TOKEN=xoxb-... python3 ict_scalp_scanner.py

Required env vars:
    SLACK_BOT_TOKEN  — Slack bot OAuth token with chat:write scope
    SLACK_CHANNEL    — optional, defaults to #crypto-scalp-alerts
"""

import os
import json
import urllib.request
import urllib.error
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PAIRS = ["SOL-USDT", "ETH-USDT", "LINK-USDT"]
BLOFIN_CANDLES_URL = "https://openapi.blofin.com/api/v1/market/candles"
CANDLE_LIMIT = 50
BAR = "5m"
SLACK_CHANNEL = os.environ.get("SLACK_CHANNEL", "#crypto-scalp-alerts")
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
MIN_CONFIDENCE = 50  # percent

# Killzone windows (UTC hours, inclusive start, exclusive end)
KILLZONES = {
    "Asian":  (20, 23),
    "London": (2, 5),
    "NY":     (12, 15),
}

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Candle:
    ts: int        # Unix ms
    o: float
    h: float
    l: float
    c: float
    vol: float
    dt: datetime = field(init=False)

    def __post_init__(self):
        self.dt = datetime.fromtimestamp(self.ts / 1000, tz=timezone.utc)

    @property
    def bullish(self) -> bool:
        return self.c >= self.o

    @property
    def body_size(self) -> float:
        return abs(self.c - self.o)

    @property
    def range(self) -> float:
        return self.h - self.l


@dataclass
class Setup:
    pair: str
    direction: str          # "LONG" | "SHORT"
    killzone: str
    entry_low: float
    entry_high: float
    stop: float
    tp1: float
    tp2: float
    confluence: list[str]
    confidence: int         # 0–100


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def fetch_candles(inst_id: str) -> list[Candle]:
    """Fetch last CANDLE_LIMIT 5-min candles from Blofin (newest first → reversed)."""
    url = (
        f"{BLOFIN_CANDLES_URL}"
        f"?instId={inst_id}&bar={BAR}&limit={CANDLE_LIMIT}"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ICT-Scanner/1.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Blofin HTTP {exc.code} for {inst_id}: {exc.read()[:120]}") from exc

    # Blofin returns: { "code": "0", "data": [[ts, o, h, l, c, vol, ...], ...] }
    if payload.get("code") != "0":
        raise RuntimeError(f"Blofin API error for {inst_id}: {payload}")

    candles = []
    for row in reversed(payload["data"]):   # oldest → newest
        ts, o, h, l, c, vol = int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])
        candles.append(Candle(ts=ts, o=o, h=h, l=l, c=c, vol=vol))
    return candles


# ---------------------------------------------------------------------------
# ICT analysis helpers
# ---------------------------------------------------------------------------

def current_killzone(dt: datetime) -> Optional[str]:
    h = dt.hour
    for name, (start, end) in KILLZONES.items():
        if start <= h < end:
            return name
    return None


def find_swing_highs(candles: list[Candle], lookback: int = 3) -> list[int]:
    """Indices that are swing highs (highest high in ±lookback window)."""
    highs = []
    for i in range(lookback, len(candles) - lookback):
        window = candles[i - lookback : i + lookback + 1]
        if candles[i].h == max(c.h for c in window):
            highs.append(i)
    return highs


def find_swing_lows(candles: list[Candle], lookback: int = 3) -> list[int]:
    lows = []
    for i in range(lookback, len(candles) - lookback):
        window = candles[i - lookback : i + lookback + 1]
        if candles[i].l == min(c.l for c in window):
            lows.append(i)
    return lows


def detect_order_blocks(candles: list[Candle], swing_highs: list[int], swing_lows: list[int]):
    """
    Bullish OB: last bearish candle before a bullish impulse that breaks a prior swing high.
    Bearish OB: last bullish candle before a bearish impulse that breaks a prior swing low.
    Returns (bullish_obs, bearish_obs) as lists of Candle indices.
    """
    bullish_obs, bearish_obs = [], []
    for i in range(2, len(candles) - 1):
        c = candles[i]
        # Bullish OB: bearish candle followed by strong bullish close above it
        if not c.bullish:
            next_c = candles[i + 1]
            if next_c.bullish and next_c.c > c.h:
                bullish_obs.append(i)
        # Bearish OB: bullish candle followed by strong bearish close below it
        else:
            if i + 1 < len(candles):
                next_c = candles[i + 1]
                if not next_c.bullish and next_c.c < c.l:
                    bearish_obs.append(i)
    return bullish_obs, bearish_obs


def detect_fvg(candles: list[Candle]):
    """
    3-candle FVG: gap between candle[i-1].low and candle[i+1].high (bullish FVG)
    or candle[i-1].high and candle[i+1].low (bearish FVG).
    Returns list of (index, direction, gap_low, gap_high).
    """
    fvgs = []
    for i in range(1, len(candles) - 1):
        prev, curr, nxt = candles[i - 1], candles[i], candles[i + 1]
        # Bullish FVG: prev.low > nxt.high  (gap above)
        if prev.l > nxt.h and curr.bullish:
            fvgs.append((i, "bullish", nxt.h, prev.l))
        # Bearish FVG: prev.high < nxt.low  (gap below)
        if prev.h < nxt.l and not curr.bullish:
            fvgs.append((i, "bearish", prev.h, nxt.l))
    return fvgs


def detect_liquidity_sweep(candles: list[Candle], swing_highs: list[int], swing_lows: list[int]):
    """
    Sweep: a candle wicks above a prior swing high (bearish sweep) or
    below a prior swing low (bullish sweep) but closes back inside.
    Returns (bullish_sweeps, bearish_sweeps) as sets of candle indices.
    """
    bullish_sweeps, bearish_sweeps = [], []
    n = len(candles)
    for i in range(5, n):
        c = candles[i]
        # Sweep below prior swing lows then closes back above
        prior_lows = [candles[j].l for j in swing_lows if j < i - 1]
        if prior_lows:
            recent_low = min(prior_lows[-3:]) if len(prior_lows) >= 3 else min(prior_lows)
            if c.l < recent_low and c.c > recent_low:
                bullish_sweeps.append(i)
        # Sweep above prior swing highs then closes back below
        prior_highs = [candles[j].h for j in swing_highs if j < i - 1]
        if prior_highs:
            recent_high = max(prior_highs[-3:]) if len(prior_highs) >= 3 else max(prior_highs)
            if c.h > recent_high and c.c < recent_high:
                bearish_sweeps.append(i)
    return bullish_sweeps, bearish_sweeps


def detect_mss_bos(candles: list[Candle], swing_highs: list[int], swing_lows: list[int]):
    """
    BOS (Break of Structure): price closes beyond the most recent confirmed swing.
    MSS (Market Structure Shift): opposite-direction break after a sweep.
    Returns (bullish_signals, bearish_signals) each as list of (index, label).
    """
    bullish_sigs, bearish_sigs = [], []
    if not swing_highs or not swing_lows:
        return bullish_sigs, bearish_sigs

    last_high_idx = max(swing_highs)
    last_low_idx = max(swing_lows)
    last_high = candles[last_high_idx].h
    last_low = candles[last_low_idx].l

    for i in range(max(last_high_idx, last_low_idx) + 1, len(candles)):
        c = candles[i]
        if c.c > last_high:
            label = "BOS" if c.bullish else "MSS"
            bullish_sigs.append((i, label))
        if c.c < last_low:
            label = "BOS" if not c.bullish else "MSS"
            bearish_sigs.append((i, label))
    return bullish_sigs, bearish_sigs


def premium_discount_zone(candles: list[Candle]) -> str:
    """
    Equilibrium = 50% of the full range over the look-back.
    Above 50% = Premium (prefer shorts), Below 50% = Discount (prefer longs).
    """
    hi = max(c.h for c in candles)
    lo = min(c.l for c in candles)
    mid = (hi + lo) / 2
    current = candles[-1].c
    pct = (current - lo) / (hi - lo) * 100 if hi != lo else 50
    if pct > 60:
        return f"Premium ({pct:.0f}% of range)"
    elif pct < 40:
        return f"Discount ({pct:.0f}% of range)"
    else:
        return f"Equilibrium ({pct:.0f}% of range)"


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

def analyse_pair(pair: str) -> Optional[Setup]:
    candles = fetch_candles(pair)
    if len(candles) < 10:
        return None

    latest = candles[-1]
    kz = current_killzone(latest.dt)
    if kz is None:
        return None   # outside all killzones

    swing_highs = find_swing_highs(candles)
    swing_lows = find_swing_lows(candles)
    bull_obs, bear_obs = detect_order_blocks(candles, swing_highs, swing_lows)
    fvgs = detect_fvg(candles)
    bull_sweeps, bear_sweeps = detect_liquidity_sweep(candles, swing_highs, swing_lows)
    bull_mss, bear_mss = detect_mss_bos(candles, swing_highs, swing_lows)
    pd_zone = premium_discount_zone(candles)

    current_price = latest.c
    atr = sum(c.range for c in candles[-14:]) / 14  # 14-bar ATR proxy

    # -----------------------------------------------------------------------
    # Score LONG setup
    # -----------------------------------------------------------------------
    long_conf = 0
    long_conf_list = []

    if kz:
        long_conf += 10
        long_conf_list.append(f"{kz} killzone active")

    if bull_sweeps:
        long_conf += 20
        long_conf_list.append("Liquidity sweep below swing low (stop-hunt)")

    if bull_obs:
        ob_idx = max(bull_obs)
        ob = candles[ob_idx]
        if ob.l <= current_price <= ob.h + atr * 0.5:
            long_conf += 20
            long_conf_list.append(f"Bullish OB in play ({ob.l:.4f}–{ob.h:.4f})")

    bull_fvgs = [(i, d, gl, gh) for i, d, gl, gh in fvgs if d == "bullish"]
    if bull_fvgs:
        _, _, fvg_l, fvg_h = bull_fvgs[-1]
        if fvg_l <= current_price <= fvg_h + atr:
            long_conf += 15
            long_conf_list.append(f"Bullish FVG present ({fvg_l:.4f}–{fvg_h:.4f})")

    if bull_mss:
        long_conf += 15
        labels = list({lbl for _, lbl in bull_mss})
        long_conf_list.append(f"Bullish {'/'.join(labels)} confirmed")

    if "Discount" in pd_zone:
        long_conf += 10
        long_conf_list.append(f"Price in {pd_zone}")
    elif "Equilibrium" in pd_zone:
        long_conf += 5
        long_conf_list.append(f"Price at {pd_zone}")

    # -----------------------------------------------------------------------
    # Score SHORT setup
    # -----------------------------------------------------------------------
    short_conf = 0
    short_conf_list = []

    if kz:
        short_conf += 10
        short_conf_list.append(f"{kz} killzone active")

    if bear_sweeps:
        short_conf += 20
        short_conf_list.append("Liquidity sweep above swing high (stop-hunt)")

    if bear_obs:
        ob_idx = max(bear_obs)
        ob = candles[ob_idx]
        if ob.l - atr * 0.5 <= current_price <= ob.h:
            short_conf += 20
            short_conf_list.append(f"Bearish OB in play ({ob.l:.4f}–{ob.h:.4f})")

    bear_fvgs = [(i, d, gl, gh) for i, d, gl, gh in fvgs if d == "bearish"]
    if bear_fvgs:
        _, _, fvg_l, fvg_h = bear_fvgs[-1]
        if fvg_l - atr <= current_price <= fvg_h:
            short_conf += 15
            short_conf_list.append(f"Bearish FVG present ({fvg_l:.4f}–{fvg_h:.4f})")

    if bear_mss:
        short_conf += 15
        labels = list({lbl for _, lbl in bear_mss})
        short_conf_list.append(f"Bearish {'/'.join(labels)} confirmed")

    if "Premium" in pd_zone:
        short_conf += 10
        short_conf_list.append(f"Price in {pd_zone}")
    elif "Equilibrium" in pd_zone:
        short_conf += 5
        short_conf_list.append(f"Price at {pd_zone}")

    # -----------------------------------------------------------------------
    # Pick best direction if above threshold
    # -----------------------------------------------------------------------
    best_conf = max(long_conf, short_conf)
    if best_conf < MIN_CONFIDENCE:
        return None

    if long_conf >= short_conf:
        direction = "LONG"
        conf = long_conf
        conf_list = long_conf_list
        if bull_obs:
            ob = candles[max(bull_obs)]
            entry_low, entry_high = ob.l, ob.h
        else:
            entry_low = current_price - atr * 0.3
            entry_high = current_price
        stop = entry_low - atr * 1.5
        tp1 = entry_high + atr * 2
        tp2 = entry_high + atr * 4
    else:
        direction = "SHORT"
        conf = short_conf
        conf_list = short_conf_list
        if bear_obs:
            ob = candles[max(bear_obs)]
            entry_low, entry_high = ob.l, ob.h
        else:
            entry_high = current_price + atr * 0.3
            entry_low = current_price
        stop = entry_high + atr * 1.5
        tp1 = entry_low - atr * 2
        tp2 = entry_low - atr * 4

    return Setup(
        pair=pair,
        direction=direction,
        killzone=kz,
        entry_low=round(entry_low, 4),
        entry_high=round(entry_high, 4),
        stop=round(stop, 4),
        tp1=round(tp1, 4),
        tp2=round(tp2, 4),
        confluence=conf_list,
        confidence=min(conf, 100),
    )


# ---------------------------------------------------------------------------
# Slack helpers
# ---------------------------------------------------------------------------

def slack_post(text: str, blocks: Optional[list] = None) -> None:
    if not SLACK_BOT_TOKEN:
        print("[SLACK MOCK]", text)
        return
    payload = {"channel": SLACK_CHANNEL, "text": text}
    if blocks:
        payload["blocks"] = blocks
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        "https://slack.com/api/chat.postMessage",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {SLACK_BOT_TOKEN}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        result = json.loads(resp.read())
        if not result.get("ok"):
            raise RuntimeError(f"Slack error: {result.get('error')}")


def format_setup_message(s: Setup) -> str:
    dir_emoji = "🟢" if s.direction == "LONG" else "🔴"
    lines = [
        f"{dir_emoji} *{s.pair}* — {s.direction}  |  {s.killzone} Killzone  |  Confidence: *{s.confidence}%*",
        f"  • *Entry zone:* {s.entry_low} – {s.entry_high}",
        f"  • *Stop:*       {s.stop}",
        f"  • *Target 1:*   {s.tp1}",
        f"  • *Target 2:*   {s.tp2}",
        f"  • *Confluence:*",
    ]
    for item in s.confluence:
        lines.append(f"      – {item}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    now_utc = datetime.now(tz=timezone.utc)
    scan_time = now_utc.strftime("%Y-%m-%d %H:%M UTC")

    setups = []
    errors = []

    for pair in PAIRS:
        try:
            setup = analyse_pair(pair)
            if setup:
                setups.append(setup)
        except Exception as exc:
            errors.append(f"{pair}: {exc}")

    if errors:
        err_text = "\n".join(errors)
        slack_post(f":warning: ICT Scanner errors ({scan_time}):\n```{err_text}```")

    if not setups:
        slack_post(
            f":mag: *ICT Scan — {scan_time}*\n"
            "Scan complete — no valid ICT setups found across SOL/ETH/LINK."
        )
        return

    header = f":mag: *ICT 5m Scalp Scan — {scan_time}*\n_{len(setups)} setup(s) found_\n{'─' * 48}"
    blocks_text = "\n\n".join(format_setup_message(s) for s in setups)
    full_message = f"{header}\n\n{blocks_text}"
    slack_post(full_message)
    print(full_message)


if __name__ == "__main__":
    main()
