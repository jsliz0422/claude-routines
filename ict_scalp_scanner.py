#!/usr/bin/env python3
"""
ICT Scalping Scanner — SOL/ETH/LINK vs USDT
Fetches 50×5m candles from Blofin, runs ICT confluence checks,
posts qualifying setups (confidence >= 50%) to Slack #crypto-scalp-alerts.

Requirements:
    pip install requests python-dotenv

Environment variables (or .env file):
    SLACK_BOT_TOKEN   — xoxb-... token with chat:write scope
    SLACK_CHANNEL_ID  — channel ID for #crypto-scalp-alerts (e.g. C0123ABCDEF)
"""

from __future__ import annotations

import os
import sys
import time
import math
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
PAIRS = ["SOL-USDT", "ETH-USDT", "LINK-USDT"]
BLOFIN_BASE = "https://openapi.blofin.com/api/v1/market/candles"
BAR = "5m"
LIMIT = 50
MIN_CONFIDENCE = 50  # percent

SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN", "")
SLACK_CHANNEL_ID = os.getenv("SLACK_CHANNEL_ID", "")

# Killzone windows (UTC hour ranges, inclusive start, exclusive end)
KILLZONES = {
    "Asian":  (20, 23),   # 20:00–23:00 UTC
    "London": (2,  5),    # 02:00–05:00 UTC
    "NY":     (12, 15),   # 12:00–15:00 UTC
}


# ── Data structures ─────────────────────────────────────────────────────────────
@dataclass
class Candle:
    ts: int       # unix ms
    o: float
    h: float
    l: float
    c: float
    vol: float

    @property
    def bullish(self) -> bool:
        return self.c >= self.o

    @property
    def body_size(self) -> float:
        return abs(self.c - self.o)

    @property
    def range(self) -> float:
        return self.h - self.l

    def datetime_utc(self) -> datetime:
        return datetime.fromtimestamp(self.ts / 1000, tz=timezone.utc)


@dataclass
class Setup:
    pair: str
    direction: str          # "LONG" | "SHORT"
    entry_zone: tuple[float, float]
    stop: float
    target1: float
    target2: float
    confluence: list[str] = field(default_factory=list)
    confidence: int = 0

    def rr1(self) -> float:
        entry_mid = (self.entry_zone[0] + self.entry_zone[1]) / 2
        risk = abs(entry_mid - self.stop)
        reward = abs(self.target1 - entry_mid)
        return round(reward / risk, 2) if risk else 0

    def rr2(self) -> float:
        entry_mid = (self.entry_zone[0] + self.entry_zone[1]) / 2
        risk = abs(entry_mid - self.stop)
        reward = abs(self.target2 - entry_mid)
        return round(reward / risk, 2) if risk else 0


# ── Blofin fetcher ──────────────────────────────────────────────────────────────
def fetch_candles(pair: str, retries: int = 4) -> list[Candle]:
    """Fetch last LIMIT 5-minute candles from Blofin (newest first → reverse)."""
    params = {"instId": pair, "bar": BAR, "limit": LIMIT}
    delay = 2
    for attempt in range(retries):
        try:
            resp = requests.get(BLOFIN_BASE, params=params, timeout=10)
            resp.raise_for_status()
            payload = resp.json()
            # Blofin returns: {"code":"0","data":[[ts,o,h,l,c,vol,volCcy,volCcyQuote,confirm],...]}
            raw = payload.get("data", [])
            candles = []
            for row in raw:
                candles.append(Candle(
                    ts=int(row[0]),
                    o=float(row[1]),
                    h=float(row[2]),
                    l=float(row[3]),
                    c=float(row[4]),
                    vol=float(row[5]),
                ))
            # API returns newest first; reverse so index 0 = oldest
            candles.reverse()
            return candles
        except Exception as exc:
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
            else:
                raise RuntimeError(f"Failed to fetch {pair}: {exc}") from exc
    return []


# ── Killzone detection ──────────────────────────────────────────────────────────
def current_killzone(dt: Optional[datetime] = None) -> Optional[str]:
    """Return active killzone name or None if outside all windows."""
    if dt is None:
        dt = datetime.now(tz=timezone.utc)
    h = dt.hour
    for name, (start, end) in KILLZONES.items():
        if start < end:
            if start <= h < end:
                return name
        else:  # wraps midnight (not present here, but defensive)
            if h >= start or h < end:
                return name
    return None


# ── ICT analysis helpers ────────────────────────────────────────────────────────
def find_swing_highs_lows(candles: list[Candle], lookback: int = 3):
    """Return lists of (index, price) for swing highs and swing lows."""
    highs, lows = [], []
    n = len(candles)
    for i in range(lookback, n - lookback):
        if all(candles[i].h >= candles[j].h for j in range(i - lookback, i + lookback + 1) if j != i):
            highs.append((i, candles[i].h))
        if all(candles[i].l <= candles[j].l for j in range(i - lookback, i + lookback + 1) if j != i):
            lows.append((i, candles[i].l))
    return highs, lows


def find_order_blocks(candles: list[Candle], last_n: int = 20) -> dict:
    """
    Bullish OB: last bearish candle before a strong bullish impulse move up.
    Bearish OB: last bullish candle before a strong bearish impulse move down.
    Returns dict with 'bullish' and 'bearish' lists of (index, candle).
    """
    obs = {"bullish": [], "bearish": []}
    window = candles[-last_n:]
    offset = len(candles) - last_n

    for i in range(1, len(window) - 2):
        c0 = window[i]
        c1 = window[i + 1]
        c2 = window[i + 2] if i + 2 < len(window) else None

        # Bullish OB: bearish candle followed by 2 strong bullish candles
        if (not c0.bullish and c1.bullish and c2 and c2.bullish
                and c1.body_size > c0.range * 0.5
                and c2.h > c0.h):
            obs["bullish"].append((offset + i, c0))

        # Bearish OB: bullish candle followed by 2 strong bearish candles
        if (c0.bullish and not c1.bullish and c2 and not c2.bullish
                and c1.body_size > c0.range * 0.5
                and c2.l < c0.l):
            obs["bearish"].append((offset + i, c0))

    return obs


def find_fvgs(candles: list[Candle], last_n: int = 30) -> dict:
    """
    Fair Value Gap: 3-candle pattern where candle[0].h < candle[2].l (bullish FVG)
    or candle[0].l > candle[2].h (bearish FVG).
    Returns unfilled FVGs closest to current price.
    """
    fvgs = {"bullish": [], "bearish": []}
    window = candles[-last_n:]
    current_price = candles[-1].c

    for i in range(len(window) - 2):
        c0, c1, c2 = window[i], window[i + 1], window[i + 2]
        # Bullish FVG: gap between c0 high and c2 low (price jumped up)
        if c0.h < c2.l:
            gap_low, gap_high = c0.h, c2.l
            # Only include if not yet filled (current price still above or inside)
            if current_price >= gap_low:
                fvgs["bullish"].append({"low": gap_low, "high": gap_high, "idx": i})
        # Bearish FVG: gap between c0 low and c2 high (price dropped)
        if c0.l > c2.h:
            gap_low, gap_high = c2.h, c0.l
            # Only include if not yet filled
            if current_price <= gap_high:
                fvgs["bearish"].append({"low": gap_low, "high": gap_high, "idx": i})

    # Return most recent unfilled FVG of each type
    return {
        "bullish": fvgs["bullish"][-1] if fvgs["bullish"] else None,
        "bearish": fvgs["bearish"][-1] if fvgs["bearish"] else None,
    }


def find_liquidity_sweeps(candles: list[Candle], swing_highs, swing_lows) -> dict:
    """
    Sweep: price wicks beyond a prior swing high/low then closes back inside.
    Returns most recent sweep direction.
    """
    sweeps = {"buyside": None, "sellside": None}
    if len(candles) < 3:
        return sweeps

    last = candles[-1]
    prev = candles[-2]

    for idx, level in swing_highs:
        if idx < len(candles) - 3:  # only use established swings
            if prev.h > level and prev.c < level:  # wick above, closed below
                sweeps["buyside"] = level
                break

    for idx, level in swing_lows:
        if idx < len(candles) - 3:
            if prev.l < level and prev.c > level:  # wick below, closed above
                sweeps["sellside"] = level
                break

    return sweeps


def detect_structure_shift(candles: list[Candle], swing_highs, swing_lows) -> Optional[str]:
    """
    MSS/BOS:
    - Bullish BOS: price closes above the most recent swing high
    - Bearish BOS: price closes below the most recent swing low
    - MSS is the first BOS after a sweep (directional change)
    Returns 'bullish_bos', 'bearish_bos', or None.
    """
    if not candles:
        return None
    last_close = candles[-1].c

    if swing_highs:
        latest_sh = max(swing_highs, key=lambda x: x[0])
        if last_close > latest_sh[1]:
            return "bullish_bos"

    if swing_lows:
        latest_sl = min(swing_lows, key=lambda x: x[0])
        if last_close < latest_sl[1]:
            return "bearish_bos"

    return None


def premium_discount_zone(candles: list[Candle]) -> dict:
    """
    Determine if current price is in premium (>50% of range) or discount (<50%).
    Uses the full 50-candle range as the dealing range.
    """
    high = max(c.h for c in candles)
    low = min(c.l for c in candles)
    mid = (high + low) / 2
    current = candles[-1].c
    eq_high = low + (high - low) * 0.75  # top 25% = premium
    eq_low  = low + (high - low) * 0.25  # bottom 25% = discount

    if current >= eq_high:
        zone = "premium"
    elif current <= eq_low:
        zone = "discount"
    else:
        zone = "equilibrium"

    return {
        "zone": zone, "high": high, "low": low,
        "mid": mid, "eq_high": eq_high, "eq_low": eq_low,
        "current": current,
    }


# ── Core analysis per pair ──────────────────────────────────────────────────────
def analyze_pair(pair: str, candles: list[Candle]) -> Optional[Setup]:
    """Run full ICT checklist; return Setup if confidence >= MIN_CONFIDENCE."""
    now_utc = candles[-1].datetime_utc()
    kz = current_killzone(now_utc)

    swing_highs, swing_lows = find_swing_highs_lows(candles)
    obs = find_order_blocks(candles)
    fvgs = find_fvgs(candles)
    sweeps = find_liquidity_sweeps(candles, swing_highs, swing_lows)
    structure = detect_structure_shift(candles, swing_highs, swing_lows)
    pd = premium_discount_zone(candles)

    current = candles[-1].c
    atr = sum(c.range for c in candles[-14:]) / 14  # 14-period ATR proxy

    # ── Score LONG setup ─────────────────────────────────────────────────────
    long_conf = 0
    long_confluence = []

    if kz:
        long_conf += 15
        long_confluence.append(f"Active killzone: {kz}")

    if pd["zone"] == "discount":
        long_conf += 15
        long_confluence.append("Price in discount zone (below 25% of dealing range)")

    if obs["bullish"]:
        ob_idx, ob_candle = obs["bullish"][-1]
        if ob_candle.l <= current <= ob_candle.h + atr:
            long_conf += 20
            long_confluence.append(f"Bullish OB @ {ob_candle.l:.4f}–{ob_candle.h:.4f}")

    if fvgs["bullish"] and fvgs["bullish"]["low"] <= current <= fvgs["bullish"]["high"] + atr:
        long_conf += 15
        long_confluence.append(f"Bullish FVG @ {fvgs['bullish']['low']:.4f}–{fvgs['bullish']['high']:.4f}")

    if sweeps["sellside"]:
        long_conf += 20
        long_confluence.append(f"Sell-side liquidity sweep @ {sweeps['sellside']:.4f}")

    if structure == "bullish_bos":
        long_conf += 15
        long_confluence.append("Bullish BOS / MSS confirmed")

    # ── Score SHORT setup ────────────────────────────────────────────────────
    short_conf = 0
    short_confluence = []

    if kz:
        short_conf += 15
        short_confluence.append(f"Active killzone: {kz}")

    if pd["zone"] == "premium":
        short_conf += 15
        short_confluence.append("Price in premium zone (above 75% of dealing range)")

    if obs["bearish"]:
        ob_idx, ob_candle = obs["bearish"][-1]
        if ob_candle.l - atr <= current <= ob_candle.h:
            short_conf += 20
            short_confluence.append(f"Bearish OB @ {ob_candle.l:.4f}–{ob_candle.h:.4f}")

    if fvgs["bearish"] and fvgs["bearish"]["low"] - atr <= current <= fvgs["bearish"]["high"]:
        short_conf += 15
        short_confluence.append(f"Bearish FVG @ {fvgs['bearish']['low']:.4f}–{fvgs['bearish']['high']:.4f}")

    if sweeps["buyside"]:
        short_conf += 20
        short_confluence.append(f"Buy-side liquidity sweep @ {sweeps['buyside']:.4f}")

    if structure == "bearish_bos":
        short_conf += 15
        short_confluence.append("Bearish BOS / MSS confirmed")

    # ── Determine best setup ─────────────────────────────────────────────────
    if long_conf >= short_conf and long_conf >= MIN_CONFIDENCE:
        direction = "LONG"
        confidence = min(long_conf, 95)
        confluence = long_confluence

        # Entry: nearest bullish OB or FVG, else 1 ATR below current
        if obs["bullish"]:
            ob_c = obs["bullish"][-1][1]
            entry_zone = (ob_c.l, ob_c.h)
        elif fvgs["bullish"]:
            entry_zone = (fvgs["bullish"]["low"], fvgs["bullish"]["high"])
        else:
            entry_zone = (current - atr, current)

        stop = entry_zone[0] - atr * 0.5
        target1 = pd["mid"]
        target2 = pd["high"]

    elif short_conf > long_conf and short_conf >= MIN_CONFIDENCE:
        direction = "SHORT"
        confidence = min(short_conf, 95)
        confluence = short_confluence

        if obs["bearish"]:
            ob_c = obs["bearish"][-1][1]
            entry_zone = (ob_c.l, ob_c.h)
        elif fvgs["bearish"]:
            entry_zone = (fvgs["bearish"]["low"], fvgs["bearish"]["high"])
        else:
            entry_zone = (current, current + atr)

        stop = entry_zone[1] + atr * 0.5
        target1 = pd["mid"]
        target2 = pd["low"]

    else:
        return None  # No setup qualifies

    return Setup(
        pair=pair,
        direction=direction,
        entry_zone=entry_zone,
        stop=stop,
        target1=target1,
        target2=target2,
        confluence=confluence,
        confidence=confidence,
    )


# ── Slack formatting ────────────────────────────────────────────────────────────
def fmt_price(p: float) -> str:
    """Format price with adaptive precision."""
    if p >= 1000:
        return f"{p:,.2f}"
    if p >= 10:
        return f"{p:.3f}"
    return f"{p:.4f}"


def build_setup_message(setup: Setup) -> str:
    direction_emoji = "🟢" if setup.direction == "LONG" else "🔴"
    conf_bar = "█" * (setup.confidence // 10) + "░" * (10 - setup.confidence // 10)
    entry_mid = (setup.entry_zone[0] + setup.entry_zone[1]) / 2

    lines = [
        f"{direction_emoji} *{setup.pair} — {setup.direction}*",
        f"",
        f"*Entry zone:*  `{fmt_price(setup.entry_zone[0])} – {fmt_price(setup.entry_zone[1])}`",
        f"*Stop:*        `{fmt_price(setup.stop)}`",
        f"*Target 1:*    `{fmt_price(setup.target1)}`  (R/R {setup.rr1()}:1)",
        f"*Target 2:*    `{fmt_price(setup.target2)}`  (R/R {setup.rr2()}:1)",
        f"",
        f"*Confluence:*",
    ]
    for item in setup.confluence:
        lines.append(f"  • {item}")
    lines += [
        f"",
        f"*Confidence:*  {conf_bar}  *{setup.confidence}%*",
        f"_Scan time: {datetime.now(tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}_",
    ]
    return "\n".join(lines)


def build_no_setup_message() -> str:
    return (
        f"🔍 *ICT Scan Complete* — {datetime.now(tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n\n"
        "Scan complete — no valid ICT setups found across SOL/ETH/LINK."
    )


# ── Slack poster ────────────────────────────────────────────────────────────────
def post_to_slack(message: str) -> None:
    if not SLACK_BOT_TOKEN or not SLACK_CHANNEL_ID:
        print("⚠️  SLACK_BOT_TOKEN or SLACK_CHANNEL_ID not set — printing to stdout instead:\n")
        print(message)
        return

    resp = requests.post(
        "https://slack.com/api/chat.postMessage",
        headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}",
                 "Content-Type": "application/json"},
        json={"channel": SLACK_CHANNEL_ID, "text": message, "mrkdwn": True},
        timeout=10,
    )
    data = resp.json()
    if not data.get("ok"):
        raise RuntimeError(f"Slack error: {data.get('error')}")
    print(f"✅ Posted to Slack: {data.get('ts')}")


# ── Main ────────────────────────────────────────────────────────────────────────
def main() -> None:
    setups: list[Setup] = []
    errors: list[str] = []

    for pair in PAIRS:
        try:
            print(f"Fetching {pair}…")
            candles = fetch_candles(pair)
            if len(candles) < 20:
                errors.append(f"{pair}: insufficient candle data ({len(candles)} candles)")
                continue

            setup = analyze_pair(pair, candles)
            if setup:
                print(f"  → {setup.direction} setup found (confidence {setup.confidence}%)")
                setups.append(setup)
            else:
                print(f"  → No qualifying setup")
        except Exception as exc:
            errors.append(f"{pair}: {exc}")
            print(f"  ✗ {exc}", file=sys.stderr)

    if errors:
        print("\nErrors encountered:")
        for e in errors:
            print(f"  • {e}")

    if setups:
        # Post each setup as a separate Slack message
        for setup in setups:
            msg = build_setup_message(setup)
            post_to_slack(msg)
    else:
        post_to_slack(build_no_setup_message())


if __name__ == "__main__":
    main()
