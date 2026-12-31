import os
import time
import math
import threading
import requests
import numpy as np
import pandas as pd
from flask import Flask
from datetime import datetime, timezone, timedelta

# ── CREDENTIALS
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "9209316467:AAHEMubvHXBwSTIDsMsc-mvTL2I9Y_TzMOA")
CHAT_ID        = os.getenv("CHAT_ID", "-1005692437455")
TWELVE_API_KEY = os.getenv("TWELVE_API_KEY", "d4af71b3d6e349cc8957d8db35651523")

# Gold + GBPJPY first (checked 2 seconds after candle close)
SYMBOLS = ["XAU/USD", "GBP/JPY", "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD"]
TIMEFRAME = "15min"
TF_MIN = 15

# ── INDICATOR INPUTS (Matching your TradingView w610 Trend v3 settings)
MODE = "Both"
MIN_SCORE = 3
ONE_PER = True
COOLDOWN = 3

ATR_LEN = 10
ATR_MULT = 4.0

SWEEP_LEN = 5
MS_LEN = 3
EMA_LEN = 50
DELTA_LEN = 5
VOL_LEN = 20
DBL_TOL = 0.3
DBL_LIFE = 30

USE_ADX = True
ADX_MIN = 19.0
USE_LATE = True
MAX_DIST = 3.0
USE_HUGE = True
HUGE_MULT = 2.0
USE_SESS = False

SL_BUF = 0.15
MIN_RISK = 0.5
RR1, RR2, RR3 = 1.0, 2.0, 3.0
USE_BE = True
REV_EXIT = True

BALANCE = 1000.0
RISK_PCT = 1.0

USE_TRAIL_SL = True
TRAIL_MULT = 2.0
USE_RE = True
PB_LEN = 20

USE_SR = True
SR_LEN = 10
SR_DIST = 1.0
USE_LOCK = True

# ── KEEP-ALIVE WEB SERVER FOR RENDER
app = Flask(__name__)

@app.route("/")
def health():
    return "w610 Trend v3 Bot is running", 200

def send_telegram(text):
    url = "https://" + "api.telegram.org/bot" + TELEGRAM_TOKEN + "/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": CHAT_ID, "text": text}, timeout=10)
        if r.status_code != 200:
            print(f"Telegram failed: {r.text}")
    except Exception as e:
        print(f"Telegram error: {e}")

def fetch_candles(symbol, interval, outputsize=300):
    url = "https://" + "api." + "twelvedata.com" + "/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVE_API_KEY,
        "order": "ASC"
    }
    try:
        r = requests.get(url, params=params, timeout=15).json()
    except Exception as e:
        print(f"Request error for {symbol}: {e}")
        return None
    if "values" not in r:
        print(f"Data error for {symbol} ({interval}): {r.get('message', r)}")
        return None
    df = pd.DataFrame(r["values"])
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype(float) if "volume" in df.columns else 0.0
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    return df.iloc[:-1].reset_index(drop=True)

def rma(series, length):
    return series.ewm(alpha=1/length, adjust=False).mean()

def calc_atr(df, length):
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return rma(tr, length)

def calc_adx(df, length=14):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr_val = calc_atr(df, length)
    plus_di = 100 * rma(pd.Series(plus_dm), length) / atr_val
    minus_di = 100 * rma(pd.Series(minus_dm), length) / atr_val
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return rma(dx.fillna(0), length)

def compute_trail(df, length=10, mult=4.0):
    atr_s = calc_atr(df, length)
    hl2 = (df["high"] + df["low"]) / 2.0
    up_arr, dir_arr = [], []
    up, dn, direction = np.nan, np.nan, 1
    for i in range(len(df)):
        a = atr_s.iloc[i]
        u = hl2.iloc[i] - mult * a
        d = hl2.iloc[i] + mult * a
        if i > 0 and not np.isnan(up) and df["close"].iloc[i-1] > up:
            u = max(u, up)
        if i > 0 and not np.isnan(dn) and df["close"].iloc[i-1] < dn:
            d = min(d, dn)
        if direction == 1 and df["close"].iloc[i] < u:
            direction = -1
        elif direction == -1 and df["close"].iloc[i] > d:
            direction = 1
        up, dn = u, d
        up_arr.append(u if direction == 1 else d)
        dir_arr.append(direction)
    return pd.Series(up_arr), pd.Series(dir_arr)

def get_lot_size(symbol, risk_dist, close_px):
    if risk_dist <= 0:
        return "0.00"
    lot_units = 100.0 if "XAU" in symbol else 100000.0
    if symbol.endswith("/USD"):
        fx_to_usd = 1.0
    elif symbol.startswith("USD/"):
        fx_to_usd = 1.0 / close_px
    elif symbol.endswith("/JPY"):
        fx_to_usd = 0.0065
    else:
        fx_to_usd = 1.0
    raw = (BALANCE * (RISK_PCT / 100.0)) / (risk_dist * lot_units * fx_to_usd)
    lots = math.floor(raw * 100) / 100
    return "Below 0.01, skip" if lots < 0.01 else f"{lots:.2f}"

state = {
    s: {
        "last_sig": 0,
        "last_ts": None,
        "synced": False,
        "pos": 0,
        "entry": 0.0,
        "sl": 0.0,
        "risk": 0.0,
        "tp1": 0.0,
        "tp2": 0.0,
        "tp3": 0.0,
        "hits": 0,
        "banked": 0.0,
        "armed": 0,
        "re_used": False,
        "bars_since_entry": 999,
        "bars_since_arm": 999
    }
    for s in SYMBOLS
}

def evaluate_symbol(symbol):
    df = fetch_candles(symbol, TIMEFRAME, 300)
    df_1h = fetch_candles(symbol, "1h", 150)
    df_4h = fetch_candles(symbol, "4h", 150)
    if df is None or df_1h is None or df_4h is None or len(df) < 60:
        return

    latest_ts = df["datetime"].iloc[-1]
    st = state[symbol]
    if st["last_ts"] == latest_ts:
        return
    st["last_ts"] = latest_ts
    st["bars_since_entry"] += 1
    st["bars_since_arm"] += 1

    atr = calc_atr(df, 14)
    ema = df["close"].ewm(span=EMA_LEN, adjust=False).mean()
    pb_ema = df["close"].ewm(span=PB_LEN, adjust=False).mean()
    t_line, t_dir = compute_trail(df, ATR_LEN, ATR_MULT)
    _, h_dir_s = compute_trail(df_1h, ATR_LEN, ATR_MULT)
    _, lock_dir_s = compute_trail(df_4h, ATR_LEN, ATR_MULT)

    h_dir = int(h_dir_s.iloc[-1])
    lock_dir = int(lock_dir_s.iloc[-1])
    adx = calc_adx(df, 14)

    # On very first run after startup, lock into the existing trend so we don't send an old mid-trend alert
    if not st["synced"]:
        st["last_sig"] = int(t_dir.iloc[-1])
        st["synced"] = True
        print(f"Synced {symbol} to existing trend ({st['last_sig']})")
        return

    sweep_hi_levels, sweep_lo_levels = [], []
    sr_hi_levels, sr_lo_levels = [], []
    last_ph, last_pl, ms_trend = np.nan, np.nan, 0
    prev_sph, prev_spl = np.nan, np.nan
    dbl_top_bar, dbl_bot_bar = -999, -999
    sweep_high_now, sweep_low_now = False, False

    for i in range(len(df)):
        hi, lo, op, cl = df["high"].iloc[i], df["low"].iloc[i], df["open"].iloc[i], df["close"].iloc[i]
        a_val = atr.iloc[i]

        sh, sl_flag = False, False
        for idx in range(len(sweep_hi_levels) - 1, -1, -1):
            lv = sweep_hi_levels[idx]
            if hi > lv:
                sweep_hi_levels.pop(idx)
                if op <= lv and cl < lv:
                    sh = True
        for idx in range(len(sweep_lo_levels) - 1, -1, -1):
            lv = sweep_lo_levels[idx]
            if lo < lv:
                sweep_lo_levels.pop(idx)
                if op >= lv and cl > lv:
                    sl_flag = True

        if i >= SWEEP_LEN * 2:
            p_idx = i - SWEEP_LEN
            if df["high"].iloc[p_idx] == df["high"].iloc[p_idx - SWEEP_LEN : i + 1].max():
                sph = df["high"].iloc[p_idx]
                sweep_hi_levels.append(sph)
                if len(sweep_hi_levels) > 50: sweep_hi_levels.pop(0)
                if not np.isnan(prev_sph) and abs(sph - prev_sph) <= DBL_TOL * a_val:
                    dbl_top_bar = i
                prev_sph = sph
            if df["low"].iloc[p_idx] == df["low"].iloc[p_idx - SWEEP_LEN : i + 1].min():
                spl = df["low"].iloc[p_idx]
                sweep_lo_levels.append(spl)
                if len(sweep_lo_levels) > 50: sweep_lo_levels.pop(0)
                if not np.isnan(prev_spl) and abs(spl - prev_spl) <= DBL_TOL * a_val:
                    dbl_bot_bar = i
                prev_spl = spl

        if i >= MS_LEN * 2:
            m_idx = i - MS_LEN
            if df["high"].iloc[m_idx] == df["high"].iloc[m_idx - MS_LEN : i + 1].max():
                last_ph = df["high"].iloc[m_idx]
            if df["low"].iloc[m_idx] == df["low"].iloc[m_idx - MS_LEN : i + 1].min():
                last_pl = df["low"].iloc[m_idx]

        if not np.isnan(last_ph) and cl > last_ph:
            ms_trend = 1
            last_ph = np.nan
        if not np.isnan(last_pl) and cl < last_pl:
            ms_trend = -1
            last_pl = np.nan

        for idx in range(len(sr_hi_levels) - 1, -1, -1):
            if cl > sr_hi_levels[idx]: sr_hi_levels.pop(idx)
        for idx in range(len(sr_lo_levels) - 1, -1, -1):
            if cl < sr_lo_levels[idx]: sr_lo_levels.pop(idx)

        if i >= SR_LEN * 2:
            s_idx = i - SR_LEN
            if df["high"].iloc[s_idx] == df["high"].iloc[s_idx - SR_LEN : i + 1].max():
                sr_hi_levels.append(df["high"].iloc[s_idx])
                if len(sr_hi_levels) > 30: sr_hi_levels.pop(0)
            if df["low"].iloc[s_idx] == df["low"].iloc[s_idx - SR_LEN : i + 1].min():
                sr_lo_levels.append(df["low"].iloc[s_idx])
                if len(sr_lo_levels) > 30: sr_lo_levels.pop(0)

        if i == len(df) - 1:
            sweep_high_now = sh
            sweep_low_now = sl_flag

    i = len(df) - 1
    op, cl, hi, lo = df["open"].iloc[i], df["close"].iloc[i], df["high"].iloc[i], df["low"].iloc[i]
    a_now, ema_now, pb_now = atr.iloc[i], ema.iloc[i], pb_ema.iloc[i]
    cur_tdir, prev_tdir = int(t_dir.iloc[i]), int(t_dir.iloc[i-1])
    clean_sym = symbol.replace("/", "")
    dec = 2 if "XAU" in symbol else (3 if "JPY" in symbol else 5)

    # ── 1. MANAGE OPEN TRADE (SL, Breakeven, TP1, TP2, TP3, Trailing SL, Trend Flip)
    if st["pos"] != 0 and st["bars_since_entry"] >= 1:
        pos = st["pos"]
        stop_hit = (lo <= st["sl"]) if pos == 1 else (hi >= st["sl"])

        if stop_hit:
            result_r = st["banked"] + (1.0 - st["hits"] / 3.0) * pos * (st["sl"] - st["entry"]) / st["risk"]
            is_be = USE_BE and st["hits"] > 0
            if is_be:
                send_telegram(
                    f"🛡️ BREAKEVEN / PROTECTED STOP HIT — {clean_sym} (15m)\n"
                    f"Exit Price: {st['sl']:.{dec}f}\n"
                    f"Net Result: {result_r:+.2f} R"
                )
            else:
                send_telegram(
                    f"❌ STOP LOSS HIT — {clean_sym} (15m)\n"
                    f"SL Price: {st['sl']:.{dec}f}\n"
                    f"Net Result: {result_r:+.2f} R"
                )
            if USE_RE and not st["re_used"] and cur_tdir == pos:
                st["armed"] = pos
                st["bars_since_arm"] = 0
            st["pos"] = 0
        else:
            best = hi if pos == 1 else lo
            if st["hits"] == 0 and pos * (best - st["tp1"]) >= 0:
                st["hits"] = 1
                st["banked"] += RR1 / 3.0
                be_note = ""
                if USE_BE:
                    st["sl"] = st["entry"]
                    be_note = f"\n🛡️ SL moved to Breakeven: {st['sl']:.{dec}f}"
                send_telegram(
                    f"🎯 TP1 HIT (+{RR1:.1f}R) — {clean_sym} (15m)\n"
                    f"Target: {st['tp1']:.{dec}f}{be_note}"
                )

            if st["hits"] == 1 and pos * (best - st["tp2"]) >= 0:
                st["hits"] = 2
                st["banked"] += RR2 / 3.0
                send_telegram(
                    f"🎯🎯 TP2 HIT (+{RR2:.1f}R) — {clean_sym} (15m)\n"
                    f"Target: {st['tp2']:.{dec}f}\n"
                    f"📈 Trailing stop now active"
                )

            if st["hits"] == 2 and pos * (best - st["tp3"]) >= 0:
                st["hits"] = 3
                st["banked"] += RR3 / 3.0
                send_telegram(
                    f"🏆 TP3 FULL TARGET HIT (+{RR3:.1f}R) — {clean_sym} (15m)\n"
                    f"Target: {st['tp3']:.{dec}f}\n"
                    f"Total Net Result: +{st['banked']:.2f} R"
                )
                st["pos"] = 0

    if USE_TRAIL_SL and st["pos"] != 0 and st["hits"] >= 2:
        pos = st["pos"]
        cand = cl - pos * TRAIL_MULT * a_now
        if pos == 1:
            cand = min(max(cand, st["tp1"]), cl - 1e-5)
            st["sl"] = max(st["sl"], cand)
        else:
            cand = max(min(cand, st["tp1"]), cl + 1e-5)
            st["sl"] = min(st["sl"], cand)

    if cur_tdir != prev_tdir:
        st["re_used"] = False
        st["armed"] = 0

    if REV_EXIT and ONE_PER and MODE == "Trend flip" and st["pos"] != 0 and cur_tdir != prev_tdir and cur_tdir == -st["pos"]:
        pos = st["pos"]
        flip_r = st["banked"] + (1.0 - st["hits"] / 3.0) * pos * (cl - st["entry"]) / st["risk"]
        send_telegram(
            f"🔄 TREND FLIP EXIT — {clean_sym} (15m)\n"
            f"Closed at: {cl:.{dec}f}\n"
            f"Net Result: {flip_r:+.2f} R"
        )
        st["pos"] = 0

    # ── 2. CHECK FOR NEW ENTRY OR RE-ENTRY
    rng = df["high"] - df["low"]
    clv = np.where(rng > 0, ((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng, 0.0)
    vol_s = df["volume"].replace(0, 1.0)
    delta = pd.Series(clv * vol_s).ewm(span=DELTA_LEN, adjust=False).mean().iloc[i]
    vol_avg = df["volume"].rolling(VOL_LEN).mean().iloc[i]
    vol_ok = vol_avg > 0 and df["volume"].iloc[i] > vol_avg

    dbl_top = (i - dbl_top_bar) <= DBL_LIFE
    dbl_bot = (i - dbl_bot_bar) <= DBL_LIFE

    adx_ok = (not USE_ADX) or (adx.iloc[i] >= ADX_MIN)
    dist_ok = (not USE_LATE) or (abs(cl - ema_now) <= MAX_DIST * a_now)
    size_ok = (not USE_HUGE) or ((hi - lo) <= atr.iloc[i-1] * HUGE_MULT)
    lagos_hour = (latest_ts + timedelta(hours=1)).hour
    sess_ok = (not USE_SESS) or (8 <= lagos_hour < 18)
    filters_ok = adx_ok and dist_ok and size_ok and sess_ok

    room_up = all(abs(lv - cl) >= SR_DIST * a_now for lv in sr_hi_levels)
    room_dn = all(abs(lv - cl) >= SR_DIST * a_now for lv in sr_lo_levels)
    allow_l = ((not USE_SR) or room_up) and ((not USE_LOCK) or lock_dir == 1)
    allow_s = ((not USE_SR) or room_dn) and ((not USE_LOCK) or lock_dir == -1)

    score_l = (h_dir == 1) + (ms_trend == 1) + (cl > ema_now) + (delta > 0) + vol_ok + dbl_bot
    score_s = (h_dir == -1) + (ms_trend == -1) + (cl < ema_now) + (delta < 0) + vol_ok + dbl_top

    use_flip = MODE != "Liquidity sweep"
    use_sweep = MODE != "Trend flip"
    flip_l = (cur_tdir == 1 and prev_tdir == -1)
    flip_s = (cur_tdir == -1 and prev_tdir == 1)
    raw_l = (use_flip and (cur_tdir == 1 if ONE_PER else flip_l)) or (use_sweep and sweep_low_now)
    raw_s = (use_flip and (cur_tdir == -1 if ONE_PER else flip_s)) or (use_sweep and sweep_high_now)

    if st["last_sig"] != 0 and cur_tdir != prev_tdir and cur_tdir == -st["last_sig"]:
        st["last_sig"] = 0

    ready = filters_ok and st["bars_since_entry"] > COOLDOWN
    sig_l = ready and raw_l and not raw_s and score_l >= MIN_SCORE and allow_l and (not ONE_PER or st["last_sig"] != 1)
    sig_s = ready and raw_s and not raw_l and score_s >= MIN_SCORE and allow_s and (not ONE_PER or st["last_sig"] != -1)

    can_re = ready and st["pos"] == 0 and st["armed"] != 0 and cur_tdir == st["armed"] and st["bars_since_arm"] >= 1
    re_l = can_re and st["armed"] == 1 and lo <= pb_now and cl > pb_now and cl > op and score_l >= MIN_SCORE and allow_l
    re_s = can_re and st["armed"] == -1 and hi >= pb_now and cl < pb_now and cl < op and score_s >= MIN_SCORE and allow_s

    want = 1 if sig_l else (-1 if sig_s else (1 if re_l else (-1 if re_s else 0)))
    is_re = (not sig_l) and (not sig_s) and (re_l or re_s)

    if want != 0 and (st["pos"] == 0 or (REV_EXIT and want != st["pos"])):
        if st["pos"] != 0:
            prev_pos = st["pos"]
            rev_r = st["banked"] + (1.0 - st["hits"] / 3.0) * prev_pos * (cl - st["entry"]) / st["risk"]
            send_telegram(
                f"🔄 OPPOSITE SIGNAL EXIT — {clean_sym} (15m)\n"
                f"Closed at: {cl:.{dec}f} | Net Result: {rev_r:+.2f} R"
            )

        raw_sl = t_line.iloc[i]
        if want == 1 and sweep_low_now and USE_SWEEP:
            raw_sl = lo - SL_BUF * a_now
        if want == -1 and sweep_high_now and USE_SWEEP:
            raw_sl = hi + SL_BUF * a_now

        risk = max(want * (cl - raw_sl), MIN_RISK * a_now, 1e-5)
        sl = cl - want * risk
        tp1 = cl + want * risk * RR1
        tp2 = cl + want * risk * RR2
        tp3 = cl + want * risk * RR3
        lots = get_lot_size(symbol, risk, cl)
        sc = score_l if want == 1 else score_s

        st["pos"] = want
        st["entry"] = cl
        st["sl"] = sl
        st["risk"] = risk
        st["tp1"] = tp1
        st["tp2"] = tp2
        st["tp3"] = tp3
        st["hits"] = 0
        st["banked"] = 0.0
        st["bars_since_entry"] = 0
        st["armed"] = 0
        if is_re:
            st["re_used"] = True
        st["last_sig"] = want

        prefix = "RE-" if is_re else ""
        msg = (
            f"{'🟢 ' + prefix + 'BUY' if want == 1 else '🔴 ' + prefix + 'SELL'} {clean_sym} (15m) — Score {sc}/6\n"
            f"Entry: {cl:.{dec}f}\n"
            f"SL: {sl:.{dec}f}\n"
            f"TP1: {tp1:.{dec}f}\n"
            f"TP2: {tp2:.{dec}f}\n"
            f"TP3: {tp3:.{dec}f}\n"
            f"Lot size: {lots}"
        )
        print(msg)
        send_telegram(msg)

def bot_loop():
    send_telegram("✅ w610 Trend v3 Bot is LIVE & synced on 15m (Both mode, TP/SL/BE alerts active).")
    # Immediately sync to current market trends on startup so no late mid-trend signal fires
    for idx in range(0, len(SYMBOLS), 2):
        batch = SYMBOLS[idx:idx+2]
        for sym in batch:
            evaluate_symbol(sym)
        if idx + 2 < len(SYMBOLS):
            time.sleep(62)

    while True:
        now = datetime.now(timezone.utc)
        wait_sec = ((TF_MIN - (now.minute % TF_MIN)) * 60) - now.second + 2
        if wait_sec <= 0:
            wait_sec += TF_MIN * 60
        time.sleep(wait_sec)

        for idx in range(0, len(SYMBOLS), 2):
            batch = SYMBOLS[idx:idx+2]
            for sym in batch:
                evaluate_symbol(sym)
            if idx + 2 < len(SYMBOLS):
                time.sleep(62)

if __name__ == "__main__":
    threading.Thread(target=bot_loop, daemon=True).start()
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
