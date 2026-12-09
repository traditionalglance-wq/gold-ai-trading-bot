import streamlit as st
import yfinance as yf
import requests
import pandas as pd
import plotly.graph_objects as go
import smtplib
from email.mime.text import MIMEText
from google import genai
from github import Github, Auth
import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

PKT = ZoneInfo("Asia/Karachi")
UTC = ZoneInfo("UTC")

st.set_page_config(page_title="Gold AI Auto-Trader SaaS", page_icon="🪙", layout="wide")

DEFAULT_STATE = {
    "balance": 10000.0,
    "active_trade": None,
    "trade_history": [],
    "bot_running": False,
    "lot_size": 0.3,
    "max_daily_trades": 3,
    "daily_trade_date": datetime.now(PKT).strftime("%Y-%m-%d"),
    "daily_trade_count": 0,
    "logs": [],
}


def now_pkt_str(fmt="%Y-%m-%d %H:%M:%S"):
    return datetime.now(PKT).strftime(fmt)


def now_utc_str(fmt="%Y-%m-%d %H:%M:%S"):
    return datetime.now(UTC).strftime(fmt)


def get_gh_file():
    gh_pat = st.secrets.get("GH_PAT", "").strip()
    repo_name = st.secrets.get("GITHUB_REPO", "traditionalglance-wq/gold-ai-trading-bot").strip()
    if not gh_pat:
        return None, None, None
    gh = Github(auth=Auth.Token(gh_pat))
    repo = gh.get_repo(repo_name)
    content = repo.get_contents("state.json", ref="main")
    return repo, content, json.loads(content.decoded_content.decode("utf-8"))


def load_state():
    today_str = now_pkt_str("%Y-%m-%d")
    try:
        _, _, data = get_gh_file()
        if data:
            state = {**DEFAULT_STATE, **data}
            if state.get("daily_trade_date") != today_str:
                state["daily_trade_date"] = today_str
                state["daily_trade_count"] = 0
            return state
    except Exception as e:
        st.session_state["last_state_error"] = str(e)

    if "fallback_state" not in st.session_state:
        st.session_state.fallback_state = {**DEFAULT_STATE, "daily_trade_date": today_str}
    return st.session_state.fallback_state


def save_state(state):
    today_str = now_pkt_str("%Y-%m-%d")
    if state.get("daily_trade_date") != today_str:
        state["daily_trade_date"] = today_str
        state["daily_trade_count"] = 0
    state["logs"] = state.get("logs", [])[:50]
    st.session_state.fallback_state = state

    try:
        repo, content, _ = get_gh_file()
        if repo and content:
            repo.update_file(
                path="state.json",
                message="Update state from dashboard",
                content=json.dumps(state, indent=2),
                sha=content.sha,
                branch="main",
            )
            st.session_state.pop("last_state_error", None)
    except Exception as e:
        st.session_state["last_state_error"] = str(e)


def add_log(state, msg):
    ts = now_pkt_str("%H:%M:%S")
    ts_utc = now_utc_str("%H:%M")
    state.setdefault("logs", []).insert(0, f"[{ts} PKT / {ts_utc} UTC] {msg}")
    state["logs"] = state["logs"][:50]


def send_email_alert(sender_email, app_password, receiver_email, subject, body):
    if not (sender_email and app_password and receiver_email):
        return False
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = sender_email
        msg["To"] = receiver_email
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender_email, app_password.replace(" ", ""))
            server.sendmail(sender_email, receiver_email, msg.as_string())
        return True
    except Exception:
        return False


def add_indicators(df):
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()
    current_price = round(float(df["Close"].iloc[-1]), 2)
    return df, current_price


def fetch_symbol_df(symbol, interval="5m"):
    period = "2d" if interval == "1m" else ("5d" if interval == "5m" else "10d")
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)
    if df is None or df.empty:
        return None, None
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC").tz_convert(PKT)
    else:
        df.index = df.index.tz_convert(PKT)
    return add_indicators(df)


def fetch_twelvedata_df(api_key, interval="5m", outputsize=80):
    if not api_key or not api_key.strip():
        return None, None
    td_interval = {"1m": "1min", "5m": "5min", "15m": "15min"}.get(interval, "5min")
    try:
        resp = requests.get(
            "https://api.twelvedata.com/time_series",
            params={
                "symbol": "XAU/USD",
                "interval": td_interval,
                "outputsize": outputsize,
                "apikey": api_key.strip(),
            },
            timeout=15,
        )
        data = resp.json()
        values = data.get("values")
        if not values:
            return None, None

        df = pd.DataFrame(values)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(PKT)
        df = df.sort_values("datetime").set_index("datetime")
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)

        df.rename(
            columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"},
            inplace=True,
        )
        return add_indicators(df)
    except Exception:
        return None, None


def get_gold_data(selected_symbol="GC=F", interval="5m", td_api_key=""):
    df_gc, price_gc = fetch_symbol_df("GC=F", interval=interval)
    _, price_xau_yf = fetch_symbol_df("XAUUSD=X", interval=interval)

    used_fallback = False
    source_note = ""

    if selected_symbol == "XAUUSD=X":
        df_td, price_td = fetch_twelvedata_df(td_api_key, interval=interval)
        if df_td is not None and price_td is not None:
            return df_td, price_td, "XAU/USD (Twelve Data)", price_gc, price_td, False, ""

        df_xau, price_xau = fetch_symbol_df("XAUUSD=X", interval=interval)
        if df_xau is not None and price_xau is not None:
            used_fallback = True
            source_note = "Twelve Data XAU/USD unavailable—yfinance XAUUSD=X show ho raha hai."
            return df_xau, price_xau, "XAUUSD=X", price_gc, price_xau, used_fallback, source_note

        if df_gc is not None and price_gc is not None:
            used_fallback = True
            source_note = "XAU/USD ka data nahi mila—GC=F fallback show ho raha hai."
            return df_gc, price_gc, "GC=F", price_gc, price_xau_yf, used_fallback, source_note

        return None, None, "XAUUSD=X", price_gc, price_xau_yf, True, "Is waqt kisi bhi feed se data nahi mil raha."

    if df_gc is not None and price_gc is not None:
        return df_gc, price_gc, "GC=F", price_gc, price_xau_yf, False, ""

    df_td, price_td = fetch_twelvedata_df(td_api_key, interval=interval)
    if df_td is not None and price_td is not None:
        return df_td, price_td, "XAU/USD (Twelve Data)", price_gc, price_xau_yf, True, "GC=F empty tha—Twelve Data XAU/USD show ho raha hai."

    return None, None, "GC=F", price_gc, price_xau_yf, True, "GC=F ka data is waqt unavailable hai."


def parse_trade_pkt_time(ts_str):
    if not ts_str:
        return None
    clean = str(ts_str).split(" PKT")[0].strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(clean, fmt).replace(tzinfo=PKT)
        except ValueError:
            continue
    return None


def snap_to_candle_time(dt_val, index_series):
    if dt_val is None or index_series is None or len(index_series) == 0:
        return dt_val
    diffs = abs(index_series - dt_val)
    nearest_idx = diffs.argmin()
    return index_series[nearest_idx]


def calc_tp_sl(action, entry_price, tp_pct=2.0, sl_pct=1.0):
    if action == "BUY":
        tp = round(entry_price * (1.0 + tp_pct / 100.0), 2)
        sl = round(entry_price * (1.0 - sl_pct / 100.0), 2)
    else:
        tp = round(entry_price * (1.0 - tp_pct / 100.0), 2)
        sl = round(entry_price * (1.0 + sl_pct / 100.0), 2)
    return tp, sl


def ask_gemini_decision(api_key, df, current_price, symbol, interval):
    client = genai.Client(api_key=api_key)
    recent_df = df[["Close", "RSI", "EMA_9", "EMA_21"]].tail(6).copy()
    recent_df["time_pkt"] = recent_df.index.strftime("%Y-%m-%d %H:%M")
    recent_df["time_utc"] = recent_df.index.tz_convert(UTC).strftime("%H:%M")
    recent = recent_df.to_dict(orient="records")

    prompt = f"""
    You are an expert Gold ({symbol}) algorithmic trader on the {interval} timeframe.
    Current Gold Price ({symbol}): ${current_price}
    Recent {interval} candles with RSI, EMA_9, EMA_21: {json.dumps(recent)}

    Analyze momentum and trend. Decide whether to BUY, SELL, or HOLD.
    Only choose BUY or SELL if there is a clear momentum/trend setup; otherwise HOLD.

    Respond ONLY in strict JSON format:
    {{
        "action": "BUY" or "SELL" or "HOLD",
        "confidence": 75,
        "reason": "Short clear explanation"
    }}
    """
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    text = resp.text.strip().replace("```json", "").replace("```", "").strip()
    return json.loads(text)


state = load_state()

if "last_state_error" in st.session_state:
    st.warning(f"state.json sync note: {st.session_state['last_state_error']}")

with st.sidebar:
    st.header("🔑 API & Email Settings")
    default_gemini = st.secrets.get("GEMINI_API_KEY", "")
    gemini_key = st.text_input("Gemini API Key", value=default_gemini, type="password")

    default_td_key = st.secrets.get("TWELVE_DATA_API_KEY", "")
    td_api_key = st.text_input("Twelve Data API Key (XAU/USD)", value=default_td_key, type="password")

    st.subheader("📧 Gmail Alert Setup")
    sender_email = st.text_input("Your Gmail Address")
    app_password = st.text_input("Gmail App Password (16-digit)", type="password")
    receiver_email = st.text_input("Alert Receiver Email (Client/Yours)")

    st.subheader("⚙️ Trade & Data Settings")
    data_feed = st.selectbox("Primary Gold Feed", ["GC=F", "XAUUSD=X"], index=0)
    timeframe = st.selectbox("Timeframe", ["1m", "5m", "15m"], index=1)
    lot_size = st.number_input(
        "Trade Quantity (oz)",
        min_value=0.1,
        max_value=10.0,
        value=float(state.get("lot_size", 0.3)),
        step=0.1,
    )
    max_daily_trades = int(
        st.number_input(
            "Aaj Kitni Trades Leni Hain? (Max 20)",
            min_value=1,
            max_value=20,
            value=int(state.get("max_daily_trades", 3)),
            step=1,
        )
    )
    tp_pct = st.number_input("Take Profit (%)", min_value=0.1, max_value=20.0, value=2.0, step=0.1)
    sl_pct = st.number_input("Stop Loss (%)", min_value=0.1, max_value=20.0, value=1.0, step=0.1)
    zoom_candles = st.checkbox("Keep Chart Focused on Candles & Entry", value=True)
    refresh_sec = st.slider("Auto-Check Interval (seconds)", 30, 300, 60)

    if st.button("💾 Save Settings to state.json", use_container_width=True):
        state["lot_size"] = float(lot_size)
        state["max_daily_trades"] = max_daily_trades
        if state.get("daily_trade_count", 0) >= max_daily_trades and state.get("active_trade") is None:
            state["bot_running"] = False
        add_log(
            state,
            f"Settings saved: Feed={data_feed}, TF={timeframe}, Qty={lot_size} oz, DailyTarget={max_daily_trades:02d} (Max 20), TP={tp_pct}%, SL={sl_pct}%",
        )
        save_state(state)
        st.success("Saved!")
        st.rerun()

st.title("🪙 Gold AI Autonomous Trading Dashboard")

df, live_price, active_sym, gc_price, xau_price, used_fallback, source_note = get_gold_data(
    data_feed, timeframe, td_api_key
)
total_pnl = round(sum(t.get("pnl", 0) for t in state.get("trade_history", [])), 2)
trades_done = int(state.get("daily_trade_count", 0))

candle_pkt = df.index[-1].strftime("%Y-%m-%d %H:%M PKT") if df is not None and not df.empty else "N/A"
candle_utc = df.index[-1].tz_convert(UTC).strftime("%H:%M UTC") if df is not None and not df.empty else "N/A"

if used_fallback and source_note:
    st.caption(source_note)

st.markdown(
    f"**Active Feed:** `{active_sym}` (`{timeframe}`) | **GC=F:** `${gc_price if gc_price else 'N/A'}` | "
    f"**XAU/USD:** `${xau_price if xau_price else 'N/A'}` | **Candle Time:** `{candle_pkt}` (TradingView/UTC: `{candle_utc}`)"
)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Virtual Balance", f"${state.get('balance', 10000.0):,.2f}")
with col2:
    if df is not None and live_price is not None:
        st.metric(f"Live Gold ({active_sym})", f"${live_price:,.2f}")
    else:
        st.metric(f"Live Gold ({active_sym})", "Unavailable")
with col3:
    st.metric("Bot Status", "🟢 RUNNING" if state.get("bot_running") else "🔴 STOPPED")
with col4:
    total_pnl_text = f"-${abs(total_pnl):,.2f}" if total_pnl < 0 else f"${total_pnl:,.2f}"
    st.metric("Total Realized P&L", total_pnl_text, delta=total_pnl)
with col5:
    st.metric("Trades Today", f"{trades_done:02d}")

btn1, btn2, btn3, _ = st.columns([1.2, 1.2, 1.4, 3])
with btn1:
    if st.button("▶️ Start Auto-Bot", use_container_width=True, type="primary"):
        if not gemini_key:
            st.error("Pehle Gemini API Key dalein!")
        elif trades_done >= max_daily_trades:
            st.warning(
                f"Aaj ki limit ({trades_done:02d} / {max_daily_trades:02d}) poori ho chuki hai. "
                f"Mazeed trades ke liye sidebar mein 'Aaj Kitni Trades Leni Hain?' barha kar Save Settings dabayein."
            )
        else:
            state["bot_running"] = True
            state["lot_size"] = float(lot_size)
            state["max_daily_trades"] = max_daily_trades
            add_log(state, f"🚀 Bot Started on {active_sym} [{timeframe}] (Daily Limit: {max_daily_trades:02d} / Max 20)")
            save_state(state)
            st.rerun()

with btn2:
    if st.button("⏹️ Stop Bot", use_container_width=True):
        state["bot_running"] = False
        add_log(state, "🛑 Bot Stopped.")
        save_state(state)
        st.rerun()

with btn3:
    if st.button("🔄 Refresh State", use_container_width=True):
        st.rerun()

st.divider()

left_col, right_col = st.columns([2, 1])
with left_col:
    st.subheader(f"📈 {active_sym} Candlestick Chart ({timeframe} — PKT & UTC)")
    if df is not None and not df.empty:
        plot_df = df.tail(60)
        fig = go.Figure()
        fig.add_trace(
            go.Candlestick(
                x=plot_df.index,
                open=plot_df["Open"],
                high=plot_df["High"],
                low=plot_df["Low"],
                close=plot_df["Close"],
                name=active_sym,
            )
        )
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA_9"], mode="lines", name="EMA 9"))
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA_21"], mode="lines", name="EMA 21"))

        past_x, past_y, past_text = [], [], []
        for h_trade in state.get("trade_history", [])[:15]:
            dt_open = parse_trade_pkt_time(h_trade.get("opened_at"))
            if dt_open is not None and plot_df.index[0] <= dt_open <= plot_df.index[-1] + pd.Timedelta(minutes=15):
                snapped_t = snap_to_candle_time(dt_open, plot_df.index)
                past_x.append(snapped_t)
                past_y.append(h_trade.get("entry"))
                past_text.append(
                    f"Closed {h_trade.get('action')} @ ${h_trade.get('entry')} | PnL: ${h_trade.get('pnl')}"
                )
        if past_x:
            fig.add_trace(
                go.Scatter(
                    x=past_x,
                    y=past_y,
                    mode="markers",
                    name="Past Trade Entries",
                    marker=dict(size=9, symbol="circle-open", color="purple", line=dict(width=2)),
                    text=past_text,
                    hoverinfo="text+y",
                )
            )

        active_t = state.get("active_trade")
        y_min = float(plot_df["Low"].min())
        y_max = float(plot_df["High"].max())

        if active_t:
            entry_val = float(active_t["entry"])
            tp_val = float(active_t["tp"])
            sl_val = float(active_t["sl"])
            act_name = active_t.get("action", "BUY")

            dt_act = parse_trade_pkt_time(active_t.get("opened_at"))
            marker_x = snap_to_candle_time(dt_act, plot_df.index) if dt_act else plot_df.index[-1]

            fig.add_trace(
                go.Scatter(
                    x=[marker_x],
                    y=[entry_val],
                    mode="markers+text",
                    name=f"Active {act_name} Entry",
                    text=[f"{act_name} ${entry_val}"],
                    textposition="top center" if act_name == "BUY" else "bottom center",
                    marker=dict(
                        size=13,
                        symbol="triangle-up" if act_name == "BUY" else "triangle-down",
                        color="blue",
                    ),
                )
            )

            fig.add_hline(y=entry_val, line_dash="dash", line_color="blue", annotation_text=f"Entry ${entry_val}")

            if not zoom_candles:
                fig.add_hline(y=tp_val, line_dash="dot", line_color="green", annotation_text=f"TP ${tp_val}")
                fig.add_hline(y=sl_val, line_dash="dot", line_color="red", annotation_text=f"SL ${sl_val}")
                y_min = min(y_min, tp_val, sl_val, entry_val)
                y_max = max(y_max, tp_val, sl_val, entry_val)
            else:
                y_min = min(y_min, entry_val)
                y_max = max(y_max, entry_val)

        pad = max((y_max - y_min) * 0.08, 1.0)
        fig.update_layout(
            xaxis_title="Time (PKT)",
            yaxis_title="Price (USD)",
            yaxis=dict(range=[y_min - pad, y_max + pad]),
            xaxis_rangeslider_visible=False,
            height=430,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"{timeframe} ka data is waqt nahi mil raha. Doosra timeframe ya feed try karein.")

with right_col:
    st.subheader("⚡ Active Position")
    trade = state.get("active_trade")
    if trade and live_price:
        unrealized = (
            (live_price - trade["entry"]) * trade["qty"]
            if trade["action"] == "BUY"
            else (trade["entry"] - live_price) * trade["qty"]
        )
        pnl_val = round(unrealized, 2)
        pnl_text = f"-${abs(pnl_val):,.2f}" if pnl_val < 0 else f"${pnl_val:,.2f}"

        st.info(f"**{trade['action']}** {trade['qty']} oz @ **${trade['entry']}** ({trade.get('symbol', active_sym)})")
        st.write(f"🎯 **Take Profit (+{tp_pct}%):** ${trade['tp']} | 🛑 **Stop Loss (-{sl_pct}%):** ${trade['sl']}")
        st.caption(f"Opened: {trade.get('opened_at', '')}")
        st.metric("Floating P&L", pnl_text, delta=pnl_val)
        st.caption(f"AI Reason: {trade.get('reason', '')}")

        if st.button("Close Trade Manually"):
            pnl = pnl_val
            state["balance"] = round(state.get("balance", 10000.0) + pnl, 2)
            trade["exit"] = live_price
            trade["pnl"] = pnl
            trade["closed_at"] = f"{now_pkt_str()} PKT ({now_utc_str('%H:%M')} UTC)"
            state.setdefault("trade_history", []).insert(0, trade)
            state["active_trade"] = None
            add_log(state, f"Manual Close @ ${live_price} | P&L: ${pnl}")
            if state.get("daily_trade_count", 0) >= max_daily_trades:
                state["bot_running"] = False
                add_log(state, f"🛑 Daily limit ({max_daily_trades:02d}) complete—bot auto-stopped.")
            save_state(state)
            send_email_alert(
                sender_email,
                app_password,
                receiver_email,
                f"Gold Trade Closed (P&L: ${pnl})",
                f"Closed at ${live_price} ({now_pkt_str()} PKT / {now_utc_str('%H:%M')} UTC). P&L: ${pnl}. Balance: ${state['balance']}",
            )
            st.rerun()
    else:
        st.write("Koi active trade nahi hai. Bot best opportunity ka intezar kar raha hai...")

if state.get("bot_running") and live_price and gemini_key and df is not None:
    trade = state.get("active_trade")
    changed = False

    if trade:
        hit_tp = (trade["action"] == "BUY" and live_price >= trade["tp"]) or (
            trade["action"] == "SELL" and live_price <= trade["tp"]
        )
        hit_sl = (trade["action"] == "BUY" and live_price <= trade["sl"]) or (
            trade["action"] == "SELL" and live_price >= trade["sl"]
        )
        if hit_tp or hit_sl:
            pnl = (
                (live_price - trade["entry"]) * trade["qty"]
                if trade["action"] == "BUY"
                else (trade["entry"] - live_price) * trade["qty"]
            )
            pnl = round(pnl, 2)
            state["balance"] = round(state.get("balance", 10000.0) + pnl, 2)
            label = "TAKE PROFIT HIT ✅" if hit_tp else "STOP LOSS HIT 🛑"
            trade["exit"] = live_price
            trade["pnl"] = pnl
            trade["closed_at"] = f"{now_pkt_str()} PKT ({now_utc_str('%H:%M')} UTC)"
            state.setdefault("trade_history", []).insert(0, trade)
            state["active_trade"] = None
            add_log(state, f"🔔 {label} @ ${live_price} | P&L: ${pnl}")
            if state.get("daily_trade_count", 0) >= max_daily_trades:
                state["bot_running"] = False
                add_log(state, f"🛑 Daily limit ({max_daily_trades:02d}) complete—bot auto-stopped.")
            changed = True
            save_state(state)
            send_email_alert(
                sender_email,
                app_password,
                receiver_email,
                f"Gold Bot: {label} (${pnl})",
                f"Closed at ${live_price} ({now_pkt_str()} PKT / {now_utc_str('%H:%M')} UTC). P&L: ${pnl}. Balance: ${state['balance']}",
            )
    else:
        if state.get("daily_trade_count", 0) >= max_daily_trades:
            state["bot_running"] = False
            add_log(state, f"🛑 Daily limit ({max_daily_trades:02d}) complete—bot auto-stopped.")
            save_state(state)
            st.rerun()
        else:
            try:
                decision = ask_gemini_decision(gemini_key, df, live_price, active_sym, timeframe)
                action = decision.get("action", "HOLD").upper()
                conf = decision.get("confidence", 0)
                reason = decision.get("reason", "")
                add_log(state, f"🧠 AI ({active_sym}/{timeframe}): {action} ({conf}%) - {reason}")
                changed = True
                if action in ["BUY", "SELL"] and conf >= 50:
                    tp, sl = calc_tp_sl(action, live_price, tp_pct=float(tp_pct), sl_pct=float(sl_pct))
                    state["active_trade"] = {
                        "action": action,
                        "symbol": active_sym,
                        "timeframe": timeframe,
                        "entry": live_price,
                        "tp": tp,
                        "sl": sl,
                        "qty": float(lot_size),
                        "reason": reason,
                        "opened_at": f"{now_pkt_str()} PKT ({now_utc_str('%H:%M')} UTC)",
                    }
                    state["daily_trade_count"] = state.get("daily_trade_count", 0) + 1
                    add_log(
                        state,
                        f"✅ OPENED ({state['daily_trade_count']:02d} / Max 20) {action} @ ${live_price} | TP (+{tp_pct}%): ${tp} | SL (-{sl_pct}%): ${sl}",
                    )
                    save_state(state)
                    send_email_alert(
                        sender_email,
                        app_password,
                        receiver_email,
                        f"Gold Trade Opened: {action} @ ${live_price}",
                        f"{action} {lot_size} oz @ ${live_price} ({now_pkt_str()} PKT / {now_utc_str('%H:%M')} UTC), TP: ${tp}, SL: ${sl}\nReason: {reason}",
                    )
            except Exception as e:
                add_log(state, f"⚠️ AI Error: {e}")
                changed = True

    if changed:
        save_state(state)

    time.sleep(refresh_sec)
    st.rerun()

st.divider()
hist_col, log_col = st.columns(2)
with hist_col:
    st.subheader("📜 Closed Trades History")
    if state.get("trade_history"):
        st.dataframe(pd.DataFrame(state["trade_history"]), use_container_width=True)
    else:
        st.caption("Abhi tak koi trade close nahi hui.")

with log_col:
    st.subheader("🖥️ Live AI Activity Logs")
    for log in state.get("logs", [])[:15]:
        st.text(log)import streamlit as st
import yfinance as yf
import requests
import pandas as pd
import plotly.graph_objects as go
import smtplib
from email.mime.text import MIMEText
from google import genai
from github import Github, Auth
import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

PKT = ZoneInfo("Asia/Karachi")
UTC = ZoneInfo("UTC")

st.set_page_config(page_title="Gold AI Auto-Trader SaaS", page_icon="🪙", layout="wide")

DEFAULT_STATE = {
    "balance": 10000.0,
    "active_trade": None,
    "trade_history": [],
    "bot_running": False,
    "lot_size": 0.3,
    "max_daily_trades": 3,
    "daily_trade_date": datetime.now(PKT).strftime("%Y-%m-%d"),
    "daily_trade_count": 0,
    "logs": [],
}


def now_pkt_str(fmt="%Y-%m-%d %H:%M:%S"):
    return datetime.now(PKT).strftime(fmt)


def now_utc_str(fmt="%Y-%m-%d %H:%M:%S"):
    return datetime.now(UTC).strftime(fmt)


def get_gh_file():
    gh_pat = st.secrets.get("GH_PAT", "").strip()
    repo_name = st.secrets.get("GITHUB_REPO", "traditionalglance-wq/gold-ai-trading-bot").strip()
    if not gh_pat:
        return None, None, None
    gh = Github(auth=Auth.Token(gh_pat))
    repo = gh.get_repo(repo_name)
    content = repo.get_contents("state.json", ref="main")
    return repo, content, json.loads(content.decoded_content.decode("utf-8"))


def load_state():
    today_str = now_pkt_str("%Y-%m-%d")
    try:
        _, _, data = get_gh_file()
        if data:
            state = {**DEFAULT_STATE, **data}
            if state.get("daily_trade_date") != today_str:
                state["daily_trade_date"] = today_str
                state["daily_trade_count"] = 0
            return state
    except Exception as e:
        st.session_state["last_state_error"] = str(e)

    if "fallback_state" not in st.session_state:
        st.session_state.fallback_state = {**DEFAULT_STATE, "daily_trade_date": today_str}
    return st.session_state.fallback_state


def save_state(state):
    today_str = now_pkt_str("%Y-%m-%d")
    if state.get("daily_trade_date") != today_str:
        state["daily_trade_date"] = today_str
        state["daily_trade_count"] = 0
    state["logs"] = state.get("logs", [])[:50]
    st.session_state.fallback_state = state

    try:
        repo, content, _ = get_gh_file()
        if repo and content:
            repo.update_file(
                path="state.json",
                message="Update state from dashboard",
                content=json.dumps(state, indent=2),
                sha=content.sha,
                branch="main",
            )
            st.session_state.pop("last_state_error", None)
    except Exception as e:
        st.session_state["last_state_error"] = str(e)


def add_log(state, msg):
    ts = now_pkt_str("%H:%M:%S")
    ts_utc = now_utc_str("%H:%M")
    state.setdefault("logs", []).insert(0, f"[{ts} PKT / {ts_utc} UTC] {msg}")
    state["logs"] = state["logs"][:50]


def send_email_alert(sender_email, app_password, receiver_email, subject, body):
    if not (sender_email and app_password and receiver_email):
        return False
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = sender_email
        msg["To"] = receiver_email
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender_email, app_password.replace(" ", ""))
            server.sendmail(sender_email, receiver_email, msg.as_string())
        return True
    except Exception:
        return False


def add_indicators(df):
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()
    current_price = round(float(df["Close"].iloc[-1]), 2)
    return df, current_price


def fetch_symbol_df(symbol, interval="5m"):
    period = "2d" if interval == "1m" else ("5d" if interval == "5m" else "10d")
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)
    if df is None or df.empty:
        return None, None
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC").tz_convert(PKT)
    else:
        df.index = df.index.tz_convert(PKT)
    return add_indicators(df)


def fetch_twelvedata_df(api_key, interval="5m", outputsize=80):
    if not api_key or not api_key.strip():
        return None, None
    td_interval = {"1m": "1min", "5m": "5min", "15m": "15min"}.get(interval, "5min")
    try:
        resp = requests.get(
            "https://api.twelvedata.com/time_series",
            params={
                "symbol": "XAU/USD",
                "interval": td_interval,
                "outputsize": outputsize,
                "apikey": api_key.strip(),
            },
            timeout=15,
        )
        data = resp.json()
        values = data.get("values")
        if not values:
            return None, None

        df = pd.DataFrame(values)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(PKT)
        df = df.sort_values("datetime").set_index("datetime")
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)

        df.rename(
            columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"},
            inplace=True,
        )
        return add_indicators(df)
    except Exception:
        return None, None


def get_gold_data(selected_symbol="GC=F", interval="5m", td_api_key=""):
    df_gc, price_gc = fetch_symbol_df("GC=F", interval=interval)
    _, price_xau_yf = fetch_symbol_df("XAUUSD=X", interval=interval)

    used_fallback = False
    source_note = ""

    if selected_symbol == "XAUUSD=X":
        df_td, price_td = fetch_twelvedata_df(td_api_key, interval=interval)
        if df_td is not None and price_td is not None:
            return df_td, price_td, "XAU/USD (Twelve Data)", price_gc, price_td, False, ""

        df_xau, price_xau = fetch_symbol_df("XAUUSD=X", interval=interval)
        if df_xau is not None and price_xau is not None:
            used_fallback = True
            source_note = "Twelve Data XAU/USD unavailable—yfinance XAUUSD=X show ho raha hai."
            return df_xau, price_xau, "XAUUSD=X", price_gc, price_xau, used_fallback, source_note

        if df_gc is not None and price_gc is not None:
            used_fallback = True
            source_note = "XAU/USD ka data nahi mila—GC=F fallback show ho raha hai."
            return df_gc, price_gc, "GC=F", price_gc, price_xau_yf, used_fallback, source_note

        return None, None, "XAUUSD=X", price_gc, price_xau_yf, True, "Is waqt kisi bhi feed se data nahi mil raha."

    if df_gc is not None and price_gc is not None:
        return df_gc, price_gc, "GC=F", price_gc, price_xau_yf, False, ""

    df_td, price_td = fetch_twelvedata_df(td_api_key, interval=interval)
    if df_td is not None and price_td is not None:
        return df_td, price_td, "XAU/USD (Twelve Data)", price_gc, price_xau_yf, True, "GC=F empty tha—Twelve Data XAU/USD show ho raha hai."

    return None, None, "GC=F", price_gc, price_xau_yf, True, "GC=F ka data is waqt unavailable hai."


def parse_trade_pkt_time(ts_str):
    if not ts_str:
        return None
    clean = str(ts_str).split(" PKT")[0].strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(clean, fmt).replace(tzinfo=PKT)
        except ValueError:
            continue
    return None


def snap_to_candle_time(dt_val, index_series):
    if dt_val is None or index_series is None or len(index_series) == 0:
        return dt_val
    diffs = abs(index_series - dt_val)
    nearest_idx = diffs.argmin()
    return index_series[nearest_idx]


def calc_tp_sl(action, entry_price, tp_pct=2.0, sl_pct=1.0):
    if action == "BUY":
        tp = round(entry_price * (1.0 + tp_pct / 100.0), 2)
        sl = round(entry_price * (1.0 - sl_pct / 100.0), 2)
    else:
        tp = round(entry_price * (1.0 - tp_pct / 100.0), 2)
        sl = round(entry_price * (1.0 + sl_pct / 100.0), 2)
    return tp, sl


def ask_gemini_decision(api_key, df, current_price, symbol, interval):
    client = genai.Client(api_key=api_key)
    recent_df = df[["Close", "RSI", "EMA_9", "EMA_21"]].tail(6).copy()
    recent_df["time_pkt"] = recent_df.index.strftime("%Y-%m-%d %H:%M")
    recent_df["time_utc"] = recent_df.index.tz_convert(UTC).strftime("%H:%M")
    recent = recent_df.to_dict(orient="records")

    prompt = f"""
    You are an expert Gold ({symbol}) algorithmic trader on the {interval} timeframe.
    Current Gold Price ({symbol}): ${current_price}
    Recent {interval} candles with RSI, EMA_9, EMA_21: {json.dumps(recent)}

    Analyze momentum and trend. Decide whether to BUY, SELL, or HOLD.
    Only choose BUY or SELL if there is a clear momentum/trend setup; otherwise HOLD.

    Respond ONLY in strict JSON format:
    {{
        "action": "BUY" or "SELL" or "HOLD",
        "confidence": 75,
        "reason": "Short clear explanation"
    }}
    """
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    text = resp.text.strip().replace("```json", "").replace("```", "").strip()
    return json.loads(text)


state = load_state()

if "last_state_error" in st.session_state:
    st.warning(f"state.json sync note: {st.session_state['last_state_error']}")

with st.sidebar:
    st.header("🔑 API & Email Settings")
    default_gemini = st.secrets.get("GEMINI_API_KEY", "")
    gemini_key = st.text_input("Gemini API Key", value=default_gemini, type="password")

    default_td_key = st.secrets.get("TWELVE_DATA_API_KEY", "")
    td_api_key = st.text_input("Twelve Data API Key (XAU/USD)", value=default_td_key, type="password")

    st.subheader("📧 Gmail Alert Setup")
    sender_email = st.text_input("Your Gmail Address")
    app_password = st.text_input("Gmail App Password (16-digit)", type="password")
    receiver_email = st.text_input("Alert Receiver Email (Client/Yours)")

    st.subheader("⚙️ Trade & Data Settings")
    data_feed = st.selectbox("Primary Gold Feed", ["GC=F", "XAUUSD=X"], index=0)
    timeframe = st.selectbox("Timeframe", ["1m", "5m", "15m"], index=1)
    lot_size = st.number_input(
        "Trade Quantity (oz)",
        min_value=0.1,
        max_value=10.0,
        value=float(state.get("lot_size", 0.3)),
        step=0.1,
    )
    max_daily_trades = int(
        st.number_input(
            "Aaj Kitni Trades Leni Hain? (Max 20)",
            min_value=1,
            max_value=20,
            value=int(state.get("max_daily_trades", 3)),
            step=1,
        )
    )
    tp_pct = st.number_input("Take Profit (%)", min_value=0.1, max_value=20.0, value=2.0, step=0.1)
    sl_pct = st.number_input("Stop Loss (%)", min_value=0.1, max_value=20.0, value=1.0, step=0.1)
    zoom_candles = st.checkbox("Keep Chart Focused on Candles & Entry", value=True)
    refresh_sec = st.slider("Auto-Check Interval (seconds)", 30, 300, 60)

    if st.button("💾 Save Settings to state.json", use_container_width=True):
        state["lot_size"] = float(lot_size)
        state["max_daily_trades"] = max_daily_trades
        if state.get("daily_trade_count", 0) >= max_daily_trades and state.get("active_trade") is None:
            state["bot_running"] = False
        add_log(
            state,
            f"Settings saved: Feed={data_feed}, TF={timeframe}, Qty={lot_size} oz, DailyTarget={max_daily_trades:02d} (Max 20), TP={tp_pct}%, SL={sl_pct}%",
        )
        save_state(state)
        st.success("Saved!")
        st.rerun()

st.title("🪙 Gold AI Autonomous Trading Dashboard")

df, live_price, active_sym, gc_price, xau_price, used_fallback, source_note = get_gold_data(
    data_feed, timeframe, td_api_key
)
total_pnl = round(sum(t.get("pnl", 0) for t in state.get("trade_history", [])), 2)
trades_done = int(state.get("daily_trade_count", 0))

candle_pkt = df.index[-1].strftime("%Y-%m-%d %H:%M PKT") if df is not None and not df.empty else "N/A"
candle_utc = df.index[-1].tz_convert(UTC).strftime("%H:%M UTC") if df is not None and not df.empty else "N/A"

if used_fallback and source_note:
    st.caption(source_note)

st.markdown(
    f"**Active Feed:** `{active_sym}` (`{timeframe}`) | **GC=F:** `${gc_price if gc_price else 'N/A'}` | "
    f"**XAU/USD:** `${xau_price if xau_price else 'N/A'}` | **Candle Time:** `{candle_pkt}` (TradingView/UTC: `{candle_utc}`)"
)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Virtual Balance", f"${state.get('balance', 10000.0):,.2f}")
with col2:
    if df is not None and live_price is not None:
        st.metric(f"Live Gold ({active_sym})", f"${live_price:,.2f}")
    else:
        st.metric(f"Live Gold ({active_sym})", "Unavailable")
with col3:
    st.metric("Bot Status", "🟢 RUNNING" if state.get("bot_running") else "🔴 STOPPED")
with col4:
    total_pnl_text = f"-${abs(total_pnl):,.2f}" if total_pnl < 0 else f"${total_pnl:,.2f}"
    st.metric("Total Realized P&L", total_pnl_text, delta=total_pnl)
with col5:
    st.metric("Trades Today", f"{trades_done:02d}")

btn1, btn2, btn3, _ = st.columns([1.2, 1.2, 1.4, 3])
with btn1:
    if st.button("▶️ Start Auto-Bot", use_container_width=True, type="primary"):
        if not gemini_key:
            st.error("Pehle Gemini API Key dalein!")
        elif trades_done >= max_daily_trades:
            st.warning(
                f"Aaj ki limit ({trades_done:02d} / {max_daily_trades:02d}) poori ho chuki hai. "
                f"Mazeed trades ke liye sidebar mein 'Aaj Kitni Trades Leni Hain?' barha kar Save Settings dabayein."
            )
        else:
            state["bot_running"] = True
            state["lot_size"] = float(lot_size)
            state["max_daily_trades"] = max_daily_trades
            add_log(state, f"🚀 Bot Started on {active_sym} [{timeframe}] (Daily Limit: {max_daily_trades:02d} / Max 20)")
            save_state(state)
            st.rerun()

with btn2:
    if st.button("⏹️ Stop Bot", use_container_width=True):
        state["bot_running"] = False
        add_log(state, "🛑 Bot Stopped.")
        save_state(state)
        st.rerun()

with btn3:
    if st.button("🔄 Refresh State", use_container_width=True):
        st.rerun()

st.divider()

left_col, right_col = st.columns([2, 1])
with left_col:
    st.subheader(f"📈 {active_sym} Candlestick Chart ({timeframe} — PKT & UTC)")
    if df is not None and not df.empty:
        plot_df = df.tail(60)
        fig = go.Figure()
        fig.add_trace(
            go.Candlestick(
                x=plot_df.index,
                open=plot_df["Open"],
                high=plot_df["High"],
                low=plot_df["Low"],
                close=plot_df["Close"],
                name=active_sym,
            )
        )
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA_9"], mode="lines", name="EMA 9"))
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA_21"], mode="lines", name="EMA 21"))

        past_x, past_y, past_text = [], [], []
        for h_trade in state.get("trade_history", [])[:15]:
            dt_open = parse_trade_pkt_time(h_trade.get("opened_at"))
            if dt_open is not None and plot_df.index[0] <= dt_open <= plot_df.index[-1] + pd.Timedelta(minutes=15):
                snapped_t = snap_to_candle_time(dt_open, plot_df.index)
                past_x.append(snapped_t)
                past_y.append(h_trade.get("entry"))
                past_text.append(
                    f"Closed {h_trade.get('action')} @ ${h_trade.get('entry')} | PnL: ${h_trade.get('pnl')}"
                )
        if past_x:
            fig.add_trace(
                go.Scatter(
                    x=past_x,
                    y=past_y,
                    mode="markers",
                    name="Past Trade Entries",
                    marker=dict(size=9, symbol="circle-open", color="purple", line=dict(width=2)),
                    text=past_text,
                    hoverinfo="text+y",
                )
            )

        active_t = state.get("active_trade")
        y_min = float(plot_df["Low"].min())
        y_max = float(plot_df["High"].max())

        if active_t:
            entry_val = float(active_t["entry"])
            tp_val = float(active_t["tp"])
            sl_val = float(active_t["sl"])
            act_name = active_t.get("action", "BUY")

            dt_act = parse_trade_pkt_time(active_t.get("opened_at"))
            marker_x = snap_to_candle_time(dt_act, plot_df.index) if dt_act else plot_df.index[-1]

            fig.add_trace(
                go.Scatter(
                    x=[marker_x],
                    y=[entry_val],
                    mode="markers+text",
                    name=f"Active {act_name} Entry",
                    text=[f"{act_name} ${entry_val}"],
                    textposition="top center" if act_name == "BUY" else "bottom center",
                    marker=dict(
                        size=13,
                        symbol="triangle-up" if act_name == "BUY" else "triangle-down",
                        color="blue",
                    ),
                )
            )

            fig.add_hline(y=entry_val, line_dash="dash", line_color="blue", annotation_text=f"Entry ${entry_val}")

            if not zoom_candles:
                fig.add_hline(y=tp_val, line_dash="dot", line_color="green", annotation_text=f"TP ${tp_val}")
                fig.add_hline(y=sl_val, line_dash="dot", line_color="red", annotation_text=f"SL ${sl_val}")
                y_min = min(y_min, tp_val, sl_val, entry_val)
                y_max = max(y_max, tp_val, sl_val, entry_val)
            else:
                y_min = min(y_min, entry_val)
                y_max = max(y_max, entry_val)

        pad = max((y_max - y_min) * 0.08, 1.0)
        fig.update_layout(
            xaxis_title="Time (PKT)",
            yaxis_title="Price (USD)",
            yaxis=dict(range=[y_min - pad, y_max + pad]),
            xaxis_rangeslider_visible=False,
            height=430,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"{timeframe} ka data is waqt nahi mil raha. Doosra timeframe ya feed try karein.")

with right_col:
    st.subheader("⚡ Active Position")
    trade = state.get("active_trade")
    if trade and live_price:
        unrealized = (
            (live_price - trade["entry"]) * trade["qty"]
            if trade["action"] == "BUY"
            else (trade["entry"] - live_price) * trade["qty"]
        )
        pnl_val = round(unrealized, 2)
        pnl_text = f"-${abs(pnl_val):,.2f}" if pnl_val < 0 else f"${pnl_val:,.2f}"

        st.info(f"**{trade['action']}** {trade['qty']} oz @ **${trade['entry']}** ({trade.get('symbol', active_sym)})")
        st.write(f"🎯 **Take Profit (+{tp_pct}%):** ${trade['tp']} | 🛑 **Stop Loss (-{sl_pct}%):** ${trade['sl']}")
        st.caption(f"Opened: {trade.get('opened_at', '')}")
        st.metric("Floating P&L", pnl_text, delta=pnl_val)
        st.caption(f"AI Reason: {trade.get('reason', '')}")

        if st.button("Close Trade Manually"):
            pnl = pnl_val
            state["balance"] = round(state.get("balance", 10000.0) + pnl, 2)
            trade["exit"] = live_price
            trade["pnl"] = pnl
            trade["closed_at"] = f"{now_pkt_str()} PKT ({now_utc_str('%H:%M')} UTC)"
            state.setdefault("trade_history", []).insert(0, trade)
            state["active_trade"] = None
            add_log(state, f"Manual Close @ ${live_price} | P&L: ${pnl}")
            if state.get("daily_trade_count", 0) >= max_daily_trades:
                state["bot_running"] = False
                add_log(state, f"🛑 Daily limit ({max_daily_trades:02d}) complete—bot auto-stopped.")
            save_state(state)
            send_email_alert(
                sender_email,
                app_password,
                receiver_email,
                f"Gold Trade Closed (P&L: ${pnl})",
                f"Closed at ${live_price} ({now_pkt_str()} PKT / {now_utc_str('%H:%M')} UTC). P&L: ${pnl}. Balance: ${state['balance']}",
            )
            st.rerun()
    else:
        st.write("Koi active trade nahi hai. Bot best opportunity ka intezar kar raha hai...")

if state.get("bot_running") and live_price and gemini_key and df is not None:
    trade = state.get("active_trade")
    changed = False

    if trade:
        hit_tp = (trade["action"] == "BUY" and live_price >= trade["tp"]) or (
            trade["action"] == "SELL" and live_price <= trade["tp"]
        )
        hit_sl = (trade["action"] == "BUY" and live_price <= trade["sl"]) or (
            trade["action"] == "SELL" and live_price >= trade["sl"]
        )
        if hit_tp or hit_sl:
            pnl = (
                (live_price - trade["entry"]) * trade["qty"]
                if trade["action"] == "BUY"
                else (trade["entry"] - live_price) * trade["qty"]
            )
            pnl = round(pnl, 2)
            state["balance"] = round(state.get("balance", 10000.0) + pnl, 2)
            label = "TAKE PROFIT HIT ✅" if hit_tp else "STOP LOSS HIT 🛑"
            trade["exit"] = live_price
            trade["pnl"] = pnl
            trade["closed_at"] = f"{now_pkt_str()} PKT ({now_utc_str('%H:%M')} UTC)"
            state.setdefault("trade_history", []).insert(0, trade)
            state["active_trade"] = None
            add_log(state, f"🔔 {label} @ ${live_price} | P&L: ${pnl}")
            if state.get("daily_trade_count", 0) >= max_daily_trades:
                state["bot_running"] = False
                add_log(state, f"🛑 Daily limit ({max_daily_trades:02d}) complete—bot auto-stopped.")
            changed = True
            save_state(state)
            send_email_alert(
                sender_email,
                app_password,
                receiver_email,
                f"Gold Bot: {label} (${pnl})",
                f"Closed at ${live_price} ({now_pkt_str()} PKT / {now_utc_str('%H:%M')} UTC). P&L: ${pnl}. Balance: ${state['balance']}",
            )
    else:
        if state.get("daily_trade_count", 0) >= max_daily_trades:
            state["bot_running"] = False
            add_log(state, f"🛑 Daily limit ({max_daily_trades:02d}) complete—bot auto-stopped.")
            save_state(state)
            st.rerun()
        else:
            try:
                decision = ask_gemini_decision(gemini_key, df, live_price, active_sym, timeframe)
                action = decision.get("action", "HOLD").upper()
                conf = decision.get("confidence", 0)
                reason = decision.get("reason", "")
                add_log(state, f"🧠 AI ({active_sym}/{timeframe}): {action} ({conf}%) - {reason}")
                changed = True
                if action in ["BUY", "SELL"] and conf >= 70:
                    tp, sl = calc_tp_sl(action, live_price, tp_pct=float(tp_pct), sl_pct=float(sl_pct))
                    state["active_trade"] = {
                        "action": action,
                        "symbol": active_sym,
                        "timeframe": timeframe,
                        "entry": live_price,
                        "tp": tp,
                        "sl": sl,
                        "qty": float(lot_size),
                        "reason": reason,
                        "opened_at": f"{now_pkt_str()} PKT ({now_utc_str('%H:%M')} UTC)",
                    }
                    state["daily_trade_count"] = state.get("daily_trade_count", 0) + 1
                    add_log(
                        state,
                        f"✅ OPENED ({state['daily_trade_count']:02d} / Max 20) {action} @ ${live_price} | TP (+{tp_pct}%): ${tp} | SL (-{sl_pct}%): ${sl}",
                    )
                    save_state(state)
                    send_email_alert(
                        sender_email,
                        app_password,
                        receiver_email,
                        f"Gold Trade Opened: {action} @ ${live_price}",
                        f"{action} {lot_size} oz @ ${live_price} ({now_pkt_str()} PKT / {now_utc_str('%H:%M')} UTC), TP: ${tp}, SL: ${sl}\nReason: {reason}",
                    )
            except Exception as e:
                add_log(state, f"⚠️ AI Error: {e}")
                changed = True

    if changed:
        save_state(state)

    time.sleep(refresh_sec)
    st.rerun()

st.divider()
hist_col, log_col = st.columns(2)
with hist_col:
    st.subheader("📜 Closed Trades History")
    if state.get("trade_history"):
        st.dataframe(pd.DataFrame(state["trade_history"]), use_container_width=True)
    else:
        st.caption("Abhi tak koi trade close nahi hui.")

with log_col:
    st.subheader("🖥️ Live AI Activity Logs")
    for log in state.get("logs", [])[:15]:
        st.text(log)
