import streamlit as st
import yfinance as yf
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
    state.setdefault("logs", []).insert(0, f"[{ts} PKT] {msg}")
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


def fetch_symbol_df(symbol):
    ticker = yf.Ticker(symbol)
    df = ticker.history(period="2d", interval="5m")
    if df is None or df.empty:
        return None, None
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC").tz_convert(PKT)
    else:
        df.index = df.index.tz_convert(PKT)

    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()
    current_price = round(float(df["Close"].iloc[-1]), 2)
    return df, current_price


def get_gold_data(primary_symbol="GC=F"):
    secondary_symbol = "XAUUSD=X" if primary_symbol == "GC=F" else "GC=F"
    df_primary, price_primary = fetch_symbol_df(primary_symbol)
    df_secondary, price_secondary = fetch_symbol_df(secondary_symbol)

    active_symbol = primary_symbol
    active_df = df_primary
    active_price = price_primary

    if active_df is None or active_price is None:
        active_symbol = secondary_symbol
        active_df = df_secondary
        active_price = price_secondary

    return active_df, active_price, active_symbol, price_primary, price_secondary


def calc_tp_sl(action, entry_price, tp_pct=2.0, sl_pct=1.0):
    if action == "BUY":
        tp = round(entry_price * (1.0 + tp_pct / 100.0), 2)
        sl = round(entry_price * (1.0 - sl_pct / 100.0), 2)
    else:
        tp = round(entry_price * (1.0 - tp_pct / 100.0), 2)
        sl = round(entry_price * (1.0 + sl_pct / 100.0), 2)
    return tp, sl


def ask_gemini_decision(api_key, df, current_price, symbol):
    client = genai.Client(api_key=api_key)
    recent_df = df[["Close", "RSI", "EMA_9", "EMA_21"]].tail(6).copy()
    recent_df["time_pkt"] = recent_df.index.strftime("%Y-%m-%d %H:%M")
    recent = recent_df.to_dict(orient="records")

    prompt = f"""
    You are an expert Gold ({symbol}) algorithmic trader.
    Current Gold Price ({symbol}): ${current_price}
    Recent 5-min candles in PKT with RSI, EMA_9, EMA_21: {json.dumps(recent)}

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

    st.subheader("📧 Gmail Alert Setup")
    sender_email = st.text_input("Your Gmail Address")
    app_password = st.text_input("Gmail App Password (16-digit)", type="password")
    receiver_email = st.text_input("Alert Receiver Email (Client/Yours)")

    st.subheader("⚙️ Trade & Data Settings")
    data_feed = st.selectbox("Primary Gold Feed", ["GC=F", "XAUUSD=X"], index=0)
    lot_size = st.number_input(
        "Trade Quantity (oz)",
        min_value=0.1,
        max_value=10.0,
        value=float(state.get("lot_size", 0.3)),
        step=0.1,
    )
    max_daily_trades = st.number_input(
        "Aaj Kitni Trades Leni Hain? (Max Trades Per Day)",
        min_value=1,
        max_value=20,
        value=int(state.get("max_daily_trades", 3)),
        step=1,
    )
    tp_pct = st.number_input("Take Profit (%)", min_value=0.1, max_value=20.0, value=2.0, step=0.1)
    sl_pct = st.number_input("Stop Loss (%)", min_value=0.1, max_value=20.0, value=1.0, step=0.1)
    refresh_sec = st.slider("Auto-Check Interval (seconds)", 30, 300, 60)

    if st.button("💾 Save Settings to state.json", use_container_width=True):
        state["lot_size"] = float(lot_size)
        state["max_daily_trades"] = int(max_daily_trades)
        if state.get("daily_trade_count", 0) >= int(max_daily_trades) and state.get("active_trade") is None:
            state["bot_running"] = False
        add_log(
            state,
            f"Settings saved: Qty={lot_size} oz, DailyTarget={int(max_daily_trades)} trades, TP={tp_pct}%, SL={sl_pct}%",
        )
        save_state(state)
        st.success("Saved!")
        st.rerun()

st.title("🪙 Gold AI Autonomous Trading Dashboard (PKT)")
st.caption("Candlestick Chart (PKT) + GC=F / XAUUSD=X + 2% TP / 1% SL + Custom Daily Trades Limit")

df, live_price, active_sym, gc_price, xau_price = get_gold_data(data_feed)
total_pnl = round(sum(t.get("pnl", 0) for t in state.get("trade_history", [])), 2)
target_trades = int(state.get("max_daily_trades", max_daily_trades))

st.caption(
    f"Active Feed: **{active_sym}** | GC=F: **${gc_price if gc_price else 'N/A'}** | "
    f"XAUUSD=X: **${xau_price if xau_price else 'N/A'}** | Last Candle (PKT): "
    f"**{df.index[-1].strftime('%Y-%m-%d %H:%M PKT') if df is not None and not df.empty else 'N/A'}**"
)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Virtual Balance", f"${state.get('balance', 10000.0):,.2f}")
with col2:
    st.metric(f"Live Gold ({active_sym})", f"${live_price:,.2f}" if live_price else "Loading...")
with col3:
    st.metric("Bot Status", "🟢 RUNNING" if state.get("bot_running") else "🔴 STOPPED")
with col4:
    st.metric("Total Realized P&L", f"${total_pnl:,.2f}", delta=f"{total_pnl:,.2f}")
with col5:
    st.metric("Trades Today", f"{state.get('daily_trade_count', 0)} / {target_trades}")

btn1, btn2, btn3, _ = st.columns([1.2, 1.2, 1.4, 3])
with btn1:
    if st.button("▶️ Start Auto-Bot", use_container_width=True, type="primary"):
        if not gemini_key:
            st.error("Pehle Gemini API Key dalein!")
        elif state.get("daily_trade_count", 0) >= int(max_daily_trades):
            st.warning(
                f"Aaj ki limit ({state.get('daily_trade_count', 0)}/{int(max_daily_trades)}) poori ho chuki hai. "
                f"Mazeed trades ke liye sidebar mein 'Aaj Kitni Trades Leni Hain?' barha kar Save Settings dabayein."
            )
        else:
            state["bot_running"] = True
            state["lot_size"] = float(lot_size)
            state["max_daily_trades"] = int(max_daily_trades)
            add_log(state, f"🚀 Bot Started (Daily Limit: {int(max_daily_trades)} trades)")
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
    st.subheader(f"📈 {active_sym} Candlestick Chart (5m — PKT)")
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

        active_t = state.get("active_trade")
        if active_t:
            fig.add_hline(y=active_t["entry"], line_dash="dash", line_color="blue", annotation_text=f"Entry ${active_t['entry']}")
            fig.add_hline(y=active_t["tp"], line_dash="dot", line_color="green", annotation_text=f"TP ${active_t['tp']}")
            fig.add_hline(y=active_t["sl"], line_dash="dot", line_color="red", annotation_text=f"SL ${active_t['sl']}")

        fig.update_layout(
            xaxis_title="Time (PKT)",
            yaxis_title="Price (USD)",
            xaxis_rangeslider_visible=False,
            height=430,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.subheader("⚡ Active Position")
    trade = state.get("active_trade")
    if trade and live_price:
        unrealized = (
            (live_price - trade["entry"]) * trade["qty"]
            if trade["action"] == "BUY"
            else (trade["entry"] - live_price) * trade["qty"]
        )
        st.info(f"**{trade['action']}** {trade['qty']} oz @ **${trade['entry']}** ({trade.get('symbol', active_sym)})")
        st.write(f"🎯 **Take Profit (+{tp_pct}%):** ${trade['tp']} | 🛑 **Stop Loss (-{sl_pct}%):** ${trade['sl']}")
        st.caption(f"Opened (PKT): {trade.get('opened_at', '')}")
        st.metric("Floating P&L", f"${unrealized:,.2f}", delta=f"{unrealized:,.2f}")
        st.caption(f"AI Reason: {trade.get('reason', '')}")

        if st.button("Close Trade Manually"):
            pnl = round(unrealized, 2)
            state["balance"] = round(state.get("balance", 10000.0) + pnl, 2)
            trade["exit"] = live_price
            trade["pnl"] = pnl
            trade["closed_at"] = now_pkt_str()
            state.setdefault("trade_history", []).insert(0, trade)
            state["active_trade"] = None
            add_log(state, f"Manual Close @ ${live_price} | P&L: ${pnl}")
            if state.get("daily_trade_count", 0) >= int(max_daily_trades):
                state["bot_running"] = False
                add_log(state, f"🛑 Daily limit ({int(max_daily_trades)}) complete—bot auto-stopped.")
            save_state(state)
            send_email_alert(
                sender_email,
                app_password,
                receiver_email,
                f"Gold Trade Closed (P&L: ${pnl})",
                f"Closed at ${live_price} (PKT: {now_pkt_str()}). P&L: ${pnl}. Balance: ${state['balance']}",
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
            trade["closed_at"] = now_pkt_str()
            state.setdefault("trade_history", []).insert(0, trade)
            state["active_trade"] = None
            add_log(state, f"🔔 {label} @ ${live_price} | P&L: ${pnl}")
            if state.get("daily_trade_count", 0) >= int(max_daily_trades):
                state["bot_running"] = False
                add_log(state, f"🛑 Daily limit ({int(max_daily_trades)}) complete—bot auto-stopped.")
            changed = True
            save_state(state)
            send_email_alert(
                sender_email,
                app_password,
                receiver_email,
                f"Gold Bot: {label} (${pnl})",
                f"Closed at ${live_price} (PKT: {now_pkt_str()}). P&L: ${pnl}. Balance: ${state['balance']}",
            )
    else:
        if state.get("daily_trade_count", 0) >= int(max_daily_trades):
            state["bot_running"] = False
            add_log(state, f"🛑 Daily limit ({int(max_daily_trades)}) complete—bot auto-stopped.")
            save_state(state)
            st.rerun()
        else:
            try:
                decision = ask_gemini_decision(gemini_key, df, live_price, active_sym)
                action = decision.get("action", "HOLD").upper()
                conf = decision.get("confidence", 0)
                reason = decision.get("reason", "")
                add_log(state, f"🧠 AI ({active_sym}): {action} ({conf}%) - {reason}")
                changed = True
                if action in ["BUY", "SELL"] and conf >= 50:
                    tp, sl = calc_tp_sl(action, live_price, tp_pct=float(tp_pct), sl_pct=float(sl_pct))
                    state["active_trade"] = {
                        "action": action,
                        "symbol": active_sym,
                        "entry": live_price,
                        "tp": tp,
                        "sl": sl,
                        "qty": float(lot_size),
                        "reason": reason,
                        "opened_at": now_pkt_str(),
                    }
                    state["daily_trade_count"] = state.get("daily_trade_count", 0) + 1
                    add_log(
                        state,
                        f"✅ OPENED ({state['daily_trade_count']}/{int(max_daily_trades)}) {action} @ ${live_price} | TP (+{tp_pct}%): ${tp} | SL (-{sl_pct}%): ${sl}",
                    )
                    save_state(state)
                    send_email_alert(
                        sender_email,
                        app_password,
                        receiver_email,
                        f"Gold Trade Opened: {action} @ ${live_price}",
                        f"{action} {lot_size} oz @ ${live_price} (PKT: {now_pkt_str()}), TP: ${tp}, SL: ${sl}\nReason: {reason}",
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
    st.subheader("📜 Closed Trades History (PKT)")
    if state.get("trade_history"):
        st.dataframe(pd.DataFrame(state["trade_history"]), use_container_width=True)
    else:
        st.caption("Abhi tak koi trade close nahi hui.")

with log_col:
    st.subheader("🖥️ Live AI Activity Logs (PKT)")
    for log in state.get("logs", [])[:15]:
        st.text(log)
