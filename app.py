import streamlit as st
import yfinance as yf
import pandas as pd
import smtplib
from email.mime.text import MIMEText
from google import genai
import json
import time
from datetime import datetime

st.set_page_config(page_title="Gold AI Auto-Trader SaaS", page_icon="🪙", layout="wide")

# Initialize Session State for Paper Trading
if "balance" not in st.session_state:
    st.session_state.balance = 10000.0
if "active_trade" not in st.session_state:
    st.session_state.active_trade = None
if "trade_history" not in st.session_state:
    st.session_state.trade_history = []
if "bot_running" not in st.session_state:
    st.session_state.bot_running = False
if "logs" not in st.session_state:
    st.session_state.logs = []

def add_log(msg):
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.insert(0, f"[{timestamp}] {msg}")

def send_email_alert(sender_email, app_password, receiver_email, subject, body):
    if not (sender_email and app_password and receiver_email):
        return
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = sender_email
        msg["To"] = receiver_email
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender_email, app_password.replace(" ", ""))
            server.sendmail(sender_email, receiver_email, msg.as_string())
        add_log("📧 Email alert sent successfully!")
    except Exception as e:
        add_log(f"⚠️ Email error: {e}")

def get_gold_data():
    # Fetch real-time Gold futures/spot data
    ticker = yf.Ticker("GC=F")
    df = ticker.history(period="2d", interval="5m")
    if df.empty:
        return None, None
    # Calculate RSI & EMA
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()
    current_price = round(float(df["Close"].iloc[-1]), 2)
    return df, current_price

def ask_gemini_decision(api_key, df, current_price):
    client = genai.Client(api_key=api_key)
    recent = df[["Close", "RSI", "EMA_9", "EMA_21"]].tail(6).to_dict(orient="records")
    prompt = f"""
    You are an expert XAU/USD (Gold) algorithmic trader.
    Current Gold Price: ${current_price}
    Recent 5-min candles with RSI, EMA_9, EMA_21: {json.dumps(recent)}
    
    Analyze momentum, trend, and profit probability. Decide whether to BUY, SELL, or HOLD.
    Only choose BUY or SELL if there is a clear high-probability setup; otherwise HOLD.
    Set realistic Take Profit (TP) and Stop Loss (SL) distances ($3 to $10 away from current price).
    
    Respond ONLY in strict JSON format:
    {{
        "action": "BUY" or "SELL" or "HOLD",
        "confidence": 85,
        "take_profit": 2655.0,
        "stop_loss": 2645.0,
        "reason": "Short clear explanation"
    }}
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    text = response.text.strip().replace("```json", "").replace("```", "").strip()
    return json.loads(text)

# Sidebar - SaaS Client Configuration
with st.sidebar:
    st.header("🔑 API & Email Settings")
    gemini_key = st.text_input("Gemini API Key", type="password")
    st.subheader("📧 Gmail Alert Setup")
    sender_email = st.text_input("Your Gmail Address")
    app_password = st.text_input("Gmail App Password (16-digit)", type="password")
    receiver_email = st.text_input("Alert Receiver Email (Client/Yours)")
    
    st.subheader("⚙️ Trade Risk Settings")
    lot_size = st.number_input("Trade Quantity (oz)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
    refresh_sec = st.slider("Auto-Check Interval (seconds)", 30, 300, 60)

# Main Dashboard UI
st.title("🪙 Gold (XAU/USD) AI Autonomous Trading Dashboard")
st.caption("Real-Time Market Paper Trading | Autonomous AI Entry & Exit | Cloud SaaS Ready")

col1, col2, col3, col4 = st.columns(4)
df, live_price = get_gold_data()

with col1:
    st.metric("Virtual Balance", f"${st.session_state.balance:,.2f}")
with col2:
    st.metric("Live Gold Price", f"${live_price:,.2f}" if live_price else "Loading...")
with col3:
    status_text = "🟢 RUNNING" if st.session_state.bot_running else "🔴 STOPPED"
    st.metric("Bot Status", status_text)
with col4:
    total_pnl = sum(t["pnl"] for t in st.session_state.trade_history)
    st.metric("Total Realized P&L", f"${total_pnl:,.2f}", delta=f"{total_pnl:,.2f}")

# Start / Stop Controls
btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 4])
with btn_col1:
    if st.button("▶️ Start Auto-Bot", use_container_width=True, type="primary"):
        if not gemini_key:
            st.error("Pehle sidebar mein Gemini API Key dalein!")
        else:
            st.session_state.bot_running = True
            add_log("🚀 Autonomous Gold Bot Started!")
            st.rerun()
with btn_col2:
    if st.button("⏹️ Stop Bot", use_container_width=True):
        st.session_state.bot_running = False
        add_log("🛑 Bot Stopped by User.")
        st.rerun()

st.divider()

# Active Trade & Chart Section
left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("📈 Live Gold Chart (5m)")
    if df is not None:
        st.line_chart(df[["Close", "EMA_9", "EMA_21"]].tail(50))

with right_col:
    st.subheader("⚡ Active Position")
    trade = st.session_state.active_trade
    if trade and live_price:
        unrealized = (live_price - trade["entry"]) * trade["qty"] if trade["action"] == "BUY" else (trade["entry"] - live_price) * trade["qty"]
        st.info(f"**{trade['action']}** {trade['qty']} oz @ **${trade['entry']}**")
        st.write(f"🎯 **Take Profit:** ${trade['tp']} | 🛑 **Stop Loss:** ${trade['sl']}")
        st.metric("Floating P&L", f"${unrealized:,.2f}", delta=f"{unrealized:,.2f}")
        st.caption(f"AI Reason: {trade['reason']}")
        
        if st.button("Close Trade Manually"):
            st.session_state.balance += unrealized
            trade["exit"] = live_price
            trade["pnl"] = round(unrealized, 2)
            trade["closed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.trade_history.insert(0, trade)
            st.session_state.active_trade = None
            add_log(f"Manual Close: P&L ${unrealized:,.2f}")
            send_email_alert(sender_email, app_password, receiver_email, f"Gold Trade Closed (P&L: ${unrealized:,.2f})", f"Trade manually closed at ${live_price}. P&L: ${unrealized:,.2f}")
            st.rerun()
    else:
        st.write("Koi active trade nahi hai. Bot best profit opportunity ka intezar kar raha hai...")

# Autonomous Execution Engine
if st.session_state.bot_running and live_price and gemini_key:
    trade = st.session_state.active_trade
    
    # 1. Check if Active Trade hit TP or SL
    if trade:
        hit_tp = (trade["action"] == "BUY" and live_price >= trade["tp"]) or (trade["action"] == "SELL" and live_price <= trade["tp"])
        hit_sl = (trade["action"] == "BUY" and live_price <= trade["sl"]) or (trade["action"] == "SELL" and live_price >= trade["sl"])
        
        if hit_tp or hit_sl:
            pnl = (live_price - trade["entry"]) * trade["qty"] if trade["action"] == "BUY" else (trade["entry"] - live_price) * trade["qty"]
            pnl = round(pnl, 2)
            st.session_state.balance += pnl
            status_label = "TAKE PROFIT HIT ✅" if hit_tp else "STOP LOSS HIT 🛑"
            trade["exit"] = live_price
            trade["pnl"] = pnl
            trade["closed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.trade_history.insert(0, trade)
            st.session_state.active_trade = None
            
            msg = f"Gold {trade['action']} Closed ({status_label})\nEntry: ${trade['entry']} -> Exit: ${live_price}\nNet P&L: ${pnl}\nNew Balance: ${st.session_state.balance:,.2f}"
            add_log(f"🔔 {status_label} | P&L: ${pnl}")
            send_email_alert(sender_email, app_password, receiver_email, f"Gold Bot Alert: {status_label} (${pnl})", msg)
            st.rerun()
        else:
            add_log(f"Monitoring {trade['action']} @ ${live_price} (TP: ${trade['tp']} | SL: ${trade['sl']})")
            
    # 2. If No Active Trade, Ask AI to Analyze & Decide
    else:
        try:
            decision = ask_gemini_decision(gemini_key, df, live_price)
            action = decision.get("action", "HOLD").upper()
            conf = decision.get("confidence", 0)
            reason = decision.get("reason", "")
            add_log(f"🧠 AI Analysis: {action} ({conf}% conf) - {reason}")
            
            if action in ["BUY", "SELL"] and conf >= 70:
                tp = round(float(decision["take_profit"]), 2)
                sl = round(float(decision["stop_loss"]), 2)
                st.session_state.active_trade = {
                    "action": action,
                    "entry": live_price,
                    "tp": tp,
                    "sl": sl,
                    "qty": lot_size,
                    "reason": reason,
                    "opened_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                email_body = (
                    f"Salam,\n\nAI Bot ne real-time Gold analysis ke baad trade open kar di hai:\n"
                    f"- Action: {action}\n- Entry Price: ${live_price}\n"
                    f"- Take Profit: ${tp}\n- Stop Loss: ${sl}\n"
                    f"- Confidence: {conf}%\n- Reason: {reason}"
                )
                add_log(f"✅ NEW TRADE OPENED: {action} @ ${live_price} | TP: ${tp} | SL: ${sl}")
                send_email_alert(sender_email, app_password, receiver_email, f"Gold Trade Opened: {action} @ ${live_price}", email_body)
                st.rerun()
        except Exception as e:
            add_log(f"⚠️ AI Error: {e}")

    time.sleep(refresh_sec)
    st.rerun()

# History & Logs
st.divider()
hist_col, log_col = st.columns(2)
with hist_col:
    st.subheader("📜 Closed Trades History")
    if st.session_state.trade_history:
        st.dataframe(pd.DataFrame(st.session_state.trade_history), use_container_width=True)
    else:
        st.caption("Abhi tak koi trade close nahi hui.")

with log_col:
    st.subheader("🖥️ Live AI Activity Logs")
    for log in st.session_state.logs[:15]:
        st.text(log)
