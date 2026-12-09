import os
import json
import smtplib
from email.mime.text import MIMEText
from datetime import datetime
import yfinance as yf
from google import genai
from github import Github, Auth


def add_log(state, msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    state.setdefault("logs", []).insert(0, f"[{ts}] {msg}")
    state["logs"] = state["logs"][:50]


def send_email_alert(subject, body):
    sender = os.getenv("SENDER_EMAIL", "").strip()
    pwd = os.getenv("APP_PASSWORD", "").replace(" ", "").strip()
    receiver = os.getenv("RECEIVER_EMAIL", "").strip()
    if not (sender and pwd and receiver):
        return
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = receiver
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, pwd)
            server.sendmail(sender, receiver, msg.as_string())
    except Exception:
        pass


def get_gold_data():
    ticker = yf.Ticker("GC=F")
    df = ticker.history(period="2d", interval="5m")
    if df.empty:
        return None, None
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

    Analyze momentum and trend. Decide whether to BUY, SELL, or HOLD.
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
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    text = resp.text.strip().replace("```json", "").replace("```", "").strip()
    return json.loads(text)


def main():
    gh_token = os.environ["GH_PAT"].strip()
    repo_name = os.environ["GITHUB_REPOSITORY"].strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    gh = Github(auth=Auth.Token(gh_token))
    repo = gh.get_repo(repo_name)
    file_content = repo.get_contents("state.json", ref="main")
    state = json.loads(file_content.decoded_content.decode("utf-8"))

    today_str = datetime.now().strftime("%Y-%m-%d")
    if state.get("daily_trade_date") != today_str:
        state["daily_trade_date"] = today_str
        state["daily_trade_count"] = 0

    if not state.get("bot_running", False):
        add_log(state, "Background worker skipped: Bot is STOPPED.")
    else:
        df, live_price = get_gold_data()
        if live_price is None or df is None:
            add_log(state, "⚠️ Gold price fetch nahi ho saki.")
        else:
            max_trades = int(state.get("max_daily_trades", 3))
            trade = state.get("active_trade")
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
                    trade["closed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    state.setdefault("trade_history", []).insert(0, trade)
                    state["active_trade"] = None
                    add_log(state, f"🔔 {label} @ ${live_price} | P&L: ${pnl}")
                    if state.get("daily_trade_count", 0) >= max_trades:
                        state["bot_running"] = False
                        add_log(state, f"🛑 Daily limit ({max_trades}) complete—bot auto-stopped.")
                    send_email_alert(
                        f"Gold Bot: {label} (${pnl})",
                        f"Closed at ${live_price}. P&L: ${pnl}. Balance: ${state['balance']}",
                    )
                else:
                    add_log(
                        state,
                        f"Monitoring {trade['action']} @ ${live_price} (TP: ${trade['tp']} | SL: ${trade['sl']})",
                    )
            else:
                if state.get("daily_trade_count", 0) >= max_trades:
                    state["bot_running"] = False
                    add_log(state, f"🛑 Daily limit ({max_trades}) complete—bot auto-stopped.")
                elif not gemini_key:
                    add_log(state, "⚠️ GEMINI_API_KEY secret set nahi hai.")
                else:
                    try:
                        decision = ask_gemini_decision(gemini_key, df, live_price)
                        action = decision.get("action", "HOLD").upper()
                        conf = decision.get("confidence", 0)
                        reason = decision.get("reason", "")
                        add_log(state, f"🧠 AI: {action} ({conf}%) - {reason}")
                        if action in ["BUY", "SELL"] and conf >= 70:
                            qty = float(state.get("lot_size", 0.3))
                            tp = round(float(decision["take_profit"]), 2)
                            sl = round(float(decision["stop_loss"]), 2)
                            state["active_trade"] = {
                                "action": action,
                                "entry": live_price,
                                "tp": tp,
                                "sl": sl,
                                "qty": qty,
                                "reason": reason,
                                "opened_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            }
                            state["daily_trade_count"] = state.get("daily_trade_count", 0) + 1
                            add_log(
                                state,
                                f"✅ OPENED ({state['daily_trade_count']}/{max_trades}) {action} @ ${live_price} | TP: ${tp} | SL: ${sl}",
                            )
                            send_email_alert(
                                f"Gold Trade Opened: {action} @ ${live_price}",
                                f"{action} {qty} oz @ ${live_price}, TP: ${tp}, SL: ${sl}\nReason: {reason}",
                            )
                    except Exception as e:
                        add_log(state, f"⚠️ AI Error: {e}")

    repo.update_file(
        path="state.json",
        message="Update trading state from background worker",
        content=json.dumps(state, indent=2),
        sha=file_content.sha,
        branch="main",
    )


if __name__ == "__main__":
    main()
