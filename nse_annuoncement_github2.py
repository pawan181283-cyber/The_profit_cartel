# -*- coding: utf-8 -*-
"""NSE Corporate Announcements Bot — Complete Executable (Colab + Render)"""
import os
import sys
import time
import random
import threading
import traceback
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import datetime, timezone, timedelta

# --- Path & Import Setup ---
_BOT_DIR = os.path.dirname(os.path.abspath(__file__))
if _BOT_DIR not in sys.path:
    sys.path.insert(0, _BOT_DIR)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import requests
from curl_cffi import requests as crequests

from dedup_bot_pdf_pipeline import (
    build_final_telegram_summary,
    download_nse_pdf,
    load_seen_keys,
    make_announcement_key,
    save_seen_keys,
    DATA_DIR,
)
from PDF_reader_bot_2 import analyze_pdf_file, cleanup_pdf_file

# --- Config & Secrets (Colab + Render Compatible) ---
def get_secret(key_name: str, default: str = "") -> str:
    try:
        from google.colab import userdata
        val = userdata.get(key_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    return os.getenv(key_name, default).strip()

TELEGRAM_BOT_TOKEN = (
    get_secret("TELEGRAM_BOT_TOKEN")
    or get_secret("TELEGRAM_BOT_TOKEN_GOVT")
    or get_secret("TELEGRAM_TOKEN")
)
TELEGRAM_CHAT_ID = get_secret("TELEGRAM_CHAT_ID")
PORT = int(get_secret("PORT", "10000"))
CHECK_INTERVAL_SECONDS = max(30, int(get_secret("CHECK_INTERVAL_SECONDS", "300")))
MAX_ITEMS_PER_CYCLE = int(get_secret("MAX_ITEMS_PER_CYCLE", "5"))
IST = timezone(timedelta(hours=5, minutes=30))

# --- Paths ---
PDF_DOWNLOAD_DIR = os.path.join(DATA_DIR, "nse_pdf_cache")
os.makedirs(PDF_DOWNLOAD_DIR, exist_ok=True)

# --- Render Health Check Server ---
class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"NSE Corporate Announcements Bot is running.")

    def log_message(self, format, *args):
        return  # Keep logs clean

def start_health_server():
    """Render Web Service ke liye port bind karta hai (Colab par skip hoga)."""
    if not (os.getenv("RENDER") or os.getenv("RENDER_EXTERNAL_URL")):
        return
    try:
        server = ThreadingHTTPServer(("0.0.0.0", PORT), _HealthHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        print(f"🌐 Render health server running on port {PORT}")
    except Exception as e:
        print(f"⚠️ Health server skipped: {e}")

# --- NSE Session & Fetching ---
NSE_RSS_URL = "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml"
NSE_HOME_URL = "https://www.nseindia.com"
nse_http_session = None
last_cookie_refresh = 0.0

def refresh_nse_session() -> bool:
    global nse_http_session, last_cookie_refresh
    try:
        session = crequests.Session(impersonate="chrome120")
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/html,application/xhtml+xml",
        }
        resp = session.get(NSE_HOME_URL, headers=headers, timeout=20)
        if resp.status_code == 200:
            nse_http_session = session
            last_cookie_refresh = time.time()
            return True
    except Exception as e:
        print(f"❌ NSE session refresh failed: {e}")
    return False

def get_nse_session():
    global nse_http_session, last_cookie_refresh
    if nse_http_session is None or (time.time() - last_cookie_refresh) > 1800:
        refresh_nse_session()
    return nse_http_session

def fetch_nse_announcements(max_retries: int = 3) -> list:
    session = get_nse_session()
    if session is None:
        return []

    rss_headers = {
        "Accept": "application/xml,text/xml,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    for _ in range(max_retries):
        try:
            resp = session.get(NSE_RSS_URL, headers=rss_headers, timeout=25)
            if resp.status_code in (401, 403):
                refresh_nse_session()
                session = get_nse_session()
                time.sleep(2)
                continue
            if resp.status_code != 200:
                time.sleep(2)
                continue

            root = ET.fromstring(resp.content)
            announcements = []
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                desc = (item.findtext("description") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()

                symbol = title.split("-")[0].strip()[:20] if title else "NSE"

                announcements.append({
                    "symbol": symbol,
                    "headline": title or desc[:120],
                    "desc": f"{title} | {desc}" if desc else title,
                    "an_dt": pub_date,
                    "attchmntFile": link,
                })
            return announcements
        except Exception as e:
            print(f"⚠️ RSS fetch retry error: {e}")
            time.sleep(2)
    return []

# --- Telegram Dispatch ---
def send_telegram_message(text: str, max_retries: int = 3) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("❌ Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": False,
    }
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.post(url, data=payload, timeout=25)
            if r.status_code == 200:
                return True
            if r.status_code == 429:
                time.sleep((2 ** attempt) + random.uniform(0, 1))
                continue
            print(f"❌ Telegram API error {r.status_code}: {r.text}")
            return False
        except requests.exceptions.RequestException as e:
            print(f"⚠️ Telegram network error: {e}")
            time.sleep((2 ** attempt) + random.uniform(0, 1))
    return False

# --- Main Cycle ---
def run_cycle() -> None:
    now_ist = datetime.now(IST).strftime("%d-%b %I:%M:%S %p IST")
    print(f"\n🔄 [{now_ist}] Checking NSE RSS...")

    seen = load_seen_keys()
    announcements = fetch_nse_announcements()
    print(f"📥 Fetched {len(announcements)} announcements.")

    new_items = []
    for item in announcements:
        key = make_announcement_key(item)
        if key not in seen:
            new_items.append((key, item))

    if not new_items:
        print("✅ No new announcements.")
        return

    print(f"🆕 Processing {min(len(new_items), MAX_ITEMS_PER_CYCLE)} new announcements...")
    processed_count = 0

    for key, item in new_items[:MAX_ITEMS_PER_CYCLE]:
        symbol = item.get("symbol", "NSE")
        pdf_link = item.get("attchmntFile", "")
        pdf_path = ""
        pdf_analysis = {"ok": False, "analysis": "", "reason": "No PDF attached"}

        if pdf_link.lower().split("?", 1)[0].endswith(".pdf"):
            print(f"📄 Downloading PDF for {symbol}...")
            dl = download_nse_pdf(
                pdf_link,
                symbol=symbol,
                out_dir=PDF_DOWNLOAD_DIR,
                session=get_nse_session(),
            )
            if dl.get("ok"):
                pdf_path = dl.get("pdf_path") or ""
                print(f"🤖 Analyzing PDF with Gemini ({symbol})...")
                pdf_analysis = analyze_pdf_file(pdf_path)
                if not pdf_analysis.get("ok"):
                    print(f"⚠️ PDF analysis failed: {pdf_analysis.get('reason')}")
            else:
                print(f"⚠️ PDF download failed: {dl.get('reason')}")
                pdf_analysis = {"ok": False, "analysis": "", "reason": dl.get("reason", "Download failed")}

        message = build_final_telegram_summary(item, pdf_analysis)
        sent = send_telegram_message(message)

        if pdf_path:
            cleanup_pdf_file(pdf_path, keep_files=False)

        if sent:
            seen.add(key)
            save_seen_keys(seen)
            processed_count += 1
            print(f"✅ Sent to Telegram: {symbol}")
            time.sleep(2)
        else:
            print(f"❌ Failed to send: {symbol}")

    print(f"📊 Cycle done. Sent: {processed_count}")

def main() -> None:
    print("🚀 Starting NSE Corporate Announcements Bot...")
    start_health_server()
    try:
        while True:
            try:
                run_cycle()
            except Exception:
                traceback.print_exc()
            print(f"⏳ Sleeping {CHECK_INTERVAL_SECONDS}s...")
            time.sleep(CHECK_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("🛑 Bot stopped manually.")

if __name__ == "__main__":
    main()