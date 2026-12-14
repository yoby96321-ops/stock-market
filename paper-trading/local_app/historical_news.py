"""Date-bounded Google News RSS lookup for leakage-safe historical replay.

Google News RSS is an undocumented, best-effort source, not a complete archive.
Every result is filtered by its published timestamp before it can be used.
"""
from __future__ import annotations

import csv
import email.utils
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Taipei")
URL = "https://news.google.com/rss/search?"
QUERIES = ["00403A", "主動統一升級50", "台股 ETF 資金流"]


def search_news_for_day(day: date, cache_path: Path) -> list[dict]:
    """Search news for one historical date; cache results to a local CSV."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = []
    if cache_path.exists():
        try:
            with cache_path.open("r", encoding="utf-8-sig", newline="") as f:
                cached = list(csv.DictReader(f))
            if cached and all(x.get("trade_date") == day.isoformat() for x in cached):
                return cached
        except (OSError, csv.Error):
            pass

    start = day - timedelta(days=1)
    end = day + timedelta(days=1)
    rows, seen = [], set()
    for term in QUERIES:
        query = f'{term} after:{start.isoformat()} before:{end.isoformat()}'
        params = urllib.parse.urlencode({"q": query, "hl": "zh-TW", "gl": "TW", "ceid": "TW:zh-Hant"})
        request = urllib.request.Request(URL + params, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                root = ET.fromstring(response.read())
        except Exception:
            continue
        for item in root.findall("./channel/item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = item.findtext("pubDate") or ""
            try:
                published = email.utils.parsedate_to_datetime(pub).astimezone(TZ)
            except Exception:
                continue
            # Do not accept a result published after the historical session.
            cutoff = datetime.combine(day, time(13, 30), TZ)
            if published > cutoff or not title or link in seen:
                continue
            seen.add(link)
            rows.append({"trade_date": day.isoformat(), "published_at": published.isoformat(),
                         "title": title, "source": "Google News RSS", "url": link})

    with cache_path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["trade_date", "published_at", "title", "source", "url"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows
