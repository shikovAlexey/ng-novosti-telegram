import html
import json
import os
import random
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from urllib.parse import urljoin

import feedparser
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from google import genai
from google.genai import types


def load_env(env_path: str = ".env") -> None:
    """Загружает переменные из .env в os.environ без сторонних зависимостей."""
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip("'\"")
                if key and key not in os.environ:
                    os.environ[key] = val
    except Exception as e:
        print(f"Предупреждение: не удалось прочитать {env_path}: {e}")


# Загружаем переменные окружения
load_env()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHANNEL_ID = os.environ.get("TG_CHANNEL_ID", "@ng_novosti_glavnoe").strip()

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY не задан. Укажите его в .env или переменных окружения.")
if not TG_BOT_TOKEN:
    raise ValueError("TG_BOT_TOKEN не задан. Укажите его в .env или переменных окружения.")

CHANNEL_URL = f"https://t.me/{TG_CHANNEL_ID.lstrip('@')}"

RSS_FEEDS = [
    "https://rssexport.rbc.ru/rbcnews/news/30/full.rss",
    "https://lenta.ru/rss/news",
    "https://www.kommersant.ru/RSS/news.xml",
    "https://www.vedomosti.ru/rss/news",
    "https://ria.ru/export/rss2/archive/index.xml",
    "https://tass.ru/rss/v2.xml",
    "https://www.interfax.ru/rss",
    "https://iz.ru/xml/rss/all.xml",
    "https://www.gazeta.ru/export/rss/lenta.xml",
    "https://www.mk.ru/rss/news/index.xml",
]

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}
RSS_TIMEOUT = 7
MAX_CANDIDATES_FOR_LLM = 100
TG_CAPTION_LIMIT = 1024
IMAGE_MIN_BYTES = 5_000
IMAGE_MAX_BYTES = 9 * 1024 * 1024

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_ID = "gemini-3.5-flash-lite"


def _normalize_title(title: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", (title or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _clean_rss_text(raw_html: str) -> str:
    """Очищает HTML-теги и спецсимволы из текста RSS summary/description."""
    if not raw_html:
        return ""
    text = html.unescape(raw_html)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_entry_published(entry) -> str:
    """Извлекает реальное время публикации из RSS в формате ISO UTC."""
    time_struct = entry.get("published_parsed") or entry.get("updated_parsed")
    if time_struct:
        try:
            dt = datetime(*time_struct[:6], tzinfo=timezone.utc)
            return dt.isoformat()
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def _split_sentences_nicely(block: str) -> list[str]:
    """Разбивает текст по точкам в конце предложений, не разрывая числа (например 1.5), инициалы и т.п."""
    text = re.sub(r"\s+", " ", (block or "").strip())
    if not text:
        return []
    # Защищаем точки в десятичных числах, инициалах и частых сокращениях
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", text)
    protected = re.sub(r"\b([А-ЯЁA-Z])\.", r"\1<DOT>", protected)
    for abbr in ("т.д.", "т.п.", "др.", "г.", "млн.", "млрд.", "тыс.", "руб.", "коп.", "ул.", "пос.", "им.", "ст."):
        protected = protected.replace(abbr, abbr.replace(".", "<DOT>"))

    parts = re.split(r"(?<=[.!?…])\s+", protected)
    result = []
    for part in parts:
        restored = part.replace("<DOT>", ".").strip()
        if restored:
            result.append(restored)
    return result


def _format_post_layout(text: str) -> str:
    """Приводит пост к чистому виду: заголовок, абзацы через пустую строку и подпись-ссылка."""
    cleaned = re.sub(r"<br\s*/?>", "\n", text or "", flags=re.IGNORECASE)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").strip()

    # Выделяем заголовок в <b>...</b>, тело и хвостовую ссылку на канал
    title_match = re.match(r"^\s*<b>(.*?)</b>\s*(.*)$", cleaned, flags=re.DOTALL)
    if title_match:
        title_html = f"<b>{title_match.group(1).strip()}</b>"
        rest = title_match.group(2).strip()
    else:
        lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
        if not lines:
            return cleaned
        title_html = f"<b>{re.sub(r'^</?b>|</?b>$', '', lines[0]).strip()}</b>"
        rest = "\n".join(lines[1:]).strip()

    footer_html = f'<a href="{CHANNEL_URL}">НГ — Новости. Главное</a>'
    footer_pattern = re.compile(
        r"(?:—\s*)?<a\b[^>]*>.*?</a>\s*$",
        flags=re.DOTALL | re.IGNORECASE,
    )
    body_text = footer_pattern.sub("", rest).strip()

    # Разбиваем тело по существующим пустым строкам и по точкам внутри абзацев
    raw_chunks = [ch.strip() for ch in re.split(r"\n\s*\n+", body_text) if ch.strip()]
    paragraphs = []
    for chunk in raw_chunks:
        for line in chunk.split("\n"):
            line = line.strip()
            if not line:
                continue
            paragraphs.extend(_split_sentences_nicely(line))

    blocks = [title_html] + paragraphs + [footer_html]
    return "\n\n".join(blocks)


def _escape_html_preserving_allowed_tags(text: str) -> str:
    """
    Экранирует &, <, > для Telegram parse_mode='HTML',
    сохраняя при этом допустимые теги (<b>, </b>, <i>, </i>, <a href="...">, </a>).
    """
    if not text:
        return ""

    tokens = []

    def replacer(match):
        idx = len(tokens)
        tokens.append(match.group(0))
        return f"__HTML_TOKEN_{idx}__"

    tag_regex = re.compile(r"<\/?b>|<\/?i>|<a\s+href=[\"'][^\"']+[\"']>|<\/a>", re.IGNORECASE)
    tokenized = tag_regex.sub(replacer, text)
    escaped = html.escape(tokenized, quote=False)

    for idx, token in enumerate(tokens):
        escaped = escaped.replace(f"__HTML_TOKEN_{idx}__", token)

    return escaped


def _strip_tags_for_fallback(text: str) -> str:
    no_tags = re.sub(r"<[^>]+>", "", text or "")
    return re.sub(r"\n{3,}", "\n\n", no_tags).strip()



def _clean_image_url(url: str, base: str = "") -> str:
    """Оставляет только http(s)-адрес картинки и отбрасывает логотипы, баннеры с водяными знаками и пиксели."""
    url = html.unescape((url or "").strip())
    if not url or url.lower().startswith("data:"):
        return ""
    if base:
        url = urljoin(base, url)
    if url.startswith("//"):
        url = "https:" + url
    if not url.startswith(("http://", "https://")):
        return ""

    url_lower = url.lower()
    # Отсекаем брендированные карточки соцсетей с логотипами/заголовками и фото с вотермарками
    if any(
        marker in url_lower
        for marker in (
            "/images/sharing/",
            "/sharing/",
            "socialpics",
            "source-sid=",
            "_80_0_1_",
            "watermark",
            "default-share",
            "share_image",
            "og-image",
            "og_image",
            # Универсальные подстроки для служебных графических подложек / инфографики сайтов (например, iz.ru)
            "default",
            "plug",
            "stub",
            "banner",
            "bg_",
            "background",
            # Дополнительно отсекаем пути Интерфакса с текстовыми превью без реальных фото
            "textphotos",
            "/aspimg/",
            # Дополнительные маркеры шапок сайтов, логотипов и брендинга
            "logo",
            "brand",
            "header",
            "head_",
            "top_img",
            "stub_",
            "plug_",
            "infografika",
            "infographic",
        )
    ):
        return ""

    path = url_lower.split("?", 1)[0]
    if path.endswith((
        ".svg", ".ico", ".gif", ".bmp", ".avif",
        ".mp4", ".webm", ".mov", ".mp3", ".m4a", ".pdf",
    )):
        return ""
    name = path.rsplit("/", 1)[-1]
    if any(
        bad in name
        for bad in ("logo", "favicon", "sprite", "placeholder", "pixel", "1x1", "blank", "spacer", "stub", "zaglushka")
    ):
        return ""
    return url


def _image_meta_ok(meta: dict) -> bool:
    mime = str(meta.get("type") or "").lower()
    medium = str(meta.get("medium") or "").lower()
    if mime and not mime.startswith("image"):
        return False
    if medium and medium != "image":
        return False
    try:
        width = int(meta.get("width") or 0)
    except (TypeError, ValueError):
        width = 0
    if width and width < 300:
        return False
    return True


def _extract_image_url(entry) -> str:
    """Извлекает URL картинки из RSS entry (media:content, enclosure или <img> в описании)."""
    base = (entry.get("link") or "").strip()

    def take(url: str, meta: dict | None = None) -> str:
        if meta is not None and not _image_meta_ok(meta):
            return ""
        return _clean_image_url(url, base)

    media_content = entry.get("media_content")
    if isinstance(media_content, dict):
        media_content = [media_content]
    if isinstance(media_content, list):
        for item in media_content:
            if isinstance(item, dict):
                found = take(item.get("url") or "", item)
                if found:
                    return found

    for enc in entry.get("enclosures") or []:
        if isinstance(enc, dict):
            found = take(enc.get("href") or enc.get("url") or "", enc)
            if found:
                return found

    for link in entry.get("links") or []:
        if not isinstance(link, dict):
            continue
        rel = link.get("rel") or ""
        mime = str(link.get("type") or "")
        if rel == "enclosure" or mime.startswith("image"):
            found = take(link.get("href") or "", link)
            if found:
                return found

    for key, value in entry.items():
        if "image" not in str(key).lower() or not isinstance(value, str):
            continue
        found = take(value)
        if found:
            return found

    for field in ("summary", "description", "content"):
        content = entry.get(field)
        if isinstance(content, list):
            content = " ".join(str(c.get("value", "")) for c in content if isinstance(c, dict))
        if isinstance(content, str):
            for img_match in re.finditer(r"<img[^>]+src=[\"']([^\"']+)[\"']", content, re.IGNORECASE):
                found = take(img_match.group(1))
                if found:
                    return found

    media_thumbnail = entry.get("media_thumbnail")
    if isinstance(media_thumbnail, dict):
        media_thumbnail = [media_thumbnail]
    if isinstance(media_thumbnail, list):
        for item in media_thumbnail:
            if isinstance(item, dict):
                found = _clean_image_url(item.get("url") or "", base)
                if found:
                    return found
    return ""


def init_db():
    conn = sqlite3.connect("news.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS news (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            link TEXT UNIQUE,
            title TEXT,
            summary TEXT,
            published_at TIMESTAMP,
            posted_single INTEGER DEFAULT 0,
            posted_text TEXT,
            image_url TEXT
        )
    """)
    # Мягкая миграция для добавления недостающих колонок
    c.execute("PRAGMA table_info(news)")
    columns = {row[1] for row in c.fetchall()}
    if "posted_text" not in columns:
        c.execute("ALTER TABLE news ADD COLUMN posted_text TEXT")
    if "image_url" not in columns:
        c.execute("ALTER TABLE news ADD COLUMN image_url TEXT")

    # Индексы для ускорения выборок и очистки
    c.execute("CREATE INDEX IF NOT EXISTS idx_news_published ON news (published_at)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_news_posted ON news (posted_single, id DESC)")

    # Раздельная политика очистки:
    # 1. Неопубликованные удаляем через 5 дней
    cutoff_unposted = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
    c.execute("DELETE FROM news WHERE posted_single = 0 AND published_at < ?", (cutoff_unposted,))

    # 2. Опубликованные храним 60 дней для защиты от повторов
    cutoff_posted = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
    c.execute("DELETE FROM news WHERE posted_single = 1 AND published_at < ?", (cutoff_posted,))

    conn.commit()
    return conn


def _fetch_single_feed(url: str):
    """Скачивает RSS с коротким таймаутом, чтобы недоступный сайт не тормозил запуск."""
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=RSS_TIMEOUT)
        resp.raise_for_status()
        return url, feedparser.parse(resp.content)
    except Exception as e:
        print(f"Лента недоступна или медленно отвечает ({url}): {e}")
        return url, feedparser.FeedParserDict(entries=[])


def fetch_rss(conn):
    c = conn.cursor()
    cutoff_check = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
    c.execute("SELECT title FROM news WHERE published_at >= ?", (cutoff_check,))
    existing_norm_titles = {_normalize_title(row[0]) for row in c.fetchall() if row[0]}

    new_items = []
    print(f"Запускаю параллельный опрос {len(RSS_FEEDS)} RSS-лент...")
    with ThreadPoolExecutor(max_workers=min(10, len(RSS_FEEDS))) as executor:
        future_to_url = {
            executor.submit(_fetch_single_feed, url): url
            for url in RSS_FEEDS
        }
        for future in as_completed(future_to_url):
            url, feed = future.result()
            entries = getattr(feed, "entries", [])
            for entry in entries[:25]:
                link = (entry.get("link") or "").strip()
                title = (entry.get("title") or "").strip()
                full_text = entry.get("rbc_news_full-text", "")
                raw_desc = full_text if full_text else entry.get("summary", entry.get("description", ""))
                desc = _clean_rss_text(raw_desc)
                if not link or not title:
                    continue

                norm_title = _normalize_title(title)
                if norm_title and norm_title in existing_norm_titles:
                    continue

                pub_time = _parse_entry_published(entry)
                image_url = _extract_image_url(entry)
                try:
                    c.execute(
                        "INSERT INTO news (link, title, summary, published_at, image_url) VALUES (?, ?, ?, ?, ?)",
                        (link, title, desc[:1000], pub_time, image_url),
                    )
                    if norm_title:
                        existing_norm_titles.add(norm_title)
                    new_items.append((c.lastrowid, title, desc[:1000], image_url))
                except sqlite3.IntegrityError:
                    pass
    conn.commit()
    print(f"Найдено новых новостей: {len(new_items)}")
    return new_items


def _is_image_bytes(data: bytes) -> bool:
    if data.startswith(b"\xff\xd8\xff"):
        return True
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    return data.startswith(b"RIFF") and data[8:12] == b"WEBP"


def _image_size(data: bytes) -> tuple[int, int]:
    """Читает ширину и высоту из заголовка JPEG, PNG или WEBP. (0, 0), если формат не распознан."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP" and data[12:16] == b"VP8X" and len(data) >= 30:
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return width, height
    if not data.startswith(b"\xff\xd8"):
        return 0, 0

    index = 2
    while index + 9 < len(data):
        if data[index] != 0xFF:
            index += 1
            continue
        marker = data[index + 1]
        if marker in {0xC0, 0xC1, 0xC2}:
            height = int.from_bytes(data[index + 5:index + 7], "big")
            width = int.from_bytes(data[index + 7:index + 9], "big")
            return width, height
        if marker in {0xD8, 0xD9}:
            index += 2
            continue
        if index + 4 > len(data):
            break
        segment_length = int.from_bytes(data[index + 2:index + 4], "big")
        if segment_length < 2:
            break
        index += 2 + segment_length
    return 0, 0


def _photo_filename(data: bytes) -> tuple[str, str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "photo.png", "image/png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "photo.webp", "image/webp"
    return "photo.jpg", "image/jpeg"


def _fit_photo_caption(text: str, limit: int = TG_CAPTION_LIMIT) -> str:
    """Укладывает подпись в лимит Telegram для фото, сохраняя заголовок и ссылку на канал."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text

    parts = [part for part in text.split("\n\n") if part]
    if len(parts) < 2:
        return text[:limit].rstrip()

    footer = parts[-1]
    head = parts[:-1]
    while len(head) > 1 and len("\n\n".join(head + [footer])) > limit:
        head.pop()

    caption = "\n\n".join(head + [footer])
    if len(caption) <= limit:
        return caption

    room = limit - len(footer) - 2
    if room < 1:
        return footer[:limit]
    title = head[0]
    match = re.match(r"^(<b>)(.*)(</b>)$", title, flags=re.DOTALL | re.IGNORECASE)
    if match:
        inner_room = room - len(match.group(1)) - len(match.group(3))
        if inner_room > 1:
            title = f"{match.group(1)}{match.group(2)[:inner_room].rstrip()}{match.group(3)}"
        else:
            title = title[:room].rstrip()
    else:
        title = title[:room].rstrip()
    return f"{title}\n\n{footer}"


def _download_image_once(url: str, referer: str = "") -> bytes | None:
    headers = dict(HTTP_HEADERS)
    headers["Accept"] = "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"
    if referer:
        headers["Referer"] = referer
    try:
        resp = requests.get(url, headers=headers, timeout=(8, 15), stream=True)
        resp.raise_for_status()
        content_type = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type.startswith("text/") or content_type in {"application/json", "application/xml"}:
            return None
        chunks = []
        total = 0
        for chunk in resp.iter_content(64 * 1024):
            if not chunk:
                continue
            total += len(chunk)
            if total > IMAGE_MAX_BYTES:
                return None
            chunks.append(chunk)
        data = b"".join(chunks)
    except Exception as e:
        print(f"Фото не скачалось ({url}): {e}")
        return None
    if len(data) < IMAGE_MIN_BYTES or not _is_image_bytes(data):
        return None
    width, height = _image_size(data)
    if width and height and (width < 400 or height < 220):
        print(f"Фото слишком маленькое ({width}x{height}), пропускаю: {url}")
        return None
    return data


def _download_image(url: str, referer: str = "") -> bytes | None:
    data = _download_image_once(url, referer)
    if data or not referer:
        return data
    return _download_image_once(url)


def _extract_ld_json_image(soup: BeautifulSoup, article_url: str) -> str:
    """Извлекает чистое главное фото из JSON-LD (NewsArticle / Article)."""
    def pick_from_node(node) -> str:
        if isinstance(node, list):
            for item in node:
                found = pick_from_node(item)
                if found:
                    return found
            return ""
        if not isinstance(node, dict):
            return ""
        node_type = node.get("@type")
        types_list = node_type if isinstance(node_type, list) else [node_type]
        if any(t in ("NewsArticle", "Article", "ReportageNewsArticle") for t in types_list):
            img_field = node.get("image")
            candidates = []
            if isinstance(img_field, str):
                candidates.append(img_field)
            elif isinstance(img_field, dict):
                candidates.append(img_field.get("url") or img_field.get("contentUrl") or "")
            elif isinstance(img_field, list):
                for entry in img_field:
                    if isinstance(entry, str):
                        candidates.append(entry)
                    elif isinstance(entry, dict):
                        candidates.append(entry.get("url") or entry.get("contentUrl") or "")
            for cand in candidates:
                cleaned = _clean_image_url(cand, article_url)
                if cleaned:
                    return cleaned
        for val in node.values():
            if isinstance(val, (dict, list)):
                found = pick_from_node(val)
                if found:
                    return found
        return ""

    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text() or ""
        if not raw.strip():
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        found = pick_from_node(data)
        if found:
            return found
    return ""


def _image_from_article(article_url: str) -> str:
    """Берёт чистое главное фото со страницы материала (relap-image, JSON-LD, preload, og:image)."""
    if not article_url:
        return ""
    try:
        resp = requests.get(article_url, headers=HTTP_HEADERS, timeout=(8, 12))
        resp.raise_for_status()
    except Exception as e:
        print(f"Страница новости недоступна ({article_url}): {e}")
        return ""

    soup = BeautifulSoup(resp.content, "html.parser")

    # 1. Приоритетные мета-теги без шаринговых логотипов (например, relap-image у РИА)
    priority_specs = (
        {"name": "relap-image"},
    )
    for attrs in priority_specs:
        tag = soup.find("meta", attrs=attrs)
        found = _clean_image_url((tag.get("content") if tag else "") or "", article_url)
        if found:
            return found

    # 2. Чистое фото из JSON-LD (NewsArticle / Article)
    ld_image = _extract_ld_json_image(soup, article_url)
    if ld_image:
        return ld_image

    # 3. Предзагруженное главное фото статьи (<link rel="preload" as="image">)
    preload = soup.find("link", rel="preload", attrs={"as": "image"})
    if preload and preload.get("href"):
        found = _clean_image_url(preload["href"], article_url)
        if found:
            return found

    # 4. Стандартные og:image / twitter:image (с фильтрацией /sharing/ и вотермарок)
    specs = (
        {"property": "og:image:secure_url"},
        {"property": "og:image"},
        {"property": "og:image:url"},
        {"name": "twitter:image"},
        {"name": "twitter:image:src"},
        {"property": "twitter:image"},
    )
    for attrs in specs:
        tag = soup.find("meta", attrs=attrs)
        found = _clean_image_url((tag.get("content") if tag else "") or "", article_url)
        if found:
            return found

    link = soup.find("link", rel="image_src")
    if link and link.get("href"):
        found = _clean_image_url(link["href"], article_url)
        if found:
            return found

    best_url = ""
    best_width = 0
    for img in soup.find_all("img"):
        classes = " ".join(img.get("class") or []).lower()
        if any(bad in classes for bad in ("logo", "icon", "avatar", "sprite")):
            continue
        # Пропускаем изображения из блоков рекомендаций/боковых колонок
        parent_classes = " ".join(
            " ".join(p.get("class") or [])
            for p in img.parents
            if getattr(p, "get", None) and p.get("class")
        ).lower()
        if any(bad in parent_classes for bad in ("related", "recommend", "teaser", "sidebar", "footer", "read-more")):
            continue
        src = img.get("src") or img.get("data-src") or img.get("data-lazy-src") or img.get("data-original") or ""
        srcset = img.get("srcset") or img.get("data-srcset") or ""
        declared = 0
        if srcset:
            for piece in srcset.split(","):
                bits = piece.strip().split()
                if not bits:
                    continue
                width = 0
                if len(bits) > 1 and bits[1].endswith("w"):
                    try:
                        width = int(bits[1][:-1])
                    except ValueError:
                        width = 0
                if width >= declared:
                    declared = width
                    src = bits[0]
        if not declared:
            try:
                declared = int(img.get("width") or 0)
            except (TypeError, ValueError):
                declared = 0
        if declared and declared < 400:
            continue
        found = _clean_image_url(src, article_url)
        if not found:
            continue
        if declared > best_width:
            best_url = found
            best_width = declared
        elif not best_url:
            best_url = found
    return best_url


def _search_image_urls(title: str) -> list[str]:
    """Ищет фото по заголовку, если в ленте и на странице картинки нет."""
    query = re.sub(r"\s+", " ", title or "").strip()
    if not query:
        return []
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*duckduckgo_search.*")
            return _search_image_urls_ddgs(query)
    except Exception as e:
        print(f"Поиск фото не удался: {e}")
    return []


def _search_image_urls_ddgs(query: str) -> list[str]:
    with DDGS() as ddgs:
        for size in ("Large", None):
            rows = ddgs.images(
                query,
                region="ru-ru",
                safesearch="moderate",
                type_image="photo",
                size=size,
                max_results=5,
            )
            urls = []
            for row in rows or []:
                try:
                    width = int(row.get("width") or 0)
                    height = int(row.get("height") or 0)
                except (TypeError, ValueError):
                    width = height = 0
                if width and height and (width < 400 or height < 250):
                    continue
                cleaned = _clean_image_url(row.get("image") or "")
                if cleaned and cleaned not in urls:
                    urls.append(cleaned)
            if urls:
                return urls
    return []


def _telegram_photo_status(resp: requests.Response) -> str:
    if resp.ok:
        return "ok"
    if resp.status_code == 429:
        return "rate"
    text = resp.text.lower()
    if any(marker in text for marker in ("parse entities", "can't parse", "unsupported start tag")):
        return "bad_caption"
    if resp.status_code == 400:
        return "bad_image"
    return "error"


def send_telegram(text: str, photo: bytes, retries: int = 4) -> str:
    """Отправляет пост фотографией. Возвращает ok, bad_image или error."""
    clean_html = _format_post_layout(text)
    captions = [
        ("HTML", _fit_photo_caption(_escape_html_preserving_allowed_tags(clean_html))),
        ("", _fit_photo_caption(_strip_tags_for_fallback(clean_html))),
    ]
    filename, mime = _photo_filename(photo)
    api = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendPhoto"
    caption_idx = 0

    with requests.Session() as session:
        for attempt in range(1, retries + 1):
            parse_mode, caption = captions[caption_idx]
            data = {"chat_id": TG_CHANNEL_ID, "caption": caption}
            if parse_mode:
                data["parse_mode"] = parse_mode
            try:
                resp = session.post(
                    api,
                    data=data,
                    files={"photo": (filename, photo, mime)},
                    timeout=(10, 40),
                )
            except requests.exceptions.RequestException as e:
                print(f"Попытка {attempt}/{retries} отправки фото не удалась: {e}")
                if attempt < retries:
                    time.sleep(attempt * 2)
                continue

            kind = _telegram_photo_status(resp)
            if kind == "ok":
                print("Пост с фото отправлен в Telegram.")
                return "ok"
            if kind == "rate":
                retry_after = 10
                try:
                    retry_after = int(resp.json().get("parameters", {}).get("retry_after", 10))
                except Exception:
                    pass
                print(f"Telegram Rate Limit (429). Ожидание {retry_after + 1} сек...")
                time.sleep(retry_after + 1)
                continue
            if kind == "bad_caption" and caption_idx == 0:
                print(f"Telegram не принял подпись ({resp.status_code}), отправляю без HTML.")
                caption_idx = 1
                continue
            if kind == "bad_image":
                print(f"Telegram не принял файл фото ({resp.status_code} {resp.text[:300]}).")
                return "bad_image"
            print(f"Попытка {attempt}/{retries}: Telegram {resp.status_code} {resp.text[:300]}")
            if attempt < retries:
                time.sleep(attempt * 2)

    print("Не удалось отправить пост в Telegram после всех попыток.")
    return "error"


def _send_photo_candidate(text: str, image_url: str, referer: str) -> str:
    """Пробует одну картинку. Возвращает sent, next или stop."""
    photo = _download_image(image_url, referer=referer)
    if not photo:
        return "next"
    print(f"Пробую фото: {image_url}")
    result = send_telegram(text, photo)
    if result == "ok":
        return "sent"
    if result == "bad_image":
        return "next"
    return "stop"


def send_telegram_text(text: str, retries: int = 4) -> str:
    """Отправляет текстовый пост в Telegram (без фотографий). Возвращает ok или error."""
    clean_html = _format_post_layout(text)
    safe_html = _escape_html_preserving_allowed_tags(clean_html)
    api = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"

    with requests.Session() as session:
        for attempt in range(1, retries + 1):
            try:
                payload = {
                    "chat_id": TG_CHANNEL_ID,
                    "text": safe_html,
                    "parse_mode": "HTML",
                    "link_preview_options": {"is_disabled": True},
                }
                resp = session.post(api, json=payload, timeout=(10, 20))

                if resp.status_code == 429:
                    retry_after = 10
                    try:
                        retry_after = int(resp.json().get("parameters", {}).get("retry_after", 10))
                    except Exception:
                        pass
                    print(f"Telegram Rate Limit (429). Ожидание {retry_after + 1} сек...")
                    time.sleep(retry_after + 1)
                    continue

                if not resp.ok:
                    print(f"Telegram отклонил HTML ({resp.status_code} {resp.text}), пробую без тегов...")
                    fallback_payload = {
                        "chat_id": TG_CHANNEL_ID,
                        "text": _strip_tags_for_fallback(clean_html),
                        "link_preview_options": {"is_disabled": True},
                    }
                    resp = session.post(api, json=fallback_payload, timeout=(10, 20))

                resp.raise_for_status()
                print("Текстовый пост успешно отправлен в Telegram!")
                return "ok"
            except requests.exceptions.RequestException as e:
                wait_sec = attempt * 3
                print(f"Попытка {attempt}/{retries} отправки в Telegram не удалась: {e}")
                if attempt < retries:
                    time.sleep(wait_sec)

    print("Не удалось отправить текстовый пост в Telegram после всех попыток.")
    return "error"


def publish_post(text: str, article_url: str, title: str, rss_image: str) -> bool:
    """Публикует новость ТОЛЬКО текстом (без картинок)."""
    print(f"Публикую новость текстом: {title}")
    result = send_telegram_text(text)
    if result == "ok":
        return True

    print(f"Не удалось опубликовать новость: {title}")
    return False


def _call_gemini_with_retry(prompt: str, retries: int = 5):
    """Вызывает Gemini API с повторными попытками при сетевых ошибках и высокой нагрузке (503)."""
    for attempt in range(1, retries + 1):
        try:
            return client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
        except Exception as e:
            print(f"Ошибка вызова Gemini API (попытка {attempt}/{retries}): {e}")
            if attempt < retries:
                wait_time = attempt * 5  # 5, 10, 15, 20 секунд
                print(f"Ожидаю {wait_time} сек. перед повтором...")
                time.sleep(wait_time)
    return None


def run_hourly_check(conn):
    new_items = fetch_rss(conn)
    if not new_items:
        print("Новых записей нет.")
        return

    c = conn.cursor()
    c.execute(
        """
        SELECT title, posted_text
        FROM news
        WHERE posted_single = 1
        ORDER BY id DESC
        LIMIT 60
        """
    )
    recent_rows = c.fetchall()

    recent_lines = []
    for title, posted_text in recent_rows:
        snippet = ""
        if posted_text:
            clean_txt = re.sub(r"<[^>]+>", " ", posted_text)
            clean_txt = re.sub(r"\s+", " ", clean_txt).strip()
            snippet = f" — {clean_txt[:180]}"
        recent_lines.append(f"- {title}{snippet}")

    recent_text = "\n".join(recent_lines) if recent_lines else "Пока нет"
    candidates_slice = new_items[:MAX_CANDIDATES_FOR_LLM]
    candidates_text = "\n".join([f"ID {item[0]}: {item[1]} — {item[2]}" for item in candidates_slice])

    prompt = f"""
Ты — главный редактор новостного канала «НГ — Новости. Главное».
Отбери среди свежих новостей ТОЛЬКО по-настоящему цепляющие, важные и интересные читателям события (оцени каждое по шкале важности/интереса от 1 до 10).
В приоритете:
- важные события и решения, связанные с Россией, США и Украиной, здоровьем, людьми в опасности, войной, а также абсурдные;
- яркие, необычные или резонансные истории про животных;
- всё остальное, что реально интересно и важно широкой аудитории: законы, финансы, налоги, ЖКХ, цены, технологии, крупный резонансный спорт и открытия.

Мелкие бытовые ДТП, скучные протокольные заявления второстепенных лиц, локальные новости без широкого интереса и пустой кликбейт — ИГНОРИРУЙ. Общайся с читателем на равных, живо и по делу, без снисходительности и воды.

СТРОГИЙ ЗАПРЕТ НА ПОВТОРЫ:
Ниже приведён список УЖЕ опубликованных новостей. Не выбирай новости про то же самое событие, решение, инцидент или тему, даже если они пришли из другого СМИ, с новыми деталями или переписаны другими словами.

Список УЖЕ опубликованных новостей:
{recent_text}

Правило отбора количества:
1. Выбери 1 главную новость с оценкой от 8 до 10 (и поставь её первой).
2. Дополнительные новости (максимум ещё 2, то есть всего до 3 новостей) добавляй ТОЛЬКО если у каждой из них оценка строго от 8 до 10 (исключительный резонанс/важность) и они не пересекаются ни между собой, ни с уже опубликованными.
3. Если достойных новых новостей (не из списка выше) с оценкой 5+ нет — верни пустой список [].

Список свежих кандидатов:
{candidates_text}

Оформи каждый пост строго по шаблону (используй переносы строк \\n\\n между каждым предложением/абзацем, НЕ используй <br>; из HTML-тегов допустимы только <b> и <a href="...">):

<b>[Емкий заголовок, ОБЯЗАТЕЛЬНО сохраняющий ключевые уточнения, названия, виды, локации и суть (например: не просто «Тигр вышел к людям», а «Амурский тигр вышел к посёлку в Приморье»)]</b>

[Первое сжатое предложение — суть события и ключевые факты.]

[Второе предложение — цифры, детали или контекст. Не выбрасывай важные детали ради краткости.]

[Третье предложение при необходимости — развитие ситуации или итог.]

<a href="{CHANNEL_URL}">Новости. Главное</a>

Верни ответ строго в JSON формате (отсортируй от самой важной к следующим):
[{{"id": 123, "importance": 8, "post": "текст поста"}}]
"""

    print(f"Отправляю {len(candidates_slice)} новостей на отбор в Gemini...")
    response = _call_gemini_with_retry(prompt)
    if not response or not getattr(response, "text", None):
        print("Не удалось получить корректный ответ от Gemini.")
        return

    try:
        raw_text = response.text.strip()
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
            raw_text = re.sub(r"\s*```$", "", raw_text)
        selected = json.loads(raw_text)
    except Exception as e:
        print("Ошибка разбора ответа от Gemini:", e, response.text)
        return

    if not isinstance(selected, list) or not selected:
        print("Редактор решил, что сейчас нет подходящих новостей.")
        return

    valid_ids = {item[0] for item in candidates_slice}
    seen_ids = set()
    filtered = []

    for idx, entry in enumerate(selected):
        if not isinstance(entry, dict) or "id" not in entry or "post" not in entry:
            continue
        try:
            news_id = int(entry["id"])
        except (TypeError, ValueError):
            continue
        if news_id not in valid_ids or news_id in seen_ids:
            continue
        seen_ids.add(news_id)
        entry["id"] = news_id

        imp = entry.get("importance", 0)
        try:
            imp = float(imp)
        except (TypeError, ValueError):
            imp = 0.0

        if idx == 0:
            if imp >= 5.0:
                filtered.append(entry)
        else:
            if imp >= 8.0 and len(filtered) < 3:
                filtered.append(entry)

    if not filtered:
        print("Отобранные новости не прошли порог важности.")
        return

    for idx, item in enumerate(filtered):
        if idx > 0:
            delay_sec = random.randint(60, 180)
            print(f"Жду {delay_sec} сек. перед публикацией следующей важной новости...")
            time.sleep(delay_sec)

        news_id = item["id"]
        c.execute("SELECT link, title, image_url FROM news WHERE id = ?", (news_id,))
        row = c.fetchone()
        if not row:
            print(f"Новость {news_id} не найдена в базе, пропускаю.")
            continue
        article_url, title, image_url = row

        post_text = _format_post_layout(item["post"])
        success = publish_post(post_text, article_url or "", title or "", image_url or "")
        if success:
            c.execute(
                "UPDATE news SET posted_single = 1, posted_text = ? WHERE id = ?",
                (post_text, news_id),
            )
            conn.commit()


if __name__ == "__main__":
    conn = init_db()
    try:
        run_hourly_check(conn)
    finally:
        conn.close()
