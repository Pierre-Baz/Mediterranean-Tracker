"""Collect title-matched Wikimedia Commons photos with file-level attribution."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import json
import re
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from dataset_files import CACHE, ROOT, read_table, save_image, write_json


API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "MediterraneanTrackerCourseDataset/1.0 (USJ ESIB food recognition coursework)"
MAX_BYTES = 12 * 1024 * 1024
DISCARD_WORDS = re.compile(
    r"\b(?:logo|flag|map|poster|cartoon|book cover|menu board|restaurant exterior|"
    r"diagram|screenshot|signboard|festival|plant|magazine|video)\b"
)


def get_bytes(url, limit=MAX_BYTES, attempts=3):
    for attempt in range(attempts):
        try:
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=18) as response:
                data = response.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("Response exceeded size limit")
                return data
        except (HTTPError, URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}:
                raise
            if attempt + 1 == attempts:
                raise
            retry_after = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
            delay = int(retry_after) if retry_after.isdecimal() else (2 ** attempt) * 2
            time.sleep(min(delay, 60))


def plain_text(value):
    return html.unescape(re.sub(r"<[^>]+>", " ", value)).strip()


def normalize(value):
    value = unicodedata.normalize("NFKD", value.casefold())
    value = "".join(char for char in value if not unicodedata.combining(char))
    return " ".join(re.findall(r"\w+", value.replace("'", "").replace("’", "").replace("_", " ")))


def photo_variant(dish_id, title):
    if dish_id != "manakish":
        return ""
    words = set(normalize(title).split())
    cheese = bool(words & {"cheese", "jibneh", "jebneh", "جبنة", "جبن", "fromage"})
    zaatar = bool(words & {"zaatar", "zatar", "زعتر"})
    if cheese and zaatar:
        return "mixed"
    if cheese:
        return "cheese"
    if zaatar:
        return "zaatar"
    return ""


def search(dish, alias_index, page_count):
    suffix = "" if alias_index == 0 and page_count == 1 else f"_{alias_index}_{page_count}"
    cache_file = CACHE / "commons_title_queries" / f"{dish['dish_id']}{suffix}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    aliases = list(dict.fromkeys(dish["search_terms"].split("|")))
    if alias_index >= len(aliases):
        return []
    query = f'intitle:"{aliases[alias_index]}"'
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": 36,
        "prop": "imageinfo",
        "iiprop": "url|size|sha1|mime|extmetadata",
        "iiextmetadatafilter": "Artist|Credit|LicenseShortName|LicenseUrl|Attribution",
        "iiurlwidth": 500,
        "maxlag": 5,
    }
    pages = []
    for _ in range(page_count):
        response = json.loads(get_bytes(f"{API}?{urlencode(params)}", 2 * 1024 * 1024))
        time.sleep(2.5)
        if "error" in response:
            raise ValueError(response["error"])
        result = response.get("query", {}).get("pages", [])
        pages.extend(sorted(result, key=lambda row: row.get("index", 0)))
        if not response.get("continue"):
            break
        params.update(response["continue"])
    write_json(cache_file, pages)
    return pages


def photo_candidate(dish, page):
    title = page["title"].removeprefix("File:")
    normalized_title = normalize(title)
    if DISCARD_WORDS.search(normalized_title):
        return None
    aliases = [normalize(alias) for alias in dish["search_terms"].split("|")]
    if not any(f" {alias} " in f" {normalized_title} " for alias in aliases):
        return None
    info = next(iter(page.get("imageinfo", [])), {})
    if info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}:
        return None
    if min(info.get("width", 0), info.get("height", 0)) < 200:
        return None
    metadata = {key: plain_text(field.get("value", "")) for key, field in info.get("extmetadata", {}).items()}
    license_url = metadata.get("LicenseUrl", "").strip()
    license_name = metadata.get("LicenseShortName", "")
    license_host = urlsplit(license_url).hostname
    if license_host not in {"creativecommons.org", "www.creativecommons.org"}:
        return None
    if not re.match(r"https?://(?:www\.)?creativecommons\.org/(?:licenses/by(?:-sa)?/|publicdomain/(?:zero|mark)/)", license_url):
        return None
    creator = metadata.get("Attribution") or metadata.get("Artist")
    if not creator or not info.get("thumburl") or not info.get("descriptionurl"):
        return None
    return {
        "image_id": f"commons_{page['pageid']}",
        "dish_id": dish["dish_id"],
        "variant": photo_variant(dish["dish_id"], title),
        "collection": "wikimedia_commons",
        "source_title": title,
        "source_url": info["descriptionurl"],
        "image_url": info["url"],
        "creator": creator,
        "license": license_name,
        "license_url": license_url,
        "license_scope": "individual_image",
        "source_group": f"commons:{normalize(creator)}",
        "label_evidence": "commons_file_title",
        "upstream_split": "",
        "original_hash": info.get("sha1", ""),
        "thumbnail_url": info["thumburl"],
    }


def download(row):
    image_id = row["image_id"]
    dish_id = row["dish_id"]
    record = CACHE / "records" / "commons" / dish_id / f"{image_id}.json"
    if record.exists():
        cached = json.loads(record.read_text(encoding="utf-8"))
        if (ROOT / cached["path"]).is_file():
            return True

    thumbnail = urlsplit(row["thumbnail_url"])
    if thumbnail.hostname not in {"thumb.wikimedia.org", "upload.wikimedia.org"}:
        return False
    urls = [urlunsplit(thumbnail._replace(query=""))]
    original = urlsplit(row["image_url"])
    if original.hostname == "upload.wikimedia.org":
        urls.append(urlunsplit(original._replace(query="")))
    for url in urls:
        try:
            data = get_bytes(url, attempts=2)
            photo = save_image(data, f"images/commons/{dish_id}/{image_id}.jpg")
            row = {key: value for key, value in row.items() if key != "thumbnail_url"}
            write_json(record, row | photo)
            return True
        except (OSError, ValueError, SyntaxError):
            continue
    return False


def collect(dish, limit, download_pool, alias_index, page_count):
    try:
        pages = search(dish, alias_index, page_count)
    except (OSError, ValueError) as error:
        print(f"{dish['dish_id']}\tquery_error\t{error}", flush=True)
        return
    candidates = [row for page in pages if (row := photo_candidate(dish, page))]
    first_per_creator = []
    remaining = []
    seen = set()
    for row in candidates:
        creator = row["source_group"]
        if creator in seen:
            remaining.append(row)
        else:
            first_per_creator.append(row)
            seen.add(creator)
    selected = (first_per_creator + remaining)[:limit]
    saved = sum(download_pool.map(download, selected))
    print(f"{dish['dish_id']}\t{saved}/{len(selected)}\t{len(pages)} results", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=30, help="Maximum Commons photos per dish")
    parser.add_argument("--dish", action="append", help="Collect only this dish ID. May be repeated.")
    parser.add_argument("--unmapped", action="store_true", help="Include dishes without a release label")
    parser.add_argument("--alias-index", type=int, default=0, help="Search term index from dishes.tsv")
    parser.add_argument("--pages", type=int, default=1, help="Search result pages per dish")
    args = parser.parse_args()
    if min(args.limit, args.alias_index) < 0 or args.pages < 1:
        parser.error("Limit and alias index must be non-negative and pages must be positive")
    dishes = read_table(ROOT / "dishes.tsv")
    if args.dish:
        unknown = set(args.dish) - {row["dish_id"] for row in dishes}
        if unknown:
            parser.error(f"Unknown dish IDs: {', '.join(sorted(unknown))}")
    if args.unmapped:
        mapped = {row["dish_id"] for row in read_table(ROOT / "release_labels.tsv")}
        dishes = [row for row in dishes if row["dish_id"] not in mapped or row["dish_id"] in (args.dish or [])]
    elif args.dish:
        dishes = [row for row in dishes if row["dish_id"] in args.dish]
    with ThreadPoolExecutor(max_workers=4) as downloads:
        for dish in dishes:
            collect(dish, args.limit, downloads, args.alias_index, args.pages)


if __name__ == "__main__":
    main()
