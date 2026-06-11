from __future__ import annotations

import csv
import re
import time
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

from rag_project.config import DATA_DIR

HEADERS = {"User-Agent": "rag-search-system-school-project/0.1 (student project)"}


def clean_text(value: str) -> str:
    value = value.replace("\u200b", "").replace("\xa0", " ")
    value = re.sub(r"\[[^\]]+\]", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip(" ;,\n\t")


def first_year(text: str) -> str:
    match = re.search(r"(19|20)\d{2}", text)
    return match.group(0) if match else "unknown"


def fetch_page(page_title: str, lang: str = "en") -> tuple[str, str, dict[str, str], str]:
    url = f"https://{lang}.wikipedia.org/wiki/{quote(page_title)}"
    response = requests.get(url, headers=HEADERS, timeout=20)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    title = clean_text(soup.find("h1").get_text(" ")) if soup.find("h1") else page_title
    paragraphs = []
    for paragraph in soup.select("div.mw-parser-output p"):
        text = clean_text(paragraph.get_text(" "))
        if len(text) > 80:
            paragraphs.append(text)
        if len(" ".join(paragraphs)) > 900:
            break
    if not paragraphs:
        meta = soup.find("meta", attrs={"property": "og:description"})
        if meta and meta.get("content"):
            paragraphs.append(clean_text(meta["content"]))
    infobox = soup.find("table", class_=lambda c: c and "infobox" in c)
    result: dict[str, str] = {}
    if infobox:
        for row in infobox.find_all("tr"):
            header = row.find("th")
            cell = row.find("td")
            if not header or not cell:
                continue
            key = clean_text(header.get_text(" "))
            value = clean_text(cell.get_text(" ; "))
            result[key] = value
    return title, " ".join(paragraphs), result, url


def pick(info: dict[str, str], keys: list[str], default: str = "unknown") -> str:
    for key in keys:
        if key in info and info[key]:
            return info[key]
    return default


def build_dataset(seed_path: Path = DATA_DIR / "movie_seed_pages.csv") -> Path:
    rows: list[dict[str, str]] = []
    with seed_path.open(encoding="utf-8") as f:
        for item in csv.DictReader(f):
            page_title = item["page_title"]
            ko_page_title = item.get("ko_page_title", "").strip()
            try:
                en_title, en_extract, en_info, en_url = fetch_page(page_title, "en")
                if ko_page_title:
                    try:
                        title, extract, info, url = fetch_page(ko_page_title, "ko")
                        if len(extract) < 40:
                            extract = en_extract
                    except Exception:
                        title, extract, info, url = en_title, en_extract, en_info, en_url
                else:
                    title, extract, info, url = en_title, en_extract, en_info, en_url
            except Exception as exc:
                print(f"skip {page_title}: {exc}")
                continue

            director = pick(info, ["감독", "Directed by", "Director"], pick(en_info, ["Directed by", "Director"]))
            actors = pick(info, ["출연", "주연", "Starring"], pick(en_info, ["Starring"]))
            studio = pick(
                info,
                ["제작사", "배급사", "제작", "배급", "Production company", "Production companies", "Distributed by"],
                pick(en_info, ["Production company", "Production companies", "Distributed by"]),
            )
            genres = "Film"
            keywords = ";".join(
                word.lower()
                for word in re.findall(r"[A-Za-z가-힣]{2,}", f"{title} {en_title} {extract}")[:14]
            )
            year = first_year(pick(info, ["개봉일", "Release dates", "Release date"], extract))
            rows.append(
                {
                    "movie_id": page_title,
                    "title": title,
                    "english_title": en_title,
                    "year": year,
                    "director": director,
                    "genres": genres,
                    "actors": actors,
                    "studio": studio,
                    "keywords": keywords,
                    "summary": extract,
                    "country_group": item["group"],
                    "wiki_url": url,
                    "english_wiki_url": en_url,
                }
            )
            time.sleep(0.8)

    out_path = DATA_DIR / "movie_catalog.csv"
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "movie_id",
                "title",
                "english_title",
                "year",
                "director",
                "genres",
                "actors",
                "studio",
                "keywords",
                "summary",
                "country_group",
                "wiki_url",
                "english_wiki_url",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} movies -> {out_path}")
    return out_path


if __name__ == "__main__":
    build_dataset()
