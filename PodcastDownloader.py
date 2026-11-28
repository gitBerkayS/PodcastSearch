import hashlib
import http.client
import json
import re
import ssl
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
import certifi
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
ITUNES_NS = {"itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}
RSS_FEEDS = [
    "https://feeds.megaphone.fm/GLT1412515089",
    "https://feeds.megaphone.fm/on-purpose",
    "https://audioboom.com/channels/5024396.rss",
    "https://feeds.simplecast.com/58vfNLpd",
    "https://rss.libsyn.com/shows/254861/destinations/1928300.xml",
    "https://lexfridman.com/feed/podcast/",
    "https://feeds.megaphone.fm/STU4418364045",
    "https://feeds.npr.org/510298/podcast.xml",
    "https://feeds.simplecast.com/qm_9xx0g",
    "https://feeds.simplecast.com/ohmVlJZQ",
    "https://rss.libsyn.com/shows/128607/destinations/2422538.xml",
    "https://feeds.megaphone.fm/ROOSTER4571910246",
    "https://feeds.megaphone.fm/the-bill-simmons-podcast",
    "https://feeds.simplecast.com/Sl5CSM3S",
    "https://feeds.npr.org/510318/podcast.xml",
    "https://rss.buzzsprout.com/1411126.rss",
    "https://feeds.megaphone.fm/GLT4787413333",
    "https://feeds.simplecast.com/dloY8UYJ",
    "https://feed.podbean.com/pwstreet/feed.xml",
    "https://feeds.megaphone.fm/the-big-picture",
    "https://feeds.megaphone.fm/the-rewatchables",
    "https://feeds.simplecast.com/4T39_jAj",
    "https://audioboom.com/channels/5166629.rss",
    "https://feeds.simplecast.com/UCwaTX1J",
    "https://feeds.megaphone.fm/BVDWV6444647327",
    "https://feeds.megaphone.fm/TBIEA9794787572",
    "https://feeds.megaphone.fm/carpool",
    "https://feeds.megaphone.fm/ZOELIMITED9301524082",
    "https://feeds.megaphone.fm/GLT6907573392",
    "https://rss.libsyn.com/shows/604590/destinations/5264190.xml",
    "https://feeds.megaphone.fm/thedoctorsfarmacy",
    "https://rss.amperwave.net/v2/feed/audacynetwork/unpaused",
    "https://rss.libsyn.com/shows/67940/destinations/278377.xml",
    "https://www.ximalaya.com/album/51076156.xml",

]
# Convert text into a lowercase, URL-friendly filesystem slug.
def slugify(text: str, max_len: int = 60) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (cleaned[:max_len] or "untitled").strip("_")

# Build a unique podcast folder name from its title and RSS URL.
def make_podcast_folder_name(podcast_title: str, rss_url: str) -> str:
    base_slug = slugify(podcast_title, max_len=45)
    url_hash = hashlib.md5(rss_url.encode("utf-8")).hexdigest()[:6]
    return f"{base_slug}_{url_hash}"

# Infer the appropriate audio file extension from MIME type or URL.
def guess_extension(audio_url: str, mime_type: str) -> str:
    mime = mime_type.lower()
    clean_url = audio_url.split("?")[0].lower()
    if "m4a" in mime or "mp4" in mime or clean_url.endswith(".m4a"):
        return ".m4a"
    if "wav" in mime or clean_url.endswith(".wav"):
        return ".wav"
    if "ogg" in mime or clean_url.endswith(".ogg"):
        return ".ogg"
    return ".mp3"
DOWNLOAD_ERRORS = (
    urllib.error.URLError,
    TimeoutError,
    OSError,
    http.client.IncompleteRead,
    http.client.HTTPException,
)

# Download URL content with retries and return it as bytes.
def fetch_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (PodcastSearch/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CONTEXT) as resp:
                return resp.read()
        except DOWNLOAD_ERRORS as exc:
            last_exc = exc
            print(f"    [retry {attempt}/{retries}] {exc}", flush=True)
            time.sleep(2 * attempt)
    raise last_exc or RuntimeError(f"Failed to fetch {url}")

# Download recent podcast episodes and save their metadata.
def download_podcast_episodes(
    rss_urls: list[str],
    audio_root: str = "audio",
    meta_path: str = "data/episodes_meta.json",
    limit_per_feed: int = 10,
    skip_existing: bool = True,
) -> list[dict]:
    root_dir = Path(audio_root)
    root_dir.mkdir(parents=True, exist_ok=True)
    meta_file = Path(meta_path)
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    existing_records: list[dict] = []
    if meta_file.exists():
        with open(meta_file, "r", encoding="utf-8") as f:
            existing_records = json.load(f)
    records_by_id: dict[str, dict] = {
        rec["episode_id"]: rec for rec in existing_records if "episode_id" in rec
    }
    for feed_idx, rss_url in enumerate(rss_urls, start=1):
        print(f"\n[feed {feed_idx}/{len(rss_urls)}] Fetching {rss_url}", flush=True)
        try:
            xml_bytes = fetch_bytes(rss_url, timeout=30)
            root = ET.fromstring(xml_bytes)
        except (urllib.error.URLError, ET.ParseError, TimeoutError, OSError) as exc:
            print(f"[warn] Skipping feed ({exc}): {rss_url}", flush=True)
            continue
        channel = root.find("channel")
        if channel is None:
            print(f"[warn] Skipping invalid feed (missing <channel>): {rss_url}", flush=True)
            continue
        podcast_title = (channel.findtext("title") or f"Podcast {feed_idx}").strip()
        podcast_folder = make_podcast_folder_name(podcast_title, rss_url)
        show_dir = root_dir / podcast_folder
        show_dir.mkdir(parents=True, exist_ok=True)
        items = channel.findall("item")[:limit_per_feed]
        for ep_idx, item in enumerate(items, start=1):
            enclosure = item.find("enclosure")
            if enclosure is None:
                continue
            audio_url = enclosure.attrib.get("url", "").strip()
            if not audio_url:
                continue
            episode_title = (item.findtext("title") or f"Episode {ep_idx}").strip()
            ep_slug = slugify(episode_title, max_len=55)
            ext = guess_extension(audio_url, enclosure.attrib.get("type", ""))
            episode_id = f"{podcast_folder}_ep{ep_idx:02d}_{ep_slug}"
            file_name = f"ep{ep_idx:02d}_{ep_slug}{ext}"
            dest_file = show_dir / file_name
            if skip_existing and dest_file.exists() and dest_file.stat().st_size > 0:
                print(f"  [skip] {podcast_folder}/{file_name}", flush=True)
            else:
                print(f"  [download] {episode_title} -> {podcast_folder}/{file_name}", flush=True)
                try:
                    audio_bytes = fetch_bytes(audio_url, timeout=180)
                    with open(dest_file, "wb") as f:
                        f.write(audio_bytes)
                    print(
                        f"  [ok] {dest_file.stat().st_size / (1024 * 1024):.1f} MB",
                        flush=True,
                    )
                except DOWNLOAD_ERRORS as exc:
                    print(f"  [error] {episode_title}: {exc}", flush=True)
                    continue
            duration = item.findtext(
                "itunes:duration", default="", namespaces=ITUNES_NS
            ).strip()
            records_by_id[episode_id] = {
                "episode_id": episode_id,
                "podcast_title": podcast_title,
                "podcast_folder": podcast_folder,
                "episode_title": episode_title,
                "audio_file": str(dest_file).replace("\\", "/"),
                "audio_url": audio_url,
                "duration": duration,
            }
            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump(list(records_by_id.values()), f, indent=2, ensure_ascii=False)
    all_records = list(records_by_id.values())
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)
    print(f"\nDone. Saved {len(all_records)} episode records to {meta_file}", flush=True)
    return all_records
if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    download_podcast_episodes(
        rss_urls=RSS_FEEDS,
        audio_root=str(here / "audio"),
        meta_path=str(here / "data" / "episodes_meta.json"),
        limit_per_feed=10,
        skip_existing=True,
    )