import html
import os
import re

import pandas as pd
from googleapiclient.errors import HttpError

from collector import yt  # reuse the authenticated YouTube client


def slug(brand):
    return re.sub(r"\W+", "_", brand.lower()).strip("_")


def fetch_multilingual(brand, query_suffix="review hindi", n_videos=10, per_video=100, tag=""):
    os.makedirs("data/raw", exist_ok=True)
    path = f"data/raw/youtube_multi_{slug(brand)}{'_' + tag if tag else ''}.csv"
    if os.path.exists(path):
        print("Loaded cached", path)
        return pd.read_csv(path)
    videos = yt.search().list(
        q=f"{brand} {query_suffix}", part="snippet", type="video",
        maxResults=n_videos, relevanceLanguage="hi", regionCode="IN",
        order="relevance").execute()["items"]
    rows = []
    for v in videos:
        vid = v["id"]["videoId"]
        title = html.unescape(v["snippet"]["title"])
        try:
            resp = yt.commentThreads().list(
                part="snippet", videoId=vid, maxResults=min(per_video, 100),
                order="relevance", textFormat="plainText").execute()
        except HttpError as e:
            print(f"Skipping {vid} (HTTP {e.resp.status})")
            continue
        for c in resp["items"]:
            s = c["snippet"]["topLevelComment"]["snippet"]
            rows.append({"brand": brand, "text": s["textDisplay"],
                         "likes": s["likeCount"], "video_title": title})
    df = pd.DataFrame(rows)
    df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[~df["text"].str.contains(r"https?://|www\.", regex=True, na=False)]
    df = df[df["text"].str.split().str.len() >= 4].drop_duplicates(subset="text")
    df.to_csv(path, index=False)
    print(f"Collected {len(df)} comments from {len(videos)} videos for {brand!r}")
    return df
