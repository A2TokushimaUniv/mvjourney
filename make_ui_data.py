#!/usr/bin/env python3
"""
推薦画面（index.html）用の data.json を作る。

  python make_ui_data.py --pred preds/pred_stack_all_artist.csv \
      --videos youtube_data_fixed.csv --groups song_groups.csv --out data.json

--pred は videoId と 10 感情の列を持つ CSV（予測した感情分布）。
build_rec_db.py の rec_db.csv を使う場合は --pred rec_db.csv --prefix pred_<手法>_ を指定する
（列名が pred_<手法>_excitement などの形式のため）。

地図の位置: 各感情を感情の円環モデル（Russell）の座標に置き（build_rec_db.py の COORDS と同じ）、
動画ごとに「平均より強い感情」の重み（z 得点の正の部分の 1.5 乗）で座標を平均する。
"""
import argparse, json, re, unicodedata
import numpy as np, pandas as pd

E = ["excitement", "nostalgia", "sadness", "healing", "emotional", "admiration", "neutral", "creepy", "anxiety", "mysterious"]
COORDS = {"excitement": (0.7, 0.8), "nostalgia": (0.3, -0.4), "sadness": (-0.7, -0.5), "healing": (0.6, -0.7),
          "emotional": (0.5, 0.4), "admiration": (0.6, 0.3), "neutral": (0.0, 0.0), "creepy": (-0.6, 0.4),
          "anxiety": (-0.6, 0.7), "mysterious": (-0.1, 0.1)}

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True); ap.add_argument("--prefix", default="")
ap.add_argument("--videos", required=True); ap.add_argument("--groups", required=True)
ap.add_argument("--out", default="data.json")
ap.add_argument("--html", help="index.html を指定すると、データを埋め込んだ単体の HTML（*_standalone.html）も作る")
a = ap.parse_args()
p = pd.read_csv(a.pred, dtype={"videoId": str}).rename(columns={a.prefix + e: e for e in E})
extra = [c for c in ["has_label", "blocks"] if c in p]
p = p[["videoId"] + E + extra]
v = pd.read_csv(a.videos, dtype={"videoId": str})
g = pd.read_csv(a.groups, dtype={"videoId": str})
d = (p.merge(v[["videoId", "title", "channelTitle", "datetime", "viewCount"]], on="videoId", how="left")
      .merge(g[["videoId", "artist", "song_group_id"]], on="videoId", how="left")
      .drop_duplicates("videoId").reset_index(drop=True))
P = d[E].clip(lower=1e-6).to_numpy(); P = P / P.sum(1, keepdims=True)
mu, sd = P.mean(0), P.std(0); Z = (P - mu) / sd
W = np.clip(Z, 0, None) ** 1.5; C = np.array([COORDS[e] for e in E])
xy = (W @ C) / np.clip(W.sum(1, keepdims=True), 1e-9, None)

def artist(r):
    s = r.artist if isinstance(r.artist, str) and r.artist.strip() else str(r.channelTitle)
    return re.sub(r"(?i)\s*(official|channel|vevo|公式).*$", "", unicodedata.normalize("NFKC", s)).strip()[:40]

items = [{"id": r.videoId, "t": unicodedata.normalize("NFKC", str(r.title))[:90], "a": artist(r),
          "y": int(str(r.datetime)[:4]) if isinstance(r.datetime, str) else None,
          "v": int(r.viewCount) if pd.notna(r.viewCount) else 0,
          "s": str(r.song_group_id) if pd.notna(r.song_group_id) else "",
          "p": [round(float(x), 4) for x in P[i]], "x": round(float(xy[i, 0]), 3), "yy": round(float(xy[i, 1]), 3),
          **({"c": int(r.has_label)} if "has_label" in d else {}),
          **({"vis": int("thumb" in str(r.blocks))} if "blocks" in d else {})}
         for i, r in d.iterrows()]
meta = {"emotions": E, "mean": [round(float(x), 5) for x in mu], "sd": [round(float(x), 5) for x in sd], "coords": COORDS}
json.dump({"meta": meta, "items": items}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"{len(items)} 本 → {a.out}")
if a.html:
    import os
    src = open(a.html, encoding="utf-8").read()
    blob = json.dumps({"meta": meta, "items": items}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    tag = '<script id="data-json" type="application/json">' + blob + "</script>\n"
    out = os.path.join(os.path.dirname(os.path.abspath(a.html)), "emotion_rec_ui_standalone.html")
    open(out, "w", encoding="utf-8").write(src.replace("<script>\n{", tag + "<script>\n{", 1))
    print(f"データ埋め込み版 → {out}（ダブルクリックで開けます）")
