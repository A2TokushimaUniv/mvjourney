#!/usr/bin/env python3
"""index.html に data.json と comments.json を埋め込み、ダブルクリックで開ける単体 HTML を作る。

  python make_standalone.py --html index.html --data data.json --comments comments.json \
      --out emotion_rec_ui_standalone.html
（--comments を省くとコメント表示なしの版になります）
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--html", default="index.html")
ap.add_argument("--data", default="data.json")
ap.add_argument("--comments")
ap.add_argument("--out", default="emotion_rec_ui_standalone.html")
a = ap.parse_args()


def tag(i, path):
    blob = json.dumps(json.load(open(path, encoding="utf-8")), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return f'<script id="{i}" type="application/json">{blob}</script>\n'


src = open(a.html, encoding="utf-8").read()
ins = tag("data-json", a.data) + (tag("cm-json", a.comments) if a.comments else "")
assert "<script>\n{" in src
open(a.out, "w", encoding="utf-8").write(src.replace("<script>\n{", ins + "<script>\n{", 1))
print(f"→ {a.out}")
