#!/usr/bin/env python3
"""YouTube Data API で各動画が「埋め込み再生を許可しているか」を調べ、data.json に em（1=可, 0=不可）を書き込む。

  export YT_API_KEY=...       # YouTube Data API v3 のキー
  python check_embeddable.py --data data.json --out data.json

videos.list（part=status）を 50 件ずつ呼ぶので、1,588 本で約 32 回（クォータ 32 単位）です。
画面では em=0 の動画は最初から別ウィンドウで再生し、em=1 の動画には「ここで再生できます」を表示します。
"""
import argparse, json, os, sys, time, urllib.parse, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data.json")
ap.add_argument("--out", default="data.json")
ap.add_argument("--key", default=os.environ.get("YT_API_KEY"))
a = ap.parse_args()
if not a.key:
    sys.exit("API キーがありません。--key か環境変数 YT_API_KEY で指定してください。")

D = json.load(open(a.data, encoding="utf-8"))
ids = [it["id"] for it in D["items"]]
st = {}
for i in range(0, len(ids), 50):
    q = urllib.parse.urlencode({"part": "status", "id": ",".join(ids[i:i + 50]), "key": a.key, "maxResults": 50})
    with urllib.request.urlopen("https://www.googleapis.com/youtube/v3/videos?" + q, timeout=30) as r:
        for v in json.load(r).get("items", []):
            s = v.get("status", {})
            st[v["id"]] = 1 if s.get("embeddable") and s.get("privacyStatus") == "public" else 0
    time.sleep(0.1)
n1 = 0
for it in D["items"]:
    it["em"] = st.get(it["id"], 0)          # 見つからない動画（削除・非公開）も 0
    n1 += it["em"]
json.dump(D, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"埋め込み可: {n1} / {len(ids)} 本（見つからない動画: {len(ids) - len(st)} 本） → {a.out}")
print("注意: 埋め込みが許可されていても、ファイルを直接開いた状態（file://）では再生できません。")
