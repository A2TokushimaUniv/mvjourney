#!/usr/bin/env python3
"""
推薦画面の鑑賞モード用: 動画ごとのコメント（Qwen ラベル付き）と、実際のコメント感情分布を JSON にまとめる。

  python make_comments_json.py --comments youtube_comments_filtered.csv --labels-dir labels_out \
      --labels-video labels_video.csv --per-video 40 --out comments.json

- 投稿者名は出力しない。URL と @ で始まる名前は [URL] [ユーザー名] に置き換える
- 動画ごとに、いいね数の多い順に最大 --per-video 件（内容と関係ない種類も含め、文字数 3〜140 字）
- 実際の分布は labels_video.csv の content_ 列（内容への反応・個人の思い出のコメントから集計した分布）
出力: {"emotions":[...], "types":[...], "videos": {videoId: {"q":[10 感情の実分布], "n":ラベル付きコメント数,
       "c":[[本文, 主感情, 副感情(-1=なし), 種類, いいね数], ...]}}}
"""
import argparse, glob, json, os, re, unicodedata
import pandas as pd

E = ["excitement", "nostalgia", "sadness", "healing", "emotional", "admiration", "neutral", "creepy", "anxiety", "mysterious"]
T = ["content_reaction", "personal_memory", "revisit_report", "referral", "milestone", "question_callout", "other_offtopic"]

ap = argparse.ArgumentParser()
ap.add_argument("--comments", required=True)
ap.add_argument("--labels-dir", required=True)
ap.add_argument("--labels-video", required=True)
ap.add_argument("--per-video", type=int, default=40)
ap.add_argument("--out", default="comments.json")
a = ap.parse_args()

c = pd.read_csv(a.comments, encoding="utf-8-sig", dtype={"videoId": str}, usecols=["videoId", "text", "likeCount"])
c["text"] = c["text"].fillna("").astype(str)
c = c[c["text"].str.strip() != ""].copy()
c["comment_idx"] = c.groupby("videoId").cumcount()          # label_comments.py と同じ通し番号

rows = []
d = a.labels_dir if os.path.basename(a.labels_dir.rstrip("/")) == "labels" else os.path.join(a.labels_dir, "labels")
for f in glob.glob(os.path.join(d, "*.jsonl")):
    vid = os.path.basename(f)[:-6]
    for line in open(f, encoding="utf-8"):
        try:
            o = json.loads(line)
        except Exception:
            continue
        rows.append((vid, o["comment_idx"], o.get("emotion"), o.get("emotion_secondary"), o.get("comment_type")))
lab = pd.DataFrame(rows, columns=["videoId", "comment_idx", "e1", "e2", "ty"])
m = c.merge(lab, on=["videoId", "comment_idx"], how="inner")
m = m[m["e1"].isin(E)]


def clean(s):
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"https?://\S+", "[URL]", s)
    s = re.sub(r"@[\w\-\.]+", "[ユーザー名]", s)
    return re.sub(r"\s+", " ", s).strip()


m["t"] = m["text"].map(clean)
m = m[m["t"].str.len().between(3, 140)].drop_duplicates(["videoId", "t"])
m["likeCount"] = pd.to_numeric(m["likeCount"], errors="coerce").fillna(0).astype(int)
m = m.sort_values(["videoId", "likeCount"], ascending=[True, False])

lv = pd.read_csv(a.labels_video, dtype={"videoId": str}).set_index("videoId")
out = {}
for vid, g in m.groupby("videoId"):
    g = g.head(a.per_video)
    rec = {"c": [[r.t, E.index(r.e1), E.index(r.e2) if r.e2 in E else -1, T.index(r.ty) if r.ty in T else 6, int(r.likeCount)]
                 for r in g.itertuples()]}
    if vid in lv.index:
        q = lv.loc[vid, ["content_" + e for e in E]].astype(float).fillna(0).tolist()
        s = sum(q)
        if s > 0:
            rec["q"] = [round(x / s, 4) for x in q]
        rec["n"] = int(lv.loc[vid, "n_labeled"]) if "n_labeled" in lv.columns else len(g)
    out[vid] = rec
json.dump({"emotions": E, "types": T, "videos": out}, open(a.out, "w", encoding="utf-8"),
          ensure_ascii=False, separators=(",", ":"))
print(f"{len(out)} 動画・{sum(len(v['c']) for v in out.values()):,} 件 → {a.out}（{os.path.getsize(a.out) // 1024} KB）")
