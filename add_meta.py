#!/usr/bin/env python3
"""data.json の各動画に、地図のポップアップ用のメタ情報を足す。

  python add_meta.py --data data.json --videos youtube_data_fixed.csv --groups song_groups.csv \
      --visual visual_table.csv --audio recco_features.csv --out data.json

足す項目（m）: 動画の種類 / タイアップ / 映像のスタイル・場面・色・説明文（VLM）/ テンポなど（音響）/ 高評価数・コメント数
ジャンルの情報は手元のデータにないため、タイアップと動画の種類で代用している。
"""
import argparse, json, re
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data.json")
ap.add_argument("--videos", required=True)
ap.add_argument("--groups", required=True)
ap.add_argument("--visual", required=True)
ap.add_argument("--audio")
ap.add_argument("--out", default="data.json")
a = ap.parse_args()

D = json.load(open(a.data, encoding="utf-8"))
yt = pd.read_csv(a.videos, encoding="utf-8-sig", dtype={"videoId": str}).drop_duplicates("videoId").set_index("videoId")
gr = pd.read_csv(a.groups, encoding="utf-8-sig", dtype={"videoId": str}).drop_duplicates("videoId").set_index("videoId")
vt = pd.read_csv(a.visual, dtype={"videoId": str}).drop_duplicates("videoId").set_index("videoId")

AU = {}
if a.audio:
    r = pd.read_csv(a.audio)
    r = r[r["status"] == "found"]
    for _, x in r.iterrows():
        for v in str(x["video_ids"]).split("|"):
            AU[v] = x

KIND = {"official_mv": "公式MV", "live_footage": "ライブ映像", "lyric_video": "歌詞動画", "teaser": "ティザー・一部",
        "first_take": "THE FIRST TAKE", "dance_video": "ダンス動画", "anime_opening": "アニメ映像", "audio_only": "音源のみ",
        "reupload_full": "その他", "storyboard": "その他", "other": "その他"}
STYLE = {"live_action": "実写", "animation": "アニメ・イラスト", "mixed": "実写とアニメ", "lyric_video": "文字中心",
         "still_image": "静止画", "other": "その他"}
SCENE = {"city": "街", "nature": "自然", "sea_water": "海・水辺", "sky": "空", "indoor_room": "室内", "school": "学校",
         "stage_live": "ステージ", "studio": "スタジオ", "vehicle": "乗り物", "abstract_graphic": "抽象的な図形",
         "fantasy": "ファンタジー", "darkness": "暗闇"}
TIME = {"day": "昼", "evening": "夕方", "night": "夜"}
TIE = [("アニメ", r"アニメ|TVアニメ|anime|Anime|ANIME"), ("ドラマ", r"ドラマ|drama"), ("映画", r"映画|劇場版|Movie|movie"),
       ("CM", r"CM|ＣＭ|コマーシャル"), ("ゲーム", r"ゲーム|Game|game")]


def num(x):
    try:
        f = float(x)
        return None if f != f else f
    except Exception:
        return None


def argmax_group(row, prefix, names):
    best, bv = None, 0.5
    for k, lab in names.items():
        v = num(row.get(prefix + k))
        if v is not None and v > bv:
            best, bv = lab, v
    return best


n = 0
for it in D["items"]:
    vid, m = it["id"], {}
    if vid in gr.index:
        g = gr.loc[vid]
        m["k"] = KIND.get(str(g.get("visual_type")), "その他")
        if str(g.get("video_type")) == "live" and m["k"] == "その他":
            m["k"] = "ライブ映像"
    if vid in yt.index:
        y = yt.loc[vid]
        if not str(it.get("a") or "").strip():          # アーティスト名が空なら、チャンネル名で補う
            ch = re.sub(r"\s*(-\s*Topic|Official\s*(YouTube)?\s*Channel|公式チャンネル|Official|official|ch)\s*$", "", str(y.get("channelTitle", ""))).strip()
            if ch and ch != "nan":
                it["a"] = ch
        text = f"{y.get('title', '')} {y.get('description', '')}"
        tie = [lab for lab, pat in TIE if re.search(pat, str(text))]
        if "主題歌" in str(text) and not tie:
            tie = ["主題歌"]
        if tie:
            m["tie"] = tie
        for key, col in (("lk", "likeCount"), ("cc", "commentCount")):
            v = num(y.get(col))
            if v is not None:
                m[key] = int(v)
    if vid in vt.index:
        r = vt.loc[vid]
        st = argmax_group(r, "vlm_video_style_", STYLE)
        if st:
            m["st"] = st
        sc = [(lab, num(r.get("vlm_scene_" + k)) or 0) for k, lab in SCENE.items()]
        sc = [lab for lab, v in sorted(sc, key=lambda x: -x[1]) if v > 0.5][:3]
        if sc:
            m["sc"] = sc
        tm = argmax_group(r, "vlm_time_of_day_", TIME)
        if tm:
            m["tm"] = tm
        col = r.get("vlm_dominant_colors")
        if isinstance(col, str) and col.strip():
            m["col"] = col.split("|")[:3]
        d = r.get("vlm_description_ja")
        if isinstance(d, str) and d.strip():
            m["vd"] = d.strip()
    if vid in AU:
        x = AU[vid]
        au = {}
        for key, col, f in (("bpm", "tempo", 0), ("en", "energy", 2), ("va", "valence", 2), ("da", "danceability", 2),
                            ("ac", "acousticness", 2)):
            v = num(x.get(col))
            if v is not None:
                au[key] = round(v, f) if f else int(round(v))
        v = num(x.get("duration_ms"))
        if v:
            au["dur"] = int(v // 1000)
        if au:
            m["au"] = au
    if m:
        it["m"] = m
        n += 1

json.dump(D, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"メタ情報を付けた動画: {n} / {len(D['items'])} → {a.out}")
