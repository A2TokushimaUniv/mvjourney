#!/usr/bin/env python3
"""
推薦画面用: 全動画（コメントの有無を問わない）の感情分布を、投稿時点の情報から予測する。

- ラベルのある動画: アーティスト単位の GroupKFold による out-of-fold 予測（その動画のアーティストを学習に使っていない）
- ラベルのない動画（コメントなし）: ラベルのある全動画で学習したモデルで予測
- 情報が欠けているモダリティ: そのブロックの予測を学習データの平均分布で置き換える（予稿と同じ扱い）
- 統合: ブロックごとのリッジ回帰の予測を、非負最小二乗（NNLS）の重みで足し合わせる
  （重みは out-of-fold のブロック予測から一度だけ推定する。画面用の簡易版で、論文の数値には使わない）

出力: pred_all_videos.csv（videoId, 10 感情, n_blocks, blocks）
"""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

EMO = ["excitement", "nostalgia", "sadness", "healing", "emotional",
       "admiration", "neutral", "creepy", "anxiety", "mysterious"]
ALPHAS = np.logspace(-1, 4, 11)
AF = ["acousticness", "danceability", "energy", "instrumentalness", "liveness", "loudness", "speechiness", "tempo", "valence"]

ap = argparse.ArgumentParser()
for k in ["labels", "visual", "videos", "groups", "emb", "wrime", "lyrics", "audio"]:
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--out", default="pred_all_videos.csv")
a = ap.parse_args()

yt = pd.read_csv(a.videos, dtype={"videoId": str}).drop_duplicates("videoId").set_index("videoId")
vids = yt.index.to_numpy()
n = len(vids)
lab = pd.read_csv(a.labels, dtype={"videoId": str}).set_index("videoId")
Yall = lab.reindex(vids)[["content_" + e for e in EMO]].to_numpy(float)
has_y = ~np.isnan(Yall).any(1) & (np.nan_to_num(Yall).sum(1) > 0)
Y = np.nan_to_num(Yall); Y[has_y] /= Y[has_y].sum(1, keepdims=True)
grp = pd.read_csv(a.groups, dtype={"videoId": str}).drop_duplicates("videoId").set_index("videoId").reindex(vids)
artist = grp["artist"].fillna(yt["channelId"]).fillna("NA").to_numpy()

# ---- ブロック（X, 利用できるかのマスク） ----
B = {}
B["title"] = (yt["title"].fillna("").to_numpy(), np.ones(n, bool))
z = np.load(a.emb, allow_pickle=False)
pos = {v: i for i, v in enumerate(z["video_ids"])}
ok = np.array([v in pos for v in vids])
idx = np.array([pos.get(v, 0) for v in vids])
B["thumb"] = (np.hstack([z["clip_thumb"][idx], z["siglip_thumb"][idx]]), ok)
B["frames"] = (np.hstack([z["clip_frames_mean"][idx], z["siglip_frames_mean"][idx]]), ok)
B["desc"] = (np.hstack([z["gemini_desc_emb"][idx], z["vlm_desc_emb"][idx]]), ok)
vt = pd.read_csv(a.visual)
vt = vt[vt.videoId != "#NAME?"].drop_duplicates("videoId").set_index("videoId")
okv = np.array([v in vt.index and pd.notna(vt.loc[v, "gem_model"]) for v in vids])
num = [c for c in vt.columns if c.startswith(("gem_", "vlm_", "zs_")) and vt[c].dtype != object and not c.endswith(("_hash", "_model"))]
B["vlmattr"] = (vt.reindex(vids)[num].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float), okv)
w = pd.read_csv(a.wrime, encoding="utf-8-sig").drop_duplicates("videoId").set_index("videoId").reindex(vids)
l = pd.read_csv(a.lyrics, encoding="utf-8-sig").drop_duplicates("videoId").set_index("videoId").reindex(vids)
L = np.hstack([w[[c for c in w.columns if c.startswith("wrime_") and c != "wrime_n_units"]].to_numpy(float),
               l[[c for c in l.columns if c.startswith(("lemo_", "ltheme_"))]].to_numpy(float)])
B["lyrics"] = (np.nan_to_num(L), ~np.isnan(L).any(1))
r = pd.read_csv(a.audio); r = r[r.status == "found"]
rows = {v: row for _, row in r.iterrows() for v in str(row.video_ids).split("|")}
A = np.array([[rows[v][f] if v in rows else np.nan for f in AF] for v in vids], float)
B["audio"] = (np.nan_to_num(A), ~np.isnan(A).any(1))
names = list(B)
print("利用できる動画数:", {k: int(B[k][1].sum()) for k in names}, " ラベルあり:", int(has_y.sum()), "/", n)


def fit_predict(name, tr, te):
    """tr（ラベルあり・ブロックあり）で学習し、te を予測。te のうちブロックがない行は学習平均"""
    X, m = B[name]
    trb = tr[m[tr]]
    out = np.tile(Y[tr].mean(0), (len(te), 1))
    teb = te[m[te]]
    if len(trb) < 30 or len(teb) == 0:
        return out
    if name == "title":
        tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        T = tf.fit_transform(X[trb])
        svd = TruncatedSVD(min(256, T.shape[1] - 1), random_state=0)
        Xa, Xb = svd.fit_transform(T), svd.transform(tf.transform(X[teb]))
    else:
        Xa, Xb = np.nan_to_num(X[trb].astype(float)), np.nan_to_num(X[teb].astype(float))
    sc = StandardScaler().fit(Xa)
    mdl = RidgeCV(alphas=ALPHAS).fit(np.nan_to_num(sc.transform(Xa)), Y[trb])
    out[np.isin(te, teb)] = mdl.predict(np.nan_to_num(sc.transform(Xb)))
    return out


L_idx = np.where(has_y)[0]
U_idx = np.where(~has_y)[0]
# 1) ラベルあり: アーティスト単位の out-of-fold ブロック予測
OOF = {k: np.zeros((n, len(EMO))) for k in names}
MEAN = np.zeros((n, len(EMO)))
for tr_i, te_i in GroupKFold(5).split(L_idx, groups=artist[L_idx]):
    tr, te = L_idx[tr_i], L_idx[te_i]
    MEAN[te] = Y[tr].mean(0)
    for k in names:
        OOF[k][te] = fit_predict(k, tr, te)
# 2) スタッキングの重み（感情ごとの NNLS、各ブロック＋平均分布）
Wt = np.zeros((len(EMO), len(names) + 1))
for j in range(len(EMO)):
    Xs = np.column_stack([OOF[k][L_idx, j] for k in names] + [MEAN[L_idx, j]])
    Wt[j], _ = nnls(Xs, Y[L_idx, j])
print("スタッキングの重み（感情の平均）:", dict(zip(names + ["mean"], Wt.mean(0).round(3))))


def combine(blockP, meanP):
    P = np.stack([sum(Wt[j, b] * blockP[k][:, j] for b, k in enumerate(names)) + Wt[j, -1] * meanP[:, j]
                  for j in range(len(EMO))], 1)
    P = P.clip(1e-4)
    return P / P.sum(1, keepdims=True)


P = np.zeros((n, len(EMO)))
P[L_idx] = combine({k: OOF[k][L_idx] for k in names}, MEAN[L_idx])
# 3) ラベルなし: ラベルのある全動画で学習して予測
if len(U_idx):
    blk = {k: fit_predict(k, L_idx, U_idx) for k in names}
    P[U_idx] = combine(blk, np.tile(Y[L_idx].mean(0), (len(U_idx), 1)))
js = lambda p, q: 0.5 * (p * np.log(p / ((p + q) / 2))).sum(1) + 0.5 * (q * np.log(q / ((p + q) / 2))).sum(1)
Yl = Y[L_idx].clip(1e-9); Yl /= Yl.sum(1, keepdims=True)
print(f"ラベルあり動画の JS ダイバージェンス（OOF）: 予測 {js(P[L_idx], Yl).mean():.4f} / 平均分布 {js(MEAN[L_idx].clip(1e-9), Yl).mean():.4f}")
avail = np.column_stack([B[k][1] for k in names])
df = pd.DataFrame(P, columns=EMO)
df.insert(0, "videoId", vids)
df["has_label"] = has_y.astype(int)
df["n_blocks"] = avail.sum(1)
df["blocks"] = ["|".join(k for k, ok in zip(names, r) if ok) for r in avail]
df.to_csv(a.out, index=False)
print(f"{n} 本 → {a.out}（ラベルなし {len(U_idx)} 本を含む）")
