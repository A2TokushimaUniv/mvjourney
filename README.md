# 感情で探す楽曲動画（推薦画面の試作）

## 開き方
- **ダブルクリックで開く場合**: `emotion_rec_ui_standalone.html` を開く（データを埋め込んだ版。これ 1 つで動く）
- **サーバに置く場合**（GitHub Pages・研究室サーバ）: `index.html` と `data.json` を同じフォルダに置く
  手元で試すなら、このフォルダで `python -m http.server 8000` を実行し、http://localhost:8000/ を開く

`index.html` をダブルクリックで開くと、ブラウザの制限で `data.json` を読めないため動きません。

## データの作り直し
python make_ui_data.py --pred <予測CSV> --videos youtube_data_fixed.csv --groups song_groups.csv \
    --out data.json --html index.html
（build_rec_db.py の rec_db.csv を使う場合は --pred rec_db.csv --prefix pred_<手法>_ ）
`data.json` と `emotion_rec_ui_standalone.html` の両方が更新されます。

## 全動画（1,588 本）の予測
`predict_all_videos.py` で、コメントのない動画も含めた全動画の感情分布を予測し、`pred_all_videos.csv` に書き出す。
python predict_all_videos.py --labels labels_video.csv --visual visual_table.csv --videos youtube_data_fixed.csv \
    --groups song_groups.csv --emb visual_embeddings.npz --wrime wrime_all.csv --lyrics lyrics_emotions_all.csv \
    --audio recco_features.csv
python make_ui_data.py --pred pred_all_videos.csv --videos youtube_data_fixed.csv --groups song_groups.csv \
    --out data.json --html index.html
- コメントのある動画: アーティスト単位の交差検証による予測。コメントのない動画: 全体で学習したモデルの予測
- 映像の特徴量がない動画（324 本）は、タイトル・歌詞・音のみから予測（足りない種類は平均の分布で補う）
- 画面用の簡易版（スタッキングの重みを交差検証予測から一度だけ推定）。論文の数値には使わない


## 鑑賞画面・コメント表示（v4 で追加）
- 上部の「探す／鑑賞」で画面を切り替えます。おすすめの「ここで鑑賞」を押すと、YouTube の埋め込みプレーヤーで再生し、終わると次のおすすめへ進みます。
- 鑑賞画面には「予測された感情（コメントの付く前の情報から）」と、コメントが既にある動画では「実際のコメントの感情」をドーナツグラフで並べ、予測と実際の JSD を表示します。円の部分を押すと、その感情のコメントだけを表示します。
- 左の「聴きたい感情から」で、感情を 1〜3 つ選んで探せます（ピックアップコメント付き）。
- コメントのデータを作る:
  python make_comments_json.py --comments youtube_comments_filtered.csv --labels-dir labels_out \
      --labels-video labels_video.csv --per-video 16 --out comments.json
  （投稿者名は出力せず、URL と @名前 は伏字。動画ごとにいいねの多い順 16 件）
- 単体 HTML を作る: python make_standalone.py --comments comments.json
- 注意: YouTube はファイルを直接開いた場合（file://）の埋め込み再生を拒否することがあります。再生まで試すときは
  python -m http.server 8000 で起動して http://localhost:8000/ を開くか、GitHub Pages などに置いてください。


## v5 の追加（見た目・探索・メタ情報・再生）
- 地図の点にのせると、サムネイル・投稿年・再生回数・動画の種類・タイアップ・映像のスタイル・上位の感情・映像の説明（VLM）を表示し、感じ方の近い 5 本を点線で結びます。押すと詳しい情報（映像の色・場面・テンポなど）と「近い動画」が出ます。
- 「点の色」で、感情／投稿年／動画の種類／タイアップ／映像のスタイルを切り替えられます。凡例を押すとその種類だけを強調します。
- 「おまかせワープ」でまだ見ていない動画へ飛びます。見た動画は白い輪で表示し、上部に探検した数を出します。
- 探し方に「感情の旅」（出発と到着の感情を選ぶと、気分が少しずつ移り変わるプレイリスト）を追加しました。
- メタ情報を足す: python add_meta.py --data data.json --videos youtube_data_fixed.csv --groups song_groups.csv \
      --visual visual_table.csv --audio recco_features.csv --out data.json
  （ジャンルは手元のデータにないため、タイアップと動画の種類で代用しています。アーティスト名が空の 36 本はチャンネル名で補っています）
- 再生: 埋め込みを許可していない動画は、別ウィンドウ（同じウィンドウを使い回し）で再生します。どの動画が埋め込み可能かは
  check_embeddable.py（YouTube Data API）で事前に調べられます。
