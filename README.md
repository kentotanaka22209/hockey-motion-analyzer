> **移行のお知らせ**
> このリポジトリは統合モノレポ **[HockeyMotion](https://github.com/kentotanaka22209/HockeyMotion)** へ移行しました。
> 本リポジトリおよび旧URLは当面残りますが、今後の更新・issue・新規利用はすべて **[HockeyMotion](https://github.com/kentotanaka22209/HockeyMotion)** をご利用ください（Web PWA: [kentotanaka22209.github.io/HockeyMotion](https://kentotanaka22209.github.io/HockeyMotion/) / iOS `.ipa`: GitHub Releases / 1セルColab同梱）。

# Hockey & Inline Motion Analyzer

氷上アイスホッケーおよびオフアイス（インラインスケート）の練習動画から、**骨格33点・スティック・パックの動きを自動抽出し、プロのお手本と視覚的・定量的に比較分析する**完全無料アプリケーションです。

- **比較ビューア（いつでもアクセス可能・PC/iPad対応）**: https://kentotanaka22209.github.io/hockey-motion-analyzer/
- **自分の動画を解析（Google Colab 無料 T4 GPU）**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kentotanaka22209/hockey-motion-analyzer/blob/main/notebooks/01_analyze_clip.ipynb)
- **プロお手本テンプレートを作成（Google Colab）**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kentotanaka22209/hockey-motion-analyzer/blob/main/notebooks/02_build_pro_template.ipynb)

---

## 特長

1. **完全無料・サーバー不要**: 重いAI推論は Google Colab 無料枠（T4 GPU）、閲覧比較はビルド不要の単体HTML（[`viewer/index.html`](viewer/index.html)）に完全分離。
2. **氷上／オフアイス両対応**: 骨盤中心原点化＋体幹長スケーリングにより、防具の厚い氷上プロと軽装インラインをそのまま重ねて比較可能。さらに CoTracker3 点追跡により、氷上パック・グリーンビスケット・ボールのいずれでも再学習なしで追跡できます。
3. **Colab 90分切断に強いキャッシュ再開設計**: Step 1（クロップ）→ Step 2（骨格）→ Step 3（スティック＆パック追跡）ごとに中間JSONを Google Drive へ自動保存し、再実行時はキャッシュから再開します。
4. **DTW時間同期 & ルールベース自動診断**: 種目別YAMLルール（`configs/*.yaml`）に基づき、膝屈曲角・上体前傾・重心上下動・左右対称性・エッジ角・ルックアップ率・ハンドスペース・コントロールゾーン幅・切り返しテンポ（Hz）を定量診断。ビューア上でクリックすると該当フレームへ即ジャンプします。

---

## ディレクトリ構成

```text
hockey-motion-analyzer/
├── notebooks/
│   ├── 01_analyze_clip.ipynb       # 自分の動画解析メインノートブック
│   └── 02_build_pro_template.ipynb # プロ動画からお手本JSON作成ノートブック
├── src/
│   ├── io_utils.py                 # 動画トリミング・Driveステップキャッシュ管理
│   ├── cropper.py                  # YOLOv8nによる対象スケーター追尾クロップ (EMA平滑化)
│   ├── pose_tracker.py             # MediaPipe (33点) / RTMPose WholeBody + Kalman平滑化
│   ├── point_tracker.py            # CoTracker3によるスティック＆パック5点追跡
│   ├── normalizer.py               # 骨盤原点化・体幹長スケーリング・左右反転
│   ├── comparator.py               # DTW時間同期・YAMLルール差分診断
│   ├── pipeline.py                 # 全ステップ統合オーケストレーター
│   └── metrics/
│       ├── skating.py              # スケーティング5指標
│       └── stickhandling.py        # ハンドリング4指標
├── configs/
│   ├── forward_stride.yaml         # フォワードストライド評価ルール
│   ├── crossover.yaml              # クロスオーバー評価ルール
│   └── stickhandling.yaml          # スティックハンドリング評価ルール
├── templates/pro/                  # プロお手本JSONプリセット（3種目）
├── sample_data/                    # 動作確認用サンプル解析JSON
├── tests/                          # pytest ユニットテスト
└── viewer/
    └── index.html                  # 単体HTML/CSS/JS比較ビューア（オフライン動作・デモ内蔵）
```

---

## クイックスタート

### 1. まずはブラウザですぐ試す
1. [比較ビューア](https://kentotanaka22209.github.io/hockey-motion-analyzer/) を開く（内蔵デモデータですぐに Overlay / Side-by-Side / 時系列グラフ / 差分ジャンプを試せます）。
2. 右上の **「オフライン保存」** から単体HTMLをダウンロードすれば、リンクや屋外練習場でネット接続なしでも使えます。

### 2. 自分の練習動画を解析する（Google Colab 無料版）
1. iPhone（60〜120fps）で10〜20秒の動画を撮影し、Google Drive の `hockey-motion-analyzer/workspace/inputs/my_clips/` へアップロード。
2. [01_analyze_clip.ipynb を Colab で開く](https://colab.research.google.com/github/kentotanaka22209/hockey-motion-analyzer/blob/main/notebooks/01_analyze_clip.ipynb) → ランタイムを **T4 GPU** に変更。
3. セルを上から実行し、1フレーム目でスケーターIDとスティック＆パック最大5点をクリック指定。
4. 出力された `*_analysis.json` と元動画を比較ビューアにドラッグ＆ドロップして確認。

---

## 撮影ガイドライン

- **フレームレート**: 60fps以上（iPhoneのスロー120fps推奨）
- **撮影アングル**:
  - **横（サジタル面）**: フォワードストライド（膝角・上体前傾・伸展）
  - **正面／背面（フロンタル面）**: スティックハンドリング・ルックアップ・エッジワーク・クロスオーバー
- **環境**: 屋外インラインでは強い逆光・濃い影を避け、三脚や地面置きでカメラを固定
- **クリップ長**: 1動作あたり10〜20秒（720p〜1080p）

---

## 開発・テスト

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy PyYAML pytest
.venv/bin/pytest -v
```
