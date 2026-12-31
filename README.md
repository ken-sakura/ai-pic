# Image Generation Toolkit (完全ローカルモデル参照版)

Stable Diffusion 1.5 (**DreamShaper 8** + SD-VAE) を用いた、**完全ローカル・オフライン完結型の単一画像生成ツールキット**です。

推論スクリプトは外部ネットワークへの通信を遮断したオフラインモードで動作し、ローカルにダウンロードされたキャッシュモデルのみを参照します。  
1枚の画像を「設計書」のようにセクション分けして記述できる **`configs/task.json`** を読み込み、コマンドライン引数なしでそのまま実行できます。

---

## 📁 ディレクトリ構成

```text
.
├── configs/                   # 画像生成設定ファイル (JSON)
│   └── task.json              # 1枚生成用の設計・実行設定ファイル
├── outputs/                   # 生成画像の出力先ディレクトリ (.gitkeep)
├── generate.py                # メイン画像生成スクリプト (単一画像生成・引数なし・オフライン実行)
├── download_models.py         # モデル事前ダウンロード＆キャッシュ検証スクリプト
├── requirements.txt           # Python依存パッケージ一覧
├── .gitignore                 # Git管理除外設定
└── README.md                  # 本ドキュメント
```

---

## 🚀 セットアップ手順

### 1. 仮想環境の作成と有効化

```bash
# 仮想環境の作成
python3 -m venv .ve

# 仮想環境の有効化
source .ve/bin/activate

# 依存パッケージのインストール
pip install -r requirements.txt
```

---

## 📥 モデルの事前ダウンロード（重要）

本ツールキットの生成スクリプト（`generate.py`）は、セキュリティと再現性のため **完全オフラインモード** (`HF_HUB_OFFLINE=1`, `local_files_only=True`) で動作します。  
**初回の画像生成前に、必ずローカルへモデルをダウンロードしてください。**

### 方法 A: 付属のダウンロードスクリプトを使用（推奨）

付属の `download_models.py` を実行すると、必要なモデルと VAE を Hugging Face Hub から取得し、ローカルキャッシュに保存・検証します。

```bash
python download_models.py
```

- **デフォルトのダウンロード対象**:
  - ベースモデル: `Lykon/dreamshaper-8`
  - VAE: `stabilityai/sd-vae-ft-mse`
- 必要なファイルのみを効率的にダウンロードするため、無駄なストレージを消費しません。

### 方法 B: `huggingface-cli` コマンドで個別にダウンロード

```bash
# DreamShaper 8 モデルのダウンロード
huggingface-cli download Lykon/dreamshaper-8

# SD-VAE のダウンロード
huggingface-cli download stabilityai/sd-vae-ft-mse
```

### 📂 モデルの保存場所とオフラインマシンへの移行

- ダウンロードされたモデルは、ユーザーディレクトリのキャッシュに格納されます。
  - **保存先パス**: `~/.cache/huggingface/hub/`
    - `models--Lykon--dreamshaper-8/`
    - `models--stabilityai--sd-vae-ft-mse/`
- **完全スタンドアロン環境へ移行する場合**:  
  上記フォルダをアーカイブ（zip/tar）して移行先マシンの `~/.cache/huggingface/hub/` に展開するだけで、インターネット接続のない環境でも動作します。

---

## 🎨 使い方

### 画像生成 (`generate.py`)

`configs/task.json` を編集し、引数なしでスクリプトを実行するだけで 1 枚の画像を生成します。  
Euler a (Euler Ancestral) サンプラーを採用し、構図とディテールに優れたイラストを高速生成します。

```bash
python generate.py
```

- 実行設定・出力先・デバイス・モデル指定・プロンプト設計はすべて **`configs/task.json`** で管理します。
- コマンドライン引数は不要（受け付けない仕様）です。
- 実行時に最終合成された Positive / Negative プロンプト全文および使用シード値がコンソールに表示されるため、設計書の内容が意図通り解釈されているかすぐ確認できます。

---

## ⚙️ 設定ファイル (`configs/task.json`) の仕様

`configs/task.json` は人間が「絵の設計書」のように読み書きしやすいよう、**`runtime`（実行・出力設定）**、**`generation`（生成パラメータ）**、**`design`（絵の設計書）** の 3 ブロックで構成します。

```json
{
  "_note": "1枚単位の画像生成用設計ファイル。design 配下のセクションは自由に構成できます。",
  "runtime": {
    "device": "auto",
    "output_dir": "outputs",
    "output_file": "knight_pose01_peace_seed7001.png",
    "model_id": "Lykon/dreamshaper-8",
    "vae_id": "stabilityai/sd-vae-ft-mse"
  },
  "generation": {
    "width": 512,
    "height": 912,
    "steps": 28,
    "guidance_scale": 8.0,
    "seed": 7001
  },
  "design": {
    "quality": {
      "positive": [
        "masterpiece, best quality",
        "(anatomically correct human anatomy:1.2)"
      ],
      "negative": [
        "((bad anatomy, deformed, mutated, malformed:1.4))",
        "blurry, low quality"
      ]
    },
    "character": {
      "subject": "1girl, battle-hardened female knight, waist-up composition",
      "face_and_hair": [
        "thin eyebrows, red bob hair, messy hair",
        "(clear pretty face, clean aesthetic:1.2)"
      ],
      "negative": [
        "shiny pristine armor"
      ]
    },
    "background": {
      "scene": [
        "ruined gothic cathedral interior",
        "cold moonlight, sharp focus, 8k"
      ],
      "negative": [
        "bright daylight, colorful background"
      ]
    },
    "pose_and_expression": {
      "action": "(double peace sign pose, v sign with both hands:1.15)",
      "expression": "(cheerful bright open-mouth smile, big happy grin:1.2)"
    }
  }
}
```

### 各セクションの説明

#### 1. `runtime`（実行・出力・モデル設定）
| キー | デフォルト | 説明 |
| :--- | :--- | :--- |
| `device` | `"auto"` | 実行デバイス (`"auto"`, `"cuda"`, `"cpu"` のいずれか) |
| `output_dir` | `"outputs"` | 画像の保存先ディレクトリ（相対パスはプロジェクトルート基準） |
| `output_file` | `null` | 保存ファイル名。省略または `null` の場合は `image_seed<実シード>.png` で保存 |
| `model_id` | `"Lykon/dreamshaper-8"` | 使用するローカルキャッシュ済みベースモデル ID |
| `vae_id` | `"stabilityai/sd-vae-ft-mse"` | 使用する VAE モデル ID（`null` でモデル内蔵 VAE を使用） |

#### 2. `generation`（画像生成パラメータ）
| キー | デフォルト | 説明 |
| :--- | :--- | :--- |
| `width` | `512` | 出力画像の幅（正の整数） |
| `height` | `912` | 出力画像の高さ（正の整数） |
| `steps` | `28` | 推論ステップ数（正の整数） |
| `guidance_scale` | `8.0` | CFG スケール（0 以上の数値） |
| `seed` | `-1` | 乱数シード。`-1` または `null` でランダムシードを発番し、実行ログに実シードを表示 |

#### 3. `design`（自由に構成できる「絵の設計書」）
`design` 配下はスクリプトを修正せずに人間が自由にセクションを設計・整理できます。

- **セクション名・階層は自由**: `quality`, `character`, `background`, `pose_and_expression` に限らず、`camera`, `lighting`, `effects`, `accessories` など好きなセクションを追加・並べ替えできます。JSON に記述した上から順のままプロンプトへ結合されます。
- **文字列でも配列でも記述可能**: 短い指定は文字列、長い指定や要素を分けたい箇所は文字列配列で改行して記述できます（実行時に自動で `, ` 結合されます）。
- **ネガティブプロンプトの自動振り分け**: キー名が `"negative"`、`"negative_*"`、または `"*_negative"` の項目（およびその配下）は自動的にネガティブプロンプトへ収集されます。
- **人間用のメモ・注釈**: `_` で始まるキー（例: `"_note"`, `"_comment"`）はパーサーが無視するため、設計書上のメモや見出しとして自由に残せます。

> **簡易フラット形式について**  
> ちょっとしたテスト用に、`design` を使わずトップレベルに `"prompt"` と `"negative_prompt"` を直接記述した単一オブジェクト形式にも対応しています。

---

## 🔧 ハードウェア要件と動作仕様

- **GPU (NVIDIA CUDA)**:
  - `runtime.device` が `"auto"` で CUDA が検出された場合、自動的に `cuda` デバイスおよび `torch.float16`（半精度）で動作します。VRAM 4GB〜8GB 程度で快適に動作します。
- **CPU 環境**:
  - CUDA がない場合、自動的に `cpu` デバイスおよび `torch.float32` で安全にフォールバックします。
  - Attention Slicing が標準有効化されているため、省メモリ環境でも OOM（メモリ不足）を起こさず安定して完走します。
- **メモリ管理**:
  - 生成完了後にガベージコレクション (`gc.collect`) および CUDA キャッシュ解放 (`torch.cuda.empty_cache`) を自動実行します。

---

## 📄 ライセンス
本リポジトリのスクリプトコードは MIT ライセンスです。  
※ 生成モデル（DreamShaper 8 等）および生成物の取り扱いについては、各モデルのライセンス（CreativeML Open RAIL-M 等）に準拠してください。
