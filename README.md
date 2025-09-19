# ローカルマルチモーダルRAGをつくる

```mermaid
flowchart TD;

subgraph Create Vector DB;
  PDFデータ --> unstructured;
  unstructured -->|text| id4[embedding];
  unstructured -->|image| id1["VLM (mistral-small3.2)"];
  id1["VLM (mistral-small3.2)"] -->|summarized text| id4["embedding (bge-m3)"];
  id4["embedding (bge-m3)"] --> id2["Vector DB (Chroma)"];
  end

subgraph RAG;
  id0["input message"] --> id5[embedding];
  id5["embedding (bge-m3)"] -->|search| id2["Vector DB (Chroma)"];
  id2["Vector DB (Chroma)"] -->|answer chunk| id3["LLM (gpt-oss)"];
  id3["LLM (gpt-oss)"] --> answer;
  end
```

## ディレクトリ構成
```
.
├── data  // 解析したいPDFファイルを配置する
    └── .gitkeep
├── database  // ベクトルデータベースが作成される
    └── .gitkeep
├── pyproject.toml
├── README.md
├── src
    ├── .env.example  // .envファイルのコピー元
    ├── 01_demo.py  // ベクトルDBの構築で使用する
    ├── 02_demo.py  // RAGの動作時に使用する
    ├── create_vector_db.py  // ベクトルDBを構築する
    ├── rag.py  // RAGを実行する
    └── settings.py  // 環境変数を取得する
└── uv.lock
```

## 環境構築

### 開発環境
```
MacOS == 15.6.1
チップ == Apple M4
メモリ == 24GB
```
※メモリ16GBだと、`gpt-oss-20b`や`mistral-small3.2:24b`の動作が厳しい..。

### バージョン
```
uv == 0.8.17
Python == 3.11.11
```

### LLM一覧
```
LLM（回答生成用）:  gpt-oss:20b
VLM（画像要約用）:  mistral-small3.2:24b
LLM（ベクトル化用）: bge-m3:567m
```
※トータルで約30GBのストレージが必要

### Python構築手順
今回は`uv`を使って、Pythonの実行環境を構築する。

#### すでにある環境を再現する場合（こっちを推奨）
1. `pyproject.toml`があるディレクトリに移動する（=今回はディレクトリのTOP）
2. `$ uv sync`
    * `pyproject.toml`と`uv.lock`の2つのファイルを使って環境構築する

#### 1からやる場合
1. `$ brew install uv`
    * すでに`uv`をインストール済みの場合は不要
2. `$ uv init [プロジェクト名]`
    * [プロジェクト名]のディレクトリが作成される
3. `$ cd [プロジェクト名]`
4. `$ uv venv --python 3.11.11`
    * 今回は`3.11.11`のvenv環境を作成する
5. `$ uv python pin 3.11.11`
    * デフォルトだと`3.9`になっていたので、`3.11.11`に変更する
6. `$ uv add [ライブラリ名]`
    * 必要なライブラリはこのコマンドでインストールする

### Ollama構築手順
1. [Ollama公式サイト](https://ollama.com/download)より、使用するOSに合わせてダウンロード
    * 今回はMacOS版のアプリケーションをダウンロードした
2. ダウンロードしたOllamaを起動する
3. ターミナルを起動し、`$ ollama list`を実行
    * Ollamaが起動中であれば`ollama`コマンドが認識されている状態になり、ローカル上にダウンロード済みのモデル名一覧が表示される
    * Ollamaをインストールしてすぐはモデルが何も無い状態なので、何も表示されない
4. `$ ollama pull [モデル名]`にて、ローカル上にモデルをダウンロードする
    * 使用したいモデル名は[Ollama公式サイトのmodels](https://ollama.com/search)より検索可能
    * 今回は`gpt-oss:20b`と`mistral-small3.2:24b`と`bge-m3:567m`の3つを使用する
      * `gpt-oss:20b`は14GB、`mistral-small3.2:24b`は15GBのストレージがそれぞれ必要になる
      * 個人的には`:latest`タグではなく、`:20b`のようにパラメータ数でモデルを指定することをお勧めする（バグ防止のため）

## 動作方法
1. `$ cd src`
2. `$ cp .env.example .env`
3. .envファイルに使用したいLLMの名称を記入する
    * 今回は上から、`bge-m3:567m`、`mistral-small3.2:24b`、`gpt-oss:20b`を記入する
    * 他のモデルを試す場合は、Ollamaでダウンロードする必要あり
4. `$ uv run marimo edit`
    * marimoを使ったnotebook画面がlocalhostとして起動する
    * `01_demo.py`と`02_demo.py`がmarimoの操作対象ファイル

## その他
PDF解析時に以下の3つをインストールする必要あり
* poppler
  * `$ brew install poppler`
* tesseract
  * `$ brew install tesseract`
* tesseract-lang
  * `$ brew install tesseract-lang`

使用したPDFデータ
* デジタル庁職員による生成AIの利用実績に関する資料
  * https://www.digital.go.jp/news/08ded405-ca03-48c7-9b92-6b8878854a74

### メモ
* ChromaDBのデフォルトのEmbeddingモデルは`all-minilm-l6-v2`
  * https://docs.trychroma.com/docs/embeddings/embedding-functions#default-all-minilm-l6-v2
* ChromaDBのベクトル検索は、デフォルトだとL2距離