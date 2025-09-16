# gpt-oss-20bを使ってみた
案
* Ollamaを使って「gpt-oss-20b」によるRAGとAIエージェント（=ReAct）を実装してみる。
* Ollamaを使って「gpt-oss-20b」と「mistral-small3.2」を使ったマルチモーダルRAGを実装してみる。
  * 派生として、これらを使ったAIエージェント構築もアリか？？

```mermaid
flowchart TD;

subgraph Create Vector DB;
  PDFデータ --> unstructured;
  unstructured -->|text| id4[embedding];
  unstructured -->|image| id1["VLM (mistral-small3.2)"];
  id1["VLM (mistral-small3.2)"] -->|text| id4[embedding];
  id4[embedding] --> id2["Vector DB"];
  end

subgraph RAG;
  id0["input message"] --> id5[embedding];
  id5[embedding] -->|search| id2["Vector DB"];
  id2["Vector DB"] -->|answer chunk| id3["LLM (gpt-oss)"];
  id3["LLM (gpt-oss)"] --> answer;
  end
```

## 環境構築

### 開発環境
```
MacOS == 15.6.1
チップ == Apple M4
メモリ == 24GB
```
※メモリ16GBだと、gpt-oss-20bの動作が厳しい..。

### バージョン
```
uv == 0.8.17
```

### Python構築手順
今回は`uv`を使って、Pythonの実行環境を構築する。
1. `$ brew install uv`
    * すでに`uv`をインストール済みの場合は不要
2. `$ uv init [プロジェクト名]`
    * [プロジェクト名]のディレクトリが作成される
3. `$ cd [プロジェクト名]`
4. `$ uv venv --python 3.11.11`
    * 今回は`3.11.11`のvenv環境を作成する
5. `$ uv python pin 3.11.11`
    * デフォルトだと`3.9`になっているので、`3.11.11`に変更する

### Ollama構築手順
LMStudioとOllamaとで派閥があるかもしれないが、個人的にOllamaを使ってきたのでOllamaを使用。
1. [Ollama公式サイト](https://ollama.com/download)より、使用するOSに合わせてダウンロード
    * 今回はMacOS版のアプリケーションをダウンロードした
2. ダウンロードしたOllamaを起動する
    * ここまではGUI操作だが、以降の手順はCUIにて操作する
3. ターミナルを起動し、`$ ollama list`を実行
    * Ollamaが起動中であれば`ollama`コマンドが認識されている状態になり、ローカル上にダウンロード済みのモデル名一覧が表示される
    * Ollamaをインストールしてすぐはモデルが何も無い状態であるため、何も表示されない
4. `$ ollama pull [モデル名]`にて、ローカル上にモデルをダウンロードする
    * 使用したいモデル名は[Ollama公式サイトのmodels](https://ollama.com/search)より検索可能
    * 個人的には`:latest`タグではなく、`:4b`のようにパラメータ数でモデルを指定することをお勧めする（バグ防止のため）
    * 今回は`gpt-oss:20b`と`mistral-small3.2:24b`の2つを使用する
      * `gpt-oss:20b`は14GB、`mistral-small3.2:24b`は15GBのストレージがそれぞれ必要になる
