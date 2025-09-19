import marimo

__generated_with = "0.15.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import base64
    import pickle
    from io import BytesIO
    from pathlib import Path
    from typing import Final

    import marimo as mo
    from unstructured.documents.elements import Element

    from create_vector_db import (
        LLM,
        PDFParser,
        VectorDB,
        Content,
        Resource
    )
    return (
        BytesIO,
        Content,
        Element,
        PDFParser,
        Path,
        Resource,
        VectorDB,
        base64,
        mo,
        pickle,
    )


@app.cell
def _(mo):
    mo.md("""## 定数定義""")
    return


@app.cell
def _(Path):
    PDF_PATH = str(Path("..") / "data" / "20250829_news_ai_usage_report_01.pdf")
    # PDF_PATH = str(Path("..") / "data" / "sample.pdf")

    DATABASE_PATH = Path("..") / "database"
    PKL_PATH = DATABASE_PATH / "summarized_images.pkl"
    return PDF_PATH, PKL_PATH


@app.cell
def _(mo):
    mo.md("""## ベクトルデータベースを構築する""")
    return


@app.cell
def _(mo):
    mo.md("""### PDFファイルをパースしてテキストと画像の情報を取得する""")
    return


@app.cell
def _(PDFParser):
    pdf_parser = PDFParser()
    return (pdf_parser,)


@app.cell
def _(Element, PDF_PATH, pdf_parser):
    elements: list[Element] = pdf_parser.extract_pdf_content(PDF_PATH)
    return (elements,)


@app.cell
def _(Content, elements: "list[Element]", pdf_parser):
    annotated_contents: list[Content] = pdf_parser.annotate_content(elements)
    return (annotated_contents,)


@app.cell
def _(annotated_contents: "list[Content]"):
    annotated_contents
    return


@app.cell
def _(Resource, annotated_contents: "list[Content]", pdf_parser):
    resource_contents: list[Resource] = pdf_parser.flatten_content_to_text(annotated_contents)
    return (resource_contents,)


@app.cell
def _(mo):
    mo.md("""### 抽出した内容を使ってベクトルデータベースを作成する""")
    return


@app.cell
def _(VectorDB):
    vector_db = VectorDB()
    return (vector_db,)


@app.cell
def _(PDF_PATH, resource_contents: "list[Resource]", vector_db):
    vector_db.create(resource_contents, PDF_PATH)
    return


@app.cell
def _(mo):
    mo.md("""### 画像を確認してみる""")
    return


@app.cell
def _(PKL_PATH, pickle):
    with PKL_PATH.open(mode="rb") as rf:
        pairs_image_text: dict[str, str] = pickle.load(rf)

    pairs_image_text
    return (pairs_image_text,)


@app.cell
def _(BytesIO, base64, mo, pairs_image_text: dict[str, str]):
    txts = []
    images = []

    for txt, img_b64 in pairs_image_text.items():
        img_data = base64.b64decode(img_b64)
        img = BytesIO(img_data)

        txts.append(txt)
        images.append([txt, mo.image(src=img, width=500)])
    return (images,)


@app.cell
def _(images, mo):
    mo.vstack(images)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
