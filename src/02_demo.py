import marimo

__generated_with = "0.15.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import base64
    import pickle

    import marimo as mo

    from rag import DB, RAG
    return DB, RAG, mo


@app.cell
def _(mo):
    mo.md("""## ベクトル検索を実施してみる""")
    return


@app.cell
def _(DB):
    vector_db = DB()
    return (vector_db,)


@app.cell
def _(vector_db):
    vector_db.load_chroma_db()
    return


@app.cell
def _(vector_db):
    base_prompt = "markdown形式で回答してください。Shortest and Simplest in Japanese."
    query_text = "生成AIの利用実績と今後の課題を教えて。"
    results = vector_db.search(query_text)
    return base_prompt, query_text, results


@app.cell
def _(results):
    results
    return


@app.cell
def _(RAG):
    rag = RAG()
    return (rag,)


@app.cell
def _(base_prompt, query_text, rag):
    answer: str | None = rag.generate_answer(base_prompt, query_text)
    return (answer,)


@app.cell
def _(answer: str | None):
    if answer is None:
        print("回答が生成できませんでした")
    else:
        print(answer)
    return


@app.cell
def _(base_prompt, rag):
    query_text2 = "生成AIの利用回数の推移を教えて"
    answer2: str | None = rag.generate_answer(base_prompt, query_text2)

    if answer2 is None:
        print("回答が生成できませんでした")
    else:
        print(answer2)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
