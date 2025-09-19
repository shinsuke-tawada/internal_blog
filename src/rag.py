from logging import ERROR, getLogger
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
from langchain_ollama import OllamaLLM

from settings import EMBEDDING_MODEL_NAME, LLM_NAME

DATABASE_PATH = Path("..") / "database"

logger = getLogger(__name__)
logger.setLevel(ERROR)


class DB:
    """学習したリソースを管理するクラス"""

    def __init__(self) -> None:
        chroma_db_path = str(DATABASE_PATH / "chroma_db")
        self.client = chromadb.PersistentClient(path=chroma_db_path)
        self.collection: None = None

        self.embedding_function = OllamaEmbeddingFunction(model_name=EMBEDDING_MODEL_NAME)

    def load_chroma_db(self) -> None:
        """保存済みのChromaDBを呼び出す"""
        self.collection = self.client.get_collection(name="langchain", embedding_function=self.embedding_function)
        # self.collection = self.collection.modify(metadata={"hnsw:space": "cosine"})

        logger.info("Loaded vector database")

    def search(self, query_text: str, n_results: int = 3, *, verbose: bool = True) -> dict | None:
        """ベクトル検索を実施する

        "Args":
            query_text: ユーザーからの質問
            n_results: 検索の上位n件
        """
        if self.collection is None:
            logger.error("Could not find vector database")
            return None

        results: dict = self.collection.query(query_texts=[query_text], n_results=n_results)
        if verbose:
            print("Vector search results:")
            print(results)

        log_msg = f"Similarity word:\n{results}"
        logger.info(log_msg)

        return results

    def fetch_all_db(self):
        """ChromaDBの中身を全て取得する"""
        collections = self.client.list_collections()
        return [col.name for col in collections]


class RAG:
    """RAGを実施するクラス"""

    def __init__(self) -> None:
        self.client = OllamaLLM(model=LLM_NAME)

        self.db = DB()
        self.db.load_chroma_db()  # 事前に準備しているDBを呼び出す

    def generate_answer(self, base_prompt: str, query_text: str, *, verbose: bool = True) -> str | None:
        """RAGを使って回答を生成する

        "Args":
            base_prompt: ベースプロンプト
            query_text: ユーザーからの入力

        "Returns":
            生成された回答
        """
        # ベクトル検索の結果を取得する
        results: dict | None = self.db.search(query_text, verbose=verbose)
        if results is None:
            logger.error("Not found similarity resources")
            return None

        resource_docs: list[str] = results["documents"]
        logger.info(results)

        prompt_template = f"""以下のコンテキストを参考にして、質問に回答してください。
        {base_prompt}\n\n
        コンテキスト:\n{resource_docs}\n
        質問: {query_text}\n
        回答:"""

        return self.client.invoke(prompt_template)
