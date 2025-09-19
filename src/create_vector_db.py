import os
import pickle
from dataclasses import dataclass
from logging import ERROR, getLogger
from pathlib import Path
from typing import Literal

import ollama
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from tqdm import tqdm
from unstructured.documents.elements import Element
from unstructured.partition.pdf import partition_pdf

from settings import EMBEDDING_MODEL_NAME, VISION_MODEL_NAME

DATABASE_PATH = Path("..") / "database"

logger = getLogger(__name__)
logger.setLevel(ERROR)


class LLM:
    """LLMを操作するクラス"""

    def __init__(self) -> None:
        self.vlm_name = VISION_MODEL_NAME

        self.embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)
        self.persist_directory = str(DATABASE_PATH / "chroma_db")

    def _create_messages(
        self, base_prompt: str, user_prompt: str, image_base64: str | None = None
    ) -> tuple[dict, dict]:
        """メッセージを作成する

        "Args":
            base_prompt: ベースプロンプト
            user_prompt: ユーザープロンプト
            image_base64: base64にエンコードされた画像

        "Returns"
            フォーマットに沿ったmessages
        """
        system_message = {"role": "system", "content": base_prompt}

        if image_base64 is None:
            user_message = {"role": "user", "content": user_prompt}
        else:
            user_message = {"role": "user", "content": user_prompt, "images": [image_base64]}

        return [system_message, user_message]

    def summarize_image(self, image_base64: str) -> str:
        """画像をテキストに要約する

        "Args":
            image_base64: base64にエンコードされた画像

        "Returns":
            要約されたテキスト
        """
        logger.info("Sumarizing image ...")

        messages: tuple[dict, dict] = self._create_messages(
            base_prompt="", user_prompt="Summarize this image **in Japanese!**", image_base64=image_base64
        )

        response: dict = ollama.chat(model=self.vlm_name, messages=messages, options={"temperature": 0.0})
        summarize_text: str = response["message"]["content"]
        logger.info("Done")

        return summarize_text

    def create_vector_db(self, documents: list[Document]) -> None:
        """ベクトルデータベースを作成する

        "Args"
            documents: Documentオブジェクトに変換された情報リソース
        """
        Chroma.from_documents(documents=documents, embedding=self.embeddings, persist_directory=self.persist_directory)

        log_msg = f"Created vector database at {self.persist_directory}"
        logger.info(log_msg)


@dataclass
class Content:
    """抽出したコンテンツを管理

    "Parameters":
        category: 抽出されたコンテンツのカテゴリ
        content: 抽出されたコンテンツ
    """

    category: Literal["text", "image"]
    content: str


@dataclass
class Resource:
    """抽出したコンテンツのリソースを管理

    "Parameters"
        category: 抽出されたコンテンツのカテゴリ
        text: 抽出されたコンテンツのテキスト (画像の場合は要約された文)
        image_base64: base64にエンコードされた画像
    """

    category: Literal["text", "image"]
    text: str
    image_base64: str | None


class PDFParser:
    """PDFファイルの解析クラス"""

    def __init__(self) -> None:
        self.llm = LLM()

        os.environ["EXTRACT_IMAGE_BLOCK_CROP_HORIZONTAL_PAD"] = "50"  # 左右に切り抜き用のパディングを追加

    def extract_pdf_content(self, pdf_path: str) -> list[Element]:
        """PDFファイルからコンテンツを抽出する

        "Args":
            pdf_path: PDFファイルのパス

        "Returns":
            抽出されたコンテンツ
        """
        logger.info("Analyzing PDF file ...")

        elements = partition_pdf(
            filename=pdf_path,
            languages=["jpn"],
            infer_table_structure=True,
            extract_images_in_pdf=True,
            strategy="hi_res",
            extract_image_block_types=["Image", "Table"],
            extract_image_block_to_payload=True,
        )

        log_msg = f"Extracted {len(elements)} elements by {Path(pdf_path).name}"
        logger.info(log_msg)

        return elements

    def annotate_content(self, elements: list[Element]) -> list[Content]:
        """抽出したコンテンツを整備する

        "Args":
            elements: PDFファイルから抽出したコンテンツ

        "Returns":
            整備したコンテンツ
        """
        logger.info("Formatting contents ...")

        annotated_contents: list[Content] = []
        text_content = ""

        for elem in elements:
            match elem.category:
                case "Title":
                    if text_content == "":
                        text_content += elem.text.strip()
                        continue

                    annotated_contents.append(Content(category="text", content=text_content))

                    text_content = elem.text.strip()
                case "Image" | "Table":
                    image_content: str = elem.metadata.image_base64

                    annotated_contents.append(Content(category="image", content=image_content))
                case _:
                    text_content += elem.text.strip()

        if text_content != "":
            annotated_contents.append(Content(category="text", content=text_content))

        logger.info("Done")

        return annotated_contents

    def flatten_content_to_text(self, annotated_contents: list[Content]) -> list[Resource]:
        """抽出して整備したコンテンツを全てテキストに均す

        "Args":
            annotated_contents: テキストとエンコードされた画像が混ざったコンテンツ

        "Returns":
            全てテキストに変換したコンテンツ (画像はテキストに要約している)
        """
        resource_contents: list[Resource] = []

        for annotated_content in tqdm(annotated_contents):
            cat: Literal["text", "image"] = annotated_content.category
            content: str = annotated_content.content  # text or image encoded base64

            if cat == "image":
                summarized_text = self.llm.summarize_image(content)
                resource = Resource(category=cat, text=summarized_text, image_base64=content)
            else:
                resource = Resource(category=cat, text=content, image_base64=None)

            resource_contents.append(resource)

        return resource_contents


class VectorDB:
    """ベクトルデータベースを操作するクラス"""

    def __init__(self) -> None:
        self.persist_directory_summarized_images = DATABASE_PATH / "summarized_images.pkl"

        self.llm = LLM()

    def _create_documents_from_texts(self, resource_contents: list[Resource], pdf_path: str) -> list[Document]:
        """テキストコンテンツからDocumentオブジェクトを作成する

        "Args":
            text_contents: 全てテキストに均したコンテンツ
            pdf_path: コンテンツ抽出で使用したPDFファイルのパス

        "Returns":
            Documentオブジェクトに合わせたコンテンツ
        """
        logger.info("Creating 'Document' objects ...")

        documents: list[Document] = []
        for i, resource in enumerate(resource_contents):
            pdf_file_name: str = Path(pdf_path).name
            doc = Document(
                page_content=resource.text,
                metadata={"source": pdf_file_name, "chunk_id": i, "chunk_size": len(resource.text)},
            )
            documents.append(doc)

        logger.info("Done")

        return documents

    def _create_pairs_text_and_image(self, resource_contents: list[Resource]) -> None:
        """base64の画像と対応する要約文のペアを作成する

        "Args":
            resource_contents: 前処理済みのリソースデータ
        """
        pairs: dict[str, str] = {}

        for resource in resource_contents:
            cat: Literal["text", "image"] = resource.category

            if cat == "image":
                summarized_text: str = resource.text
                image_base64: str = resource.image_base64

                pairs[summarized_text] = image_base64

        with self.persist_directory_summarized_images.open(mode="wb") as wf:
            pickle.dump(pairs, wf)

    def create(self, resource_contents: list[Resource], pdf_path: str) -> None:
        """ベクトルデータベースを作成する

        "Args":
            text_contents: 文字列に変換済みのコンテンツ
            pdf_path: PDFファイルのパス

        "Returns":
            パス
        """
        logger.info("Creating vector store ...")

        documents: list[Document] = self._create_documents_from_texts(resource_contents, pdf_path)

        self.llm.create_vector_db(documents)
        self._create_pairs_text_and_image(resource_contents)
        logger.info("Done")
