"""
Data Processor for Stack Overflow Python Q&A Dataset.

Handles:
- Loading Questions.csv and Answers.csv from the Kaggle dataset
- Cleaning HTML content (stripping tags, preserving code blocks)
- Pairing questions with their best answers
- Chunking documents for vector store ingestion

Dataset: https://www.kaggle.com/datasets/stackoverflow/pythonquestions
Structure:
  - Questions.csv: Id, OwnerUserId, CreationDate, ClosedDate, Score, Title, Body
  - Answers.csv: Id, OwnerUserId, CreationDate, ParentId, Score, Body, IsAcceptedAnswer
  - Tags.csv: Id, Tag
"""

import re
import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DataProcessor:
    """Processes Stack Overflow Python Q&A data into LangChain Documents."""

    def __init__(
        self,
        data_dir: str = "./data",
        min_question_score: int = 3,
        max_documents: int = 75000,
        chunk_size: int = 1500,
        chunk_overlap: int = 200,
    ):
        self.data_dir = Path(data_dir)
        self.min_question_score = min_question_score
        self.max_documents = max_documents
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    # ──────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────

    def load_and_process(self) -> List[Document]:
        """
        Full pipeline: Load CSVs → Clean → Pair Q&A → Chunk → Return Documents.
        
        Returns:
            List of LangChain Document objects ready for embedding.
        """
        logger.info("Starting data processing pipeline...")

        # Step 1: Load raw CSVs
        questions_df, answers_df = self._load_csvs()
        logger.info(
            f"Loaded {len(questions_df)} questions, {len(answers_df)} answers"
        )

        # Step 2: Filter to high-quality questions
        questions_df = self._filter_questions(questions_df)
        logger.info(
            f"After filtering (score >= {self.min_question_score}): "
            f"{len(questions_df)} questions"
        )

        # Step 3: Get best answer per question
        paired_df = self._pair_best_answers(questions_df, answers_df)
        logger.info(f"Paired Q&A entries: {len(paired_df)}")

        # Step 4: Cap the number of documents
        if len(paired_df) > self.max_documents:
            paired_df = paired_df.head(self.max_documents)
            logger.info(f"Capped to top {self.max_documents} by question score")

        # Step 5: Build LangChain Documents
        documents = self._build_documents(paired_df)
        logger.info(f"Built {len(documents)} raw documents")

        # Step 6: Chunk long documents
        chunked_docs = self._chunk_documents(documents)
        logger.info(
            f"After chunking: {len(chunked_docs)} document chunks "
            f"(from {len(documents)} originals)"
        )

        return chunked_docs

    # ──────────────────────────────────────────────
    # Private Methods
    # ──────────────────────────────────────────────

    def _load_csvs(self) -> tuple:
        """Load Questions.csv and Answers.csv from the data directory."""
        questions_path = self.data_dir / "Questions.csv"
        answers_path = self.data_dir / "Answers.csv"

        if not questions_path.exists():
            raise FileNotFoundError(
                f"Questions.csv not found at {questions_path}. "
                f"Please download the dataset from: "
                f"https://www.kaggle.com/datasets/stackoverflow/pythonquestions"
            )
        if not answers_path.exists():
            raise FileNotFoundError(
                f"Answers.csv not found at {answers_path}. "
                f"Please download the dataset from: "
                f"https://www.kaggle.com/datasets/stackoverflow/pythonquestions"
            )

        # Use encoding that handles SO data quirks
        questions_df = pd.read_csv(
            questions_path, encoding="latin-1", on_bad_lines="skip"
        )
        answers_df = pd.read_csv(
            answers_path, encoding="latin-1", on_bad_lines="skip"
        )

        return questions_df, answers_df

    def _filter_questions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter to high-quality questions by score, sorted descending."""
        filtered = df[df["Score"] >= self.min_question_score].copy()
        filtered = filtered.sort_values("Score", ascending=False)
        return filtered

    def _pair_best_answers(
        self, questions_df: pd.DataFrame, answers_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Join each question with its best answer.
        Priority: accepted answer > highest-scored answer.
        """
        # Get the best answer per question
        # Sort by IsAcceptedAnswer (if column exists) then Score
        if "IsAcceptedAnswer" in answers_df.columns:
            answers_sorted = answers_df.sort_values(
                ["IsAcceptedAnswer", "Score"], ascending=[False, False]
            )
        else:
            answers_sorted = answers_df.sort_values("Score", ascending=False)

        # Keep only the top answer per question (ParentId)
        best_answers = answers_sorted.drop_duplicates(subset="ParentId", keep="first")

        # Merge questions with their best answer
        merged = questions_df.merge(
            best_answers[["ParentId", "Body", "Score"]],
            left_on="Id",
            right_on="ParentId",
            how="inner",
            suffixes=("_question", "_answer"),
        )

        return merged

    def _build_documents(self, df: pd.DataFrame) -> List[Document]:
        """Convert paired Q&A DataFrame rows into LangChain Documents."""
        documents = []

        for _, row in df.iterrows():
            try:
                # Clean HTML from both question and answer bodies
                question_body = self._clean_html(
                    str(row.get("Body_question", "") or "")
                )
                answer_body = self._clean_html(
                    str(row.get("Body", "") or str(row.get("Body_answer", "") or ""))
                )
                title = str(row.get("Title", "")).strip()

                # Skip entries with no meaningful content
                if not question_body and not answer_body:
                    continue

                # Build the document text
                content = f"Question: {title}\n\n{question_body}"
                if answer_body:
                    content += f"\n\nBest Answer:\n{answer_body}"

                # Attach metadata for source attribution
                metadata = {
                    "question_id": int(row["Id"]) if pd.notna(row.get("Id")) else None,
                    "title": title,
                    "question_score": (
                        int(row["Score_question"])
                        if pd.notna(row.get("Score_question"))
                        else int(row.get("Score", 0))
                    ),
                    "answer_score": (
                        int(row["Score_answer"])
                        if pd.notna(row.get("Score_answer"))
                        else 0
                    ),
                    "source": "stackoverflow",
                }

                documents.append(Document(page_content=content, metadata=metadata))

            except Exception as e:
                logger.warning(f"Skipping row due to error: {e}")
                continue

        return documents

    def _chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split long documents into smaller chunks while preserving metadata."""
        return self.text_splitter.split_documents(documents)

    @staticmethod
    def _clean_html(html_content: str) -> str:
        """
        Clean HTML from Stack Overflow posts while preserving code blocks.
        
        - Extracts <code> blocks and wraps them in markdown backticks
        - Strips all other HTML tags
        - Cleans up excessive whitespace
        """
        if not html_content or html_content == "nan":
            return ""

        soup = BeautifulSoup(html_content, "html.parser")

        # Replace <code> tags with markdown-style backticks
        for code_tag in soup.find_all("code"):
            code_text = code_tag.get_text()
            # Multi-line code gets triple backticks
            if "\n" in code_text:
                code_tag.replace_with(f"\n```python\n{code_text}\n```\n")
            else:
                code_tag.replace_with(f"`{code_text}`")

        # Replace <pre> tags (usually wrapping <code>) with newlines
        for pre_tag in soup.find_all("pre"):
            pre_tag.replace_with(f"\n{pre_tag.get_text()}\n")

        # Replace <p> and <br> with newlines
        for tag in soup.find_all(["p", "br"]):
            tag.replace_with(f"\n{tag.get_text()}\n")

        # Replace list items with bullet points
        for li_tag in soup.find_all("li"):
            li_tag.replace_with(f"\n• {li_tag.get_text()}")

        # Get remaining text
        text = soup.get_text()

        # Clean up whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)  # Max 2 consecutive newlines
        text = re.sub(r" {2,}", " ", text)  # Max 1 space
        text = text.strip()

        return text
