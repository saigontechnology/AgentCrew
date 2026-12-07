from __future__ import annotations

import os
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
from chromadb import Documents, EmbeddingFunction, Embeddings
from chromadb.api.types import Space
from chromadb.utils.embedding_functions.schemas import validate_config_schema
from google.genai import types

if TYPE_CHECKING:
    from typing import Any


class GoogleGenAiEmbeddingFunction(EmbeddingFunction[Documents]):
    """To use this EmbeddingFunction, you must have the google-genai Python package installed and have a Google API key."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "models/embedding-001",
        task_type: str = "RETRIEVAL_DOCUMENT",
        api_key_env_var: str = "CHROMA_GOOGLE_GENAI_API_KEY",
    ):
        """
        Initialize the GoogleGenAiEmbeddingFunction.

        Args:
            api_key_env_var (str, optional): Environment variable name that contains your API key for the Google Generative AI API.
                Defaults to "CHROMA_GOOGLE_GENAI_API_KEY".
            model_name (str, optional): The name of the model to use for text embeddings.
                The retained legacy default "models/embedding-001" is retired and
                raises an actionable error; configure a supported model explicitly.
            task_type (str, optional): The task type for the embeddings.
                Use "RETRIEVAL_DOCUMENT" for embedding documents and "RETRIEVAL_QUERY" for embedding queries.
                Defaults to "RETRIEVAL_DOCUMENT".
        """
        try:
            from google import genai
        except ImportError:
            raise ValueError(
                "The Google Generative AI python package is not installed. Please install it with `uv pip install google-genai`"
            )

        self.api_key_env_var = api_key_env_var
        self.api_key = api_key or os.getenv(api_key_env_var)
        if not self.api_key:
            raise ValueError(f"The {api_key_env_var} environment variable is not set.")

        self.model_name = model_name
        self.task_type = task_type

        self._genai = genai.Client(
            api_key=self.api_key, http_options=types.HttpOptions(api_version="v1")
        )

    def __call__(self, input: Documents) -> Embeddings:
        """
        Generate embeddings for the given documents.

        Args:
            input: Documents or images to generate embeddings for.

        Returns:
            Embeddings for the documents.
        """
        # Google Generative AI only works with text documents
        if not all(isinstance(item, str) for item in input):
            raise ValueError(
                "Google Generative AI only supports text documents, not images"
            )

        if input and self.model_name.removeprefix("models/") == "embedding-001":
            raise ValueError(
                f"Google model {self.model_name} was retired on 2025-10-30. "
                "Explicitly configure a supported embedding model and re-embed into "
                "a new or rebuilt collection with compatible dimensions. Existing "
                "collection configuration is unchanged; no fallback was attempted."
            )

        if (
            input
            and self.model_name.removeprefix("models/") == "gemini-embedding-2"
            and self.task_type
        ):
            raise ValueError(
                "gemini-embedding-2 does not support task_type; configure a supported "
                "model/task combination explicitly. No fallback was attempted."
            )

        embeddings_list: list[npt.NDArray[np.float32]] = []
        for text in input:
            embedding_result = self._genai.models.embed_content(
                model=self.model_name,
                contents=text,
                config=types.EmbedContentConfig(task_type=self.task_type),
            )
            if embedding_result.embeddings and len(embedding_result.embeddings) > 0:
                embeddings_list.append(
                    np.array(embedding_result.embeddings[0].values, dtype=np.float32)
                )

        # Convert to the expected Embeddings type (list[Vector])
        return cast(Embeddings, embeddings_list)

    @staticmethod
    def name() -> str:
        return "google_genai"

    def default_space(self) -> Space:
        return "cosine"

    def supported_spaces(self) -> list[Space]:
        return ["cosine", "l2", "ip"]

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> EmbeddingFunction[Documents]:
        api_key_env_var = config.get("api_key_env_var")
        model_name = config.get("model_name")
        task_type = config.get("task_type")

        if api_key_env_var is None or model_name is None or task_type is None:
            assert False, "This code should not be reached"

        return GoogleGenAiEmbeddingFunction(
            api_key_env_var=api_key_env_var, model_name=model_name, task_type=task_type
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "api_key_env_var": self.api_key_env_var,
            "model_name": self.model_name,
            "task_type": self.task_type,
        }

    def validate_config_update(
        self, old_config: dict[str, Any], new_config: dict[str, Any]
    ) -> None:
        if "model_name" in new_config:
            raise ValueError(
                "The model name cannot be changed after the embedding function has been initialized."
            )
        if "task_type" in new_config:
            raise ValueError(
                "The task type cannot be changed after the embedding function has been initialized."
            )

    @staticmethod
    def validate_config(config: dict[str, Any]) -> None:
        """
        Validate the configuration using the JSON schema.

        Args:
            config: Configuration to validate

        Raises:
            ValidationError: If the configuration does not match the schema
        """
        validate_config_schema(config, "google_generative_ai")
