import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def get_llm(*, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Create a configured Gemini chat model instance."""
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
    )
