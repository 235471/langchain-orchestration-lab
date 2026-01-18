from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.chat_models import ChatPerplexity
from utils import get_api_key

GEMINI_MODEL = "gemma-3-27b-it"
GROQ_MODEL = "llama-3.3-70b-versatile"
PERPLEXITY_MODEL = "sonar"


def get_llm_client(llm_type: str = "gemini", config: dict = None):
    if config is None:
        config = {}

    if not isinstance(config, dict):
        raise TypeError(
            f"Expected config to be a dict, but got {type(config).__name__}"
        )

    if llm_type == "gemini":
        return gemini_client(config)
    elif llm_type == "groq":
        return groq_client(config)
    elif llm_type == "perplexity":
        return perplexity_client(config)
    else:
        raise ValueError(f"Invalid LLM type: {llm_type}")


def gemini_client(config: dict = None):
    if config is None:
        config = {}

    config_copy = config.copy()

    if not config_copy:
        config_copy["model"] = GEMINI_MODEL
        config_copy["temperature"] = 0.2

    api_key = get_api_key("gemini")

    if not api_key:
        raise ValueError("Gemini API key not found")

    config_copy.setdefault("api_key", api_key)
    return ChatGoogleGenerativeAI(**config_copy)


def groq_client(config: dict = None):
    if config is None:
        config = {}

    config_copy = config.copy()

    if not config_copy:
        config_copy["model"] = GROQ_MODEL
        config_copy["temperature"] = 0.2

    api_key = get_api_key("groq")

    if not api_key:
        raise ValueError("Groq API key not found")

    config_copy.setdefault("api_key", api_key)
    return ChatGroq(**config_copy)


def perplexity_client(config: dict = None):
    if config is None:
        config = {}

    config_copy = config.copy()

    if not config_copy:
        config_copy["model"] = PERPLEXITY_MODEL
        config_copy["temperature"] = 0.2

    api_key = get_api_key("perplexity")

    if not api_key:
        raise ValueError("Perplexity API key not found")

    config_copy.setdefault("api_key", api_key)
    return ChatPerplexity(**config_copy)


def gemini_embedding_client():
    api_key = get_api_key("gemini")

    if not api_key:
        raise ValueError("Gemini API key not found")

    return GoogleGenerativeAIEmbeddings(api_key=api_key, model="gemini-embedding-001")
