from prompts import AI_PROMPT_JSON
import os
from dotenv import load_dotenv
import hashlib

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PERPLEXITY_API_KEY = os.getenv("PPLX_API_KEY")


def with_output_instructions(template, parser, model=None):
    try:
        format_instructions = parser.get_format_instructions()

        if model is not None:
            model_keys = list(model.model_fields.keys())
            format_instructions = (
                AI_PROMPT_JSON.format(
                    key1=model_keys[0],
                    key2=model_keys[1],
                )
                + format_instructions
            )

        return template.partial(format_instructions=format_instructions)

    except (AttributeError, NotImplementedError, TypeError):
        return template.partial(format_instructions="")


def get_api_key(name: str):
    if name == "gemini":
        return GEMINI_API_KEY
    elif name == "groq":
        return GROQ_API_KEY
    elif name == "perplexity":
        return PERPLEXITY_API_KEY
    else:
        raise ValueError(f"Invalid API name: {name}")


def format_docs(docs):
    """Transforma a lista de documentos do retriever em uma única string."""
    return "\n\n".join(doc.page_content for doc in docs)


def generate_id(text: str):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
