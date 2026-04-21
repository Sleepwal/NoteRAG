import os
from pathlib import Path
from dotenv import load_dotenv
from logger import get_logger

load_dotenv()

log = get_logger("config")

BASE_DIR = Path(__file__).parent

CF_API_TOKEN = os.getenv("CF_API_TOKEN", "")
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "")

NOTES_DIR = Path(os.getenv("NOTES_DIR", str(BASE_DIR / "notes")))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db")))

LLM_MODEL = os.getenv("LLM_MODEL", "@cf/meta/llama-3-8b-instruct")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "@cf/baai/bge-m3")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
SIMILARITY_TOP_K = int(os.getenv("SIMILARITY_TOP_K", "3"))
SIMILARITY_CUTOFF = float(os.getenv("SIMILARITY_CUTOFF", "0.5"))

CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", "8192"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))

WEB_HOST = os.getenv("WEB_HOST", "127.0.0.1")
WEB_PORT = int(os.getenv("WEB_PORT", "7860"))

CONVERSATION_MEMORY_ROUNDS = int(os.getenv("CONVERSATION_MEMORY_ROUNDS", "5"))

PROMPTS_DIR = Path(os.getenv("PROMPTS_DIR", str(BASE_DIR / "prompts")))

CF_API_BASE = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1"


def validate_config():
    """验证必要的配置项是否存在，缺少时抛出 ValueError。"""
    missing = []
    if not CF_API_TOKEN:
        missing.append("CF_API_TOKEN")
    if not CF_ACCOUNT_ID:
        missing.append("CF_ACCOUNT_ID")
    if missing:
        msg = f"缺少必要的环境变量: {', '.join(missing)}\n请复制 .env.example 为 .env 并填写对应值"
        log.error(msg)
        raise ValueError(msg)


def setup_settings():
    """配置 LlamaIndex 全局 Settings，包括 LLM 和 Embedding 模型。"""
    from llama_index.core import Settings
    from llama_index.llms.openai_like import OpenAILike
    from llama_index.embeddings.cloudflare_workersai import CloudflareEmbedding

    validate_config()
    log.info("配置验证通过，正在初始化 LLM 和 Embedding 模型...")

    llm = OpenAILike(
        model=LLM_MODEL,
        api_base=CF_API_BASE,
        api_key=CF_API_TOKEN,
        is_chat_model=True,
        is_function_calling_model=False,
        context_window=CONTEXT_WINDOW,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )

    embed_model = CloudflareEmbedding(
        account_id=CF_ACCOUNT_ID,
        auth_token=CF_API_TOKEN,
        model=EMBEDDING_MODEL,
    )

    Settings.llm = llm
    Settings.embed_model = embed_model
    Settings.chunk_size = CHUNK_SIZE
    Settings.chunk_overlap = CHUNK_OVERLAP

    log.info("LLM: %s, Embedding: %s", LLM_MODEL, EMBEDDING_MODEL)
    return Settings
