import os
import httpx
import warnings

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings

warnings.filterwarnings(
    "ignore",
    message="Unverified HTTPS request"
)

# -----------------------------------
# Environment Setup
# -----------------------------------

tiktoken_cache_dir = "./token"

os.makedirs(
    tiktoken_cache_dir,
    exist_ok=True
)

os.environ["TIKTOKEN_CACHE_DIR"] = (
    tiktoken_cache_dir
)

load_dotenv()

api_key = os.getenv("TCS_API_KEY")

client = httpx.Client(
    verify=False
)

# -----------------------------------
# LLM
# -----------------------------------

llm = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="azure_ai/genailab-maas-DeepSeek-V3-0324",
    api_key=api_key,
    http_client=client,
    temperature=0.1
)

# -----------------------------------
# Embeddings
# -----------------------------------

embedding_model = OpenAIEmbeddings(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-text-embedding-3-large",
    api_key=api_key,
    http_client=client
)