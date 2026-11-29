# src/config.py
# Параметри варіанта 11 (таблиця 6.1 методичних вказівок)
VARIANT = 11
DOC_PATH = "data/document.pdf"
DOC_TITLE = "Entrepreneurship (OpenStax, 2020)"
DOC_URL = "https://openstax.org/details/books/entrepreneurship"

EMB_MODEL = "sentence-transformers/all-mpnet-base-v2"   # d = 768
EMB_MAX_SEQ = 384                          # max_seq_length моделі (з [CLS] і [SEP])
QUERY_PREFIX, PASSAGE_PREFIX = "", ""      # префікси потрібні лише моделям e5
CHUNKS = {"A": (192, 24), "B": (384, 48)}  # (chunk_size, chunk_overlap) у токенах

LLM_MODEL = "qwen2.5:3b"                   # основна LLM (Ollama)
LLM_MODEL_2 = "llama3.2:3b"                # друга LLM для експерименту Е13

BEST_CHUNKS = 'B'      # краща конфігурація чанків; уточнюється на кроці 6
SEARCH = 'hybrid'       # метод пошуку: "dense" | "bm25" | "hybrid"; крок 6
TOP_K = 4              # кількість чанків у контексті; крок 6
THRESHOLD = 0.4        # поріг відмови за схожістю top-1; крок 6
SEED = VARIANT
