# src/ingest.py
import json, re
import matplotlib.pyplot as plt
from pypdf import PdfReader
from transformers import AutoTokenizer
from config import DOC_PATH, EMB_MODEL, EMB_MAX_SEQ, CHUNKS

# Колонтитули OpenStax, які повторюються на кожній сторінці і лише засмічують чанки
NOISE = [re.compile(r"Access for free at openstax\.org"),
         re.compile(r"^\d{1,3}\s+\d{1,2}\s*•"),            # «24 1 • The Entrepreneurial Perspective»
         re.compile(r"^\d{1,2}\.\d\s*•.*\s\d{1,3}$")]     # «1.1 • Entrepreneurship Today 23»

def clean(text):
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # склеїти перенесені слова
    lines = [ln for ln in text.splitlines()
             if not any(p.search(ln.strip()) for p in NOISE)]
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

def load_pages(path):
    pages = []
    for i, page in enumerate(PdfReader(path).pages, start=1):
        text = clean(page.extract_text() or "")
        if text:
            pages.append({"page": i, "text": text})
    return pages

if __name__ == "__main__":
    pages = load_pages(DOC_PATH)
    tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    n_tok = [len(tok.encode(p["text"], add_special_tokens=False)) for p in pages]
    med = sorted(n_tok)[len(n_tok) // 2]
    print(f"Сторінок у PDF: {len(PdfReader(DOC_PATH).pages)}, з текстом: {len(pages)}")
    print(f"Токенів усього: {sum(n_tok)}, середнє: {sum(n_tok) / len(n_tok):.0f}, "
          f"медіана: {med}, мінімум: {min(n_tok)}, максимум: {max(n_tok)}")
    for name, (size, overlap) in CHUNKS.items():
        print(f"{name}: {size}/{overlap} -> ~{med / (size - overlap):.1f} чанка на медіанну "
              f"сторінку; {size} + 2 службові = {size + 2} vs ліміт {EMB_MAX_SEQ}")
    with open("data/pages.json", "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False)
    plt.hist(n_tok, bins=40)
    plt.axvline(med, color="red", ls="--", label=f"медіана = {med}")
    plt.xlabel("Токенів на сторінці"); plt.ylabel("Кількість сторінок")
    plt.title("Розподіл токенів на сторінці (all-mpnet-base-v2)"); plt.legend()
    plt.savefig("reports/figures/01_tokens_per_page.png", dpi=150)
