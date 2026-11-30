# src/rag.py
import csv, time
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from index import get_embeddings, load_chunks, load_store
from eval_retrieval import load_questions, tokenize, bm25_ranking, rrf, K_MAX
from config import LLM_MODEL, TOP_K, THRESHOLD, SEED, BEST_CHUNKS, SEARCH

REFUSAL = "НЕМАЄ У ДОКУМЕНТІ"
SYSTEM = ("Ти помічник, який відповідає українською мовою ЛИШЕ на основі наданого "
          "контексту. Після кожного твердження вкажи джерело у форматі [стор. N]. "
          f"Якщо в контексті немає відповіді, напиши дослівно: {REFUSAL}.")
rag_prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM), ("human", "Контекст:\n{context}\n\nПитання: {question}")])
plain_prompt = ChatPromptTemplate.from_messages([("human", "{question}")])

def make_chains(model):
    llm = ChatOllama(model=model, temperature=0, seed=SEED, num_predict=400)
    return (rag_prompt | llm | StrOutputParser(),      # LCEL: prompt -> LLM -> текст
            plain_prompt | llm | StrOutputParser())    # базова лінія без RAG

rag_chain, plain_chain = make_chains(LLM_MODEL)

# Дані для BM25 і гібридного пошуку (конфігурація, обрана на кроці 6)
CHUNKS_BEST = load_chunks(BEST_CHUNKS)
DOC_BY_ID = {c["chunk_id"]: Document(page_content=c["text"],
                                     metadata={"chunk_id": c["chunk_id"], "page": c["page"]})
             for c in CHUNKS_BEST}
IDS = [c["chunk_id"] for c in CHUNKS_BEST]
BM25 = BM25Okapi([tokenize(c["text"]) for c in CHUNKS_BEST])

def format_docs(docs):
    return "\n\n".join(f"[стор. {d.metadata['page']}] {d.page_content}"
                       for d in docs)

def retrieve(question, store, k=TOP_K, search=SEARCH):
    """Повертає top-k документів і схожість top-1 dense-пошуку (для порогу)."""
    hits = store.similarity_search_with_score(question, k=K_MAX)
    top1 = hits[0][1] if hits else 0.0
    dense = [d.metadata["chunk_id"] for d, _ in hits]
    if search == "dense":
        ranking = dense
    elif search == "bm25":
        ranking = bm25_ranking(BM25, IDS, question)
    else:                                               # "hybrid": RRF(dense, BM25)
        ranking = rrf(dense, bm25_ranking(BM25, IDS, question))
    return [DOC_BY_ID[c] for c in ranking[:k]], top1

def ask(question, store, k=TOP_K, threshold=THRESHOLD, chain=None):
    chain = chain or rag_chain
    t0 = time.perf_counter()
    docs, top1 = retrieve(question, store, k)
    t1 = time.perf_counter()
    if not docs or top1 < threshold:                    # нічого схожого не знайдено
        return REFUSAL, [], t1 - t0, 0.0
    text = chain.invoke({"context": format_docs(docs), "question": question})
    pages = [d.metadata["page"] for d in docs]
    return text, pages, t1 - t0, time.perf_counter() - t1

if __name__ == "__main__":
    store = load_store(BEST_CHUNKS, get_embeddings())  # краща конфігурація за кроком 6
    print(f"Конфігурація {BEST_CHUNKS}, пошук {SEARCH}, k={TOP_K}, "
          f"поріг={THRESHOLD}, LLM={LLM_MODEL}")
    with open("eval/answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "mode", "answer", "pages", "t_retr", "t_gen",
                    "label", "citation_ok"])
        for q in load_questions():
            text, pages, t_r, t_g = ask(q["question"], store)
            w.writerow([q["qid"], "rag", text, ";".join(map(str, pages)),
                        f"{t_r:.3f}", f"{t_g:.3f}", "", ""])
            t0 = time.perf_counter()
            text = plain_chain.invoke({"question": q["question"]})
            t_gen = time.perf_counter() - t0
            w.writerow([q["qid"], "llm", text, "", "0", f"{t_gen:.3f}", "", ""])
            print(f"{q['qid']}: rag {t_r:.2f}+{t_g:.1f} c, llm {t_gen:.1f} c")
