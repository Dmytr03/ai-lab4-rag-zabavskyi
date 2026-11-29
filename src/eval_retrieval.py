# src/eval_retrieval.py
import csv, re
import numpy as np
import matplotlib.pyplot as plt
from rank_bm25 import BM25Okapi
from index import get_embeddings, load_chunks, load_store
from config import CHUNKS

K_MAX = 10

def load_questions(path="eval/questions.csv"):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["gold"] = {int(p) for p in r["pages"].split(";") if p.strip()}
    return rows

def tokenize(text):
    return re.findall(r"\w+", text.lower())

def bm25_ranking(bm25, ids, q, k=K_MAX):
    scores = bm25.get_scores(tokenize(q))
    return [ids[i] for i in np.argsort(scores)[::-1][:k]]

def rrf(*rankings, k=60):
    score = {}
    for ranking in rankings:
        for r, cid in enumerate(ranking, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + r)
    return sorted(score, key=score.get, reverse=True)

def hit_at_k(pages, gold, k):
    return float(any(p in gold for p in pages[:k]))

def reciprocal_rank(pages, gold):
    return next((1.0 / r for r, p in enumerate(pages, 1) if p in gold), 0.0)

if __name__ == "__main__":
    qs = load_questions()
    answerable = [q for q in qs if q["gold"]]
    emb = get_embeddings()
    rankings = {}
    top1 = {name: {"answerable": [], "unanswerable": []} for name in CHUNKS}
    top1_rows = []
    for name in CHUNKS:
        chunks = load_chunks(name)
        page_of = {c["chunk_id"]: c["page"] for c in chunks}
        ids = [c["chunk_id"] for c in chunks]
        bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        store = load_store(name, emb)
        for q in qs:
            hits = store.similarity_search_with_score(q["question"], k=K_MAX)
            dense = [d.metadata["chunk_id"] for d, _ in hits]
            lex = bm25_ranking(bm25, ids, q["question"])
            group = "answerable" if q["gold"] else "unanswerable"
            top1[name][group].append(hits[0][1])
            top1_rows.append([name, q["qid"], group, f"{hits[0][1]:.3f}"])
            for method, ranking in [("dense", dense), ("bm25", lex),
                                    ("hybrid", rrf(dense, lex)[:K_MAX])]:
                pages = [page_of[c] for c in ranking]
                rankings[(f"{name}-{method}", q["qid"])] = pages

    systems = sorted({s for s, _ in rankings})
    ks = range(1, K_MAX + 1)
    with open("eval/retrieval_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "Hit@1", "Hit@3", "Hit@5", "MRR"])
        for s in systems:
            curve = [np.mean([hit_at_k(rankings[(s, q["qid"])], q["gold"], k)
                              for q in answerable]) for k in ks]
            mrr = np.mean([reciprocal_rank(rankings[(s, q["qid"])], q["gold"])
                           for q in answerable])
            values = (curve[0], curve[2], curve[4], mrr)
            w.writerow([s] + [f"{v:.2f}" for v in values])
            print(f"{s:10s} Hit@1={curve[0]:.2f} Hit@3={curve[2]:.2f} "
                  f"Hit@5={curve[4]:.2f} Hit@10={curve[9]:.2f} MRR={mrr:.2f}")
            plt.plot(ks, curve, marker="o", label=s)
    plt.xlabel("k"); plt.ylabel("Hit@k"); plt.ylim(0, 1.05)
    plt.grid(alpha=0.3); plt.legend()
    plt.savefig("reports/figures/03_hit_at_k.png", dpi=150); plt.close()

    # ранг першого релевантного чанка для кожного запитання (0 = не знайдено в top-10)
    with open("eval/retrieval_ranks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "type"] + systems)
        for q in answerable:
            ranks = []
            for s in systems:
                rr = reciprocal_rank(rankings[(s, q["qid"])], q["gold"])
                ranks.append(round(1 / rr) if rr else 0)
            w.writerow([q["qid"], q["type"]] + ranks)
    with open("eval/top1_scores.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["config", "qid", "group", "top1"]] + top1_rows)

    fig, axes = plt.subplots(1, len(CHUNKS), figsize=(10, 4), sharey=True)
    for ax, name in zip(axes, CHUNKS):
        bins = np.linspace(0, 1, 21)
        ax.hist(top1[name]["answerable"], bins=bins, alpha=0.6, label="є відповідь")
        ax.hist(top1[name]["unanswerable"], bins=bins, alpha=0.6, label="немає відповіді")
        ax.set_title(f"Конфігурація {name}"); ax.set_xlabel("Косинусна схожість top-1 чанка")
        ax.legend()
    axes[0].set_ylabel("Кількість запитань")
    plt.tight_layout(); plt.savefig("reports/figures/04_top1_scores.png", dpi=150)

    # скільки запитань з відповіддю буде хибно відхилено при різних порогах
    for name in CHUNKS:
        a, u = top1[name]["answerable"], top1[name]["unanswerable"]
        print(f"\n{name}: top-1 з відповіддю min={min(a):.3f} median={np.median(a):.3f}; "
              f"без відповіді max={max(u):.3f} median={np.median(u):.3f}")
        for tau in np.arange(0.20, 0.65, 0.05):
            fr = sum(s < tau for s in a); ok = sum(s < tau for s in u)
            print(f"  tau={tau:.2f}: хибних відмов {fr}/{len(a)}, "
                  f"коректних відмов {ok}/{len(u)}")
