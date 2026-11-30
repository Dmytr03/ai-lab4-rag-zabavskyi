# src/experiment.py
# Е13 (варіант 11): той самий пошук, дві LLM (qwen2.5:3b і llama3.2:3b).
# Порівнюються мітки відповідей, точність посилань і час генерації.
#   python src/experiment.py generate  -> eval/answers_e13.csv (відповіді другої LLM)
#   (ручна розмітка)                   -> eval/answers_e13_labeled.csv
#   python src/experiment.py report    -> eval/experiment_e13.csv, 08_e13_two_llms.png
import csv, sys
import pandas as pd
import matplotlib.pyplot as plt
from config import LLM_MODEL, LLM_MODEL_2, BEST_CHUNKS, SEARCH, TOP_K

def generate():
    from index import get_embeddings, load_store
    from eval_retrieval import load_questions
    from rag import ask, make_chains
    chain2, _ = make_chains(LLM_MODEL_2)
    store = load_store(BEST_CHUNKS, get_embeddings())
    with open("eval/answers_e13.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "mode", "answer", "pages", "t_retr", "t_gen",
                    "label", "citation_ok"])
        for q in load_questions():
            text, pages, t_r, t_g = ask(q["question"], store, chain=chain2)
            w.writerow([q["qid"], f"rag_{LLM_MODEL_2}", text,
                        ";".join(map(str, pages)), f"{t_r:.3f}", f"{t_g:.3f}", "", ""])
            print(f"{q['qid']}: {t_g:.1f} c")

def report():
    from eval_answers import load_labeled, answer_metrics, LABELS
    base = load_labeled("eval/answers_labeled.csv")
    base = base[base["mode"] == "rag"].assign(mode=f"rag_{LLM_MODEL}")
    df = pd.concat([base, load_labeled("eval/answers_e13_labeled.csv")],
                   ignore_index=True)
    m = answer_metrics(df)
    # Пошук однаковий для обох LLM, тому Hit@k і MRR беруться з кроку 6
    ret = pd.read_csv("eval/retrieval_metrics.csv").set_index("system")
    row = ret.loc[f"{BEST_CHUNKS}-{SEARCH}"]
    m["Hit@5"], m["MRR"] = row["Hit@5"], row["MRR"]
    m["t_gen_median"] = [round(df[(df["mode"] == md) & (df["t_gen"] > 0)]["t_gen"]
                               .median(), 2) for md in m["mode"]]
    print(m.to_string(index=False))
    m.to_csv("eval/experiment_e13.csv", index=False)

    # Скільки запитань отримали різні мітки у двох LLM
    piv = df.pivot(index="qid", columns="mode", values="label")
    diff = piv[piv.iloc[:, 0] != piv.iloc[:, 1]]
    print(f"\nРізні мітки у {len(diff)} з {len(piv)} запитань:\n{diff}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5),
                                   gridspec_kw={"width_ratios": [2, 1]})
    tab = pd.crosstab(df["mode"], df["label"], normalize="index")
    tab.reindex(columns=LABELS, fill_value=0).plot.barh(stacked=True, ax=ax1)
    ax1.set_xlabel("Частка відповідей"); ax1.set_ylabel("")
    ax1.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    gen = [df[(df["mode"] == md) & (df["t_gen"] > 0)]["t_gen"] for md in m["mode"]]
    ax2.boxplot(gen, tick_labels=[md.replace("rag_", "") for md in m["mode"]])
    ax2.set_ylabel("Час генерації, с")
    plt.tight_layout(); plt.savefig("reports/figures/08_e13_two_llms.png", dpi=150)

if __name__ == "__main__":
    {"generate": generate, "report": report}[sys.argv[1] if len(sys.argv) > 1
                                            else "report"]()
