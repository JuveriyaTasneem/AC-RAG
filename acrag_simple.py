"""
AC-RAG (Adaptive Confidence-Aware RAG) - simple reference implementation.

Pipeline (matches Algorithm 1 in the paper):
  1. Draft probe: generate <=32 tokens, compute length-normalised entropy U(q)
  2. Route:  U < TAU_HIGH            -> k = 0  (answer from the draft)
             TAU_HIGH <= U <= TAU_LOW -> k = 3  (hybrid retrieval)
             U > TAU_LOW             -> k = 8  (sub-queries + hybrid retrieval)
  3. Generate the final answer with [Doc i] citations
  4. Score Token-F1 and latency

Install (Colab):
  pip install -q transformers accelerate bitsandbytes sentence-transformers rank_bm25 faiss-cpu

Notes
  * Hybrid search here = BGE-M3 dense scores + BM25 lexical scores, fused as
    ALPHA*dense + (1-ALPHA)*lexical. (BGE-M3's own sparse head via the FlagEmbedding
    package is an alternative.)
  * The entropy scale depends on how you normalise it. The paper's thresholds
    (0.35 / 0.85) should be re-tuned on a small dev set with your own setup.
"""
import re
import time
from collections import Counter

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ----------------------------- config (Table 2) ------------------------------
LLM_NAME = "meta-llama/Llama-3.1-8B-Instruct"   # or mistralai/Mistral-7B-Instruct-v0.3
EMB_NAME = "BAAI/bge-m3"
CHUNK_WORDS, OVERLAP = 512, 64
ALPHA = 0.60                      # dense weight; lexical = 1 - ALPHA
TAU_HIGH, TAU_LOW = 0.35, 0.85    # entropy thresholds
TIERS = (0, 3, 8)
DRAFT_TOKENS, MAX_NEW = 32, 256


# ------------------------------ data helpers ---------------------------------
def chunk_text(text, size=CHUNK_WORDS, overlap=OVERLAP):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words), 1), step)]


def tok(s):
    return re.findall(r"\w+", s.lower())


def token_f1(pred, gold):
    p, g = tok(pred), tok(gold)
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if not p or not g or overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return 2 * prec * rec / (prec + rec)


# ------------------------------ hybrid index ---------------------------------
class HybridIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.emb = SentenceTransformer(EMB_NAME)
        vecs = self.emb.encode(chunks, normalize_embeddings=True, batch_size=16,
                               show_progress_bar=True).astype("float32")
        self.faiss = faiss.IndexFlatIP(vecs.shape[1])
        self.faiss.add(vecs)
        self.bm25 = BM25Okapi([tok(c) for c in chunks])

    @staticmethod
    def _norm(x):
        rng = x.max() - x.min()
        return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)

    def search(self, queries, top_k):
        if isinstance(queries, str):
            queries = [queries]
        fused = np.zeros(len(self.chunks), dtype="float32")
        for q in queries:
            qv = self.emb.encode([q], normalize_embeddings=True).astype("float32")
            dense = np.zeros(len(self.chunks), dtype="float32")
            scores, ids = self.faiss.search(qv, len(self.chunks))
            dense[ids[0]] = scores[0]
            lex = np.array(self.bm25.get_scores(tok(q)), dtype="float32")
            fused = np.maximum(fused, ALPHA * self._norm(dense) + (1 - ALPHA) * self._norm(lex))
        top = np.argsort(-fused)[:top_k]
        return [self.chunks[i] for i in top]


# ---------------------------------- LLM --------------------------------------
class LLM:
    def __init__(self):
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16)
        self.tk = AutoTokenizer.from_pretrained(LLM_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(
            LLM_NAME, quantization_config=bnb, device_map="auto")

    def _prompt(self, user):
        msgs = [{"role": "user", "content": user}]
        return self.tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate(self, user, max_new, with_entropy=False):
        ids = self.tk(self._prompt(user), return_tensors="pt").to(self.model.device)
        out = self.model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                  output_scores=with_entropy, return_dict_in_generate=True)
        new = out.sequences[0, ids["input_ids"].shape[1]:]
        text = self.tk.decode(new, skip_special_tokens=True).strip()
        if not with_entropy:
            return text
        # length-normalised predictive entropy: mean token entropy over the draft
        ents = []
        for s in out.scores:
            p = torch.softmax(s[0].float(), dim=-1)
            ents.append(-(p * torch.log(p + 1e-12)).sum().item())
        return text, float(np.mean(ents)) if ents else 0.0


# ------------------------------- AC-RAG --------------------------------------
def ac_rag(q, llm, index):
    draft, U = llm.generate(f"Answer the Indian legal question briefly.\nQ: {q}\nA:",
                            DRAFT_TOKENS, with_entropy=True)
    if U < TAU_HIGH:                                   # Tier 1: parametric
        return draft, 0, U
    if U <= TAU_LOW:                                   # Tier 2: k = 3
        ctx, k = index.search(q, 3), 3
    else:                                              # Tier 3: sub-queries, k = 8
        subs = llm.generate(
            f"Split this legal question into 2-3 short sub-questions, one per line:\n{q}",
            64).split("\n")
        subs = [s.strip("-*0123456789. ") for s in subs if s.strip()][:3] or [q]
        ctx, k = index.search(subs, 8), 8
    docs = "\n\n".join(f"[Doc {i+1}] {c}" for i, c in enumerate(ctx))
    prompt = ("Answer the legal question using only the documents. "
              "Cite sources inline like [Doc 1].\n\n"
              f"{docs}\n\nQuestion: {q}\nAnswer:")
    return llm.generate(prompt, MAX_NEW), k, U


def static_rag(q, llm, index, k=5):                    # baseline
    docs = "\n\n".join(f"[Doc {i+1}] {c}" for i, c in enumerate(index.search(q, k)))
    return llm.generate(f"Use the documents and cite [Doc i].\n\n{docs}\n\nQuestion: {q}\nAnswer:",
                        MAX_NEW)


def zero_shot(q, llm):                                  # baseline
    return llm.generate(f"Answer the Indian legal question.\nQ: {q}\nA:", MAX_NEW)


# --------------------------- evaluation loop ---------------------------------
def evaluate(dataset, llm, index):
    """dataset = list of {"question": str, "answer": str}"""
    rows = {"zero_shot": [], "static_k5": [], "ac_rag": []}
    lat = {k: [] for k in rows}
    ks = []
    for ex in dataset:
        q, gold = ex["question"], ex["answer"]
        t = time.time(); a = zero_shot(q, llm);       lat["zero_shot"].append(time.time() - t)
        rows["zero_shot"].append(token_f1(a, gold))
        t = time.time(); a = static_rag(q, llm, index); lat["static_k5"].append(time.time() - t)
        rows["static_k5"].append(token_f1(a, gold))
        t = time.time(); a, k, _ = ac_rag(q, llm, index); lat["ac_rag"].append(time.time() - t)
        rows["ac_rag"].append(token_f1(a, gold)); ks.append(k)
    for m in rows:
        print(f"{m:10s}  F1={np.mean(rows[m]):.3f}  latency={np.mean(lat[m]):.2f}s")
    print("avg k (AC-RAG):", np.mean(ks), " tier counts:", Counter(ks))


if __name__ == "__main__":
    # 1) load your corpus (judgments / statutes) as plain text and chunk it
    corpus_texts = ["<paste or load judgment text here>"]
    chunks = [c for t in corpus_texts for c in chunk_text(t)]
    index = HybridIndex(chunks)
    llm = LLM()
    # 2) load a small QA subset (e.g. 100 rows of IndicLegalQA)
    data = [{"question": "Which article governs the establishment of the Supreme Court?",
             "answer": "Article 124"}]
    evaluate(data, llm, index)
