"""
Mini "Hummingbird-style" semantic search:
- Normalisasi & tokenisasi
- Ekstraksi entitas ringan
- Perluasan sinonim + query rewriting
- Pencocokan semantik (TF-IDF + cosine) + reranking entitas/intent

Jalankan: python hummingbird_mini.py
"""

import re
import math
import string
from collections import defaultdict
from typing import List, Dict, Tuple
from unidecode import unidecode

# --- NLTK (untuk WordNet English) ---
import nltk
from nltk.corpus import stopwords, wordnet as wn
from nltk.stem import WordNetLemmatizer

# Unduh resource saat pertama kali
try:
    _ = stopwords.words("english")
except:
    nltk.download("stopwords")
    nltk.download("wordnet")
    nltk.download("omw-1.4")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ----------------------------------------------------------------------
# 0) CORPUS CONTOH
# ----------------------------------------------------------------------
DOCUMENTS = [
    {
        "id": "doc1",
        "title": "Coffee shop Bandung",
        "text": "Rekomendasi coffee shop buka sampai malam di Bandung, dekat Dago. Harga minuman mulai 18 ribu, ada Wi-Fi dan colokan."
    },
    {
        "id": "doc2",
        "title": "Dentist Bandung",
        "text": "Daftar dokter gigi terpercaya di Bandung yang buka hari kerja hingga pukul 20.00. Tersedia konsultasi ortodonti dan tambal gigi."
    },
    {
        "id": "doc3",
        "title": "Cheap eats near me",
        "text": "Tempat makan murah meriah dekat pusat kota; menu nasi goreng, mie, dan ayam. Buka sekarang hingga tengah malam."
    },
    {
        "id": "doc4",
        "title": "Best fuel-efficient cars",
        "text": "Panduan mobil irit BBM dengan konsumsi rendah untuk perjalanan dalam kota dan luar kota. Termasuk komparasi harga terbaru."
    },
    {
        "id": "doc5",
        "title": "24/7 minimarket hacks breakfast",
        "text": "Ide sarapan kilat dari minimarket: roti, sosis, telur, keju. Praktis, murah, dan kenyang. Cocok saat pagi terburu-buru."
    },
]


# ----------------------------------------------------------------------
# 1) UTIL: NORMALISASI & TOKENISASI
# ----------------------------------------------------------------------
lemmatizer = WordNetLemmatizer()
EN_STOP = set(stopwords.words("english"))
ID_STOP = {
    "yang","dan","di","ke","dari","untuk","pada","itu","ini",
    "ada","dengan","atau","sampai","hingga","serta","saat","karena",
    "yang","nya","dia","kami","kita","aku","saya","kau","kamu",
}

def normalize_text(s: str) -> str:
    """Lowercase, strip accents, remove punctuation excessive spacing."""
    s = s.lower().strip()
    s = unidecode(s)                      # hilangkan aksen
    s = re.sub(r"\s+", " ", s)
    return s

def tokenize_lemmatize(s: str) -> List[str]:
    """Tokenize sederhana + lemmatize (bahasa Inggris lebih optimal)."""
    s = normalize_text(s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    toks = s.split()
    out = []
    for t in toks:
        if t in EN_STOP or t in ID_STOP:
            continue
        # lemmatize hanya untuk kata yang ASCII/English
        if re.fullmatch(r"[a-z]+", t):
            t = lemmatizer.lemmatize(t)
        out.append(t)
    return out

def untokenize(tokens: List[str]) -> str:
    return " ".join(tokens)


# ----------------------------------------------------------------------
# 2) EKSTRAKSI ENTITAS RINGAN (RULE-BASED)
#    - lokasi (daftar mini)
#    - waktu/operasional
#    - "near me" intent
# ----------------------------------------------------------------------
KNOWN_LOCATIONS = {"bandung","jakarta","dago","pusat kota","downtown"}
OPEN_NOW_PATTERNS = [r"buka sekarang", r"open now", r"24/7", r"24 jam"]
NEAR_ME_PATTERNS = [r"dekat sini", r"near me", r"terdekat", r"dekat"]

def extract_entities(query: str) -> Dict[str, List[str]]:
    qn = normalize_text(query)
    ents = {"location": [], "time": [], "near_me": []}
    for loc in KNOWN_LOCATIONS:
        if loc in qn:
            ents["location"].append(loc)
    for pat in OPEN_NOW_PATTERNS:
        if re.search(pat, qn):
            ents["time"].append("open_now")
    for pat in NEAR_ME_PATTERNS:
        if re.search(pat, qn):
            ents["near_me"].append("near_me")
    return ents


# ----------------------------------------------------------------------
# 3) SINONIM & QUERY REWRITING
#    - English via WordNet
#    - Indonesia via kamus mini (boleh kamu perluas)
# ----------------------------------------------------------------------
ID_SYNONYM_MAP = {
    "murah": ["hemat","terjangkau","budget"],
    "kopi": ["coffee","kedai kopi","coffee shop"],
    "tempat makan": ["resto","warung","restaurant","kedai"],
    "buka": ["open","operasional"],
    "terdekat": ["dekat","near","nearby","near me"],
    "irit": ["hemat","efisien"],
    "bbm": ["bahan bakar","fuel"],
    "mobil": ["kendaraan","car","auto"],
    "dokter gigi": ["dentist","klinik gigi"],
}

def english_synonyms(word: str, topk=3) -> List[str]:
    syns = set()
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            w = lemma.name().replace("_"," ").lower()
            if w != word:
                syns.add(w)
            if len(syns) >= topk:
                break
        if len(syns) >= topk:
            break
    return list(syns)

def expand_synonyms(tokens: List[str]) -> Dict[int, List[str]]:
    """
    Kembalikan kandidat sinonim tiap token.
    - Jika token ada di kamus ID, ambil.
    - Jika token english, coba WordNet.
    """
    out = defaultdict(list)
    joined = untokenize(tokens)
    # handle multiword Indonesian keys terlebih dahulu
    for k, vs in ID_SYNONYM_MAP.items():
        if k in joined:
            # tandai sebagai multiword — ganti pada tahap rewrite
            out[joined.index(k)]  # dummy to ensure dict not empty
    # token-level
    for i, t in enumerate(tokens):
        # English WordNet
        if re.fullmatch(r"[a-z]+", t):
            out[i].extend(english_synonyms(t, topk=3))
        # Indonesian manual map (single-word)
        if t in ID_SYNONYM_MAP:
            out[i].extend(ID_SYNONYM_MAP[t])
    return out

def rewrite_queries(query: str, max_variants: int = 6) -> List[str]:
    """
    Buat beberapa varian kueri:
    - ganti sebagian token dgn sinonim
    - tambahkan frasa intent (near me / open now) jika terdeteksi
    """
    base_tokens = tokenize_lemmatize(query)
    syns = expand_synonyms(base_tokens)

    variants = set()
    variants.add(untokenize(base_tokens))

    # substitusi 1 token -> sinonim
    for i, cand in syns.items():
        for s in cand[:2]:  # batasi ledakan kombinasi
            new = base_tokens.copy()
            new[i] = s
            variants.add(untokenize(new))
        if len(variants) >= max_variants:
            break

    # tambahkan intent phrase jika ada near_me / open_now
    ents = extract_entities(query)
    enriched = list(variants).copy()
    if ents["near_me"]:
        for v in list(variants):
            enriched.append(v + " near me")
    if ents["time"]:
        for v in list(variants):
            enriched.append(v + " open now")

    # batasi ukuran akhir
    variants = list(enriched)[: max_variants]
    return variants


# ----------------------------------------------------------------------
# 4) INDEKS & MATCHING (TF-IDF + COSINE)
# ----------------------------------------------------------------------
class MiniSearcher:
    def __init__(self, docs: List[Dict]):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(
            preprocessor=normalize_text,
            tokenizer=tokenize_lemmatize,
            ngram_range=(1,2),
            min_df=1
        )
        self.corpus_texts = [d["text"] for d in docs]
        self.doc_vectors = self.vectorizer.fit_transform(self.corpus_texts)

    def score_queries(self, queries: List[str]) -> List[Tuple[int, float, str]]:
        """Return list of (doc_idx, score, query_variant) sorted by score."""
        qvecs = self.vectorizer.transform(queries)
        sims = cosine_similarity(qvecs, self.doc_vectors)  # shape: [Q, D]
        scored = []
        for qi, q in enumerate(queries):
            for di in range(len(self.docs)):
                scored.append((di, float(sims[qi, di]), q))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


# ----------------------------------------------------------------------
# 5) RERANKING: tambahkan bonus skor untuk kecocokan ENTITAS/INTENT
# ----------------------------------------------------------------------
def intent_bonus(query: str, doc_text: str) -> float:
    q_ents = extract_entities(query)
    d = normalize_text(doc_text)

    bonus = 0.0
    # lokasi
    for loc in q_ents["location"]:
        if loc in d:
            bonus += 0.05
    # open now
    if q_ents["time"]:
        if ("buka" in d and "sekarang" in d) or ("open" in d and "now" in d) or ("24" in d):
            bonus += 0.05
    # near me
    if q_ents["near_me"]:
        if ("dekat" in d) or ("near" in d) or ("terdekat" in d):
            bonus += 0.05
    return bonus


# ----------------------------------------------------------------------
# 6) PIPELINE: dari query -> rewrite -> score -> rerank -> top-k
# ----------------------------------------------------------------------
def hummingbird_search(query: str, topk: int = 3) -> List[Dict]:
    ms = MiniSearcher(DOCUMENTS)
    variants = rewrite_queries(query, max_variants=8)
    scored = ms.score_queries(variants)

    # agregasi skor per dokumen (ambil maksimum varian + bonus intent)
    best_per_doc = {}
    for di, base_score, qv in scored:
        doc = DOCUMENTS[di]
        bonus = intent_bonus(query, doc["text"])
        final = base_score + bonus
        if (di not in best_per_doc) or (final > best_per_doc[di]["score"]):
            best_per_doc[di] = {
                "doc": doc,
                "score": final,
                "by_query": qv,
                "base": base_score,
                "bonus": bonus,
            }

    results = sorted(best_per_doc.values(), key=lambda x: x["score"], reverse=True)
    return results[:topk]


# ----------------------------------------------------------------------
# 7) DEMO
# ----------------------------------------------------------------------

# testing semua 

"""
keyword
        "tempat makan murah dekat sini yang buka sekarang",
        "dokter gigi bandung buka sampai malam",
        "mobil paling irit bbm",
        "coffee shop bandung yang buka malam dekat dago",
        "sarapan cepat di minimarket yang kenyang",
"""
# ----------------------------------------------------------------------
# 8 ) DEMO INTERAKTIF
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("="*80)
    print("🌐 Mini Hummingbird Search (Demo NLP) by Galang Dwiwana Thabrani")
    print("Ketik pertanyaanmu, misalnya:")
    print("- 'tempat makan murah dekat sini yang buka sekarang'")
    print("- 'dokter gigi bandung buka malam'")
    print("- 'mobil paling irit bbm'")
    print("Ketik 'exit' untuk keluar.\n")

    while True:
        query = input("🗣  Masukkan kueri: ")
        if query.lower() in ["exit", "quit", "keluar"]:
            print("Terima kasih! Program selesai.")
            break

        results = hummingbird_search(query, topk=3)
        print("-"*80)
        for i, r in enumerate(results, 1):
            print(f"\n#{i}. [{r['score']:.3f}] {r['doc']['title']}")
            print("   Match (varian kueri):", r["by_query"])
            print("   Base cosine:", round(r["base"], 3), "| Bonus intent:", round(r["bonus"], 3))
            print("   Snippet:", r['doc']['text'])
        print("\n")

import warnings
warnings.filterwarnings("ignore", category=UserWarning)


