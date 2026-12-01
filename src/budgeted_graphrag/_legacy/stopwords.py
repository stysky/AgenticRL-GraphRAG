"""Built-in stopword list used by grounding term-overlap checks (DESIGN 6.7).

The list is intentionally small (about 50 entries for each language family) and
is also reused by the BM25 tokenizer.  It is a closed, deterministic list.
"""

STOPWORDS: frozenset[str] = frozenset(
    {
        # Chinese function words
        "的", "了", "是", "在", "和", "与", "及", "对", "为", "被", "把",
        "从", "到", "中", "上", "下", "而", "或", "也", "都", "就", "有",
        "无", "不", "这", "那", "其", "之", "以", "于", "由", "等", "一个",
        "一种", "我们", "他们", "她们", "它们", "这个", "那个", "哪些", "什么",
        # English function words
        "the", "a", "an", "of", "and", "or", "to", "in", "on", "at", "by",
        "for", "with", "is", "are", "was", "were", "be", "been", "being",
        "as", "that", "this", "these", "those", "it", "its", "from", "which",
        "who", "whom", "whose", "what", "when", "where", "why", "how",
        "not", "no", "but", "if", "then", "than", "so", "such", "into",
        "during", "over", "under", "between", "within", "without", "about",
        "after", "before", "also", "can", "could", "may", "might", "must",
        "shall", "should", "will", "would", "have", "has", "had", "do", "does",
        "did", "there", "their", "they", "he", "she", "we", "you", "i",
    }
)
