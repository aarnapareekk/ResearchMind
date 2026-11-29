import re
from app.llm.embeddings import EmbeddingGenerator
from app.vectorstore.pinecone_store import PineconeStore
from app.llm.clip_embedder import CLIPEmbedder
from app.vectorstore.pinecone_store_clip import PineconeStoreCLIP


class Retriever:
    """
    Hybrid multimodal retriever.

    - text_chunks  → SentenceTransformer → rag-index (384-dim)
    - tables       → SentenceTransformer → rag-index (384-dim)
    - figures      → CLIP cross-modal   → rag-clip-index (512-dim)
    """

    def __init__(self):
        print("\n[..] Initializing Retriever...")

        self.embedder      = EmbeddingGenerator()
        self.store         = PineconeStore()
        self.clip_embedder = CLIPEmbedder()
        self.clip_store    = PineconeStoreCLIP()

        # Base score thresholds
        self.text_min_score   = 0.25
        self.figure_min_score = 0.40
        self.table_min_score  = 0.25

        # Score gap: if a result scores this much below
        # the top result, it is probably not relevant
        self.figure_score_gap = 0.15
        self.table_score_gap  = 0.18

        # Max results per namespace sent to Gemini
        self.max_text_results   = 5
        self.max_figure_results = 3
        self.max_table_results  = 3

        print("[OK] Retriever initialized")

    # ────────────────────────────────────────────────────────────────
    # Helpers
    # ────────────────────────────────────────────────────────────────

    def _contains_phrase(self, query: str, phrase: str) -> bool:
        query  = query.lower()
        phrase = phrase.lower().strip()
        if not phrase:
            return False
        if " " in phrase:
            return phrase in query
        return re.search(
            rf"\b{re.escape(phrase)}\b", query
        ) is not None

    def _truncate_text(
        self,
        text: str,
        max_chars: int = 1400
    ) -> str:
        if not text:
            return ""
        text = str(text).strip()
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n...[truncated]"

    def _apply_score_gap_filter(
        self,
        matches:   list[dict],
        gap:       float,
        max_count: int
    ) -> list[dict]:
        if not matches:
            return []

        sorted_matches = sorted(
            matches,
            key=lambda m: m.get("score", 0.0),
            reverse=True
        )

        top_score = sorted_matches[0].get("score", 0.0)
        min_score = top_score - gap

        filtered = [
            m for m in sorted_matches
            if (m.get("score") or 0.0) >= min_score
        ]

        return filtered[:max_count]

    # ────────────────────────────────────────────────────────────────
    # Paper filter inference
    # ────────────────────────────────────────────────────────────────

    def _infer_paper_filter(self, query: str):
        try:
            ingested = self.store.list_ingested_papers()
        except Exception:
            return None

        if not ingested:
            return None

        aliases_by_key = {
            "attention": [
                "attention",
                "attention is all you need",
                "transformer paper",
                "multi-head attention paper",
            ],
            "bert": [
                "bert",
                "bidirectional encoder representations",
                "masked language model",
                "next sentence prediction",
            ],
            "rag": [
                "rag",
                "retrieval augmented generation",
                "retrieval-augmented generation",
            ],
            "vit": [
                "vit",
                "vision transformer",
                "image is worth 16x16",
            ],
        }

        candidates = []

        for paper in ingested:
            norm   = paper.lower().replace("_", " ").replace("-", " ")
            checks = {paper.lower(), norm}

            for key, aliases in aliases_by_key.items():
                if key in norm or norm in key:
                    checks.update(aliases)

            if any(self._contains_phrase(query, p) for p in checks):
                candidates.append(paper)

        return candidates[0] if len(candidates) == 1 else None

    # ────────────────────────────────────────────────────────────────
    # Match filtering
    # ────────────────────────────────────────────────────────────────

    def _extract_query_terms(self, query: str) -> set[str]:
        if not query:
            return set()

        normalized = re.sub(r"[^a-z0-9]+", " ", str(query).lower()).strip()
        tokens = [t for t in normalized.split() if t not in {
            "a", "an", "the", "for", "and", "or", "of", "to", "in", "on",
            "with", "what", "why", "how", "when", "where", "explain",
            "describe", "show", "compare", "summarize", "paper", "papers"
        }]

        terms = set(tokens)

        if "self attention" in normalized:
            terms.add("self attention")
        if "multi headed" in normalized:
            terms.add("multi headed")
        if "bert" in normalized:
            terms.add("bert")
        if "roberta" in normalized:
            terms.add("roberta")

        return terms

    def _content_contains_query_terms(self, content: str, query_terms: set[str]) -> bool:
        if not query_terms:
            return True

        normalized = re.sub(r"[^a-z0-9]+", " ", str(content or "").lower()).strip()
        if not normalized:
            return False

        for term in sorted(query_terms, key=len, reverse=True):
            normalized_term = re.sub(r"[^a-z0-9]+", " ", str(term).lower()).strip()
            if not normalized_term:
                continue
            if normalized_term in normalized:
                return True

        tokens = set(normalized.split())
        return any(token in tokens for token in query_terms if " " not in str(token))

    def _filter_matches(
        self,
        matches:   list[dict],
        namespace: str,
        top_k:     int,
        query_terms: set[str] | None = None
    ) -> list[dict]:
        if not matches:
            return []

        thresholds = {
            "text_chunks": self.text_min_score,
            "figures":     self.figure_min_score,
            "tables":      self.table_min_score
        }
        min_score = thresholds.get(namespace, 0.0)
        filtered  = []

        for match in matches:
            score = match.get("score", 0.0) or 0.0
            if score < min_score:
                continue

            if namespace == "text_chunks":
                if not match.get("text"):
                    continue
                content = match.get("text", "")
            elif namespace == "figures":
                if not match.get("image_path"):
                    continue
                content = " ".join([
                    str(match.get("description", "") or ""),
                    str(match.get("paper_name", "") or ""),
                    str(match.get("figure_id", "") or "")
                ])
            elif namespace == "tables":
                if not match.get("text"):
                    continue
                content = " ".join([
                    str(match.get("text", "") or ""),
                    str(match.get("paper_name", "") or ""),
                    str(match.get("table_id", "") or "")
                ])
            else:
                content = ""

            if query_terms is not None and not self._content_contains_query_terms(content, query_terms):
                continue

            filtered.append(match)

        return filtered[:top_k]

    # ────────────────────────────────────────────────────────────────
    # CLIP figure retrieval
    # ────────────────────────────────────────────────────────────────

    def _build_figure_query_variants(self, query: str) -> list[str]:
        base_query = str(query or "").strip()
        if not base_query:
            return ["figure diagram"]

        variants = [base_query]
        query_terms = self._extract_query_terms(base_query)

        if query_terms:
            concept_terms = " ".join(sorted(query_terms, key=len, reverse=True)[:4])
            variants.extend([
                f"{concept_terms} figure",
                f"{concept_terms} diagram",
            ])

        if "figure" not in base_query.lower() and "diagram" not in base_query.lower():
            variants.append(f"{base_query} diagram")

        return list(dict.fromkeys([v for v in variants if v]))

    def _retrieve_figures_clip(
        self,
        query:        str,
        top_k:        int,
        paper_filter: str = None
    ) -> list[dict]:
        query_terms = self._extract_query_terms(query)
        query_variants = self._build_figure_query_variants(query)
        merged_matches: dict[tuple, dict] = {}

        for variant in query_variants:
            query_embedding = self.clip_embedder.embed_text(variant)
            raw = self.clip_store.search(
                query_embedding=query_embedding,
                top_k=max(top_k * 3, 12),
                paper_filter=paper_filter
            ) or []

            for match in raw:
                key = (
                    match.get("paper_name"),
                    match.get("image_path"),
                    match.get("figure_id")
                )
                content = " ".join([
                    str(match.get("description", "") or ""),
                    str(match.get("paper_name", "") or ""),
                    str(match.get("figure_id", "") or "")
                ])
                lexical_bonus = 0.05 if self._content_contains_query_terms(content, query_terms) else 0.0
                variant_bonus = 0.02 if variant == query else 0.0
                combined_score = float(match.get("score", 0.0) or 0.0) + lexical_bonus + variant_bonus

                if key not in merged_matches or combined_score > merged_matches[key]["score"]:
                    merged_matches[key] = {
                        **match,
                        "score": combined_score
                    }

        ranked_matches = list(merged_matches.values())
        filtered = self._filter_matches(
            ranked_matches,
            "figures",
            top_k * 3,
            query_terms=query_terms
        )

        if not filtered:
            print("       [SKIP] No figure matches were strongly relevant to the query")
            return []

        result = self._apply_score_gap_filter(
            matches=filtered,
            gap=self.figure_score_gap,
            max_count=self.max_figure_results
        )

        if not result:
            print("       [SKIP] Figure matches did not pass the relevance threshold")
            return []

        print(
            f"       Kept {len(result)}/{len(ranked_matches)} "
            f"(min_score={self.figure_min_score:.2f}, "
            f"gap={self.figure_score_gap:.2f})"
        )

        return result

    # ────────────────────────────────────────────────────────────────
    # Main retrieval
    # ────────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query:        str,
        top_k:        int = 5,
        paper_filter: str = None,
        namespaces:   list[str] = None
    ) -> dict[str, list[dict]]:
        print(f"[..] Retrieving context for query: '{query}'")

        results = {
            "text_chunks": [],
            "figures":     [],
            "tables":      []
        }

        if namespaces is None:
            namespaces = ["text_chunks", "figures", "tables"]

        effective_filter = paper_filter
        if effective_filter is None:
            inferred = self._infer_paper_filter(query)
            if inferred:
                effective_filter = inferred
                print(f"     [AUTO] Paper filter inferred: '{effective_filter}'")

        st_embedding = self.embedder.generate_embeddings([query])[0]
        search_k     = max(top_k * 3, 10)
        query_terms  = self._extract_query_terms(query)

        for ns in namespaces:

            if ns == "figures":
                print(f"     Namespace: [figures] | Method: CLIP")
                try:
                    results["figures"] = self._retrieve_figures_clip(
                        query=query,
                        top_k=top_k,
                        paper_filter=effective_filter
                    )
                except Exception as e:
                    print(f"     [WARN] figures failed: {e}")
                    results["figures"] = []
                continue

            print(f"     Namespace: [{ns}] | Fetching: {search_k}")

            try:
                raw = self.store.search(
                    query_embedding=st_embedding,
                    top_k=search_k,
                    namespace=ns,
                    paper_filter=effective_filter
                ) or []

                filtered = self._filter_matches(
                    raw,
                    ns,
                    search_k,
                    query_terms=query_terms
                )

                if ns == "tables":
                    relevant_tables = []
                    for table in filtered:
                        table_content = " ".join([
                            str(table.get("text", "") or ""),
                            str(table.get("paper_name", "") or ""),
                            str(table.get("table_id", "") or "")
                        ])
                        if self._content_contains_query_terms(table_content, query_terms):
                            relevant_tables.append(table)

                    result = self._apply_score_gap_filter(
                        matches=relevant_tables,
                        gap=self.table_score_gap,
                        max_count=self.max_table_results
                    )
                else:
                    result = filtered[:self.max_text_results]

                if ns == "tables" and not result:
                    print("       [SKIP] No table matches were strongly relevant to the query")

                min_s = {
                    "text_chunks": self.text_min_score,
                    "tables":      self.table_min_score
                }.get(ns, 0.0)

                print(f"       Kept {len(result)}/{len(raw)} (min_score={min_s:.2f})")

                results[ns] = result

            except Exception as e:
                print(f"     [WARN] '{ns}' failed: {e}")
                results[ns] = []

        return results

    def retrieve_multimodal(
        self,
        query:        str,
        top_k:        int = 5,
        paper_filter: str = None
    ) -> dict:
        raw = self.retrieve(
            query=query,
            top_k=top_k,
            paper_filter=paper_filter
        )
        return {
            "text":    raw.get("text_chunks", []) or [],
            "figures": raw.get("figures",     []) or [],
            "tables":  raw.get("tables",      []) or []
        }

    # ────────────────────────────────────────────────────────────────
    # Context formatting
    # ────────────────────────────────────────────────────────────────

    def format_context(
        self,
        results: dict[str, list[dict]]
    ) -> str:
        sections = []

        text_matches = results.get("text_chunks", [])
        if text_matches:
            sections.append("=== Relevant Text ===")
            for i, m in enumerate(text_matches, 1):
                sections.append(
                    f"[Text {i}] "
                    f"(score: {m.get('score', 0.0):.3f}) "
                    f"[Paper: {m.get('paper_name', '?')}]\n"
                    f"{self._truncate_text(m.get('text', ''))}"
                )

        figure_matches = results.get("figures", [])
        if figure_matches:
            sections.append("=== Relevant Figures ===")
            for i, m in enumerate(figure_matches, 1):
                sections.append(
                    f"[Figure {i}] "
                    f"(score: {m.get('score', 0.0):.3f}) "
                    f"[Paper: {m.get('paper_name', '?')}] "
                    f"[Page: {m.get('page', '?')}] "
                    f"[Figure: {m.get('figure_id', '?')}]\n"
                    f"Description: {m.get('description', 'No description')}\n"
                    f"Image: {m.get('image_path', '')}"
                )

        table_matches = results.get("tables", [])
        if table_matches:
            sections.append("=== Relevant Tables ===")
            for i, m in enumerate(table_matches, 1):
                sections.append(
                    f"[Table {i}] "
                    f"(score: {m.get('score', 0.0):.3f}) "
                    f"[Paper: {m.get('paper_name', '?')}] "
                    f"[Page: {m.get('page', '?')}] "
                    f"[Table: {m.get('table_id', '?')}] "
                    f"[{m.get('rows', '?')}×{m.get('cols', '?')}]\n"
                    f"{self._truncate_text(m.get('text', ''), 1600)}"
                )

        return (
            "\n\n".join(sections)
            if sections
            else "No relevant context found."
        )


# Shared singleton — avoids loading CLIP + SentenceTransformer 3 times
_retriever_instance = None

def get_retriever() -> Retriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = Retriever()
    return _retriever_instance
