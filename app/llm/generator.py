from dotenv import load_dotenv

from app.llm.gemini_client import GeminiClient

load_dotenv()


class Generator:
    """
    Uses Gemini 2.5 Flash to generate answers from retrieved context.

    WHY this prompt is slightly flexible:
    - Research papers often mention concepts without defining them directly.
    - If the user asks a broad educational question, the model may explain
      the concept simply, but must connect it back to retrieved paper context.
    - This avoids useless answers like:
      "I could not find this information..."
      when the retrieved context is clearly related.
    """

    def __init__(self):
        self.client = GeminiClient()
        print("[OK] Generator initialized using shared Gemini client")

    def generate(self, query: str, context: str) -> str:
        """
        Generate an answer given a query and retrieved context.

        Args:
            query:   the user's question
            context: formatted string from Retriever.format_context()

        Returns:
            answer string from Gemini

        IMPORTANT:
        This generator is grounded in retrieved context, but allows simple
        educational explanations for broad concepts like NLP, attention,
        transformers, embeddings, retrieval, fine-tuning, etc.
        """

        prompt = f"""You are ResearchMind, an expert but beginner-friendly research assistant.

You are given retrieved context from research papers.

Your job:
Answer the user's question using the retrieved context as the main evidence.

Rules:

1. Use the retrieved context as the primary source.
2. If the user asks about a broad concept such as:
   - natural language processing / NLP
   - attention
   - transformers
   - embeddings
   - retrieval
   - language modeling
   - classification
   - fine-tuning
   - pre-training
   - question answering

   then you MAY give a simple general explanation of the concept,
   but you MUST connect it back to what the retrieved paper context says.

3. Do NOT invent paper-specific details that are not supported by the context.
4. If the retrieved context has no related information at all, say:
   "I could not find this information in the provided papers."

5. If the context does not directly define a term, but discusses examples,
   tasks, or applications of that term, explain it like this:
   - first give a simple definition
   - then say how the paper discusses it

6. Follow the user's requested length and style.
   Examples:
   - If user says "briefly", keep it short.
   - If user says "in 5 points", answer in 5 points.
   - If user says "in 10 lines", answer in about 10 short lines.
   - If user says "easy", use simple language.

7. Mention paper names naturally when useful.
   Do not cite every sentence unnecessarily.

8. Only discuss figures if the retrieved context contains a "Relevant Figures" section.
9. Only discuss tables if the retrieved context contains a "Relevant Tables" section.
10. If figures/tables are not in the context, do not mention them.

Answer style:
- Clear
- Simple
- Helpful
- Not too verbose unless the user asks for detail

=== Retrieved Context ===
{context}

=== User Question ===
{query}

=== Your Answer ==="""

        try:
            response = self.client.generate(prompt)

            if not response or not getattr(response, "text", None):
                return "[ERROR] Gemini returned an empty response."

            return response.text.strip()

        except Exception as e:
            return f"[ERROR] Gemini failed: {e}"