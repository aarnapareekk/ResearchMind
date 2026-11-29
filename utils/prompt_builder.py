def build_prompt(results, question):

    prompt = f"""
User Question:
{question}

Relevant Text:
"""

    for chunk in results["text_chunks"]:
        prompt += "\n"
        prompt += chunk["text"]
        prompt += "\n"

    prompt += "\nRelevant Figures:\n"

    for fig in results["figures"]:
        prompt += (
            f"Figure {fig['figure_id']} "
            f"({fig['paper_name']}): "
            f"{fig['description']}\n"
        )

    prompt += "\nRelevant Tables:\n"

    for table in results["tables"]:
        prompt += table["text"]
        prompt += "\n"

    prompt += """

Answer using BOTH the retrieved text and figures.

When referring to figures mention their figure numbers.

"""

    return prompt
