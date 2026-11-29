from app.agents.reasoning_agent import ReasoningAgent

agent = ReasoningAgent()

state = {
    "query": "Explain attention with figure",

    "retrieved_text": [
        {
            "text": """
Attention is a mechanism that computes a weighted
combination of values based on query-key similarity.
Scaled Dot Product Attention computes

Attention(Q,K,V)=softmax(QK^T/sqrt(dk))V
            """
        }
    ],

    "retrieved_figures": [
        {
            "description": """
Figure 2 shows the Scaled Dot Product Attention.
Queries and Keys are multiplied, scaled,
passed through Softmax and multiplied by Values.
            """
        }
    ],

    "retrieved_tables": []
}

response = agent.run(state)

print("\n===================")
print(response)
print("===================")