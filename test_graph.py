from app.workflows.graph import graph

result = graph.invoke(
    {
        "query": "Explain Figure 3"
    }
)

print(result)