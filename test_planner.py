"""
Test the Planner Agent through LangGraph.
"""

from app.workflows.graph import graph


def main():
    query = input("Enter your research query: ")

    initial_state = {
        "query": query
    }

    print("\nRunning Planner Agent...\n")

    result = graph.invoke(initial_state)

    print("=" * 60)
    print("FINAL STATE")
    print("=" * 60)

    for key, value in result.items():
        print(f"\n{key}:")
        print(value)


if __name__ == "__main__":
    main()