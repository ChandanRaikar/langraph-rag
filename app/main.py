from app.ingestion import ingest
from app.graph import ask_question


def main():
    print("=" * 32)
    print("       LANGGRAPH RAG APP")
    print("=" * 32)

    while True:
        print("\n1. Ingest documents")
        print("2. Ask a question")
        print("3. Exit")

        choice = input("\nSelect option: ").strip()

        if choice == "1":
            ingest()

        elif choice == "2":
            question = input("\nAsk your question: ").strip()
            if not question:
                print("Please enter a question.")
                continue

            try:
                result = ask_question(question)
                print("\n========== ANSWER ==========\n")
                print(result["answer"])
                print("\n========== SOURCES ==========")
                for source in result["sources"]:
                    print(
                        f"- {source['source']} | "
                        f"Page: {source['page'] or 'N/A'}"
                    )
            except Exception as exc:
                print(f"RAG query failed: {exc}")

        elif choice == "3":
            print("Goodbye!")
            break

        else:
            print("Invalid option. Choose 1, 2, or 3.")


if __name__ == "__main__":
    main()
