import argparse

from dotenv import load_dotenv

from src.Tools.web_search import search


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the MAS web search tool.")
    parser.add_argument("query")
    args = parser.parse_args()

    load_dotenv(".env")
    result = search.invoke({"query": args.query})

    if result.startswith("Web search failed:"):
        raise SystemExit(result)

    print(result)


if __name__ == "__main__":
    main()