import argparse

from dotenv import load_dotenv

from src.graph import build_graph
from src.judge import judge_report
from src.state import MAState
from src.utils import say


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ask the multi-agent system a question.")
    parser.add_argument("request", help="What you would like the agents to do")
    parser.add_argument("--audio", help="Path to an audio file, if needed")
    parser.add_argument("--image", help="Path to an image file, if needed")
    parser.add_argument("--judge", action="store_true", help="Have a separate model grade the report")
    args = parser.parse_args(argv)

    load_dotenv(".env")
    state: MAState = {"user_request": args.request}
    if args.audio:
        state["audio_path"] = args.audio
    if args.image:
        state["image_path"] = args.image

    result = build_graph().invoke(state)
    print()
    say("writer", "final report:\n" + result["final_report"])

    if args.judge:
        print()
        say("judge", "evaluation:\n" + judge_report(result).model_dump_json(indent=2))


if __name__ == "__main__":
    main()