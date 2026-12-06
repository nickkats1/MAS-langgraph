from rich.console import Console

console = Console()

COLORS = {
    "supervisor": "yellow",
    "audio_agent": "magenta",
    "vision_agent": "cyan",
    "research_agent": "blue",
    "writer": "green",
    "judge": "red",
}


def say(speaker: str, text: str) -> None:
    console.print(f"[{speaker}]", style=f"bold {COLORS.get(speaker, 'white')}", end=" ", markup=False, highlight=False, soft_wrap=True)
    console.print(text, markup=False, highlight=False, soft_wrap=True)