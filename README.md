# Supervisor Multi-Agent System

![python](https://img.shields.io/badge/python-3.14-3776ab)
![license](https://img.shields.io/badge/license-MIT-007ec6)

**A supervisor routes images, audio and web questions to specialist agents, and an independent judge grades the report.**

A multi-agent architecture with three specialist agents, coordinated by a supervisor. Depending on what you give it, the supervisor sends an image to the vision agent for visual question answering, sends an audio file to the audio agent to be transcribed into text, or sends the question to the research agent to search the web. Once the specialists are done, a report writer brings their results together into one final report.

<p align="center">
  <img src="assets/images/mermaid.png" alt="Supervisor multi-agent workflow" width="700">
</p>

<p align="center">
  <img src="assets/images/demo.gif" alt="A colored run of the multi-agent system" width="800">
</p>

## Design highlights

- **Bounded routing:** each agent runs at most once, and the workflow stops after six steps, so it can never loop forever.
- **Structured decisions:** the supervisor picks the next agent through a typed routing schema, not free text.
- **Independent judge:** the judge runs on a different LLM provider from the agents, because models tend to favor their own writing.
- **Any provider:** the agents run on OpenAI, Anthropic, Google, Groq or a local Ollama model.
- **Clear output:** every speaker is labeled in its own color, so you can follow each step as it happens.

## Getting started

### API keys

The agents can run on any provider in `src/llm.py`, but the project uses **at least two different LLM providers**: one for the agents and a separate one for the judge. LLM judges tend to rate text written by their own model higher than equally good text from other sources ([Panickssery et al., 2024](https://arxiv.org/abs/2404.13076)), so the judge never grades a report written by its own provider.

Pick the agents' provider with `LLM_PROVIDER` (and optionally `LLM_MODEL`):

| `LLM_PROVIDER` | Default model | API key | Extra package |
|---|---|---|---|
| `openai` (default) | `gpt-4o` | `OPENAI_API_KEY` | included |
| `anthropic` | `claude-sonnet-5-5` | `ANTHROPIC_API_KEY` | `langchain-anthropic` |
| `google_genai` | `gemini-2.5-flash` | `GOOGLE_API_KEY` | `langchain-google-genai` |
| `groq` | `llama-3.3-70b-versatile` | `GROQ_API_KEY` | included |
| `ollama` | `llama3.1` | none (runs locally) | `langchain-ollama` |

The other keys:

| Key | Used for |
|---|---|
| `GROQ_API_KEY` | The judge (`qwen/qwen3.8-27b`), which always runs on Groq |
| `OPENAI_API_KEY` | Audio transcription with `whisper-1`, if you pass audio |
| `TAVILY_API_KEY` | Web research |

Because the judge runs on Groq, choose an agent provider other than `groq` when you use `--judge`.

### Installation

Clone this repository (the green **Code** button on GitHub gives you the link), open the project folder, then create a virtual environment and install the dependencies (CI uses Python 3.14):

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

The vision model and processor are downloaded from Hugging Face the first time the vision tool runs.

### Environment variables

Create a `.env` file in the project root. Pick one of these setups.

OpenAI agents (the default):

```dotenv
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
GROQ_API_KEY=your_groq_api_key
```

Anthropic agents:

```dotenv
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-5-5
ANTHROPIC_API_KEY=your_anthropic_api_key
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
GROQ_API_KEY=your_groq_api_key
```

Google agents:

```dotenv
LLM_PROVIDER=google_genai
LLM_MODEL=gemini-2.5-flash
GOOGLE_API_KEY=your_google_api_key
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
GROQ_API_KEY=your_groq_api_key
```

Local agents with Ollama (no agent key needed):

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
GROQ_API_KEY=your_groq_api_key
```

In the last three, `OPENAI_API_KEY` is only needed for audio and `GROQ_API_KEY` only for `--judge`. For Anthropic, Google or Ollama, install its extra package from the table above. API calls may incur charges. Keep `.env` private.

## Run

From the project root, pass a question in quotes, plus any files you want the agents to look at.

Ask about an image:

```bash
python -m src.main "What animal is in this picture, and what color is it?" --image data/dog.jpg
```

Ask about an audio file:

```bash
python -m src.main "What is this recording about?" --audio data/chapter1.mp3
```

Use all three agents at once, and have the judge grade the report. This is the run shown in the GIF above:

```bash
python -m src.main "Summarize the recording, describe the picture, and search the web for the latest news on small language models." \
  --audio data/clip.mp3 --image data/dog.jpg --judge
```

For web research, ask a question that needs current information and pass no files. You can also point `--image` or `--audio` at your own files. Run `python -m src.main --help` for all options.

While it runs, each speaker is labeled in its own color, so you can follow what every agent is doing:

| Label | Color | What it shows |
|---|---|---|
| `[supervisor]` | yellow | Which agent it picks next, why, and the task it hands over |
| `[audio_agent]` | magenta | Calling its tool and returning a result |
| `[vision_agent]` | cyan | Calling its tool and returning a result |
| `[research_agent]` | blue | Calling its tool and returning a result |
| tool names | white | Each tool reporting back when it finishes |
| `[writer]` | green | The final report |
| `[judge]` | red | The judgment, when `--judge` is used |

The judge's verdict from that run:

```json
{
  "answers_request": 5,
  "supported_by_results": true,
  "missing_or_incomplete": [],
  "explanation": "The report fully addresses all three parts of the request: summarizing the audio, describing the image, and providing web-searched news on small language models. All substantive claims in the final report are directly supported by the supplied specialist results, with no unsupported additions."
}
```

`answers_request` is a score from 1 (complete failure) to 5 (every part fully answered).

Tool arguments are printed, including file paths and search queries. The writer summarizes the specialists' results, so a request for a word-for-word transcript or a particular format may not come through exactly.

## How it works

1. The **supervisor** chooses the next specialist and supplies a task, using the request, file paths, and results collected so far.
2. The **audio agent** transcribes audio with OpenAI's `whisper-1`; the **vision agent** answers questions about an image with the local `dandelin/vilt-b32-finetuned-vqa` model; and the **research agent** searches the web with Tavily.
3. Each specialist returns its result to the supervisor. The **writer** produces a report from the request and available results.
4. If requested, a **judge** scores how well the report answers the request from 1 to 5, checks whether its factual claims are supported by the specialist results, and lists anything missing.

Each specialist can run at most once. The supervisor sends the workflow to the writer if it selects an agent that already ran, selects an agent without its required file, or reaches the six-step limit. Because routing is model-driven, the writer can receive incomplete results; check the final report against your request.

## Project structure

```text
src/
  graph.py              Supervisor routing and graph construction
  state.py              Shared state and routing schema
  nodes/                Specialist and writer nodes
  Tools/                Audio, image, and web-search tools
  llm.py                Chat model configuration
  judge.py              Optional report evaluation
  main.py               Command-line entry point
  utils.py              Colored speaker labels
notebooks/              Notebooks for each agent on its own
scripts/                check_search.py, a quick check of the web search tool
assets/images/          Workflow diagram and demo GIF
data/                   Sample audio, short clip and image
tests/                  Unit tests
demo.tape               Script that records the demo GIF with VHS
```

Run the tests with `python -m pytest`. The tests use fakes for external services; passing them does not verify live API access or output quality.

## License

MIT. See [LICENSE](LICENSE).
