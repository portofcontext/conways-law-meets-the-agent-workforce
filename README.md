# Conway's Law Meets the Agent Workforce

Acme is raising its Pro plan from $49 to $59. What has to change, who needs notice, and when can it go live?

This workshop asks that question three ways and shows you what each agent found, what it missed, and how many tokens it burned:

1. **One tool call at a time.** The agent searches Acme's documents and opens them one by one.
2. **Semantic search.** The agent embeds the question and reads the closest paragraphs.
3. **Code Mode on a context map.** The agent writes one program that walks the links Acme's teams wrote. The program runs for real in [pctx](https://github.com/portofcontext/pctx).

The first two runs simulate the LLM. We ran real LLMs on the same tools, and they behaved the same way.

## 1. Set up

This works on macOS (Apple Silicon) and Linux, and needs `git`. On Windows, use WSL.

Paste this into your terminal:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -fsSL https://pctx.ai/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/portofcontext/conways-law-meets-the-agent-workforce
cd conways-law-meets-the-agent-workforce
```

## 2. An agent that calls tools one at a time

```sh
uv run 1_tool_calls.py
```

## 3. An agent that uses semantic search

```sh
uv run 2_semantic_search.py
```

## 4. An agent that uses Code Mode on a context map

```sh
uv run 3_code_mode.py
```

## 5. Compare and publish

```sh
uv run 4_publish.py
```

This compares all three agents and asks whether to publish them. Type `y` and open the link (or scan the QR code) to see every run step by step on [agentvoyagerproject.com](https://agentvoyagerproject.com).

## 6. Do this on your company's real tools

```sh
pctx login
```

Port of Context builds the map from your teams' tools and documents, with permissions and indexing, and serves it to every agent you use.

Talk to me about your context: [cal.com/patrick-kelly/30min](https://cal.com/patrick-kelly/30min)

## What's in here

- `acme/docs/`: Acme's documents, from the billing config to the customer contract.
- `acme/map.json`: Acme's context map. Each team owns its nodes and writes the links out of them.
- `acme/tools.py`: the tools each agent gets.
- `1_tool_calls.py`, `2_semantic_search.py`, `3_code_mode.py`, `4_publish.py`: the four steps.
- `lab.py`: the agents, the visuals, and the export to AVP trajectories.

Token counts are estimates of what lands in the model's context, priced at Claude Sonnet 4.6 list rates.
