# Agents need a map

Acme is raising its Pro plan from $49 to $59. What has to change, who needs notice, and when can it go live?

This repo asks that question three ways and shows you what each agent found, what it missed, and how many tokens it burned:

1. **One tool call at a time.** A simulated agent searches Acme's documents and opens them one by one.
2. **Semantic search.** A simulated agent embeds the question and reads the closest paragraphs.
3. **Code Mode on a context map.** The agent writes one program that walks the links Acme's teams wrote. The program runs for real in [pctx](https://github.com/portofcontext/pctx).

## Run it

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh  # uv, if you don't have it
curl -fsSL https://pctx.ai/install.sh | sh      # pctx, for Code Mode
git clone https://github.com/portofcontext/agent-map-workshop && cd agent-map-workshop
uv run workshop.py
```

No API key, no Docker.

At the end, the script saves all three runs as [AVP](https://agentvoyagerproject.com) trajectories and offers to publish them at a public URL so you can compare them step by step.

Try `uv run workshop.py --patience 12` to give the tool-calling agent more rope, or `--k 10` to give search more results.

## What's in here

- `acme/docs/`: Acme's documents, from the billing config to the customer contract.
- `acme/map.json`: Acme's context map. Each team owns its nodes and writes the links out of them.
- `acme/tools.py`: the tools each agent gets.
- `workshop.py`: the three runs, the scoreboard and the AVP export.

The first two agents are scripted to behave the way agents usually do. Their token counts are estimates of what would land in a model's context, and costs use Claude Sonnet 4.6 list prices.

## Do this on your company's real tools

```sh
pctx login
```

Port of Context builds the map from your team's tools and documents, with permissions and indexing, and serves it to every agent you use. Large company? Book a demo at [pctx.ai](https://pctx.ai).
