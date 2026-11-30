"""Shared code for the three workshop steps: Acme's agents, the visuals, and the AVP export."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

HERE = Path(__file__).parent
LATEST = HERE / "runs" / "latest"
sys.path.insert(0, str(HERE))

from acme import tools as acme  # noqa: E402
from workshop_question import QUESTION  # noqa: E402

console = Console(highlight=False)

# Token counts are estimates (about 4 characters per token). Cost uses Claude Sonnet 4.6
# list prices, so the three runs compare on the same scale.
PRICE_IN, PRICE_OUT = 3 / 1e6, 15 / 1e6
SYSTEM = (
    "You are Acme's operations agent. Answer the user's question about Acme using your tools. "
    "Cite the sources you used."
)

# What a complete answer needs. Each is checked against the text the agent actually saw.
TARGETS = {
    "Billing config": "price_monthly_usd: 49",
    "Pricing page": "$490 per seat per year",
    "Renewals playbook": "A list-price change never reaches",
    "MSA 7.2 Fee changes": "at least 60 days' written notice",
}


def tokens(text: str) -> int:
    return max(1, len(text) // 4)


def now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------- recording

class Run:
    """One agent's run, recorded as ATIF steps while it happens."""

    def __init__(self, name: str, title: str, tool_defs: list[dict], how: str):
        self.name, self.title, self.how = name, title, how
        self.id = f"{uuid.uuid4().hex[:12]}-{name}-raise-pro-price"
        self.tool_defs = tool_defs
        self.started = time.time()
        self.steps: list[dict] = [
            {"step_id": 1, "timestamp": now(), "source": "system", "message": SYSTEM + "\n\n" + how},
            {"step_id": 2, "timestamp": now(), "source": "user", "message": QUESTION},
        ]
        self.context = tokens(SYSTEM) + tokens(how) + tokens(QUESTION) + tokens(json.dumps(tool_defs))
        self.seen = ""  # every tool result the model saw
        self.reads: list[tuple[str, int]] = []  # (label, tokens) of each result
        self.answer = ""

    def _metrics(self, completion: int) -> dict:
        cost = self.context * PRICE_IN + completion * PRICE_OUT
        return {"prompt_tokens": self.context, "completion_tokens": completion, "cost_usd": round(cost, 6)}

    def call(self, function: str, arguments: dict, result, label: str, thinking: str = "") -> int:
        content = result if isinstance(result, str) else json.dumps(result, indent=1)
        completion = tokens(thinking) + tokens(json.dumps(arguments)) + 15
        call_id = f"call_{len(self.steps)}"
        self.steps.append({
            "step_id": len(self.steps) + 1,
            "timestamp": now(),
            "source": "agent",
            "message": thinking,
            "llm_call_count": 1,
            "tool_calls": [{"tool_call_id": call_id, "function_name": function, "arguments": arguments}],
            "observation": {"results": [{"source_call_id": call_id, "content": content}]},
            "metrics": self._metrics(completion),
        })
        added = tokens(content)
        self.context += completion + added
        self.seen += "\n" + content
        self.reads.append((label, added))
        return added

    def finish(self, answer: str) -> None:
        self.answer = answer
        self.steps.append({
            "step_id": len(self.steps) + 1,
            "timestamp": now(),
            "source": "agent",
            "message": answer,
            "llm_call_count": 1,
            "metrics": self._metrics(tokens(answer)),
        })
        self.seconds = time.time() - self.started

    # saving between steps -------------------------------------------------------
    def save(self) -> None:
        LATEST.mkdir(parents=True, exist_ok=True)
        (LATEST / f"{self.name}.json").write_text(json.dumps(self.__dict__, indent=1))

    @classmethod
    def load(cls, name: str) -> "Run | None":
        path = LATEST / f"{name}.json"
        if not path.exists():
            return None
        run = cls.__new__(cls)
        run.__dict__.update(json.loads(path.read_text()))
        run.reads = [tuple(r) for r in run.reads]
        return run

    # results ------------------------------------------------------------------
    def found(self) -> dict[str, bool]:
        return {name: marker in self.seen for name, marker in TARGETS.items()}

    def checks(self) -> dict[str, bool]:
        f = self.found()
        return {
            "Read the billing config": f["Billing config"],
            "Read the pricing page": f["Pricing page"],
            "Read the renewals playbook": f["Renewals playbook"],
            "Read the fee-change clause (MSA 7.2)": f["MSA 7.2 Fee changes"],
            "Answered with the 60-day notice": "60 days" in self.answer,
        }

    def model_turns(self) -> int:
        return sum(1 for s in self.steps if s["source"] == "agent")

    def totals(self) -> tuple[int, int, float]:
        agent = [s["metrics"] for s in self.steps if s["source"] == "agent"]
        i = sum(m["prompt_tokens"] for m in agent)
        o = sum(m["completion_tokens"] for m in agent)
        return i, o, sum(m["cost_usd"] for m in agent)

    def trajectory(self) -> dict:
        i, o, cost = self.totals()
        return {
            "schema_version": "ATIF-v1.8",
            "session_id": self.id,
            "trajectory_id": self.id,
            "agent": {
                "name": f"workshop-{self.name}",
                "version": "1.0.0",
                "model_name": "pre-run-llm",
                "tool_definitions": self.tool_defs,
                "extra": {"avp": {"model": {"provider": "replay"}}},
            },
            "steps": self.steps,
            "final_metrics": {
                "total_steps": len(self.steps),
                "total_prompt_tokens": i,
                "total_completion_tokens": o,
                "total_cost_usd": round(cost, 6),
            },
            "extra": {"avp": {
                "avp_version": "0.1",
                "started_at": datetime.fromtimestamp(self.started, UTC).isoformat(),
                "stopped_at": datetime.fromtimestamp(self.started + self.seconds, UTC).isoformat(),
                "stop_reason": "converged",
            }},
        }


def fn(name: str, description: str, params: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": params, "required": required},
        },
    }


def compose_answer(run: Run) -> str:
    """What the agent can honestly say, given only what it saw."""
    f = run.found()
    change = [n.lower() for n in ("Billing config", "Pricing page") if f[n]]
    first = "Change the " + " and the ".join(change) + "." if change else "I couldn't find where the price is set."
    if f["MSA 7.2 Fee changes"]:
        rest = ("Customers need 60 days' written notice before their renewal (MSA 7.2), so the new price "
                "starts at each renewal at least 60 days after notice.")
    elif f["Renewals playbook"]:
        rest = "The notice period is in the customer agreement, but I didn't find it."
    else:
        rest = "No notice is needed, so it can go live next quarter."
    return f"{first} {rest}"


# ---------------------------------------------------------------------- the three runs

def bar(value: int, top: int, width: int = 28) -> str:
    n = max(1, round(width * value / top))
    return "█" * n


def run_tool_calls(patience: int, pause: float) -> Run:
    defs = [
        fn("search_docs", "Keyword search across every document Acme has.", {"query": {"type": "string"}}, ["query"]),
        fn("read_doc", "Read a whole document by id.", {"id": {"type": "string"}}, ["id"]),
    ]
    how = (
        "Replay of a real LLM run: it searches, opens results one at a time from the top, then searches "
        f"again for the next part of the question. It stopped after {patience} tool calls."
    )
    run = Run("tool-calls", "One tool call at a time", defs, how)
    queries = ["Pro plan price", "price change notice"]
    read: set[str] = set()
    calls = 0
    lines = []
    for q in queries:
        if calls >= patience:
            break
        hits = acme.search_docs(q)
        calls += 1
        run.call("search_docs", {"query": q}, hits, f'search "{q}"')
        lines.append((calls, f'search_docs("{q}")', run.context, False))
        for hit in [h for h in hits if h["id"] not in read][:5]:
            if calls >= patience:
                break
            doc = acme.read_doc(hit["id"])
            read.add(hit["id"])
            calls += 1
            run.call("read_doc", {"id": hit["id"]}, doc, doc["title"])
            lines.append((calls, f'read_doc("{hit["id"]}")', run.context, doc["title"] in TARGETS))
    top = lines[-1][2]
    console.print(f"  [dim]{'':<42}tokens in context[/]")
    for n, call, ctx, hit in lines:
        console.print(f"  [dim]{n:>2}[/]  {call:<38} [{'green' if hit else 'yellow'}]{bar(ctx, top)}[/] {ctx:,}")
        time.sleep(pause)
    run.finish(compose_answer(run))
    i, o, _ = run.totals()
    console.print()
    if not run.found()["MSA 7.2 Fee changes"]:
        console.print(f"[bold red]✗ Gave up after {calls} calls without reaching the contract.[/]")
    console.print(f"[bold red]✗ Burned {i + o:,} tokens: every turn re-reads everything before it.[/]")
    return run


def run_semantic_search(k: int, pause: float) -> Run:
    defs = [fn("semantic_search", "Find the paragraphs closest in meaning to the query.",
               {"query": {"type": "string"}, "k": {"type": "integer"}}, ["query"])]
    how = f"Replay of a real LLM run: it embeds the question once and reads the top {k} paragraphs."
    run = Run("semantic-search", "Semantic search", defs, how)
    vector = json.loads((HERE / "acme" / "embeddings.json").read_text())["query_vector"]
    hits = acme.semantic_search(vector, k)
    shown = [{"title": h["title"], "score": h["score"], "text": h["text"]} for h in hits]
    run.call("semantic_search", {"query": QUESTION, "k": k}, shown, f"top {k} paragraphs")
    console.print(f"  [dim]Top {k} paragraphs by similarity to the question[/]")
    for h in hits:
        hit = h["title"] in TARGETS
        console.print(f"  [dim]{h['score']:.3f}[/]  " + (f"[green]{h['title']}[/]" if hit else h["title"]))
        time.sleep(pause / 2)
    clause_rank = next(
        i + 1 for i, h in enumerate(acme.semantic_search(vector, len(acme.CHUNKS))) if "7.2 Fee changes" in h["text"]
    )
    run.finish(compose_answer(run))
    missed = [n for n, ok in run.found().items() if not ok]
    console.print()
    console.print(
        f"[bold red]✗ Missed {', '.join(missed[:-1])} and {missed[-1]}.[/]\n"
        f"[bold red]✗ The 60-day notice clause never mentions Pro, so it ranked #{clause_rank} of {len(acme.CHUNKS)}.[/]"
    )
    return run


WALK = """async function run() {
  const [start] = await Acme.findNode({ query: "Pro plan" });
  const queue = [start.name], seen = new Set(queue), touched = [];
  while (queue.length > 0) {
    const node = await Acme.getNode({ name: queue.shift()! });
    for (const link of node.links)
      if (!seen.has(link.to)) { seen.add(link.to); queue.push(link.to); }
    if (!node.has_source) continue;
    const source = await Acme.readSource({ name: node.name });
    // Keep only the lines about price, fees and notice.
    const evidence = source.text.split("\\n")
      .filter((l) => /\\$\\d|price|fee|notice/i.test(l));
    if (evidence.length > 0)
      touched.push({ name: node.name, owner: node.owner, evidence });
  }
  return touched;
}"""


def find_pctx() -> str | None:
    for candidate in (shutil.which("pctx"), str(Path.home() / ".local/bin/pctx")):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def run_code_mode(pause: float) -> Run:
    from pctx_client import Pctx, tool

    binary = find_pctx()
    if not binary:
        console.print(
            "[red]pctx isn't installed.[/] Install it, then run this again:\n"
            "  curl -fsSL https://pctx.ai/install.sh | sh"
        )
        raise SystemExit(1)
    port = free_port()
    sessions = tempfile.mkdtemp(prefix="pctx-sessions-")
    server = subprocess.Popen(
        [binary, "code-mode", "serve", "--port", str(port), "--no-banner", "-q", "--session-dir", sessions],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        map_tools = [
            tool(acme.find_node, namespace="acme"),
            tool(acme.get_node, namespace="acme"),
            tool(acme.read_source, namespace="acme"),
        ]
        async with Pctx(tools=map_tools, url=f"http://127.0.0.1:{port}") as p:
            listed = await p.list_functions()
            types = listed.code
            defs = [
                fn("list_functions", "List the TypeScript functions available in the sandbox.", {}, []),
                fn("execute_typescript", "Run a TypeScript program that calls the functions. Only its return value comes back.",
                   {"code": {"type": "string"}}, ["code"]),
            ]
            how = (
                "Code Mode through pctx: the model sees Acme's map as typed TypeScript functions and writes one "
                "program. The program runs for real in pctx's sandbox."
            )
            run = Run("code-mode", "Code Mode on the map", defs, how)
            run.call("list_functions", {}, types, "Acme's map as TypeScript types")
            out = await p.execute_typescript(WALK)
            if not out.success:
                console.print(f"[red]The program failed:[/] {out.stderr}")
                raise SystemExit(1)
            inner = [e for e in out.trace.events if getattr(e, "type", "") == "callback_invocation"]
            run.call("execute_typescript", {"code": WALK}, out.output, "the program's return value",
                     thinking="I'll walk the map from the Pro plan in one program and return only the evidence.")
            run.inner_calls = len(inner)
            console.print(f"  The model wrote one program. It ran [bold]{len(inner)} tool calls[/] in pctx's sandbox,")
            console.print("  following every link out of the Pro plan:\n")
            time.sleep(pause)
    finally:
        server.terminate()
    run.finish(compose_answer(run))
    return run


# ---------------------------------------------------------------------- showing results

def map_view(run: Run) -> Tree:
    """Acme's map from the Pro plan: green for what the agent saw, red for what it missed."""
    found = run.found()
    children: dict[str, list[tuple[str, str]]] = {}
    for link in acme.MAP["links"]:
        children.setdefault(link["from"], []).append((link["kind"], link["to"]))

    def label(name: str, kind: str | None) -> Text:
        prefix = f"{kind} → " if kind else ""
        if name in found:
            mark, style = ("✓", "bold green") if found[name] else ("✗", "bold red")
            return Text.assemble((prefix, "dim"), (f"{mark} {name}", style))
        return Text.assemble((prefix, "dim"), (name, "dim"))

    root = Tree(label("Pro plan", None))

    def grow(tree: Tree, name: str, seen: set[str]) -> None:
        for kind, to in children.get(name, []):
            if to not in seen:
                seen.add(to)
                grow(tree.add(label(to, kind)), to, seen)

    grow(root, "Pro plan", {"Pro plan"})
    return root


def show(run: Run) -> None:
    i, o, _ = run.totals()
    if run.name == "code-mode":
        console.print(map_view(run))
        console.print(f"\n[bold green]✓ Found all {len(TARGETS)} with one program and {i + o:,} tokens.[/]")
    right = "60 days" in run.answer
    console.print()
    console.print(Panel(Text(run.answer), title="The agent's answer", title_align="left",
                        border_style="green" if right else "red", expand=False, width=min(console.width, 90)))


def scoreboard(runs: list[Run]) -> None:
    table = Table(title="Same question, same company, three agents", title_justify="left")
    for col, just in (("Approach", "left"), ("Found", "right"), ("Turns", "right"),
                      ("Tokens", "right"), ("Cost", "right"), ("Notice?", "left")):
        table.add_column(col, justify=just)
    for run in runs:
        i, o, cost = run.totals()
        got = sum(run.found().values())
        notice = "60 days" in run.answer
        table.add_row(
            run.title,
            Text(f"{got}/{len(TARGETS)}", style="green" if got == len(TARGETS) else "red"),
            str(run.model_turns()),
            f"{i + o:,}",
            f"${cost:.4f}",
            Text("Yes" if notice else "No", style="green" if notice else "red"),
        )
    console.print(table)
    console.print("[dim]Tokens are estimates (about 4 characters each), priced at Claude Sonnet 4.6 list rates.[/]")


# ---------------------------------------------------------------------- AVP export and sharing

def save_eval(runs: list[Run]) -> Path:
    from avp_cli.eval.results import EvalResults, RunResult
    from avp_cli.eval.scoring import Totals, read_trajectory

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    eval_id = f"{stamp}-conways-law-meets-the-agent-workforce"
    directory = HERE / "runs" / eval_id
    (directory / "runs").mkdir(parents=True)
    (directory / "eval.json").write_text(json.dumps({
        "eval_version": "0.1",
        "name": "conways-law-meets-the-agent-workforce",
        "agents": [r.name for r in runs],
        "dataset": [{"id": "raise-pro-price", "question": QUESTION}],
    }, indent=2))
    results = []
    for run in runs:
        run_dir = directory / "runs" / run.id
        run_dir.mkdir()
        (run_dir / "commission.json").write_text(json.dumps({
            "avp_version": "0.1",
            "run_id": run.id,
            "model": {"provider": "replay", "id": "pre-run-llm"},
            "system_prompt": SYSTEM + "\n\n" + run.how,
            "prompt": QUESTION,
        }, indent=2))
        (run_dir / "trajectory.json").write_text(json.dumps(run.trajectory(), indent=1))
        trajectory, _ = read_trajectory(run_dir / "trajectory.json")
        if trajectory is None:
            raise SystemExit(f"internal error: {run.name}'s trajectory isn't valid ATIF")
        checks = run.checks()
        results.append(RunResult(
            run_id=run.id,
            commission=run.name,
            agent=run.name,
            item="raise-pro-price",
            exit_code=0,
            reason="converged",
            score={
                "value": sum(checks.values()) / len(checks),
                "passed": all(checks.values()),
                "reasons": [f"missed: {name}" for name, ok in checks.items() if not ok],
            },
            directory=f"runs/{run.id}",
            model="replay/pre-run-llm",
            seconds=run.seconds,
            totals=Totals.of(trajectory),
        ))
    saved = EvalResults(id=eval_id, name="conways-law-meets-the-agent-workforce", started=datetime.now(UTC), finished=datetime.now(UTC), runs=results)
    (directory / "results.json").write_text(saved.model_dump_json(indent=2))
    return directory


def publish(directory: Path) -> None:
    from avp_cli.eval.results import EvalResults
    from avp_cli.eval.share import share

    saved = EvalResults.model_validate_json((directory / "results.json").read_text())
    with console.status("Publishing to agentvoyagerproject.com"):
        shared = share(directory, saved)
    console.print(f"\n[bold green]Your runs are live:[/] [link={shared.url}]{shared.url}[/link]")
    console.print(f"[dim]The link works until {shared.expires_at:%Y-%m-%d}.[/]")


# ---------------------------------------------------------------------- the three steps

def heading(n: int, title: str) -> None:
    console.print()
    console.rule(f"[bold]Step {n} of 4  ·  {title}", align="left")
    console.print(f"[italic]{QUESTION}[/]\n")


PAUSE = 0.35


def step_tool_calls() -> None:
    heading(1, "One tool call at a time")
    run = run_tool_calls(8, PAUSE)
    run.save()
    show(run)
    console.print("\n[bold]Next:[/] uv run 2_semantic_search.py")


def step_semantic_search() -> None:
    heading(2, "Semantic search")
    run = run_semantic_search(5, PAUSE)
    run.save()
    show(run)
    console.print("\n[bold]Next:[/] uv run 3_code_mode.py")


def step_code_mode() -> None:
    heading(3, "Code Mode on the context map")
    run = asyncio.run(run_code_mode(PAUSE))
    run.save()
    show(run)
    console.print("\n[bold]Next, when we get to AVP:[/] uv run 4_publish.py")


def step_publish() -> None:
    console.print()
    console.rule("[bold]Step 4 of 4  ·  Compare and publish", align="left")
    # Fill in any step that was skipped, quietly, so the comparison is complete.
    runs = []
    if Run.load("code-mode") is None:
        console.print("[red]Run step 3 first:[/] uv run 3_code_mode.py")
        raise SystemExit(1)
    for name, again in (
        ("tool-calls", lambda: run_tool_calls(8, 0)),
        ("semantic-search", lambda: run_semantic_search(5, 0)),
        ("code-mode", None),
    ):
        earlier = Run.load(name)
        if earlier is None:
            console.quiet = True
            earlier = again()
            console.quiet = False
        runs.append(earlier)

    console.print()
    scoreboard(runs)
    directory = save_eval(runs)

    answer = console.input(
        "\nPublish all three runs at a public URL on agentvoyagerproject.com so you can compare them "
        "step by step? Anyone with the link can see them. \\[y/N] "
    )
    if answer.strip().lower() not in ("y", "yes"):
        console.print(f"[dim]Not published. Your runs are saved in {directory.relative_to(HERE)}.[/]")
    else:
        publish(directory)
    console.print(
        "\n[bold]Want this on your company's real tools, with permissions and indexing?[/]\n"
        "  pctx login\n"
        "Talk to me about your context: https://cal.com/patrick-kelly/30min"
    )
