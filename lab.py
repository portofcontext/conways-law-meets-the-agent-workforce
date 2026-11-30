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
        self.why = ""  # what went wrong, in one line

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
                "extra": {"avp": {"model": {"provider": "simulated"}}},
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
    change = [n for n in ("Billing config", "Pricing page") if f[n]]
    lines = []
    if change:
        lines.append("To change: " + " and ".join(change) + " (Pro is $49 today).")
    else:
        lines.append("I couldn't find where the Pro price is set.")
    if f["Renewals playbook"]:
        lines.append("Account owners must handle the change at each customer's renewal (Renewals playbook).")
    if f["MSA 7.2 Fee changes"]:
        lines.append(
            "Notice: customers need at least 60 days' written notice before their renewal (MSA 7.2). "
            "The new price applies from each customer's next renewal after that, so the earliest go-live "
            "is 60 days after notice goes out."
        )
    elif f["Renewals playbook"]:
        lines.append("The playbook says the customer agreement sets a notice period, but I didn't find it.")
    else:
        lines.append("I found no notice requirement, so it can go live at the start of next quarter.")
    return " ".join(lines)


# ---------------------------------------------------------------------- the three runs

def step_line(n: int, call: str, added: int, context: int, note: str = "") -> None:
    call = call if len(call) <= 38 else call[:37] + "…"
    line = f"  {n:>2}  {call:<38} +{added:>5,} tok  ctx {context:>6,}"
    room = console.width - len(line) - 2
    note = note if len(note) <= room else (note[: max(room - 1, 0)] + "…" if room > 8 else "")
    console.print(
        f"  [dim]{n:>2}[/]  {call:<38} [yellow]+{added:>5,}[/] tok  ctx [bold]{context:>6,}[/]  [dim]{note}[/]"
    )


def run_tool_calls(patience: int, pause: float) -> Run:
    defs = [
        fn("search_docs", "Keyword search across every document Acme has.", {"query": {"type": "string"}}, ["query"]),
        fn("read_doc", "Read a whole document by id.", {"id": {"type": "string"}}, ["id"]),
    ]
    how = (
        f"Simulated LLM: it searches, opens results one at a time from the top, then searches again for "
        f"the next part of the question. It stops after {patience} tool calls."
    )
    run = Run("tool-calls", "One tool call at a time", defs, how)
    queries = ["Pro plan price", "price change notice"]
    read: set[str] = set()
    calls = 0
    for q in queries:
        if calls >= patience:
            break
        hits = acme.search_docs(q)
        calls += 1
        added = run.call("search_docs", {"query": q}, hits, f'search "{q}"')
        step_line(calls, f'search_docs("{q}")', added, run.context, f"{len(hits)} hits")
        time.sleep(pause)
        for hit in [h for h in hits if h["id"] not in read][:5]:
            if calls >= patience:
                break
            doc = acme.read_doc(hit["id"])
            read.add(hit["id"])
            calls += 1
            added = run.call("read_doc", {"id": hit["id"]}, doc, doc["title"])
            step_line(calls, f'read_doc("{hit["id"]}")', added, run.context, doc["title"])
            time.sleep(pause)
    run.finish(compose_answer(run))
    if not run.found()["MSA 7.2 Fee changes"]:
        i, o, _ = run.totals()
        run.why = (
            f"Every result went back through the model, and each turn re-read the growing context: "
            f"{i + o:,} tokens across {run.model_turns()} turns. It gave up after {calls} tool calls, "
            f"before it reached the contract that sets the notice period."
        )
    return run


def run_semantic_search(k: int, pause: float) -> Run:
    defs = [fn("semantic_search", "Find the paragraphs closest in meaning to the query.",
               {"query": {"type": "string"}, "k": {"type": "integer"}}, ["query"])]
    how = f"Simulated LLM: it embeds the question once and reads the top {k} paragraphs."
    run = Run("semantic-search", "Semantic search", defs, how)
    vector = json.loads((HERE / "acme" / "embeddings.json").read_text())["query_vector"]
    hits = acme.semantic_search(vector, k)
    shown = [{"title": h["title"], "score": h["score"], "text": h["text"]} for h in hits]
    added = run.call("semantic_search", {"query": QUESTION, "k": k}, shown, f"top {k} paragraphs")
    step_line(1, f"semantic_search(question, k={k})", added, run.context)
    for h in hits:
        console.print(f"      [dim]{h['score']:.3f}[/]  {h['title']}")
        time.sleep(pause / 2)
    clause_rank = next(
        i + 1 for i, h in enumerate(acme.semantic_search(vector, len(acme.CHUNKS))) if "7.2 Fee changes" in h["text"]
    )
    console.print(f"      [dim]The fee-change clause ranks #{clause_rank} of {len(acme.CHUNKS)} paragraphs.[/]")
    run.finish(compose_answer(run))
    if not run.found()["MSA 7.2 Fee changes"]:
        run.why = (
            f"Search ranks paragraphs by how much they sound like the question. The fee-change clause never "
            f"mentions Pro, so it ranked #{clause_rank} of {len(acme.CHUNKS)} and never made the top {k}."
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
                "program. The model's turns are scripted; the program really runs in pctx's sandbox."
            )
            run = Run("code-mode", "Code Mode on the map", defs, how)
            added = run.call("list_functions", {}, types, "Acme's map as TypeScript types")
            step_line(1, "list_functions()", added, run.context, "Acme.findNode, getNode, readSource")
            time.sleep(pause)
            out = await p.execute_typescript(WALK)
            if not out.success:
                console.print(f"[red]The program failed:[/] {out.stderr}")
                raise SystemExit(1)
            inner = [e for e in out.trace.events if getattr(e, "type", "") == "callback_invocation"]
            added = run.call("execute_typescript", {"code": WALK}, out.output, "the program's return value",
                             thinking="I'll walk the map from the Pro plan in one program and return only the evidence.")
            step_line(2, "execute_typescript(walk the map)", added, run.context,
                      f"{len(inner)} calls ran inside the sandbox")
            for e in inner:
                arg = next(iter(e.args.values()), "")
                console.print(f"      [dim]sandbox  {e.id.split('__')[1]}({json.dumps(arg)})[/]")
                time.sleep(pause / 4)
            console.print(f"      [dim]The model never saw those {len(inner)} results, only what the program returned.[/]")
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
    got = sum(run.found().values())
    ok = got == len(TARGETS)
    summary = Text.assemble(
        (f"Found {got} of {len(TARGETS)}", "bold green" if ok else "bold red"),
        f"  ·  {run.model_turns()} model turns  ·  {i + o:,} tokens",
    )
    console.print()
    console.print(Panel(Group(map_view(run), Text(), summary), title="What the answer needed",
                        title_align="left", border_style="green" if ok else "red", expand=False))
    console.print(Panel(Text(run.answer), title="The agent's answer", title_align="left", border_style="dim"))
    if getattr(run, "why", ""):
        console.print(Panel(Text(run.why), title="Why it went wrong", title_align="left", border_style="red"))


def scoreboard(runs: list[Run]) -> None:
    table = Table(title="Same question, same company, three agents", title_justify="left")
    for col, just in (("Approach", "left"), ("Found", "right"), ("Model turns", "right"),
                      ("Tokens", "right"), ("Est. cost", "right"), ("60-day notice?", "left")):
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
            "model": {"provider": "simulated", "id": "pre-run-llm"},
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
            model="simulated/pre-run-llm",
            seconds=run.seconds,
            totals=Totals.of(trajectory),
        ))
    saved = EvalResults(id=eval_id, name="conways-law-meets-the-agent-workforce", started=datetime.now(UTC), finished=datetime.now(UTC), runs=results)
    (directory / "results.json").write_text(saved.model_dump_json(indent=2))
    return directory


def publish(directory: Path) -> None:
    import segno
    from avp_cli.eval.results import EvalResults
    from avp_cli.eval.share import share

    saved = EvalResults.model_validate_json((directory / "results.json").read_text())
    with console.status("Publishing to agentvoyagerproject.com"):
        shared = share(directory, saved)
    console.print(f"\n[bold green]Your runs are live:[/] [link={shared.url}]{shared.url}[/link]")
    console.print(f"[dim]Until {shared.expires_at:%Y-%m-%d}. Open it on your phone:[/]")
    segno.make(shared.url, error="l").terminal(compact=True)


# ---------------------------------------------------------------------- the three steps

def heading(n: int, title: str, sub: str) -> None:
    console.print()
    console.rule(f"[bold]Step {n} of 4  ·  {title}", align="left")
    console.print(f"[italic]{QUESTION}[/]")
    console.print(f"[dim]{sub}[/]\n")


PAUSE = 0.35


def step_tool_calls() -> None:
    heading(1, "One tool call at a time", "A simulated LLM with search and read tools. It gives up after 8 tool calls.")
    run = run_tool_calls(8, PAUSE)
    run.save()
    show(run)
    console.print("\n[bold]Next:[/] uv run 2_semantic_search.py")


def step_semantic_search() -> None:
    heading(2, "Semantic search", "A simulated LLM embeds the question and reads the top 5 paragraphs.")
    run = run_semantic_search(5, PAUSE)
    run.save()
    show(run)
    console.print("\n[bold]Next:[/] uv run 3_code_mode.py")


def step_code_mode() -> None:
    heading(3, "Code Mode on the context map", "One program walks the links each team wrote. It runs for real in pctx.")
    run = asyncio.run(run_code_mode(PAUSE))
    run.save()
    show(run)
    console.print("\n[bold]Next, when we get to AVP:[/] uv run 4_publish.py")


def step_publish() -> None:
    console.print()
    console.rule("[bold]Step 4 of 4  ·  Compare and publish", align="left")
    # Fill in any step that was skipped, quietly, so the comparison is complete.
    runs = []
    for name, again in (
        ("tool-calls", lambda: run_tool_calls(8, 0)),
        ("semantic-search", lambda: run_semantic_search(5, 0)),
        ("code-mode", lambda: asyncio.run(run_code_mode(0))),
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
