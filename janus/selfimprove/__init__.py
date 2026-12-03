"""Self-improvement orchestration.

run_improve measures a baseline benchmark, then for each round runs the
strategies in order (cheapest first). Each strategy applies one reversible
change; the benchmark is re-measured in a subprocess, and the change is kept
only if the new scorecard beats the baseline, otherwise reverted.

When ``infinite`` is True the loop continues until stopped by:
- ``Ctrl-C`` (KeyboardInterrupt)
- a ``.janus_stop`` file on disk
- hitting ``improve_max_rounds``
- ``improve_consecutive_stagnation`` rounds with no improvement
- token or time budget per round exceeded
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from janus.approval import ApprovalGate
from janus.benchmark import measure_subprocess, preflight
from janus.config import load_settings
from janus.llm import LLM
from janus.memory import Memory
from janus.selfimprove.base import ImproveContext, RoundStats
from janus.selfimprove.code_patcher import CodePatcherStrategy
from janus.selfimprove.finetune import FineTuneStrategy
from janus.selfimprove.prompt_memory import PromptMemoryStrategy
from janus.selfimprove.tool_writer import ToolWriterStrategy

__all__ = ["run_improve"]


def run_improve(
    rounds: int = 1,
    trust: bool = False,
    train: bool = False,
    adopt: bool = False,
    infinite: bool = False,
    console=None,
) -> None:
    s = load_settings()
    s.trust = trust
    s.workspace_abs.mkdir(parents=True, exist_ok=True)
    llm = LLM(s)
    mem = Memory(s.db_path)

    ok, msg = llm.ping()
    if not ok:
        if console:
            console.print(f"[red]Cannot improve:[/] {msg}")
        mem.close()
        return

    mode_label = "continuous" if infinite else f"{rounds} round(s)"
    if console:
        console.print(f"[bold]Self-improvement mode:[/] {mode_label}")

    # Interactive prompter for risky self-edits unless trusting.
    prompter = None
    if console is not None and not trust:
        from rich.prompt import Confirm

        def prompter(tool_name, args, reason):  # noqa: ANN001
            console.print(f"[yellow]Self-edit approval[/] {tool_name}: {reason}")
            for key, val in args.items():
                console.print(f"[bold]{key}[/]:")
                console.print(str(val), markup=False, highlight=False)
            return Confirm.ask("Allow this self-edit?", default=False)

    gate = ApprovalGate(s, prompter=prompter)

    ok, msg = preflight(s, trust)
    if not ok:
        if console:
            console.print(f"[red]Cannot improve:[/] {msg}")
        mem.close()
        return

    strategies = [
        PromptMemoryStrategy(),
        ToolWriterStrategy(gate=gate),
        CodePatcherStrategy(gate=gate),
        FineTuneStrategy(),
    ]

    if console:
        console.print("[bold]Measuring baseline...[/]")
    baseline = measure_subprocess(trust=trust)
    if console:
        console.print(f"baseline: {baseline.success_rate:.0%} success, "
                      f"{baseline.total_tokens} tokens, {baseline.total_seconds:.0f}s")

    ctx = ImproveContext(settings=s, llm=llm, memory=mem, console=console)
    stats = RoundStats()
    round_start_time = time.monotonic()

    while True:
        stats.round_number += 1
        stats.reset_per_round()

        # --- Budget checks ---
        if s.improve_max_rounds and stats.round_number > s.improve_max_rounds:
            if console:
                console.print(
                    f"[yellow]max_rounds={s.improve_max_rounds} reached; "
                    f"stopped after {stats.round_number} round(s)[/]"
                )
            break

        if _check_stopfile(s, console):
            if console:
                console.print("[yellow]Stop file detected; stopping improvement loop[/]")
            break

        elapsed_round = time.monotonic() - round_start_time
        if elapsed_round > s.improve_round_budget_seconds:
            if console:
                console.print(
                    f"[yellow]round budget ({s.improve_round_budget_seconds}s) exceeded; "
                    f"stopped after {stats.round_number} round(s)[/]"
                )
            break

        if console:
            console.print(f"\n[bold]=== Round {stats.round_number} ===[/]")
            console.print(
                f"[dim]budget: "
                f"{s.improve_round_budget_seconds:.0f}s elapsed "
                f"({elapsed_round:.0f}s), "
                f"{s.improve_max_rounds} rounds max ({stats.round_number} done)[/]"
            )

        round_improvements = 0

        for strat in strategies:
            # Per-strategy token budget (rough guard)
            if llm.tokens_used - stats.total_round_tokens > s.improve_round_budget_tokens:
                if console:
                    console.print(
                        f"[dim]round token budget ({s.improve_round_budget_tokens}) exceeded; "
                        f"skipping remaining strategies[/]"
                    )
                break

            change = strat.propose(ctx)
            if change is None:
                continue
            if console:
                console.print(f"[bold]Testing[/] {strat.name}: {change.description}")
            candidate = measure_subprocess(trust=trust)
            better, why = candidate.is_better_than(baseline, s.bench_min_gain)
            if better:
                change.keep()
                baseline = candidate
                round_improvements += 1
                stats.record_improvement(strat.name)
                if console:
                    console.print(f"[green]KEEP[/] {strat.name}: {why}")
            else:
                change.revert()
                if console:
                    console.print(f"[red]REVERT[/] {strat.name}: {why}")

        # Record stagnation if nothing improved this round
        if round_improvements == 0:
            stats.record_stagnation()
        else:
            stats.total_round_tokens += llm.tokens_used
            if console:
                console.print(
                    f"[bold]Round {stats.round_number}:[/] {round_improvements} improvement(s)"
                )

        # --- Check exit conditions ---
        if not infinite:
            # Finite mode: this was the last round
            break

        if stats.consecutive_stagnation >= s.improve_consecutive_stagnation:
            if console:
                console.print(
                    f"[yellow]Stagnation: {stats.consecutive_stagnation} consecutive "
                    f"round(s) with no improvement; stopping.[/]"
                )
            break

        # --- Periodic training cycle ---
        if train and s.improve_train_interval and \
                stats.round_number % s.improve_train_interval == 0:
            if console:
                console.print("\n[bold]=== Self-training ===[/]")
            from janus.train.pipeline import run_training_cycle
            # Adopting a new model is a risky action; gate it unless trusting.
            do_adopt = adopt
            if adopt and not trust and gate.prompter is not None:
                do_adopt = gate.prompter("adopt_model", {"adopt": True},
                                         "adopt a newly trained model as the active model")
            outcome = run_training_cycle(s, mem, adopt=do_adopt, console=console)
            if console:
                console.print(f"[bold]train:[/] {outcome.status} — {outcome.detail}")
            # A successful adoption changes the model that future rounds will test,
            # so we don't need to do anything special here — the next round's
            # measure_subprocess will pick up the new model automatically.

        # --- Cooldown before next round ---
        if infinite and stats.round_number < s.improve_max_rounds:
            if console:
                console.print(
                    f"[dim]cooldown: {s.improve_round_sleep}s "
                    f"(stagnation={stats.consecutive_stagnation}, "
                    f"improvements={stats.total_improvements} total)[/]"
                )
            if _sleep_interruptible(s.improve_round_sleep, s, console):
                break  # stopfile appeared during cooldown

    # --- Summary ---
    if console:
        console.print("\n[bold]=== Improvement summary ===[/]")
        console.print(f"rounds attempted: {stats.round_number}")
        console.print(f"total improvements: {stats.total_improvements}")
        if stats.strategies_improved:
            console.print("improvements by strategy:")
            for name, count in sorted(
                stats.strategies_improved.items(), key=lambda kv: -kv[1]
            ):
                console.print(f"  {name}: {count}")
        console.print(f"final baseline: {baseline.success_rate:.0%} success, "
                      f"{baseline.total_tokens} tokens, {baseline.total_seconds:.0f}s")
    mem.close()


def _check_stopfile(s, console) -> bool:
    """Return True and print a message if the stopfile exists."""
    if s.stopfile.exists():
        return True
    return False


def _sleep_interruptible(seconds: int, s, console) -> bool:
    """Sleep for up to ``seconds`` seconds, waking early if the stopfile appears.
    
    Returns True if the stopfile was found during the wait.
    """
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        # Check every second so the stopfile is responsive
        time.sleep(min(1.0, remaining))
        if s.stopfile.exists():
            if console:
                console.print("[dim]stopfile detected during cooldown; aborting[/]")
            return True
