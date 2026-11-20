"""
CHANAKYA CLI User Interface

Rich-based terminal styling and layout components:
- System Banner & Status Dashboard
- ATT&CK Badges & Tactic tags
- Probabilistic Forecast Bar Charts
- Counterfactual Delta & Defense Response Fingerprint (DRF) Tables
- Incident Timelines & Security Brief Cards
"""

from typing import Any, Dict, List, Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.progress_bar import ProgressBar
from rich.box import ROUNDED, SIMPLE, DOUBLE, HEAVY

console = Console()


def print_banner(model_loaded: bool = True, llm_connected: bool = False, model_name: str = "CHANAKYA-DCF (BiLSTM)"):
    """Render the primary CHANAKYA startup banner."""
    banner_text = Text()
    banner_text.append("   ██████╗██╗  ██╗ █████╗ ███╗   ██╗ █████╗ ██╗  ██╗██╗   ██╗ █████╗ \n", style="bold cyan")
    banner_text.append("  ██╔════╝██║  ██║██╔══██╗████╗  ██║██╔══██╗██║ ██╔╝╚██╗ ██╔╝██╔══██╗\n", style="bold cyan")
    banner_text.append("  ██║     ███████║███████║██╔██╗ ██║███████║█████╔╝  ╚████╔╝ ███████║\n", style="bold blue")
    banner_text.append("  ██║     ██╔══██║██╔══██║██║╚██╗██║██╔══██║██╔═██╗   ╚██╔╝  ██╔══██║\n", style="bold blue")
    banner_text.append("  ╚██████╗██║  ██║██║  ██║██║ ╚████║██║  ██║██║  ██╗   ██║   ██║  ██║\n", style="bold magenta")
    banner_text.append("   ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝\n", style="bold magenta")
    banner_text.append("\n  AI-Based Cyber-Adversary Forecasting System | Defensive Decision-Support\n", style="italic white")

    model_status = "[bold green]ONLINE (Ready)[/bold green]" if model_loaded else "[bold yellow]OFFLINE (Train or Load Weights)[/bold yellow]"
    llm_status = "[bold green]CONNECTED (Ollama)[/bold green]" if llm_connected else "[bold yellow]STANDALONE (Deterministic Grounding)[/bold yellow]"

    status_str = f"  • ML Forecast Engine: {model_status}\n  • Model Architecture: [cyan]{model_name}[/cyan]\n  • LLM Intelligence:  {llm_status}\n  • Operational Mode:  [bold bright_white]Analyst-in-the-Loop Decision Support[/bold bright_white]"

    panel = Panel(
        banner_text + Text.from_markup(f"\n{status_str}\n\n  Type natural language descriptions of observed attacker actions, or [bold cyan]/help[/bold cyan] for commands."),
        box=ROUNDED,
        border_style="bright_blue",
        title="[bold yellow]CHANAKYA v1.0.0[/bold yellow]",
        subtitle="[dim]BTech Major Project — CSE | Defensive Decision Support System[/dim]",
    )
    console.print(panel)


def print_help():
    """Display available interactive commands."""
    table = Table(title="CHANAKYA Command Reference", box=ROUNDED, border_style="cyan")
    table.add_column("Command", style="bold cyan", width=22)
    table.add_column("Arguments", style="italic yellow", width=18)
    table.add_column("Description", style="white")

    table.add_row("/status", "", "Display current incident state, observed techniques, and active defenses")
    table.add_row("/forecast", "[top_k=5]", "Run ML sequence model to forecast next attacker techniques")
    table.add_row("/counterfactual", "<defense_id|name>", "Simulate defensive intervention & calculate Defense Response Fingerprint")
    table.add_row("/defenses", "", "Browse available D3FEND-aligned defensive interventions")
    table.add_row("/timeline", "", "View chronological attack progression timeline")
    table.add_row("/stability", "", "Analyze forecast stability under input perturbations")
    table.add_row("/brief", "", "Generate executive analyst incident brief")
    table.add_row("/lookup", "<technique_id>", "Look up detailed MITRE ATT&CK technique knowledge")
    table.add_row("/reset", "", "Clear current incident state and reset conversation")
    table.add_row("/export", "[filename]", "Export current incident and forecasts to JSON")
    table.add_row("/mode", "analyst|research", "Switch between concise analyst output and complete research/debug output")
    table.add_row("/help", "", "Show this command guide")
    table.add_row("/exit", "", "Exit CHANAKYA session")

    console.print(table)


def render_forecast_table(forecast: Any):
    """Render rich probability table with visual distribution bars."""
    if not forecast or not forecast.predictions:
        console.print("[yellow]No predictions available.[/yellow]")
        return

    table = Table(
        title=f"Adversary Technique Forecast — Sequence Length: {len(forecast.input_techniques)} | Support: {forecast.support}",
        box=ROUNDED,
        border_style="bright_blue",
    )
    table.add_column("Rank", justify="center", style="bold cyan", width=6)
    table.add_column("Technique ID", style="bold bright_white", width=14)
    table.add_column("Technique Name", style="white", width=28)
    table.add_column("Tactic", style="magenta", width=20)
    table.add_column("Probability", justify="right", style="bold green", width=13)
    table.add_column("Distribution", width=24)

    for p in forecast.predictions:
        prob = p.probability
        pct_str = f"{prob * 100:.1f}%"
        bar_len = int(round(prob * 20))
        bar = "[green]" + "█" * bar_len + "[/green][dim]" + "░" * (20 - bar_len) + "[/dim]"
        table.add_row(
            str(p.rank),
            p.technique_id,
            p.technique_name,
            p.tactic,
            pct_str,
            bar,
        )

    conf_color = "green" if forecast.confidence == "HIGH" else "yellow" if forecast.confidence == "MEDIUM" else "red"
    footer = Text.from_markup(
        f"Forecast Confidence: [{conf_color}]{forecast.confidence}[/{conf_color}]  |  "
        f"Historical Support: [cyan]{forecast.support}[/cyan]  |  "
        f"Conditioned Defense: [italic]{forecast.defense_applied or 'None (Baseline)'}[/italic]"
    )

    console.print(table)
    console.print(Panel(footer, box=SIMPLE, border_style="dim"))


def render_counterfactual_table(result: Any):
    """Render counterfactual comparison and Defense Response Fingerprint."""
    fp = result.fingerprint
    defense = result.defense

    # 1. Defense Summary Panel
    defense_summary = (
        f"[bold cyan]Intervention:[/bold cyan] {defense.name} ([yellow]{defense.defense_id}[/yellow])\n"
        f"[bold cyan]D3FEND Technique:[/bold cyan] {defense.d3fend_id} — {defense.d3fend_name}\n"
        f"[bold cyan]Catalog mitigation mapping (not a guarantee):[/bold cyan] {', '.join(defense.mitigates_techniques) or 'None'}\n"
        f"[bold cyan]Description:[/bold cyan] {defense.description}"
    )
    console.print(Panel(defense_summary, title="[bold yellow]Simulated Defensive Action[/bold yellow]", box=ROUNDED, border_style="yellow"))

    # 2. Probability Shift Table
    table = Table(title="Counterfactual Forecast & Probability Shifts", box=ROUNDED, border_style="bright_magenta")
    table.add_column("Technique ID", style="bold bright_white", width=14)
    table.add_column("Technique Name", style="white", width=26)
    table.add_column("Tactic", style="magenta", width=18)
    table.add_column("Baseline", justify="right", style="cyan", width=10)
    table.add_column("Counterfactual", justify="right", style="yellow", width=16)
    table.add_column("Delta Shift", justify="right", width=14)
    table.add_column("Trend", justify="center", width=8)

    for s in fp.shifts:
        base_str = f"{s.baseline_probability * 100:.1f}%"
        cf_str = f"{s.counterfactual_probability * 100:.1f}%"
        shift_val = s.shift * 100
        shift_str = f"{shift_val:+.1f}%"

        if s.direction == "DECREASED":
            shift_styled = f"[bold green]{shift_str}[/bold green]"
            arrow = "[bold green]▼[/bold green]"
        elif s.direction == "INCREASED":
            shift_styled = f"[bold red]{shift_str}[/bold red]"
            arrow = "[bold red]▲[/bold red]"
        else:
            shift_styled = f"[dim]{shift_str}[/dim]"
            arrow = "[dim]—[/dim]"

        table.add_row(
            s.technique_id,
            s.technique_name,
            s.tactic,
            base_str,
            cf_str,
            shift_styled,
            arrow,
        )

    console.print(table)

    # 3. Defense Response Fingerprint Metrics Panel
    eff_pct = fp.effectiveness_score * 100
    eff_color = "green" if eff_pct > 50 else "yellow" if eff_pct > 25 else "red"

    metrics_text = (
        f"[bold bright_white]Defense Response Fingerprint (DRF) — 175-Technique Distributional Shift:[/bold bright_white]\n"
        f"  • Total Suppressed Mass:             [bold green]{fp.total_decrease*100:.2f}%[/bold green]\n"
        f"  • Redistributed Probability Mass:    [bold red]{fp.total_increase*100:+.2f}%[/bold red]\n"
        f"  • Net Probability Shift:   [bold cyan]{fp.net_probability_sum*100:+.4f}%[/bold cyan] [dim](Conserved: ∑ ΔP ≡ 0)[/dim]\n"
        f"  • Total Variation Dist:    [bold yellow]{fp.total_variation_distance:.4f}[/bold yellow]\n"
        f"  • Jensen-Shannon Div:      [bold magenta]{fp.jensen_shannon_divergence:.4f}[/bold magenta]\n"
        f"  • Intervention Sensitivity: [{eff_color}][bold]{eff_pct:.1f}%[/bold][/{eff_color}] [dim](share of suppressed mass on catalog mitigations)[/dim]\n"
        f"[dim]Interpretation: these are model-distribution shift metrics, not empirical defense effectiveness or risk reduction.[/dim]\n"
        f"[dim]Pure neural defense conditioning reports forecast redistribution under the intervention condition.[/dim]"
    )
    console.print(Panel(metrics_text, title="[bold bright_white]Research Contribution: Mathematical DRF[/bold bright_white]", box=ROUNDED, border_style="cyan"))

    if defense.side_effects:
        side_effects_text = "\n".join(f"  • [yellow]⚠[/yellow] {se}" for se in defense.side_effects)
        side_effects_text = (
            "Source: defense catalog hypothesis. These are not observed attacker responses; the model does not establish that a destructive payload exists.\n"
            + side_effects_text
        )
        console.print(Panel(side_effects_text, title="[bold red]Modelled Possible Consequences (Defense Catalog; Validate)[/bold red]", box=ROUNDED, border_style="red"))


def render_incident_status(state: Any):
    """Render comprehensive incident status dashboard."""
    summary = state.get_status_summary()

    info_lines = [
        f"[bold cyan]Incident ID:[/bold cyan] {summary['incident_id']}",
        f"[bold cyan]Status:[/bold cyan]      {summary['status'].upper()}",
        f"[bold cyan]Attack Stage:[/bold cyan] [bold yellow]{summary['attack_stage']}[/bold yellow]",
        f"[bold cyan]Created:[/bold cyan]     {summary['created_at'][:19]}",
        f"[bold cyan]Observed Techniques ({summary['observed_techniques_count']}):[/bold cyan]",
        f"[bold cyan]Observed Events ({summary['observed_events_count']}):[/bold cyan]",
    ]

    for tid in summary['observed_techniques']:
        info_lines.append(f"  • [bright_white]{tid}[/bright_white]")

    if summary['defense_simulations']:
        info_lines.append(f"\n[bold cyan]Defense Simulations ({len(summary['defense_simulations'])}):[/bold cyan]")
        for d in summary['defense_simulations']:
            info_lines.append(f"  • [yellow]{d} [SIMULATED][/yellow]")
    if summary['defenses_applied']:
        info_lines.append(f"\n[bold cyan]Defenses Applied ({len(summary['defenses_applied'])}):[/bold cyan]")
        for d in summary['defenses_applied']:
            info_lines.append(f"  • [green]{d} [APPLIED][/green]")

    panel = Panel(
        "\n".join(info_lines),
        title="[bold yellow]Active Security Incident State[/bold yellow]",
        box=ROUNDED,
        border_style="bright_blue",
    )
    console.print(panel)


def render_timeline(state: Any):
    """Render chronological attack progression timeline."""
    observations = state.observations
    if not observations:
        console.print("[yellow]No observations recorded in this incident.[/yellow]")
        return

    table = Table(title="Incident Chronological Timeline", box=ROUNDED, border_style="bright_blue")
    table.add_column("Timestamp", style="dim", width=20)
    table.add_column("Techniques", style="bold cyan", width=22)
    table.add_column("Observed Behavior / Description", style="white")

    for obs in observations:
        tech_str = ", ".join(obs.technique_ids)
        table.add_row(
            obs.timestamp[:19],
            tech_str,
            obs.raw_text[:80] + ("..." if len(obs.raw_text) > 80 else "")
        )

    console.print(table)


def render_stability_report(report: Any):
    """Render stability analysis report."""
    color = "green" if report.is_stable else "red"
    text = (
        f"[bold]Forecast Numerical Stability:[/bold] [{color}]{report.stability_rating}[/{color}]\n"
        f"  • Mean Technique Probability Shift: [cyan]{report.mean_shift*100:.2f}%[/cyan]\n"
        f"  • Maximum Perturbation Shift:      [yellow]{report.max_shift*100:.2f}%[/yellow]\n"
        f"  • Model Robustness Evaluation:     {'Passed' if report.is_stable else 'Flagged for Context Sensitivity'}\n"
    )
    if report.warnings:
        text += "\n[bold red]Stability Warnings:[/bold red]\n"
        for w in report.warnings:
            text += f"  ⚠ {w}\n"

    console.print(Panel(text, title="[bold bright_white]Forecast Stability Analysis[/bold bright_white]", box=ROUNDED, border_style=color))
