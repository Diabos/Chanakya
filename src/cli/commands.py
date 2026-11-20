"""
CHANAKYA CLI Command Handler

Processes slash commands entered in the terminal:
- /help, /status, /forecast, /counterfactual, /defenses, /timeline,
  /stability, /brief, /lookup, /reset, /export, /exit
"""

import sys
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from src.attack.incident_state import IncidentState
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.forecasting.predict import ForecastEngine
from src.forecasting.counterfactual import CounterfactualEngine
from src.forecasting.uncertainty import StabilityAnalyzer
from src.cli.ui import (
    console,
    print_help,
    render_forecast_table,
    render_counterfactual_table,
    render_incident_status,
    render_timeline,
    render_stability_report,
)

logger = logging.getLogger(__name__)


class CommandHandler:
    """Dispatches CLI slash commands to appropriate handlers."""

    def __init__(
        self,
        incident_state: IncidentState,
        attack_knowledge: AttackKnowledge,
        defense_knowledge: DefenseKnowledge,
        forecast_engine: Optional[ForecastEngine] = None,
        counterfactual_engine: Optional[CounterfactualEngine] = None,
    ):
        self.incident_state = incident_state
        self.attack_knowledge = attack_knowledge
        self.defense_knowledge = defense_knowledge
        self.forecast_engine = forecast_engine
        self.counterfactual_engine = counterfactual_engine
        self.stability_analyzer = StabilityAnalyzer(forecast_engine) if forecast_engine else None

    def execute(self, command_line: str) -> bool:
        """
        Execute command. Returns True to continue running, False to exit.
        """
        parts = command_line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        if cmd in ("/exit", "/quit"):
            console.print("[yellow]Exiting CHANAKYA. Stay secure.[/yellow]")
            return False

        elif cmd == "/help":
            print_help()

        elif cmd == "/status":
            render_incident_status(self.incident_state)

        elif cmd == "/forecast":
            self._handle_forecast(args)

        elif cmd == "/counterfactual":
            self._handle_counterfactual(args)

        elif cmd == "/defenses":
            self._handle_defenses()

        elif cmd == "/timeline":
            render_timeline(self.incident_state)

        elif cmd == "/stability":
            self._handle_stability()

        elif cmd == "/brief":
            self._handle_brief()

        elif cmd == "/lookup":
            self._handle_lookup(args)

        elif cmd == "/reset":
            self._handle_reset()

        elif cmd == "/export":
            self._handle_export(args)

        else:
            console.print(f"[red]Unknown command: {cmd}[/red]. Type [cyan]/help[/cyan] for available commands.")

        return True

    def _handle_forecast(self, args: str):
        """Execute forecast command."""
        # Use chronological sequence (with repetitions) for forecasting
        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            console.print("[yellow]No observed techniques in current incident. Describe attacker actions first.[/yellow]")
            return

        if not self.forecast_engine or not self.forecast_engine.is_available():
            console.print("[red]Forecasting engine is offline. Train or load model checkpoint first.[/red]")
            return

        top_k = 5
        if args:
            try:
                top_k = int(args.strip())
            except ValueError:
                pass

        try:
            forecast = self.forecast_engine.forecast(
                technique_ids=techniques,
                top_k=top_k,
                temperature=1.0,
            )
            render_forecast_table(forecast)
            self.incident_state.add_forecast(
                input_techniques=techniques,
                predictions=forecast.to_dict_list(),
                confidence=forecast.confidence,
                support=forecast.support,
                is_counterfactual=False,
            )
        except Exception as e:
            console.print(f"[red]Forecasting error: {e}[/red]")

    def _handle_counterfactual(self, args: str):
        """Execute counterfactual simulation command."""
        if not args.strip():
            console.print("[yellow]Usage: /counterfactual <defense_id or name>[/yellow]")
            console.print("Example: [cyan]/counterfactual isolate_host[/cyan] or [cyan]/counterfactual enable_mfa[/cyan]")
            return

        target = args.strip()
        defense = self.defense_knowledge.get_defense(target)
        if not defense:
            matches = self.defense_knowledge.search_defenses(target)
            if matches:
                defense = matches[0]
            else:
                console.print(f"[red]Defense '{target}' not found in catalog. Run /defenses to see available interventions.[/red]")
                return

        # Use chronological sequence (with repetitions) for counterfactual simulation
        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            console.print("[yellow]No observed techniques to simulate defense on. Record attacker actions first.[/yellow]")
            return

        if not self.counterfactual_engine or not self.counterfactual_engine.is_available():
            console.print("[red]Counterfactual engine offline (model weights not loaded).[/red]")
            return

        try:
            result = self.counterfactual_engine.simulate_defense(
                observed_techniques=techniques,
                defense_id=defense.defense_id,
            )
            render_counterfactual_table(result)
            self.incident_state.add_defense_action(defense.defense_id, defense.name)
            self.incident_state.add_forecast(
                input_techniques=techniques,
                predictions=result.counterfactual.to_dict_list(),
                confidence=result.counterfactual.confidence,
                support=result.counterfactual.support,
                is_counterfactual=True,
                defense_applied=defense.defense_id,
                defense_name=defense.name,
            )
        except Exception as e:
            console.print(f"[red]Counterfactual simulation error: {e}[/red]")

    def _handle_defenses(self):
        """List all defensive interventions."""
        defenses = self.defense_knowledge.get_all_defenses()
        table = Table(title="D3FEND-Aligned Defensive Interventions Catalog", box=Panel.box if hasattr(Panel, "box") else None)
        table.add_column("Defense ID", style="bold cyan", width=26)
        table.add_column("Defense Name", style="bold bright_white", width=26)
        table.add_column("D3FEND ID", style="yellow", width=14)
        table.add_column("Mitigates Techniques", style="green")

        for d in defenses:
            table.add_row(
                d.defense_id,
                d.name,
                d.d3fend_id,
                ", ".join(d.mitigates_techniques[:4]) + ("..." if len(d.mitigates_techniques) > 4 else "")
            )
        console.print(table)

    def _handle_stability(self):
        """Run stability analysis."""
        techniques = self.incident_state.get_technique_sequence()
        if not techniques:
            console.print("[yellow]No observed techniques to test stability on.[/yellow]")
            return
        if not self.stability_analyzer or not self.forecast_engine.is_available():
            console.print("[red]Forecast model offline for stability testing.[/red]")
            return

        report = self.stability_analyzer.analyze_sequence_stability(techniques)
        render_stability_report(report)

    def _handle_brief(self):
        """Generate executive brief."""
        brief = self.incident_state.generate_brief()
        console.print(Panel(brief, title="[bold bright_white]Executive Security Incident Brief[/bold bright_white]", border_style="cyan"))

    def _handle_lookup(self, args: str):
        """Lookup technique."""
        tid = args.strip().upper()
        if not tid:
            console.print("[yellow]Usage: /lookup <Txxxx>[/yellow]")
            return
        tech = self.attack_knowledge.get_technique(tid)
        if not tech:
            console.print(f"[red]Technique {tid} not found in ATT&CK catalog.[/red]")
            return
        tactics = self.attack_knowledge.get_tactic_for_technique(tid)
        tactic_names = ", ".join(t.name for t in tactics)

        text = (
            f"[bold cyan]ID:[/bold cyan] {tech.technique_id}\n"
            f"[bold cyan]Name:[/bold cyan] {tech.name}\n"
            f"[bold cyan]Tactics:[/bold cyan] {tactic_names}\n"
            f"[bold cyan]URL:[/bold cyan] {getattr(tech, 'url', f'https://attack.mitre.org/techniques/{tech.technique_id}/')}\n\n"
            f"[bold cyan]Description:[/bold cyan]\n{tech.description}"
        )
        console.print(Panel(text, title=f"[bold yellow]{tech.technique_id} — {tech.name}[/bold yellow]", border_style="blue"))

    def _handle_reset(self):
        """Reset incident state."""
        self.incident_state.reset()
        console.print("[bold green]✔ Incident state reset successfully. Ready for a new investigation.[/bold green]")

    def _handle_export(self, args: str):
        """Export state to JSON."""
        filename = args.strip() or f"incident_{self.incident_state.incident_id}.json"
        p = Path(filename)
        data = self.incident_state.to_dict()
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        console.print(f"[bold green]✔ Incident state exported to {p.resolve()}[/bold green]")
