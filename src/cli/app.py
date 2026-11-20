"""
CHANAKYA Interactive CLI Application

Provides a ChatGPT-like conversational terminal interface for cybersecurity analysts:
- Rich formatted output and streaming responses
- Prompt-toolkit powered input with auto-completion and command history
- Seamless blending of natural language incident descriptions and slash commands
- Analyst-in-the-loop decision support
"""

import sys
import os
import logging
from pathlib import Path
from typing import Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.styles import Style

from rich.console import Console
from rich.panel import Panel

from src.config import PROJECT_ROOT, KnowledgeConfig, ForecastConfig, OllamaConfig
from src.knowledge.attack import AttackKnowledge
from src.knowledge.d3fend import DefenseKnowledge
from src.forecasting.predict import ForecastEngine
from src.forecasting.counterfactual import CounterfactualEngine
from src.attack.incident_state import IncidentState
from src.llm.ollama_client import OllamaClient
from src.agent.orchestrator import ChanakyaOrchestrator
from src.cli.ui import (
    console,
    print_banner,
    render_forecast_table,
    render_counterfactual_table,
)
from src.cli.commands import CommandHandler

logger = logging.getLogger(__name__)

COMMANDS = [
    "/status",
    "/forecast",
    "/counterfactual",
    "/defenses",
    "/timeline",
    "/stability",
    "/brief",
    "/lookup",
    "/reset",
    "/export",
    "/mode",
    "/help",
    "/exit",
    "/quit",
]


class ChanakyaCLI:
    """The interactive terminal application for CHANAKYA."""

    def __init__(self):
        # 1. Load Knowledge
        k_cfg = KnowledgeConfig()
        self.attack_knowledge = AttackKnowledge(k_cfg.attack_catalog_path)
        self.defense_knowledge = DefenseKnowledge(k_cfg.defense_catalog_path)

        # 2. Load Incident State
        self.incident_state = IncidentState()

        # 3. Load Forecasting Engine
        f_cfg = ForecastConfig()
        self.forecast_engine = ForecastEngine(
            model_path=f_cfg.model_path,
            attack_knowledge=self.attack_knowledge,
        )

        # 4. Load Counterfactual Engine
        self.counterfactual_engine = CounterfactualEngine(
            forecast_engine=self.forecast_engine,
            defense_knowledge=self.defense_knowledge,
            attack_knowledge=self.attack_knowledge,
        )

        # 5. Connect Ollama LLM (optional / fallback)
        o_cfg = OllamaConfig()
        self.ollama_client = OllamaClient(
            base_url=o_cfg.base_url,
            model=o_cfg.model,
            timeout=o_cfg.timeout,
        )

        # 6. Initialize Orchestrator & Command Handler
        self.orchestrator = ChanakyaOrchestrator(
            incident_state=self.incident_state,
            attack_knowledge=self.attack_knowledge,
            defense_knowledge=self.defense_knowledge,
            forecast_engine=self.forecast_engine,
            counterfactual_engine=self.counterfactual_engine,
            ollama_client=self.ollama_client,
        )

        self.command_handler = CommandHandler(
            incident_state=self.incident_state,
            attack_knowledge=self.attack_knowledge,
            defense_knowledge=self.defense_knowledge,
            forecast_engine=self.forecast_engine,
            counterfactual_engine=self.counterfactual_engine,
        )

        # Autocompletion & Input Session
        self.completer = WordCompleter(COMMANDS, ignore_case=True)
        self.session = PromptSession(
            history=InMemoryHistory(),
            completer=self.completer,
        )
        # Analyst mode is intentionally concise for demonstrations and triage.
        # Research mode preserves the complete provenance and metric narration.
        self.display_mode = "analyst"

    def _render_analyst_response(self, response):
        """Render the decision-relevant subset of a structured agent response."""
        if not (response.extracted_techniques or response.forecast or response.counterfactual):
            console.print(response.text)
            return

        lines = []
        if response.extracted_techniques:
            lines.append("Observed ATT&CK mappings:")
            for item in response.extracted_techniques:
                status = "confirmed" if item.get("evidence_strength") == "supported" else "requires validation"
                lines.append(f"  • {item['technique_id']} — {item['name']} ({status})")
        if response.incident_stage and response.incident_stage != "Unknown":
            lines.append(f"Current stage: {response.incident_stage}")
        if lines:
            console.print(Panel("\n".join(lines), title="Analyst Summary", border_style="cyan"))

        if response.forecast:
            render_forecast_table(response.forecast)
            console.print("[dim]Forecasts are model-conditioned hypotheses; validate them against telemetry.[/dim]")

        results = response.metadata.get("counterfactual_results", [])
        if not results and response.counterfactual:
            results = [response.counterfactual]
        for result in results:
            fp = result.fingerprint
            top = fp.top_suppressed[0] if fp.top_suppressed else None
            shift = (
                f"Top suppressed: {top.technique_id} ({top.shift * 100:+.1f}%)"
                if top else "No suppressed technique recorded."
            )
            text = (
                f"Intervention: {result.defense.name}\n"
                f"Suppressed / redistributed mass: {fp.total_decrease * 100:.2f}% / {fp.total_increase * 100:.2f}%\n"
                f"Intervention Sensitivity: {fp.effectiveness_score * 100:.1f}%\n"
                f"{shift}\n"
                "This is a marginal model-distribution shift, not empirical defense effectiveness."
            )
            console.print(Panel(text, title="Defense Simulation", border_style="yellow"))
        if len(results) > 1:
            console.print("[dim]Each defense was simulated separately against the same baseline; no joint-defense forecast is produced.[/dim]")

    def run(self):
        """Main interaction loop."""
        # Check components status
        model_ready = self.forecast_engine.is_available()
        llm_ready = self.ollama_client.is_available()

        print_banner(
            model_loaded=model_ready,
            llm_connected=llm_ready,
            model_name="CHANAKYA-DCF (BiLSTM Sequence Model)"
        )

        while True:
            try:
                # Custom prompt formatting
                user_input = self.session.prompt("\n[USER] > ")
                clean_input = user_input.strip()

                if not clean_input:
                    continue

                # Handle slash commands
                if clean_input.startswith("/"):
                    if clean_input.lower().startswith("/mode"):
                        mode = clean_input[5:].strip().lower()
                        if mode not in {"analyst", "research"}:
                            console.print("[yellow]Usage: /mode analyst|research[/yellow]")
                        else:
                            self.display_mode = mode
                            console.print(f"[green]Display mode set to {mode.title()} Mode.[/green]")
                        continue
                    keep_running = self.command_handler.execute(clean_input)
                    if not keep_running:
                        break
                    continue

                # Process natural language input through the orchestrator
                with console.status("[bold cyan]CHANAKYA is analyzing adversary behavior and computing forecast...[/bold cyan]"):
                    response = self.orchestrator.process_message(clean_input)

                # Render response
                console.print(f"\n[bold magenta]CHANAKYA:[/bold magenta]")
                if self.display_mode == "research":
                    console.print(response.text)
                else:
                    self._render_analyst_response(response)

                # Research mode also exposes the full single-defense delta table.
                if self.display_mode == "research" and response.counterfactual and not response.metadata.get("defense_bundle"):
                    render_counterfactual_table(response.counterfactual)

            except (KeyboardInterrupt, EOFError):
                console.print("\n[yellow]Session interrupted. Type /exit to quit.[/yellow]")
                break
            except Exception as e:
                logger.error(f"Error processing input: {e}", exc_info=True)
                console.print(f"[red]An error occurred: {e}[/red]")


def main():
    cli = ChanakyaCLI()
    cli.run()


if __name__ == "__main__":
    main()
