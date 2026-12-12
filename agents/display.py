from __future__ import annotations

from rich.console import Console

from agents.state import AgentState


def log_stage(
    tag: str,
    message: str,
    style: str = "cyan",
    use_rich: bool = True,
    console: Console | None = None,
) -> None:
    if not use_rich:
        print(f"[{tag}] {message}")
        return
    out = console or Console()
    out.print(f"[bold {style}][{tag}][/bold {style}] {message}")


def log_node_update(
    node_name: str,
    state: AgentState,
    use_rich: bool = True,
    console: Console | None = None,
) -> None:
    if node_name == "forecast":
        result = state.get("forecast_result", {})
        model_key = result.get("registry_key", "champion")
        metrics = state.get("forecast_metrics", {})
        preview = ", ".join(f"{k}={v:.2f}" for k, v in sorted(metrics.items()))
        log_stage(
            "FORECAST",
            f"model={model_key} | {preview}",
            style="blue",
            use_rich=use_rich,
            console=console,
        )
        return

    if node_name == "alert":
        hazards = list(state.get("hazards", []))
        if not hazards:
            log_stage(
                "ALERT",
                "No hazards triggered across 6 metrics.",
                style="green",
                use_rich=use_rich,
                console=console,
            )
        else:
            items = ", ".join(f"{h.severity}:{h.metric}={h.value:.1f}" for h in hazards)
            log_stage(
                "ALERT",
                f"{len(hazards)} hazard(s) triggered ({items})",
                style="yellow",
                use_rich=use_rich,
                console=console,
            )
        return

    if node_name == "drift":
        drifts = list(state.get("drift_events", []))
        retrain = state.get("retrain_result") is not None
        if not drifts:
            log_stage(
                "DRIFT",
                "OK (0 data/model drift events).",
                style="green",
                use_rich=use_rich,
                console=console,
            )
        else:
            preview = ", ".join(f"{e.metric}={e.score:.2f}" for e in drifts[:4])
            extra = ", ..." if len(drifts) > 4 else ""
            retrain_note = " | retrain triggered" if retrain else ""
            log_stage(
                "DRIFT",
                f"{len(drifts)} event(s) ({preview}{extra}){retrain_note}",
                style="yellow",
                use_rich=use_rich,
                console=console,
            )
        return

    if node_name == "weather_report":
        report_path = state.get("report_path")
        msg = (
            f"Saved briefing -> {report_path}"
            if report_path
            else "Generated briefing (file save skipped via --noreport)"
        )
        log_stage(
            "REPORT",
            msg,
            style="magenta",
            use_rich=use_rich,
            console=console,
        )


def render_agent_summary(
    state: AgentState,
    trigger: str,
    use_rich: bool = True,
    console: Console | None = None,
) -> None:
    hazards = list(state.get("hazards", []))
    drifts = list(state.get("drift_events", []))
    metrics = dict(state.get("forecast_metrics", {}))
    report_rec = state.get("weather_report")
    report = state.get("report_path") or (
        "text-only (--noreport)" if report_rec is not None else "skipped"
    )

    if not use_rich:
        print(
            f"[DONE] Agents run complete (trigger={trigger}, alerts={len(hazards)}, "
            f"drift_events={len(drifts)}, report={report})"
        )
        if state.get("report_path") is None and report_rec is not None:
            print(report_rec.markdown_body)
        return

    out = console or Console()
    forecast_text = (
        ", ".join(f"{k}={v:.2f}" for k, v in sorted(metrics.items()))
        if metrics
        else "none"
    )
    alert_text = (
        ", ".join(f"[{h.severity}] {h.metric}={h.value:.1f}" for h in hazards)
        if hazards
        else "[green]none[/green]"
    )
    drift_text = (
        f"[yellow]{len(drifts)} event(s)[/yellow] ("
        + ", ".join(f"{e.metric}:{e.score:.2f}" for e in drifts[:4])
        + (", ..." if len(drifts) > 4 else "")
        + ")"
        if drifts
        else "[green]OK (0 events)[/green]"
    )
    retrain_text = (
        "[yellow]triggered[/yellow]"
        if state.get("retrain_result") is not None
        else "not needed"
    )

    out.print(
        f"[bold green][DONE][/bold green] Agents run complete (trigger={trigger})"
    )
    out.print(f"  [bold cyan]Forecast (24h):[/bold cyan] {forecast_text}")
    out.print(f"  [bold cyan]Alerts:[/bold cyan]         {alert_text}")
    out.print(f"  [bold cyan]Drift:[/bold cyan]          {drift_text}")
    out.print(f"  [bold cyan]Retrain:[/bold cyan]        {retrain_text}")
    out.print(f"  [bold cyan]Report:[/bold cyan]         {report}")
    if state.get("report_path") is None and report_rec is not None:
        out.print("")
        out.print(report_rec.markdown_body)
