"""Gradio UI для демонстрации триажа."""

from __future__ import annotations

import gradio as gr

from src.pipeline import TriagePipeline

_pipe: TriagePipeline | None = None


def _get_pipe() -> TriagePipeline:
    global _pipe
    if _pipe is None:
        _pipe = TriagePipeline()
    return _pipe


def run_triage(message: str, context: str) -> str:
    if not message.strip():
        return "Введите сообщение клиента."
    r = _get_pipe().predict(message, context)
    lines = [
        f"Intent: {r['intent']} / {r['sub_intent']} (conf={r['intent_confidence']:.2f})",
        f"Sentiment: {r['sentiment']} | Urgency: {r['urgency']}",
        f"Route: {r['route']['queue']} ({r['route']['priority']}) escalate={r['route']['escalate']}",
        f"Entities: {r['entities']}",
        f"KB: {r['retrieval']['top_doc_ids']}",
        f"Draft status: {r['draft']['status']}",
    ]
    if r["draft"]["status"] == "draft":
        for s in r["draft"]["steps"]:
            lines.append(f"  - [{s['citation']}] {s['text']}")
    else:
        lines.append(f"Refusal: {r['draft'].get('refusal_reason')}")
    return "\n".join(lines)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Telecom Triage Demo") as demo:
        gr.Markdown("# Intelligent Telecom Support Ticket Triage")
        msg = gr.Textbox(label="Client message", lines=3)
        ctx = gr.Textbox(label="Dialog context (optional)", lines=2)
        out = gr.Textbox(label="Pipeline output", lines=16)
        btn = gr.Button("Analyze")
        btn.click(run_triage, inputs=[msg, ctx], outputs=out)
        gr.Examples(
            examples=[
                [
                    "I've been experiencing dropped calls and slow data in downtown Los Angeles.",
                    "A: Thank you for calling.",
                ],
                ["Hi, I'm calling to cancel my mobile service. It's too expensive.", ""],
                ["Sure, my account PIN is 1234.", "A: Please verify your identity."],
            ],
            inputs=[msg, ctx],
        )
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7860)