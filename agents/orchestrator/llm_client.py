"""
LLM Client
==========
Thin wrapper around the Gemini API (google-generativeai).

Usage
-----
    from agents.orchestrator.llm_client import generate_summary

    text = generate_summary(pipeline_state_dict)
    print(text)

If GOOGLE_API_KEY is not set the function gracefully returns a formatted
plain-text summary built from the structured data, so the pipeline never
crashes just because there is no API key.
"""

import json
import textwrap

from agents.orchestrator.config import GOOGLE_API_KEY, LLM_MODEL, LLM_TEMPERATURE

# ── Try to import google-genai (new SDK) ─────────────────────────────────────
try:
    from google import genai
    from google.genai import types as genai_types
    _GENAI_AVAILABLE = True
except ImportError:
    _GENAI_AVAILABLE = False


def _build_prompt(state: dict) -> str:
    """
    Build a structured prompt from the pipeline state so the LLM can produce
    a clear agronomic prescription narrative.
    """
    disease   = state.get("disease_result",         {}) or {}
    yield_ctx = state.get("yield_context",           {}) or {}
    treatment = state.get("treatment_prescription",  {}) or {}
    env       = state.get("env_context",             {}) or {}

    # Treatment has nested structure from TreatmentAgent
    rec     = treatment.get("recommendation", {})
    env_adv = treatment.get("environmental_advisory", {})

    prompt = textwrap.dedent(f"""
        You are an expert agronomist AI assistant.
        Below are structured outputs from a multi-agent precision-agriculture pipeline.
        Write a concise, friendly prescription report (≤ 200 words) for a farmer.
        Use plain language. Be specific about actions they should take.

        === Environmental Context ===
        Crop              : {env.get('crop', state.get('crop', 'Unknown'))}
        Temperature (°C)  : {env.get('temperature_celsius', state.get('temperature_celsius', '?'))}
        Rainfall (mm)     : {env.get('rainfall_mm', state.get('rainfall_mm', '?'))}
        Weather           : {env.get('weather_condition', state.get('weather_condition', '?'))}
        Soil type         : {env.get('soil_type', state.get('soil_type', '?'))}
        Days to harvest   : {env.get('days_to_harvest', state.get('days_to_harvest', '?'))}

        === Disease Detection (Agent 2) ===
        Plant             : {disease.get('plant', '?')}
        Condition         : {disease.get('condition', '?')}
        Health status     : {disease.get('health_status', '?')}
        Confidence        : {disease.get('confidence_pct', '?')} %

        === Yield Prediction (Agent 3) ===
        Predicted yield   : {yield_ctx.get('predicted_yield_tons_per_ha', '?')} t/ha
        Yield loss risk   : {yield_ctx.get('yield_loss_risk_pct', '?')} %
        R² of model       : {yield_ctx.get('r2_score', '?')}

        === Treatment Recommendation (Agent 4) ===
        Recommended action: {rec.get('treatment_category', treatment.get('treatment_class', '?'))}
        Active substance  : {rec.get('active_substance', '?')}
        Dosage            : {rec.get('recommended_dosage', '?')}
        Spray advisory    : {env_adv.get('advisory', env_adv.get('status', '?'))}

        Write the prescription report now:
    """).strip()

    return prompt


def _fallback_summary(state: dict) -> str:
    """
    Returns a plain-text summary when the Gemini API is unavailable.
    Formats the structured data into a human-readable report.
    """
    disease   = state.get("disease_result",         {}) or {}
    yield_ctx = state.get("yield_context",           {}) or {}
    treatment = state.get("treatment_prescription",  {}) or {}

    # TreatmentAgent nests its data
    rec     = treatment.get("recommendation", {})
    env_adv = treatment.get("environmental_advisory", {})
    action  = rec.get("treatment_category", treatment.get("treatment_class", "?"))
    spray   = env_adv.get("status", "?")
    details = rec.get("active_substance", treatment.get("details", "?"))

    lines = [
        "═══════════════════════════════════════",
        "   DM_projet — Agronomic Report",
        "═══════════════════════════════════════",
        f"Crop          : {state.get('crop', 'Unknown')}",
        "",
        "── Disease Assessment ──────────────────",
        f"  Plant       : {disease.get('plant', '?')}",
        f"  Condition   : {disease.get('condition', '?')}",
        f"  Status      : {disease.get('health_status', '?')}",
        f"  Confidence  : {disease.get('confidence_pct', '?')} %",
        "",
        "── Yield Forecast ──────────────────────",
        f"  Predicted   : {yield_ctx.get('predicted_yield_tons_per_ha', '?')} t/ha",
        f"  Loss risk   : {yield_ctx.get('yield_loss_risk_pct', '?')} %",
        "",
        "── Treatment Plan ──────────────────────",
        f"  Action      : {action}",
        f"  Spray status: {spray}",
        f"  Substance   : {details}",
        "═══════════════════════════════════════",
        "(LLM summary unavailable — set GOOGLE_API_KEY for natural-language report)",
    ]
    return "\n".join(lines)


def get_llm_client():
    """
    Returns a configured Gemini GenerativeModel, or None if unavailable.
    """
    if not _GENAI_AVAILABLE:
        print("[LLM] google-genai not installed — LLM disabled.")
        return None
    if not GOOGLE_API_KEY:
        print("[LLM] GOOGLE_API_KEY not set — LLM disabled.")
        return None
    try:
        client = genai.Client(api_key=GOOGLE_API_KEY)
        print(f"[LLM] Gemini client ready ({LLM_MODEL})")
        return client
    except Exception as exc:
        print(f"[LLM] Failed to initialise Gemini client: {exc}")
        return None


def generate_summary(state: dict) -> str:
    """
    Generate a natural-language agronomic summary from the pipeline state.

    Parameters
    ----------
    state : dict
        The full LangGraph pipeline state after all agents have run.

    Returns
    -------
    str
        A human-readable prescription narrative (from Gemini or fallback).
    """
    client = get_llm_client()

    if client is None:
        return _fallback_summary(state)

    prompt = _build_prompt(state)
    try:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(temperature=LLM_TEMPERATURE),
        )
        return response.text.strip()
    except Exception as exc:
        print(f"[LLM] Gemini call failed: {exc} — using fallback summary.")
        return _fallback_summary(state)
