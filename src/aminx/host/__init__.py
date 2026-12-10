"""Host runtime utilities for inference planning, streaming, and kernel dispatch."""

from __future__ import annotations

from typing import Any

_CAMPAIGN_SINK_EXPORTS: frozenset[str] = frozenset(
  {
    "CampaignSinkInspector",
    "CampaignSinkSummary",
    "UnifiedCampaignSink",
    "inspect_campaign_sink",
  },
)

_XTRAX_CAMPAIGN_EXPORTS: frozenset[str] = frozenset(
  {
    "AminxC3AuditFinding",
    "AminxC3AuditReport",
    "AminxCampaignUnitFn",
    "attach_client_input_hashes",
    "audit_aminx_campaign_seed_policy",
    "compute_xtrax_row_input_hash",
    "make_aminx_unit_fn",
    "rows_from_xtrax",
    "sampling_spec_from_payload",
    "sampling_spec_payload_from_xtrax_row",
    "spec_from_xtrax_row",
    "strip_xtrax_chunk_suffix",
  },
)

__all__ = [
  "AminxC3AuditFinding",
  "AminxC3AuditReport",
  "AminxCampaignUnitFn",
  "CampaignSinkInspector",
  "CampaignSinkSummary",
  "UnifiedCampaignSink",
  "attach_client_input_hashes",
  "audit_aminx_campaign_seed_policy",
  "compute_xtrax_row_input_hash",
  "inspect_campaign_sink",
  "make_aminx_unit_fn",
  "rows_from_xtrax",
  "sampling_spec_from_payload",
  "sampling_spec_payload_from_xtrax_row",
  "spec_from_xtrax_row",
  "strip_xtrax_chunk_suffix",
]


def __getattr__(name: str) -> Any:  # noqa: ANN401
  if name in _CAMPAIGN_SINK_EXPORTS:
    from aminx.io import campaign_sink  # noqa: PLC0415

    return getattr(campaign_sink, name)
  if name in _XTRAX_CAMPAIGN_EXPORTS:
    from aminx.host import xtrax_campaign  # noqa: PLC0415

    return getattr(xtrax_campaign, name)
  msg = f"module {__name__!r} has no attribute {name!r}"
  raise AttributeError(msg)
