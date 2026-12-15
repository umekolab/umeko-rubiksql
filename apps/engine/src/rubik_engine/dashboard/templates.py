"""Bundled fictional dashboard examples; loading never queries a data source.

All examples use the public Dashboard contract. Each call returns independent
models so editing a preview cannot change another user's template selection.
"""

import json
from pathlib import Path

from .models import DashboardTemplate


def list_templates() -> list[DashboardTemplate]:
    """Return the five official templates in library display order."""
    payload = json.loads(Path(__file__).with_name("templates.json").read_text(encoding="utf-8"))
    return [DashboardTemplate.model_validate(item) for item in payload]


def get_template(template_id: str) -> DashboardTemplate:
    """Return an editable copy of one template, or reject an unknown ID."""
    for template in list_templates():
        if template.id == template_id:
            return template
    raise ValueError(f"Unknown dashboard template: {template_id}")
