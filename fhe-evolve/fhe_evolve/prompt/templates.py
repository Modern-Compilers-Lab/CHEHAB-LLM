"""
Prompt templates for FHE-Evolve.

The authoritative templates live in ``prompts/defaults/*.txt`` and are
overridden by ``prompts/veclang/*.txt`` (or any custom template directory).
The Python constants below are kept ONLY for backward compatibility with
tests that import ``DEFAULT_TEMPLATES``.  They are never used at runtime —
``TemplateManager`` loads from the filesystem.
"""

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Legacy Python constants (not used at runtime — .txt files are canonical)
# -----------------------------------------------------------------------

BASE_SYSTEM_TEMPLATE = "(loaded from prompts/defaults/system_message.txt)"
BASE_EVALUATOR_SYSTEM_TEMPLATE = "(loaded from prompts/defaults/evaluator_system_message.txt)"
FULL_REWRITE_USER_TEMPLATE = "(loaded from prompts/defaults/full_rewrite_user.txt)"
EVOLUTION_HISTORY_TEMPLATE = "(loaded from prompts/defaults/evolution_history.txt)"
PREVIOUS_ATTEMPT_TEMPLATE = "(loaded from prompts/defaults/previous_attempt.txt)"
TOP_PROGRAM_TEMPLATE = "(loaded from prompts/defaults/top_program.txt)"
INSPIRATIONS_SECTION_TEMPLATE = "(loaded from prompts/defaults/inspirations_section.txt)"
INSPIRATION_PROGRAM_TEMPLATE = "(loaded from prompts/defaults/inspiration_program.txt)"
EVALUATION_TEMPLATE = "(loaded from prompts/defaults/evaluation.txt)"

# Kept for backward compatibility with tests that check key membership.
DEFAULT_TEMPLATES = {
    "system_message": BASE_SYSTEM_TEMPLATE,
    "evaluator_system_message": BASE_EVALUATOR_SYSTEM_TEMPLATE,
    "full_rewrite_user": FULL_REWRITE_USER_TEMPLATE,
    "evolution_history": EVOLUTION_HISTORY_TEMPLATE,
    "previous_attempt": PREVIOUS_ATTEMPT_TEMPLATE,
    "top_program": TOP_PROGRAM_TEMPLATE,
    "inspirations_section": INSPIRATIONS_SECTION_TEMPLATE,
    "inspiration_program": INSPIRATION_PROGRAM_TEMPLATE,
    "evaluation": EVALUATION_TEMPLATE,
}


class TemplateManager:
    """Manages templates with cascading override support"""

    def __init__(self, custom_template_dir: Optional[str] = None):
        self.default_dir = Path(__file__).parent.parent / "prompts" / "defaults"
        self.custom_dir = Path(custom_template_dir) if custom_template_dir else None

        self.templates = {}
        self.fragments = {}

        # 1. Load defaults
        self._load_from_directory(self.default_dir)

        # 2. Override with custom templates (if provided)
        if self.custom_dir:
            if self.custom_dir.exists():
                self._load_from_directory(self.custom_dir)
            else:
                logger.warning("Custom template directory does not exist, using default prompt.")

    def _load_from_directory(self, directory: Path) -> None:
        """Load all templates and fragments from a directory"""
        if not directory.exists():
            return

        for txt_file in directory.glob("*.txt"):
            template_name = txt_file.stem
            with open(txt_file, "r") as f:
                self.templates[template_name] = f.read()

        fragments_file = directory / "fragments.json"
        if fragments_file.exists():
            with open(fragments_file, "r") as f:
                loaded_fragments = json.load(f)
                self.fragments.update(loaded_fragments)

    def get_template(self, name: str) -> str:
        """Get a template by name"""
        if name not in self.templates:
            raise ValueError(f"Template '{name}' not found")
        return self.templates[name]

    def get_fragment(self, name: str, **kwargs) -> str:
        """Get and format a fragment"""
        if name not in self.fragments:
            return f"[Missing fragment: {name}]"
        try:
            return self.fragments[name].format(**kwargs)
        except KeyError as e:
            return f"[Fragment formatting error: {e}]"

    def add_template(self, template_name: str, template: str) -> None:
        """Add or update a template"""
        self.templates[template_name] = template

    def add_fragment(self, fragment_name: str, fragment: str) -> None:
        """Add or update a fragment"""
        self.fragments[fragment_name] = fragment
