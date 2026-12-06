from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateError

from common.exceptions import PipelineError


class ReadmeGenerator:
    def __init__(self, template_dir: Path) -> None:
        if not template_dir.is_dir():
            raise PipelineError(f"Template directory not found: {template_dir}")
        self.template_dir = template_dir
        self.env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def render(
        self, template_name: str, context: dict[str, Any], output_path: Path
    ) -> Path:
        try:
            template = self.env.get_template(template_name)
            content = template.render(**context)
        except TemplateError as exc:
            raise PipelineError(
                f"Failed rendering template '{template_name}': {exc}"
            ) from exc
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content.rstrip() + "\n", encoding="utf-8")
        return output_path
