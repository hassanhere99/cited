from pathlib import Path

from pydantic import BaseModel, model_validator


class Question(BaseModel):
    id: str
    question: str
    expected_sources: list[str]
    answerable: bool

    @model_validator(mode="after")
    def _sources_match_answerable(self) -> "Question":
        if self.answerable != bool(self.expected_sources):
            raise ValueError(f"{self.id}: answerable questions need sources, others must have none")
        return self


def load_questions(path: Path, corpus_root: Path) -> list[Question]:
    """Parse the golden set and fail if ids repeat or a cited source is not a corpus file."""
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    questions = [Question.model_validate_json(line) for line in lines]
    ids = [q.id for q in questions]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate question ids: {duplicates}")
    missing = sorted(
        {s for q in questions for s in q.expected_sources if not (corpus_root / s).is_file()}
    )
    if missing:
        raise ValueError(f"expected sources not found under {corpus_root}: {missing}")
    return questions
