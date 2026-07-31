from dataclasses import dataclass
from enum import Enum


class MatchType(Enum):
    # the study variants and reference variants intersect perfectly and are in the same order
    ORDERED = 0
    # the study variants and reference variants intersect perfectly but are not in the same order
    DIFFERENT_ORDER = 1
    # Legacy mismatch states retained for compatibility.
    DIFFERENT_SIZE = 2
    DIFFERENT_ID = 3
    # The study has missing reference variants and/or additional variants.
    PARTIAL_OVERLAP = 4


@dataclass
class Variants:
    """
    A class containing variant information that guarantees variant order is the same across reference and study
    variants when the object is instantiated.
    """
    reference_variants: list[str]
    study_variants: list[str]
    match_type: MatchType
    # When alignment is needed, each entry maps one reference row to its study
    # row. A value of -1 means the reference variant is absent from the study.
    study_indexes: list[int]

    def __repr__(self):
        if self.study_indexes:
            missing = sum(index < 0 for index in self.study_indexes)
            indexes = f"{len(self.study_indexes)} rows ({missing} missing)"
        else:
            indexes = "already ordered"
        attrs = ["Variants object, containing:",
                 f"Reference variants: {self.reference_variants[0]}, ...",
                 f"Study variants: {self.study_variants[0]}, ...",
                 f"Match type: {self.match_type}",
                 f"Study indexes: {indexes}"]
        return "\n".join(attrs).strip("\n")

    def __post_init__(self):
        assert self.reference_variants == self.study_variants
