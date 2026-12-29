"""The clip manifest (`configs/clips.yaml`).

Pipeline stages only ever receive a `ClipSource`, which carries the installation facts and none of
the answers. `ClipEntry` and `Manifest` are for the CLI and the eval stage.
"""

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from doorwatch import paths

Polygon = Annotated[list[tuple[float, float]], Field(min_length=3)]
SplitChoice = Literal["dev", "holdout", "all"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceInfo(_Model):
    page: str | None
    download: str | None
    licence: str
    licence_checked: date | None
    publish_ok: bool
    sha256: str | None


class Zones(_Model):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entry: Polygon | None
    lock: Polygon | None


class Expected(_Model):
    max_state: Literal["NORMAL", "SUSPICIOUS", "ALERT"]
    evident_at_s: float | None
    labelled_by: str
    # Time ranges in which a human sees a person in the picture; None means the whole clip.
    person_in_view_s: list[tuple[float, float]] | None = None


class ClipSource(_Model):
    """What pipeline stages receive about a clip."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    file: str
    page: str | None
    download: str | None
    licence: str
    licence_checked: date | None
    publish_ok: bool
    sha256: str | None
    staged: bool
    camera: Literal["static", "moving"]
    baked_overlay: bool
    use_range_s: tuple[float, float] | None
    zones: Zones


class ClipEntry(_Model):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*$")
    file: str
    source: SourceInfo
    staged: bool
    camera: Literal["static", "moving"]
    baked_overlay: bool
    use_range_s: tuple[float, float] | None
    zones: Zones
    split: Literal["dev", "holdout"]
    expected: Expected
    notes: str = ""

    @field_validator("use_range_s")
    @classmethod
    def _ordered_range(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and not 0 <= value[0] < value[1]:
            raise ValueError(f"use_range_s needs 0 <= start < end, got {value}")
        return value

    def to_source(self) -> ClipSource:
        return ClipSource(
            id=self.id,
            file=self.file,
            **self.source.model_dump(),
            staged=self.staged,
            camera=self.camera,
            baked_overlay=self.baked_overlay,
            use_range_s=self.use_range_s,
            zones=self.zones.model_copy(deep=True),
        )


class Manifest(_Model):
    clips: list[ClipEntry]

    @field_validator("clips")
    @classmethod
    def _unique_ids(cls, clips: list[ClipEntry]) -> list[ClipEntry]:
        seen: set[str] = set()
        for clip in clips:
            if clip.id in seen:
                raise ValueError(f"duplicate clip id: {clip.id}")
            seen.add(clip.id)
        return clips

    def get(self, clip_id: str) -> ClipEntry:
        for clip in self.clips:
            if clip.id == clip_id:
                return clip
        raise KeyError(clip_id)


def load_manifest(path: Path | None = None) -> Manifest:
    path = path or paths.manifest_path()
    return Manifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def select_sources(
    manifest: Manifest, *, clip_ids: Sequence[str] | None = None, split: SplitChoice = "dev"
) -> list[ClipSource]:
    """Choose clips, in manifest order. Explicit `clip_ids` win over `split`."""
    if clip_ids is not None:
        for clip_id in clip_ids:
            manifest.get(clip_id)  # raises KeyError for an unknown id
        wanted = set(clip_ids)
        return [c.to_source() for c in manifest.clips if c.id in wanted]
    return [c.to_source() for c in manifest.clips if split in ("all", c.split)]


def holdout_ids(manifest: Manifest) -> set[str]:
    return {c.id for c in manifest.clips if c.split == "holdout"}


def problems(manifest: Manifest) -> list[str]:
    """Readable warnings about the manifest. Never raises."""
    found: list[str] = []
    for clip in manifest.clips:
        if not paths.resolve(clip.file).is_file():
            found.append(f"{clip.id}: local file missing: {clip.file}")
        if clip.expected.max_state != "NORMAL" and clip.expected.evident_at_s is None:
            found.append(f"{clip.id}: expected {clip.expected.max_state} without evident_at_s")
        if clip.source.publish_ok and clip.source.licence_checked is None:
            found.append(f"{clip.id}: publish_ok without licence_checked")
        if clip.camera == "static" and clip.zones.entry is None:
            found.append(f"{clip.id}: static camera without an entry zone")
    return found
