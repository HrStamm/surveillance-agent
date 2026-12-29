"""Stage 0 (spec 7.3): the normalised copy of a raw clip, cached."""

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from doorwatch import paths
from doorwatch.config import Config, config_hash
from doorwatch.io import cache, video
from doorwatch.io.fetch import sha256_file
from doorwatch.io.manifest import ClipSource
from doorwatch.schemas import Stage

log = logging.getLogger(__name__)


class IngestRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str
    source: video.VideoInfo  # the raw file
    video: video.VideoInfo  # the normalised copy, with an exact frame count
    raw_sha256: str


def _record_path(clip_id: str) -> Path:
    return paths.stage_path(clip_id, Stage.INGEST, "json")


def _raw_file(clip: ClipSource) -> Path:
    raw = paths.resolve(clip.file)
    if not raw.is_file():
        raise FileNotFoundError(
            f"no raw file for clip {clip.id} at {clip.file}: "
            "run `doorwatch fetch` or put the file in data/raw/"
        )
    return raw


def _hashes(clip: ClipSource, cfg: Config, raw: Path) -> tuple[str, str]:
    """The config hash and upstream hash that the cached output must match."""
    config = cache.combine_hash(
        config_hash(cfg, Stage.INGEST), cache.hash_obj({"use_range_s": clip.use_range_s})
    )
    return config, sha256_file(raw)


def _fresh(clip_id: str, config: str, raw_sha: str) -> bool:
    outputs = [paths.source_video_path(clip_id), _record_path(clip_id)]
    return cache.is_fresh(clip_id, Stage.INGEST, config, raw_sha, outputs=outputs)


def is_cached(clip: ClipSource, cfg: Config) -> bool:
    """Whether `run_ingest` would answer from the cache."""
    config, raw_sha = _hashes(clip, cfg, _raw_file(clip))
    return _fresh(clip.id, config, raw_sha)


def run_ingest(clip: ClipSource, cfg: Config, *, force: bool = False) -> IngestRecord:
    raw = _raw_file(clip)
    config, raw_sha = _hashes(clip, cfg, raw)
    if not force and _fresh(clip.id, config, raw_sha):
        log.debug("%s: ingest is cached", clip.id)
        return load_ingest(clip.id)

    source = video.probe(raw)
    # An interrupted run must not leave old hashes vouching for a new source.mp4.
    paths.stage_meta_path(clip.id, Stage.INGEST).unlink(missing_ok=True)
    normalised = video.ingest(
        raw,
        paths.source_video_path(clip.id),
        use_range_s=clip.use_range_s,
        max_long_side_px=cfg.ingest.max_long_side_px,
        crf=cfg.ingest.crf,
    )
    record = IngestRecord(clip_id=clip.id, source=source, video=normalised, raw_sha256=raw_sha)
    cache.write_json(_record_path(clip.id), record)
    cache.write_meta(clip.id, Stage.INGEST, config, raw_sha)
    return record


def load_ingest(clip_id: str) -> IngestRecord:
    path = _record_path(clip_id)
    if not path.is_file():
        message = f"no ingest output for clip {clip_id}: run `doorwatch ingest` first"
        raise FileNotFoundError(message)
    return IngestRecord.model_validate(cache.read_json(path))
