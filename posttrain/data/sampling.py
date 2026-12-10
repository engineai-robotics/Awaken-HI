"""Train-only integer repetition over retained steps, without changing caches."""

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase
import math
from numbers import Integral
import operator

from omegaconf import OmegaConf


def normalize_sampling_repeat_rules(rules):
    """Validate a serializable rule list; no data reads or random operations."""
    if rules is None:
        return []
    # Training wraps OmegaConf with AccessTrackedConfig; unwrap to native
    # containers so Sequence/Mapping checks accept ListConfig-backed rules.
    if hasattr(rules, "unwrap"):
        rules = rules.unwrap()
    if OmegaConf.is_config(rules):
        rules = OmegaConf.to_container(rules, resolve=True)
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise ValueError("sampling_repeat_rules must be a list of rule mappings")
    normalized, names = [], set()
    allowed = {"name", "dataset_pattern", "repeat", "metadata_filters"}
    for position, rule in enumerate(rules):
        if not isinstance(rule, Mapping) or set(rule) - allowed:
            raise ValueError(f"sampling_repeat_rules[{position}]: unknown fields or invalid rule mapping")
        name = rule.get("name", f"rule_{position + 1}")
        pattern = rule.get("dataset_pattern")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("sampling repeat rule names must be nonempty and unique")
        if (not isinstance(pattern, str) or not pattern.strip()
                or "/" in pattern or pattern != pattern.strip()):
            raise ValueError(f"{name}: dataset_pattern must be a nonempty component-name glob, not a path")
        repeat = rule.get("repeat")
        if isinstance(repeat, bool) or not isinstance(repeat, Integral) or repeat < 1:
            raise ValueError(f"{name}: repeat must be a positive integer (total copies)")
        filters = rule.get("metadata_filters", {})
        if not isinstance(filters, Mapping):
            raise ValueError(f"{name}: metadata_filters must be a mapping")
        normalized_filters = {}
        for key, value in filters.items():
            if not isinstance(key, str) or not key.strip() or key != key.strip():
                raise ValueError(f"{name}: metadata field names must be nonempty strings")
            values = value if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) else [value]
            if not values:
                raise ValueError(f"{name}: metadata filter {key} must not be an empty list")
            for candidate in values:
                if (candidate is not None and not isinstance(candidate, (str, bool, int, float))
                        or isinstance(candidate, float) and not math.isfinite(candidate)):
                    raise ValueError(f"{name}: metadata filter {key} requires finite JSON scalar values")
            normalized_filters[key] = tuple(values)
        names.add(name)
        normalized.append({"name": name, "dataset_pattern": pattern, "repeat": int(repeat),
                           "metadata_filters": normalized_filters})
    return normalized


def sampling_metadata_fields(dataset_name, data_cfg):
    """Retain only fields needed by active rules for this component.

    Whole-component rules need no episode dictionaries. This matters for
    datasets with many episodes trained on many ranks.
    """
    if data_cfg is None or str(data_cfg.get("episode_split", "train")).lower() in {
        "val", "test", "eval", "validation"
    }:
        return set()
    rules = normalize_sampling_repeat_rules(data_cfg.get("sampling_repeat_rules"))
    fields = {key for rule in rules if rule["repeat"] > 1
              and fnmatchcase(str(dataset_name), rule["dataset_pattern"])
              for key in rule["metadata_filters"]}
    return fields


class RepeatedSamplingSteps(Sequence):
    """Original slots followed by repeated original intervals, O(episodes)."""

    def __init__(self, base_steps, segments, rule_summaries):
        self.base_steps = base_steps
        self.base_step_count = len(base_steps)
        self.rule_summaries = rule_summaries
        self.selected_episode_count = sum(row["selected_episode_count"] for row in rule_summaries)
        self.selected_step_count = sum(row["selected_step_count"] for row in rule_summaries)
        self._segments, self._extra_ends = [], []
        extra_steps = 0
        for start, length, repeat in segments:
            self._segments.append((start, length))
            extra_steps += length * (repeat - 1)
            self._extra_ends.append(extra_steps)
        self.extra_step_count = extra_steps

    def __len__(self):
        return self.base_step_count + self.extra_step_count

    def original_step_index(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index < self.base_step_count:
            return index
        extra_index = index - self.base_step_count
        segment = bisect_right(self._extra_ends, extra_index)
        previous_end = self._extra_ends[segment - 1] if segment else 0
        start, length = self._segments[segment]
        return start + (extra_index - previous_end) % length

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        return self.base_steps[self.original_step_index(index)]


def _retained_segments(dataset):
    """Yield (episode, original start, retained length) without dense expansion."""
    base, name = dataset.all_steps, dataset.dataset_name
    fields = ("trajectory_ids", "trajectory_lengths", "cumulative_lengths")
    if all(hasattr(base, field) for field in fields):
        ids, lengths, ends = (getattr(base, field) for field in fields)
        if not len(ids) == len(lengths) == len(ends):
            raise ValueError(f"{name}: inconsistent compact step-index arrays")
        start = 0
        for raw_id, raw_length, raw_end in zip(ids, lengths, ends):
            episode, length, end = map(operator.index, (raw_id, raw_length, raw_end))
            if length <= 0 or end != start + length:
                raise ValueError(f"{name}: inconsistent compact step-index segment lengths")
            yield episode, start, length
            start = end
        if start != len(base):
            raise ValueError(f"{name}: compact step-index length does not match its segments")
        return
    previous_episode, start, length = None, 0, 0
    for index, step in enumerate(base):
        try:
            if isinstance(step, (str, bytes)) or len(step) != 2:
                raise TypeError
            episode, _ = map(operator.index, step)
        except (TypeError, ValueError, IndexError):
            raise ValueError(f"{name}: all_steps[{index}] must be (episode_id, base_index)") from None
        if length and episode != previous_episode:
            yield previous_episode, start, length
            start, length = index, 0
        previous_episode = episode
        length += 1
    if length:
        yield previous_episode, start, length


def _metadata_value_matches(actual, expected):
    # JSON bool and numeric labels are distinct, although Python True == 1.
    if type(actual).__module__.startswith("numpy") and hasattr(actual, "item"):
        actual = actual.item()
    if actual is not None and not isinstance(actual, (str, bool, int, float)):
        raise ValueError("sampling metadata filters require scalar episode values")
    return isinstance(actual, bool) == isinstance(expected, bool) and actual == expected


def build_sampling_steps(dataset, mode="train", rules=None):
    """Apply disjoint per-component/episode integer repetition rules in train.

    Without a matching rule the original ``all_steps`` object is returned
    unchanged. Rules add total copies, never multiply overlapping rules or
    alter raw data.
    """
    base = dataset.all_steps
    if mode != "train":
        return base
    generic = normalize_sampling_repeat_rules(rules)
    name = str(dataset.dataset_name)
    matching = [rule for rule in generic if rule["repeat"] > 1
                and fnmatchcase(name, rule["dataset_pattern"])]
    if not matching or not len(base):
        return base
    summaries = [{"name": rule["name"], "repeat": rule["repeat"],
                  "selected_episode_count": 0, "selected_step_count": 0, "extra_step_count": 0}
                 for rule in matching]

    # Entire-component repetition requires neither metadata nor scanning frames.
    if len(matching) == 1 and not matching[0]["metadata_filters"]:
        summaries[0].update(selected_episode_count=len(getattr(base, "trajectory_ids", dataset.trajectory_ids)),
                            selected_step_count=len(base), extra_step_count=len(base) * (matching[0]["repeat"] - 1))
        return RepeatedSamplingSteps(base, [(0, len(base), matching[0]["repeat"])], summaries)

    unconditional = [rule["name"] for rule in matching if not rule["metadata_filters"]]
    if len(unconditional) > 1:
        raise ValueError(f"{name}: overlapping whole-component sampling rules {unconditional}")

    required = {key for rule in matching for key in rule["metadata_filters"]}
    metadata = getattr(dataset, "trajectory_ids_to_metadata", None) if required else None
    if required and not isinstance(metadata, Mapping):
        raise ValueError(f"{name}: sampling rules require trajectory_ids_to_metadata")
    retained_ids = getattr(dataset, "trajectory_ids", None)
    retained_ids = None if retained_ids is None else {operator.index(value) for value in retained_ids}
    selected_by_episode, selected_episodes, segments = {}, [set() for _ in matching], []
    for episode, start, length in _retained_segments(dataset):
        if episode not in selected_by_episode:
            if retained_ids is not None and episode not in retained_ids:
                raise ValueError(f"{name}: cached episode {episode} is not a retained trajectory")
            record = metadata.get(episode, metadata.get(str(episode))) if required else {}
            if not isinstance(record, Mapping):
                raise ValueError(f"{name}: missing episode metadata for retained episode {episode}")
            if "episode_index" in record and record["episode_index"] != episode:
                raise ValueError(f"{name}: episode_index does not match metadata key {episode}")
            for key in required:
                if key not in record:
                    raise ValueError(f"{name}: missing metadata field {key} for retained episode {episode}")
            selected = [index for index, rule in enumerate(matching)
                        if all(any(_metadata_value_matches(record[key], value) for value in values)
                               for key, values in rule["metadata_filters"].items())]
            if len(selected) > 1:
                names = [matching[index]["name"] for index in selected]
                raise ValueError(f"{name}: overlapping sampling rules {names} for retained episode {episode}")
            selected_by_episode[episode] = selected[0] if selected else None
        selected = selected_by_episode[episode]
        if selected is None:
            continue
        multiplier = matching[selected]["repeat"]
        segments.append((start, length, multiplier))
        selected_episodes[selected].add(episode)
        summaries[selected]["selected_step_count"] += length
        summaries[selected]["extra_step_count"] += length * (multiplier - 1)
    for summary, episodes in zip(summaries, selected_episodes):
        summary["selected_episode_count"] = len(episodes)
    if not segments:
        return base
    return RepeatedSamplingSteps(base, segments, summaries)
