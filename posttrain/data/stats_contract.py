"""On-disk contracts for root-frame post-training statistics.

Training itself only needs a ``local_root`` profile in
``meta/stats_local_root.json``. The launch preflight additionally checks the
``__local_root_provenance__`` marker so callers do not silently mix an
incompatible stats production chain with this recipe.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

# Known frozen producers of the local_root profile used by this recipe.
ALLOWED_LOCAL_ROOT_STATS_METHODS = frozenset(
    {
        "exact_full",
        "native_exact_full_valid_ranges",
    }
)


def validate_local_root_provenance(
    provenance: Optional[Mapping[str, Any]],
    *,
    chunk_size: int,
    component_names: Optional[Sequence[str]] = None,
    require_exact: bool = True,
    allowed_methods: Iterable[str] = ALLOWED_LOCAL_ROOT_STATS_METHODS,
) -> list[str]:
    """Validate root-frame statistics provenance.

    Returns a list of warning strings when ``require_exact`` is false and the
    marker is missing or unrecognized. Raises ``AssertionError`` when
    ``require_exact`` is true and the contract is not met.
    """
    allowed = frozenset(allowed_methods)
    warnings: list[str] = []

    if provenance is None:
        message = (
            "stats file has local_root but no __local_root_provenance__ marker."
        )
        if require_exact:
            raise AssertionError(message + " Set REQUIRE_EXACT_STATS=0 to bypass.")
        warnings.append(message)
        return warnings

    method = provenance.get("method")
    state_ref = provenance.get("state_ref")
    prov_chunk = provenance.get("chunk_size", -1)
    try:
        prov_chunk_int = int(prov_chunk)
    except (TypeError, ValueError):
        prov_chunk_int = -1

    if method not in allowed:
        message = (
            f"unsupported local_root provenance method {method!r}; "
            f"allowed={sorted(allowed)}"
        )
        if require_exact:
            raise AssertionError(message + ". Set REQUIRE_EXACT_STATS=0 to bypass.")
        warnings.append(message)

    if state_ref is not True:
        message = f"provenance state_ref must be True, got {state_ref!r}"
        if require_exact:
            raise AssertionError(message)
        warnings.append(message)

    if prov_chunk_int != int(chunk_size):
        message = (
            f"provenance chunk_size {prov_chunk!r} does not match ACTION_CHUNK_SIZE "
            f"{chunk_size}"
        )
        if require_exact:
            raise AssertionError(message)
        warnings.append(message)

    provenance_components = provenance.get("components")
    if component_names is not None and provenance_components is not None:
        expected_components = sorted(str(name) for name in component_names)
        actual_components = sorted(str(comp) for comp in provenance_components)
        if actual_components != expected_components:
            message = (
                f"provenance components {actual_components} != {expected_components}"
            )
            if require_exact:
                raise AssertionError(message)
            warnings.append(message)

    return warnings
