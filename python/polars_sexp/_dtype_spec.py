from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import polars as pl

from polars_sexp._internal import parse_dtype_spec

if TYPE_CHECKING:
    from polars._typing import PolarsDataType

_DECODED_AS_TEXT_THEN_CAST = (pl.Enum, pl.Categorical, pl.Decimal)


def plugin_dtype(dtype: PolarsDataType) -> PolarsDataType:
    if isinstance(dtype, _DECODED_AS_TEXT_THEN_CAST) or dtype in _DECODED_AS_TEXT_THEN_CAST:
        return pl.String()
    if isinstance(dtype, type):
        dtype = dtype()
    if isinstance(dtype, pl.Array):
        inner = plugin_dtype(dtype.inner)
        return pl.List(inner) if dtype.size == 0 else pl.Array(inner, dtype.size)
    if isinstance(dtype, pl.List):
        return pl.List(plugin_dtype(dtype.inner))
    if isinstance(dtype, pl.Struct):
        return pl.Struct({f.name: plugin_dtype(f.dtype) for f in dtype.fields})
    return dtype


def _spec(dtype: PolarsDataType, format: str | None) -> dict[str, Any]:
    kind = dtype.base_type().__name__
    if isinstance(dtype, (pl.Date, pl.Time)):
        return {"kind": kind, "format": format}
    if isinstance(dtype, pl.Datetime):
        return {
            "kind": kind,
            "unit": dtype.time_unit,
            "time_zone": dtype.time_zone,
            "format": format,
        }
    if isinstance(dtype, pl.Duration):
        return {"kind": kind, "unit": dtype.time_unit}
    if isinstance(dtype, pl.List):
        return {"kind": kind, "inner": _spec(dtype.inner, format)}
    if isinstance(dtype, pl.Array):
        return {"kind": kind, "inner": _spec(dtype.inner, format), "width": dtype.size}
    if isinstance(dtype, pl.Struct):
        return {
            "kind": kind,
            "fields": _field_specs({f.name: f.dtype for f in dtype.fields}, format),
        }
    return {"kind": kind}


def _field_specs(fields: dict[str, PolarsDataType], format: str | None) -> list[dict[str, Any]]:
    return [{"name": name, "dtype": _spec(dtype, format)} for name, dtype in fields.items()]


def dtype_spec(dtype: PolarsDataType, format: str | None) -> dict[str, Any]:
    spec = _spec(plugin_dtype(dtype), format)
    parse_dtype_spec(json.dumps(spec))
    return spec


def tagged_spec(variants: dict[str, PolarsDataType], format: str | None) -> dict[str, Any]:
    plugin_variants = {name: plugin_dtype(dtype) for name, dtype in variants.items()}
    spec = {"kind": "Tagged", "variants": _field_specs(plugin_variants, format)}
    parse_dtype_spec(json.dumps(spec))
    return spec


def dtype_from_spec(spec: dict[str, Any]) -> PolarsDataType:
    kind = spec["kind"]
    if kind == "Datetime":
        return pl.Datetime(spec["unit"], spec["time_zone"])
    if kind == "List":
        return pl.List(dtype_from_spec(spec["inner"]))
    if kind == "Struct":
        return pl.Struct({f["name"]: dtype_from_spec(f["dtype"]) for f in spec["fields"]})
    return getattr(pl, kind)()
