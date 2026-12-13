from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, ParamSpec

import polars as pl
from polars.plugins import register_plugin_function

from polars_sexp._dtype_spec import dtype_from_spec, dtype_spec, plugin_dtype, tagged_spec
from polars_sexp._internal import TAG_FIELD, __version__

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Concatenate

    from polars._typing import IntoExpr, PolarsDataType

__all__ = [
    "__version__",
    "decode",
    "decode_tagged",
    "encode",
    "get",
    "infer_dtype",
    "is_valid",
    "to_json",
]

PLUGIN_PATH = Path(__file__).parent
DEFAULT_INFER_SCHEMA_LENGTH = 100

P = ParamSpec("P")


def _call_plugin(
    function_name: str, expr: IntoExpr, *, returns_scalar: bool = False, **kwargs: object
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name=function_name,
        args=expr,
        kwargs=kwargs or None,
        is_elementwise=not returns_scalar,
        returns_scalar=returns_scalar,
    )


def to_json(expr: IntoExpr) -> pl.Expr:
    return _call_plugin("sexp_to_json", expr)


def is_valid(expr: IntoExpr) -> pl.Expr:
    return _call_plugin("sexp_is_valid", expr)


def get(expr: IntoExpr, key: str, *nested_keys: str) -> pl.Expr:
    return _call_plugin("sexp_get", expr, path=[key, *nested_keys])


def encode(expr: IntoExpr) -> pl.Expr:
    return _call_plugin("sexp_encode", expr)


def decode(
    expr: IntoExpr, dtype: PolarsDataType, *, format: str | None = None, strict: bool = False
) -> pl.Expr:
    decoded = _call_plugin("sexp_decode", expr, dtype=dtype_spec(dtype, format), strict=strict)
    return decoded if plugin_dtype(dtype) == dtype else decoded.cast(dtype, strict=strict)


def decode_tagged(
    expr: IntoExpr,
    variants: Mapping[str, PolarsDataType],
    *,
    format: str | None = None,
    strict: bool = False,
) -> pl.Expr:
    spec = tagged_spec(dict(variants), format)
    target = pl.Struct({TAG_FIELD: pl.Enum(list(variants)), **variants})
    return _call_plugin("sexp_decode", expr, dtype=spec, strict=strict).cast(target, strict=strict)


def infer_dtype(
    series: pl.Series, *, infer_schema_length: int | None = DEFAULT_INFER_SCHEMA_LENGTH
) -> PolarsDataType:
    sample = series if infer_schema_length is None else series.head(infer_schema_length)
    spec = sample.to_frame().select(
        _call_plugin("sexp_infer_dtype", pl.first(), returns_scalar=True)
    )
    return dtype_from_spec(json.loads(spec.item()))


def _on_expr(
    function: Callable[Concatenate[IntoExpr, P], pl.Expr],
) -> Callable[Concatenate[SexpNamespace, P], pl.Expr]:
    def method(self: SexpNamespace, *args: P.args, **kwargs: P.kwargs) -> pl.Expr:
        return function(self._expr, *args, **kwargs)

    return method


def _on_series(
    function: Callable[Concatenate[IntoExpr, P], pl.Expr],
) -> Callable[Concatenate[SexpSeriesNamespace, P], pl.Series]:
    def method(self: SexpSeriesNamespace, *args: P.args, **kwargs: P.kwargs) -> pl.Series:
        return self._series.to_frame().select(function(pl.first(), *args, **kwargs)).to_series()

    return method


@pl.api.register_expr_namespace("sexp")
class SexpNamespace:
    def __init__(self, expr: pl.Expr) -> None:
        self._expr = expr

    to_json = _on_expr(to_json)
    is_valid = _on_expr(is_valid)
    get = _on_expr(get)
    encode = _on_expr(encode)
    decode = _on_expr(decode)
    decode_tagged = _on_expr(decode_tagged)


@pl.api.register_series_namespace("sexp")
class SexpSeriesNamespace:
    def __init__(self, series: pl.Series) -> None:
        self._series = series

    to_json = _on_series(to_json)
    is_valid = _on_series(is_valid)
    get = _on_series(get)
    decode_tagged = _on_series(decode_tagged)

    def encode(self) -> pl.Series:
        readable = self._series.cast(plugin_dtype(self._series.dtype))
        return readable.to_frame().select(encode(pl.first())).to_series()

    def infer_dtype(
        self, *, infer_schema_length: int | None = DEFAULT_INFER_SCHEMA_LENGTH
    ) -> PolarsDataType:
        return infer_dtype(self._series, infer_schema_length=infer_schema_length)

    def decode(
        self,
        dtype: PolarsDataType | None = None,
        *,
        format: str | None = None,
        strict: bool = False,
        infer_schema_length: int | None = DEFAULT_INFER_SCHEMA_LENGTH,
    ) -> pl.Series:
        if dtype is None:
            dtype = infer_dtype(self._series, infer_schema_length=infer_schema_length)
        return _on_series(decode)(self, dtype, format=format, strict=strict)
