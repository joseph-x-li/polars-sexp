use polars::prelude::*;
use pyo3_polars::export::polars_arrow::array::ListArray;
use pyo3_polars::export::polars_arrow::offset::OffsetsBuffer;

use crate::sexp::push_atom;
use crate::temporal::{self, Unit};

const NIL: &str = "()";

struct Writer {
    validity: BooleanChunked,
    values: Values,
}

enum Values {
    Null,
    Text(StringChunked),
    Boolean(BooleanChunked),
    Signed(Int64Chunked),
    Unsigned(UInt64Chunked),
    Signed128(Int128Chunked),
    Unsigned128(UInt128Chunked),
    Float32(Float32Chunked),
    Float64(Float64Chunked),
    Date(Int32Chunked),
    Datetime {
        counts: Int64Chunked,
        unit: Unit,
        zone: Option<chrono_tz::Tz>,
    },
    Duration {
        counts: Int64Chunked,
        unit: Unit,
    },
    Time(Int64Chunked),
    List {
        offsets: OffsetsBuffer<i64>,
        elements: Box<Writer>,
    },
    Struct {
        fields: Vec<StructField>,
        all_null_entry: String,
    },
}

struct StructField {
    opening: String,
    writer: Writer,
}

impl Writer {
    fn new(s: &Series) -> PolarsResult<Writer> {
        let s = s.rechunk();
        if let DataType::Array(inner, _) = s.dtype() {
            return Writer::new(&s.cast(&DataType::List(inner.clone()))?);
        }
        Ok(Writer {
            validity: s.is_not_null(),
            values: Values::new(&s)?,
        })
    }

    fn is_null(&self, row: usize) -> bool {
        self.validity.get(row) != Some(true)
    }

    fn write_or_nil(&self, row: usize, out: &mut String) {
        if self.is_null(row) {
            out.push_str(NIL);
        } else {
            self.write(row, out);
        }
    }

    fn write_or_nil_on_overflow(out: &mut String, push: impl FnOnce(&mut String) -> Option<()>) {
        let written = out.len();
        if push(out).is_none() {
            out.truncate(written);
            out.push_str(NIL);
        }
    }

    fn write(&self, row: usize, out: &mut String) {
        let mut integers = itoa::Buffer::new();
        let mut floats = ryu::Buffer::new();
        match &self.values {
            Values::Null => out.push_str(NIL),
            Values::Text(ca) => push_atom(out, ca.get(row).unwrap_or_default()),
            Values::Boolean(ca) => out.push_str(if ca.get(row) == Some(true) {
                "true"
            } else {
                "false"
            }),
            Values::Signed(ca) => out.push_str(integers.format(ca.get(row).unwrap_or_default())),
            Values::Unsigned(ca) => out.push_str(integers.format(ca.get(row).unwrap_or_default())),
            Values::Signed128(ca) => out.push_str(integers.format(ca.get(row).unwrap_or_default())),
            Values::Unsigned128(ca) => {
                out.push_str(integers.format(ca.get(row).unwrap_or_default()))
            }
            Values::Float32(ca) => out.push_str(floats.format(ca.get(row).unwrap_or_default())),
            Values::Float64(ca) => out.push_str(floats.format(ca.get(row).unwrap_or_default())),
            Values::Date(ca) => Writer::write_or_nil_on_overflow(out, |out| {
                temporal::push_date(out, ca.get(row).unwrap_or_default())
            }),
            Values::Datetime { counts, unit, zone } => {
                Writer::write_or_nil_on_overflow(out, |out| {
                    let count = counts.get(row).unwrap_or_default();
                    temporal::push_timestamp(out, count, *unit, zone.as_ref())
                })
            }
            Values::Duration { counts, unit } => {
                temporal::push_duration(out, counts.get(row).unwrap_or_default(), *unit)
            }
            Values::Time(ca) => temporal::push_time(out, ca.get(row).unwrap_or_default()),
            Values::List {
                offsets, elements, ..
            } => {
                let (start, end) = offsets.start_end(row);
                out.push('(');
                for element in start..end {
                    if element > start {
                        out.push(' ');
                    }
                    elements.write_or_nil(element, out);
                }
                out.push(')');
            }
            Values::Struct {
                fields,
                all_null_entry,
                ..
            } => {
                out.push('(');
                let mut present = fields.iter().filter(|f| !f.writer.is_null(row)).peekable();
                if present.peek().is_none() {
                    out.push_str(all_null_entry);
                }
                for (i, field) in present.enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    out.push_str(&field.opening);
                    field.writer.write(row, out);
                    out.push(')');
                }
                out.push(')');
            }
        }
    }
}

impl Values {
    fn new(s: &Series) -> PolarsResult<Values> {
        Ok(match s.dtype() {
            DataType::Null => Values::Null,
            DataType::String => Values::Text(s.str()?.clone()),
            DataType::Boolean => Values::Boolean(s.bool()?.clone()),
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
                Values::Signed(s.cast(&DataType::Int64)?.i64()?.clone())
            }
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
                Values::Unsigned(s.cast(&DataType::UInt64)?.u64()?.clone())
            }
            DataType::Int128 => Values::Signed128(s.i128()?.clone()),
            DataType::UInt128 => Values::Unsigned128(s.u128()?.clone()),
            DataType::Float32 => Values::Float32(s.f32()?.clone()),
            DataType::Float64 => Values::Float64(s.f64()?.clone()),
            DataType::Date => Values::Date(s.date()?.physical().clone()),
            DataType::Datetime(unit, tz) => Values::Datetime {
                counts: s.datetime()?.physical().clone(),
                unit: Unit::from_polars(*unit),
                zone: tz.as_ref().map(|tz| tz.to_chrono()).transpose()?,
            },
            DataType::Duration(unit) => Values::Duration {
                counts: s.duration()?.physical().clone(),
                unit: Unit::from_polars(*unit),
            },
            DataType::Time => Values::Time(s.time()?.physical().clone()),
            DataType::Decimal(_, _) | DataType::Categorical(_, _) | DataType::Enum(_, _) => {
                Values::Text(s.cast(&DataType::String)?.str()?.clone())
            }
            DataType::List(_) => {
                let ca = s.list()?;
                let arr: &ListArray<i64> = ca.downcast_as_array();
                Values::List {
                    offsets: arr.offsets().clone(),
                    elements: Box::new(Writer::new(&ca.get_inner())?),
                }
            }
            DataType::Struct(_) => {
                let field_series = s.struct_()?.fields_as_series();
                let fields = field_series
                    .iter()
                    .map(|field| {
                        let mut opening = String::from("(");
                        push_atom(&mut opening, field.name());
                        opening.push(' ');
                        Ok(StructField {
                            opening,
                            writer: Writer::new(field)?,
                        })
                    })
                    .collect::<PolarsResult<_>>()?;
                Values::Struct {
                    all_null_entry: all_null_entry(&field_series),
                    fields,
                }
            }
            dtype => polars_bail!(InvalidOperation: "sexp.encode does not support {}", dtype),
        })
    }
}

fn all_null_entry(fields: &[Series]) -> String {
    let reads_nil_as_null =
        |dtype: &DataType| !matches!(dtype, DataType::List(_) | DataType::Array(..));
    let key = match fields.iter().find(|f| reads_nil_as_null(f.dtype())) {
        Some(field) => field.name().to_string(),
        None if fields.is_empty() => return String::new(),
        None => {
            let mut key = String::from("_");
            while fields.iter().any(|f| f.name().as_str() == key) {
                key.push('_');
            }
            key
        }
    };
    let mut entry = String::from("(");
    push_atom(&mut entry, &key);
    entry.push(' ');
    entry.push_str(NIL);
    entry.push(')');
    entry
}

pub fn encode(s: &Series) -> PolarsResult<StringChunked> {
    let writer = Writer::new(s)?;
    let mut builder = StringChunkedBuilder::new(s.name().clone(), s.len());
    let mut row_text = String::new();
    for row in 0..s.len() {
        if writer.is_null(row) {
            builder.append_null();
        } else {
            row_text.clear();
            writer.write(row, &mut row_text);
            builder.append_value(&row_text);
        }
    }
    Ok(builder.finish())
}
