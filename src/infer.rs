use crate::decode::{DtypeSpec, FieldSpec};
use crate::record::Value;
use crate::sexp::Sexp;
use crate::temporal::{self, DatetimeKind, Unit};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum IntegerWidth {
    FitsI64,
    NeedsI128,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    Unknown,
    Boolean,
    Integer(IntegerWidth),
    Float,
    Date,
    Datetime(DatetimeKind),
    Text,
    List(Box<Shape>),
    Record(Vec<(String, Shape)>),
}

fn of_atom(atom: &str) -> Shape {
    if matches!(atom, "true" | "false") {
        return Shape::Boolean;
    }
    if atom.parse::<i64>().is_ok() {
        return Shape::Integer(IntegerWidth::FitsI64);
    }
    if atom.parse::<i128>().is_ok() {
        return Shape::Integer(IntegerWidth::NeedsI128);
    }
    if matches!(atom, "NaN" | "inf" | "-inf") {
        return Shape::Float;
    }
    let starts_like_a_number = atom
        .trim_start_matches(['-', '+'])
        .starts_with(|c: char| c.is_ascii_digit() || c == '.');
    if starts_like_a_number && atom.parse::<f64>().is_ok() {
        return Shape::Float;
    }
    let starts_like_an_iso_year = atom
        .trim_start()
        .trim_start_matches(['-', '+'])
        .starts_with(|c: char| c.is_ascii_digit());
    if !starts_like_an_iso_year {
        return Shape::Text;
    }
    if temporal::parse_days_since_epoch(atom, None).is_some() {
        return Shape::Date;
    }
    temporal::classify_datetime(atom).map_or(Shape::Text, Shape::Datetime)
}

fn record_fields<'a>(items: &'a [Sexp<'a>]) -> Option<Vec<(&'a str, Value<'a>)>> {
    let mut fields: Vec<(&str, Value)> = Vec::with_capacity(items.len());
    for item in items {
        let Sexp::List(entry) = item else { return None };
        let Some((Sexp::Atom(key), values)) = entry.split_first() else {
            return None;
        };
        if of_atom(key) != Shape::Text || fields.iter().any(|(k, _)| k == key) {
            return None;
        }
        fields.push((key, Value::FieldValues(values)));
    }
    (!fields.is_empty()).then_some(fields)
}

const MAX_INFERRED_NESTING: usize = 64;

pub fn of_value(value: Value) -> Shape {
    of_value_within(value, MAX_INFERRED_NESTING)
}

fn of_value_within(value: Value, nesting_left: usize) -> Shape {
    if let Some(atom) = value.as_atom() {
        return of_atom(atom);
    }
    let Some(nesting_left) = nesting_left.checked_sub(1) else {
        return Shape::Text;
    };
    let items = value.as_items().unwrap_or_default();
    match record_fields(items) {
        Some(fields) => Shape::Record(
            fields
                .into_iter()
                .map(|(k, field)| (k.to_string(), of_value_within(field, nesting_left)))
                .collect(),
        ),
        None => Shape::List(Box::new(
            items
                .iter()
                .map(|c| of_value_within(Value::Node(c), nesting_left))
                .fold(Shape::Unknown, merge_rows),
        )),
    }
}

fn merge_records(mut left: Vec<(String, Shape)>, right: Vec<(String, Shape)>) -> Shape {
    for (key, shape) in right {
        match left.iter_mut().find(|(k, _)| *k == key) {
            Some((_, existing)) => {
                *existing = merge(
                    std::mem::replace(existing, Shape::Unknown),
                    shape,
                    Position::RecordFieldValue,
                )
            }
            None => left.push((key, shape)),
        }
    }
    Shape::Record(left)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Position {
    RowOrListElement,
    RecordFieldValue,
}

pub fn merge_rows(left: Shape, right: Shape) -> Shape {
    merge(left, right, Position::RowOrListElement)
}

fn merge(left: Shape, right: Shape, position: Position) -> Shape {
    use Shape::*;
    match (left, right) {
        (Unknown, s) | (s, Unknown) => s,
        (l, r) if l == r => l,
        (Integer(l), Integer(r)) => Integer(l.max(r)),
        (Integer { .. }, Float) | (Float, Integer { .. }) => Float,
        (Date, Datetime(kind)) | (Datetime(kind), Date) => Datetime(kind),
        (Datetime(_), Datetime(_)) => Datetime(DatetimeKind::Instant),
        (List(l), List(r)) => List(Box::new(merge_rows(*l, *r))),
        (Record(l), Record(r)) => merge_records(l, r),
        (Record(fields), List(empty)) | (List(empty), Record(fields)) if *empty == Unknown => {
            Record(fields)
        }
        (List(empty), scalar) | (scalar, List(empty)) if *empty == Unknown => scalar,
        (List(l), atom) | (atom, List(l))
            if position == Position::RecordFieldValue && atom.is_atom() =>
        {
            List(Box::new(merge_rows(*l, atom)))
        }
        _ => Text,
    }
}

impl Shape {
    fn is_atom(&self) -> bool {
        !matches!(self, Shape::Unknown | Shape::List(_) | Shape::Record(_))
    }

    pub fn spec(self) -> DtypeSpec {
        match self {
            Shape::Unknown | Shape::Text => DtypeSpec::String,
            Shape::Boolean => DtypeSpec::Boolean,
            Shape::Integer(IntegerWidth::FitsI64) => DtypeSpec::Int64,
            Shape::Integer(IntegerWidth::NeedsI128) => DtypeSpec::Int128,
            Shape::Float => DtypeSpec::Float64,
            Shape::Date => DtypeSpec::Date { format: None },
            Shape::Datetime(kind) => DtypeSpec::Datetime {
                unit: Unit::Us,
                time_zone: (kind == DatetimeKind::Instant).then(|| "UTC".to_string()),
                format: None,
            },
            Shape::List(inner) => DtypeSpec::List {
                inner: Box::new(inner.spec()),
            },
            Shape::Record(fields) => DtypeSpec::Struct {
                fields: fields
                    .into_iter()
                    .map(|(name, shape)| FieldSpec {
                        name,
                        dtype: shape.spec(),
                    })
                    .collect(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse_exactly_one;

    fn depth(shape: &Shape) -> usize {
        match shape {
            Shape::List(inner) => 1 + depth(inner),
            _ => 0,
        }
    }

    fn infer(rows: &[&str]) -> Shape {
        rows.iter()
            .map(|row| of_value(Value::Node(&parse_exactly_one(row).unwrap())))
            .fold(Shape::Unknown, merge_rows)
    }

    #[test]
    fn one_atom_reads_as_a_list_only_as_a_record_field_value() {
        let strings = Shape::List(Box::new(Shape::Text));
        assert_eq!(infer(&["a", "(a b)"]), Shape::Text);
        assert_eq!(infer(&["((a) b)"]), Shape::List(Box::new(Shape::Text)));
        assert_eq!(
            infer(&["((tags a))", "((tags a b))"]),
            Shape::Record(vec![("tags".into(), strings)])
        );
    }

    #[test]
    fn nesting_past_the_inference_limit_becomes_text() {
        let deep = "(".repeat(1000) + &")".repeat(1000);
        let sexp = parse_exactly_one(&deep).unwrap();
        assert_eq!(depth(&of_value(Value::Node(&sexp))), MAX_INFERRED_NESTING);
    }
}
