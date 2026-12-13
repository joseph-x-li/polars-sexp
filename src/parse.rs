use std::borrow::Cow;

use crate::sexp::{is_delimiter, Sexp};

const MAX_NESTING_DEPTH: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParseErrorKind {
    UnexpectedEndOfInput,
    UnexpectedCloseParen,
    NestedTooDeeply,
    UnclosedParen,
    UnterminatedString,
    TrailingInput,
}

impl std::fmt::Display for ParseErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ParseErrorKind::UnexpectedEndOfInput => "unexpected end of input",
            ParseErrorKind::UnexpectedCloseParen => "unexpected ')'",
            ParseErrorKind::NestedTooDeeply => "lists nested too deeply",
            ParseErrorKind::UnclosedParen => "unclosed '('",
            ParseErrorKind::UnterminatedString => "unterminated string",
            ParseErrorKind::TrailingInput => "trailing input after expression",
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParseError {
    pub pos: usize,
    pub kind: ParseErrorKind,
}

pub fn parse_exactly_one(input: &str) -> Result<Sexp<'_>, ParseError> {
    let mut p = Parser {
        src: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let sexp = p.parse_sexp()?;
    p.skip_whitespace_and_comments();
    if p.pos != p.src.len() {
        return Err(p.err(ParseErrorKind::TrailingInput));
    }
    Ok(sexp)
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn err(&self, kind: ParseErrorKind) -> ParseError {
        ParseError {
            pos: self.pos,
            kind,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn consume(&mut self, expected: u8) {
        debug_assert_eq!(self.peek(), Some(expected));
        self.pos += 1;
    }

    fn skip_whitespace_and_comments(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_ascii_whitespace() {
                self.pos += 1;
            } else if c == b';' {
                while self.peek().is_some_and(|c| c != b'\n') {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn parse_sexp(&mut self) -> Result<Sexp<'a>, ParseError> {
        self.skip_whitespace_and_comments();
        match self.peek() {
            None => Err(self.err(ParseErrorKind::UnexpectedEndOfInput)),
            Some(b'(') => self.parse_list(),
            Some(b')') => Err(self.err(ParseErrorKind::UnexpectedCloseParen)),
            Some(b'"') => self.parse_string(),
            Some(_) => Ok(self.parse_symbol()),
        }
    }

    fn parse_list(&mut self) -> Result<Sexp<'a>, ParseError> {
        if self.depth == MAX_NESTING_DEPTH {
            return Err(self.err(ParseErrorKind::NestedTooDeeply));
        }
        self.consume(b'(');
        self.depth += 1;
        let mut items = Vec::new();
        loop {
            self.skip_whitespace_and_comments();
            match self.peek() {
                None => return Err(self.err(ParseErrorKind::UnclosedParen)),
                Some(b')') => {
                    self.consume(b')');
                    self.depth -= 1;
                    return Ok(Sexp::List(items));
                }
                Some(_) => items.push(self.parse_sexp()?),
            }
        }
    }

    fn parse_string(&mut self) -> Result<Sexp<'a>, ParseError> {
        self.consume(b'"');
        let start = self.pos;
        let rest = &self.src[start..];
        let Some(len) = rest.iter().position(|&c| c == b'"' || c == b'\\') else {
            self.pos = self.src.len();
            return Err(self.err(ParseErrorKind::UnterminatedString));
        };
        self.pos += len;
        if rest[len] == b'"' {
            self.consume(b'"');
            return Ok(Sexp::Atom(Cow::Borrowed(self.text(start, start + len))));
        }
        let mut out = rest[..len].to_vec();
        loop {
            match self.peek() {
                None => return Err(self.err(ParseErrorKind::UnterminatedString)),
                Some(b'"') => {
                    self.consume(b'"');
                    let text = String::from_utf8(out)
                        .expect("UTF-8 input split only at ASCII quotes stays UTF-8");
                    return Ok(Sexp::Atom(Cow::Owned(text)));
                }
                Some(b'\\') => {
                    self.consume(b'\\');
                    let escaped = self
                        .peek()
                        .ok_or_else(|| self.err(ParseErrorKind::UnterminatedString))?;
                    out.push(match escaped {
                        b'n' => b'\n',
                        b't' => b'\t',
                        b'r' => b'\r',
                        literal => literal,
                    });
                    self.pos += 1;
                }
                Some(c) => {
                    out.push(c);
                    self.pos += 1;
                }
            }
        }
    }

    fn parse_symbol(&mut self) -> Sexp<'a> {
        let start = self.pos;
        while self.peek().is_some_and(|c| !is_delimiter(c)) {
            self.pos += 1;
        }
        Sexp::Atom(Cow::Borrowed(self.text(start, self.pos)))
    }

    fn text(&self, start: usize, end: usize) -> &'a str {
        std::str::from_utf8(&self.src[start..end])
            .expect("UTF-8 input split only at ASCII delimiters stays UTF-8")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(s: &str) -> Sexp<'_> {
        Sexp::Atom(s.into())
    }

    fn list<'a>(items: &[Sexp<'a>]) -> Sexp<'a> {
        Sexp::List(items.to_vec())
    }

    #[test]
    fn semicolon_starts_a_line_comment() {
        assert_eq!(
            parse_exactly_one("(a ; ignored )\n b)").unwrap(),
            list(&[atom("a"), atom("b")])
        );
    }

    #[test]
    fn unknown_escapes_keep_the_escaped_char_even_when_multibyte() {
        assert_eq!(parse_exactly_one(r#""\q\"\λ\n""#).unwrap(), atom("q\"λ\n"));
    }

    #[test]
    fn nesting_beyond_the_depth_limit_is_an_error_not_a_stack_overflow() {
        let nested = |depth: usize| "(".repeat(depth) + &")".repeat(depth);
        assert!(parse_exactly_one(&nested(MAX_NESTING_DEPTH)).is_ok());
        for depth in [MAX_NESTING_DEPTH + 1, 1_000_000] {
            assert_eq!(
                parse_exactly_one(&nested(depth)).unwrap_err().kind,
                ParseErrorKind::NestedTooDeeply
            );
        }
    }

    #[test]
    fn trailing_input_after_one_expression_is_an_error() {
        for input in ["(a) b", "a)"] {
            assert_eq!(
                parse_exactly_one(input).unwrap_err().kind,
                ParseErrorKind::TrailingInput
            );
        }
    }
}
