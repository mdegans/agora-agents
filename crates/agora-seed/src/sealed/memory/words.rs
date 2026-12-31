//! The words an operator looks for in an agent's saved history. They are
//! what must go, so they are kept nowhere: not in a log, a file, an error or
//! this program's arguments. [`Words`] has no `Display`, and its `Debug` says
//! only how many there are.

use zeroize::Zeroizing;

/// The fewest visible characters a phrase may have: less matches everything.
pub const SHORTEST: usize = 3;

/// One or more phrases, compared in lower case and with any run of white
/// space, line breaks too, as one space.
pub struct Words(Vec<Zeroizing<String>>);

impl std::fmt::Debug for Words {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Words({})", self.0.len())
    }
}

/// Where phrases stand in one text.
#[derive(Default)]
pub struct Hits {
    pub matches: usize,
    /// The lines that hold them, as they are, each once.
    pub lines: Vec<Zeroizing<String>>,
}

impl Words {
    /// One phrase a line; empty lines are passed over.
    pub fn read(text: &str) -> anyhow::Result<Self> {
        let mut out = Vec::new();
        for line in text.lines() {
            let phrase = plain(line).0;
            if phrase.trim().is_empty() {
                continue;
            }
            anyhow::ensure!(
                phrase.chars().filter(|c| !c.is_whitespace()).count() >= SHORTEST,
                "one of the phrases is shorter than {SHORTEST} characters: it would match nearly \
                 everything"
            );
            out.push(Zeroizing::new(phrase.trim().to_string()));
        }
        anyhow::ensure!(!out.is_empty(), "no words were given to look for");
        Ok(Self(out))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Where they stand in `text`.
    pub fn in_text(&self, text: &str) -> Hits {
        let (flat, line_of) = plain(text);
        let mut out = Hits::default();
        let mut lines = std::collections::BTreeSet::new();
        for phrase in &self.0 {
            for (at, found) in flat.match_indices(phrase.as_str()) {
                out.matches += 1;
                lines.extend(line_of[at]..=line_of[at + found.len() - 1]);
            }
        }
        if !lines.is_empty() {
            out.lines = text
                .lines()
                .enumerate()
                .filter(|(n, line)| lines.contains(n) && !line.trim().is_empty())
                .map(|(_, line)| Zeroizing::new(line.to_string()))
                .collect();
        }
        out
    }

    pub fn are_in(&self, text: &str) -> bool {
        self.in_text(text).matches > 0
    }
}

/// `text` as it is compared, and for each byte of that the line it is from.
fn plain(text: &str) -> (Zeroizing<String>, Vec<usize>) {
    let mut out = Zeroizing::new(String::with_capacity(text.len()));
    let mut line_of = Vec::with_capacity(text.len());
    let mut line = 0;
    for c in text.chars() {
        let before = out.len();
        if c.is_whitespace() {
            if !out.ends_with(' ') {
                out.push(' ');
            }
        } else {
            out.extend(c.to_lowercase());
        }
        line_of.resize(line_of.len() + out.len() - before, line);
        line += usize::from(c == '\n');
    }
    (out, line_of)
}

/// Every text in `value`, each with the name of the part of a state it is
/// in: `memory`, `soul`. Not a hash or an id, which could hold a number by
/// chance.
pub fn texts(value: &serde_json::Value, each: &mut impl FnMut(&str, &str)) {
    fn walk(part: &str, value: &serde_json::Value, each: &mut impl FnMut(&str, &str)) {
        use serde_json::Value as V;
        match value {
            V::String(s) if is_a_name(s) => {}
            V::String(s) => each(part, s),
            V::Number(n) => each(part, &n.to_string()),
            V::Array(all) => all.iter().for_each(|v| walk(part, v, each)),
            V::Object(all) => {
                for (key, v) in all {
                    each(part, key);
                    walk(part, v, each);
                }
            }
            V::Null | V::Bool(_) => {}
        }
    }
    match value {
        serde_json::Value::Object(all) => {
            for (key, v) in all {
                walk(key, v, each);
            }
        }
        other => walk("text", other, each),
    }
}

fn is_a_name(s: &str) -> bool {
    s.len() >= 32 && s.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_found_across_case_and_lines_and_shown_nowhere() {
        let w = Words::read("Alice  Example\n\n+43 660 1234\n").unwrap();
        assert_eq!(format!("{w:?}"), "Words(2)");
        let hits = w.in_text("one\nof ALICE\n  example's\ntwo\n+43 660 1234.\nalice exam");
        assert_eq!(hits.matches, 2);
        let lines: Vec<&str> = hits.lines.iter().map(|l| l.as_str()).collect();
        assert_eq!(lines, ["of ALICE", "  example's", "+43 660 1234."]);
        assert!(w.are_in("ALICE EXAMPLE") && !w.are_in("Alice, Example"));
        for bad in ["", " \n", "ab"] {
            Words::read(bad).unwrap_err();
        }
        // Lower case can be longer: the lines still come out right
        let w = Words::read("i̇stanbul").unwrap();
        assert_eq!(w.in_text("x\nİSTANBUL\ny").lines.len(), 1);
    }

    #[test]
    fn every_text_of_a_state_is_looked_at_and_no_hash() {
        let hash = "0".repeat(20) + &"5551234".repeat(3);
        let v = serde_json::json!({
            "memory": {"content": "a"}, "transcript": [{"b": 5551234}], "seen": {"c": hash},
        });
        let mut got = Vec::new();
        texts(&v, &mut |part, text| got.push(format!("{part}:{text}")));
        got.sort();
        assert_eq!(
            got,
            [
                "memory:a",
                "memory:content",
                "seen:c",
                "transcript:5551234",
                "transcript:b"
            ]
        );
    }
}
