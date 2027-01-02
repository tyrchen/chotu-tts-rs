//! Structured Markdown, YAML frontmatter, fenced code, table, image/link, and inline
//! technical-span shield (`XCodeN` / `XPathN` / `XUrlN` / `XVerN`) for `glossa-core`.
//!
//! Operates completely in pure Rust (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero
//! external dependencies):
//! 1. **Block-level structural parser**: preserves YAML frontmatter keys/metadata (translating
//!    only `title`, `excerpt`, `description`, `subtitle` prose scalars including folded
//!    multi-line continuations), fenced code blocks (` ``` ` / ` ~~~ `), horizontal rules,
//!    Markdown headings/blockquotes/lists, Markdown tables, and standalone images `![alt](dest)`.
//! 2. **Inline technical-span shield**: runs **before** `split_clauses` so `.` inside file
//!    paths, dotfiles, technical filenames, URLs, and multi-dot versions never splits a clause,
//!    and replaces inline backtick code, URLs, config assignments, CLI commands with flags,
//!    file paths, dotfiles, technical filenames, multi-dot versions, `snake_case`, and technical
//!    `kebab-case` names with short ASCII CamelCase+digit tokens (`XCodeN`, `XPathN`, `XUrlN`,
//!    `XVerN`) compatible with the Pointer-Copy Gate (`<T>Tok<G>Tok</T>`).
//! 3. **Deterministic restoration**: restores placeholders back to their exact original literals
//!    with case/spacing-tolerant fallback and dropped-sentinel recovery so zero URLs, paths, or
//!    code snippets are ever silently lost.

use alloc::string::String;
use alloc::vec::Vec;

use crate::anchor::{reflow_hard_wrapped_lines, should_passthrough_clause};
use crate::weights::Direction;

/// Placeholder category for inline technical-span shielding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShieldKind {
    /// Inline backtick code, config assignments, CLI commands, `snake_case`, technical `kebab-case`.
    Code,
    /// File paths (`~/...`, `./...`, `../...`, `/a/b/c`), dotfiles, technical filenames.
    Path,
    /// Bare `http(s)://` URLs, `<https://...>` autolinks, and inline Markdown links `[label](dest)`.
    Url,
    /// Multi-dot version numbers (`26.1218.102019`, `2026.53.0`, `v1.2.3`).
    Ver,
}

impl ShieldKind {
    const fn prefix(self) -> &'static str {
        match self {
            Self::Code => "XCode",
            Self::Path => "XPath",
            Self::Url => "XUrl",
            Self::Ver => "XVer",
        }
    }
}

/// Single shielded inline technical span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShieldEntry {
    /// Short ASCII placeholder token (e.g. `XCode0`, `XPath1`, `XUrl0`, `XVer0`).
    pub placeholder: String,
    /// Category of the shielded span.
    pub kind: ShieldKind,
    /// Exact original literal (or Markdown link destination for inline links).
    pub original: String,
    /// Optional inline Markdown link metadata `(raw_label, translate_label)`.
    pub link_label: Option<(String, bool)>,
}

/// Clause/paragraph-local shield table mapping `XCodeN`/`XPathN`/`XUrlN`/`XVerN` back to originals.
#[derive(Debug, Clone, Default)]
pub struct InlineShield {
    entries: Vec<ShieldEntry>,
    next_code: usize,
    next_path: usize,
    next_url: usize,
    next_ver: usize,
}

impl InlineShield {
    /// Allocates a verbatim placeholder token of `kind` for `original`.
    pub fn push(&mut self, kind: ShieldKind, original: String) -> String {
        let idx = match kind {
            ShieldKind::Code => {
                let n = self.next_code;
                self.next_code += 1;
                n
            }
            ShieldKind::Path => {
                let n = self.next_path;
                self.next_path += 1;
                n
            }
            ShieldKind::Url => {
                let n = self.next_url;
                self.next_url += 1;
                n
            }
            ShieldKind::Ver => {
                let n = self.next_ver;
                self.next_ver += 1;
                n
            }
        };
        let placeholder = format_placeholder(kind.prefix(), idx);
        self.entries.push(ShieldEntry {
            placeholder: placeholder.clone(),
            kind,
            original,
            link_label: None,
        });
        placeholder
    }

    /// Allocates an `XUrlN` placeholder for an inline Markdown link `[label](dest)`.
    pub fn push_link(&mut self, raw_label: String, dest: String, translate_label: bool) -> String {
        let idx = self.next_url;
        self.next_url += 1;
        let placeholder = format_placeholder(ShieldKind::Url.prefix(), idx);
        self.entries.push(ShieldEntry {
            placeholder: placeholder.clone(),
            kind: ShieldKind::Url,
            original: dest,
            link_label: Some((raw_label, translate_label)),
        });
        placeholder
    }

    /// Returns all shielded entries in allocation order.
    #[must_use]
    pub fn entries(&self) -> &[ShieldEntry] {
        &self.entries
    }

    /// Returns `true` when no inline technical spans were shielded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Restores all shielded placeholders inside `decoded` back to their exact original literals.
    ///
    /// `translated_link_labels` must align with entries that have `link_label.is_some()` (in
    /// allocation order), or may be empty to fall back to `raw_label`.
    /// Uses exact matching first, then case-insensitive / single-space-tolerant fallback, and
    /// gracefully recovers any dropped URL/path/code/version sentinel so no technical payload is
    /// silently lost.
    #[must_use]
    #[cold]
    #[inline(never)]
    pub fn restore(&self, decoded: &str, translated_link_labels: &[String]) -> String {
        if self.entries.is_empty() {
            return scrub_residual_placeholders(decoded);
        }

        // Map each entry index to its final replacement string.
        let mut replacements: Vec<String> = Vec::with_capacity(self.entries.len());
        let mut link_cursor = 0usize;
        for entry in &self.entries {
            if let Some((raw_label, _)) = &entry.link_label {
                let lbl = translated_link_labels
                    .get(link_cursor)
                    .filter(|s| !s.trim().is_empty())
                    .map_or(raw_label.as_str(), String::as_str);
                link_cursor += 1;
                let mut md = String::with_capacity(lbl.len() + entry.original.len() + 4);
                md.push('[');
                md.push_str(lbl.trim());
                md.push_str("](");
                md.push_str(&entry.original);
                md.push(')');
                replacements.push(md);
            } else {
                replacements.push(entry.original.clone());
            }
        }

        let mut out = String::from(decoded);
        let mut missing: Vec<usize> = Vec::new();

        // Pass 1 & 2: Replace in reverse order (higher indices like `XCode10` before `XCode1`)
        // with non-digit right boundaries so `XCode1` can never collide with `XCode10`.
        for idx in (0..self.entries.len()).rev() {
            let ph = &self.entries[idx].placeholder;
            let rep = &replacements[idx];
            if let Some(next) = replace_placeholder_exact(&out, ph, rep) {
                out = next;
            } else if let Some(next) = replace_placeholder_fuzzy(&out, ph, rep) {
                out = next;
            } else {
                missing.push(idx);
            }
        }

        // Pass 3: Recover corrupted-digit or bare-stem same-kind placeholders in place
        // (e.g. decoder emitted `XPath11` or bare `XCode` for missing `XPath1` / `XCode0`).
        let mut still_missing: Vec<usize> = Vec::new();
        if !missing.is_empty() {
            missing.reverse();
            for idx in missing {
                let prefix = self.entries[idx].kind.prefix();
                if let Some(next) =
                    replace_corrupted_kind_placeholder(&out, prefix, &replacements[idx])
                {
                    out = next;
                } else {
                    still_missing.push(idx);
                }
            }
        }

        // Pass 4: Gracefully recover any sentinel completely dropped by the decoder.
        if !still_missing.is_empty() {
            let mut suffix = String::new();
            for idx in still_missing {
                if !suffix.is_empty() {
                    suffix.push(' ');
                }
                suffix.push_str(&replacements[idx]);
            }
            out = insert_before_trailing_punct(&out, &suffix);
        }

        // Pass 5: Scrub any stray hallucinated placeholder tokens so zero leaks ever reach output.
        scrub_residual_placeholders(&out)
    }

    /// Sub-shield containing only entries whose placeholders actually appear in `clause`.
    #[must_use]
    pub fn slice_for_clause(&self, clause: &str) -> Self {
        let mut sub = Self::default();
        for entry in &self.entries {
            if contains_placeholder_exact(clause, &entry.placeholder) {
                sub.entries.push(entry.clone());
            }
        }
        sub
    }
}

/// Returns `true` if `token` is one of our shared placeholder tokens
/// (`XCode<digits>`, `XPath<digits>`, `XUrl<digits>`, or `XVer<digits>`).
#[must_use]
pub fn is_placeholder_token(token: &str) -> bool {
    let rest = token
        .strip_prefix("XCode")
        .or_else(|| token.strip_prefix("XPath"))
        .or_else(|| token.strip_prefix("XUrl"))
        .or_else(|| token.strip_prefix("XVer"));
    rest.is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

/// Structured block-level document unit produced by [`parse_markdown_document`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DocumentUnit {
    /// Emitted 100% byte-for-byte verbatim (frontmatter metadata, fenced code, blank lines,
    /// horizontal rules, table divider rows, standalone short-alt images).
    Verbatim(String),
    /// YAML frontmatter prose field (`title:`, `excerpt:`, `description:`, `subtitle:`).
    FrontmatterField {
        /// Exact `key: ` prefix including original spacing.
        prefix: String,
        /// Optional enclosing quote (`"` or `'`).
        quote: Option<char>,
        /// Joined prose text to translate.
        prose: String,
    },
    /// Translatable prose line/paragraph with exact preserved prefix and suffix
    /// (e.g., heading `## `, list `1. `, blockquote `> `, or standalone prose-alt image `![`/`](dest)`).
    PrefixedLine {
        /// Verbatim leading Markdown syntax.
        prefix: String,
        /// Translatable prose body.
        body: String,
        /// Verbatim trailing Markdown syntax.
        suffix: String,
    },
    /// Markdown table row whose cells are translated individually while preserving pipes.
    TableRow {
        /// Leading indentation before the first `|`.
        leading: String,
        /// Cell contents between pipes (trimmed).
        cells: Vec<String>,
        /// Whether the row had a trailing `|`.
        trailing_pipe: bool,
    },
}

/// Parses a Markdown (or plain-text) document into lossless structural [`DocumentUnit`]s.
///
/// Plain-text documents without Markdown structure fall through to `reflow_hard_wrapped_lines`
/// identically to previous behavior.
#[must_use]
#[cold]
#[inline(never)]
pub fn parse_markdown_document(document: &str) -> Vec<DocumentUnit> {
    let raw_lines: Vec<&str> = document.split('\n').collect();
    let mut units: Vec<DocumentUnit> = Vec::with_capacity(raw_lines.len());
    let mut i = 0usize;

    // 1. Optional YAML Frontmatter (only when document starts with `---` and has closing `---`).
    if let Some(fm_end) = find_frontmatter_end(&raw_lines) {
        parse_frontmatter(&raw_lines[..=fm_end], &mut units);
        i = fm_end + 1;
    }

    // 2. Body lines with fenced code, tables, standalone images, headings/lists/quotes, and reflowed prose.
    let mut prose_buf: Vec<&str> = Vec::new();
    let flush_prose = |buf: &mut Vec<&str>, out: &mut Vec<DocumentUnit>| {
        if buf.is_empty() {
            return;
        }
        let joined = buf.join("\n");
        buf.clear();
        for line in reflow_hard_wrapped_lines(&joined) {
            if line.is_empty() {
                out.push(DocumentUnit::Verbatim(String::new()));
            } else {
                out.push(DocumentUnit::PrefixedLine {
                    prefix: String::new(),
                    body: line,
                    suffix: String::new(),
                });
            }
        }
    };

    while i < raw_lines.len() {
        let line = raw_lines[i];
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);

        // 2a. Fenced code block (` ``` ` or ` ~~~ `, 3+ fence chars, optional leading indentation).
        if let Some((fence_ch, fence_len)) = detect_fence_open(line_no_cr) {
            flush_prose(&mut prose_buf, &mut units);
            units.push(DocumentUnit::Verbatim(String::from(line_no_cr)));
            i += 1;
            while i < raw_lines.len() {
                let fl = raw_lines[i].strip_suffix('\r').unwrap_or(raw_lines[i]);
                units.push(DocumentUnit::Verbatim(String::from(fl)));
                i += 1;
                if is_fence_close(fl, fence_ch, fence_len) {
                    break;
                }
            }
            continue;
        }

        // 2b. Blank line or horizontal rule.
        if line_no_cr.trim().is_empty() || is_horizontal_rule(line_no_cr) {
            flush_prose(&mut prose_buf, &mut units);
            units.push(DocumentUnit::Verbatim(String::from(line_no_cr)));
            i += 1;
            continue;
        }

        // 2c. Markdown table row (starts with optional whitespace + `|`, contains another `|`).
        if is_table_line(line_no_cr) {
            flush_prose(&mut prose_buf, &mut units);
            if is_table_divider(line_no_cr) {
                units.push(DocumentUnit::Verbatim(String::from(line_no_cr)));
            } else if let Some(row) = parse_table_row(line_no_cr) {
                units.push(row);
            } else {
                units.push(DocumentUnit::Verbatim(String::from(line_no_cr)));
            }
            i += 1;
            continue;
        }

        // 2d. Standalone Markdown image line `![alt](dest)`.
        if let Some((lead, alt, rest_after_alt)) = parse_standalone_image(line_no_cr) {
            flush_prose(&mut prose_buf, &mut units);
            if should_translate_image_alt(alt) {
                let mut prefix = String::with_capacity(lead.len() + 2);
                prefix.push_str(lead);
                prefix.push_str("![");
                units.push(DocumentUnit::PrefixedLine {
                    prefix,
                    body: String::from(alt),
                    suffix: String::from(rest_after_alt),
                });
            } else {
                units.push(DocumentUnit::Verbatim(String::from(line_no_cr)));
            }
            i += 1;
            continue;
        }

        // 2e. Markdown block prefixes (blockquote `> `, heading `# `, unordered/ordered list).
        if let Some((prefix, body)) = split_block_prefix(line_no_cr) {
            flush_prose(&mut prose_buf, &mut units);
            if body.trim().is_empty() {
                units.push(DocumentUnit::Verbatim(String::from(line_no_cr)));
            } else if let Some((img_lead, alt, img_tail)) = parse_standalone_image(body) {
                if should_translate_image_alt(alt) {
                    let mut full_prefix = String::with_capacity(prefix.len() + img_lead.len() + 2);
                    full_prefix.push_str(prefix);
                    full_prefix.push_str(img_lead);
                    full_prefix.push_str("![");
                    units.push(DocumentUnit::PrefixedLine {
                        prefix: full_prefix,
                        body: String::from(alt),
                        suffix: String::from(img_tail),
                    });
                } else {
                    units.push(DocumentUnit::Verbatim(String::from(line_no_cr)));
                }
            } else {
                units.push(DocumentUnit::PrefixedLine {
                    prefix: String::from(prefix),
                    body: String::from(body),
                    suffix: String::new(),
                });
            }
            i += 1;
            continue;
        }

        // 2f. Plain prose line: buffer for paragraph reflow.
        prose_buf.push(line_no_cr);
        i += 1;
    }

    flush_prose(&mut prose_buf, &mut units);
    units
}

/// Extracts only the human-prose portions of `units` for Pass-1 [`crate::DocumentAnalyzer`]
/// domain voting and proper-noun analysis, preventing YAML hashes/keys, fenced code, or image
/// URLs from polluting term locks.
#[must_use]
#[cold]
#[inline(never)]
pub fn extract_prose_for_analysis(units: &[DocumentUnit]) -> String {
    let mut out = String::new();
    for u in units {
        match u {
            DocumentUnit::Verbatim(_) => {}
            DocumentUnit::FrontmatterField { prefix, prose, .. } => {
                if !prose.is_empty() {
                    if prefix.trim_start().starts_with("title:") {
                        out.push_str(&normalize_title_case_heading(prose));
                    } else {
                        out.push_str(prose);
                    }
                    out.push('\n');
                }
            }
            DocumentUnit::PrefixedLine { prefix, body, .. } => {
                if !body.is_empty() {
                    if prefix.trim_start().starts_with('#') {
                        out.push_str(&normalize_title_case_heading(body));
                    } else {
                        out.push_str(body);
                    }
                    out.push('\n');
                }
            }
            DocumentUnit::TableRow { cells, .. } => {
                for c in cells {
                    if !c.is_empty() {
                        out.push_str(c);
                        out.push(' ');
                    }
                }
                out.push('\n');
            }
        }
    }
    out
}

/// Normalizes English Title-Case headings (e.g. `The Newcomer's "First Step"`,
/// `The "Deliberate Practice" of the Future`) to natural sentence case so neural MT does not
/// misclassify capitalized common nouns (`Newcomer`, `Deliberate`) as foreign proper names.
///
/// Leaves already-sentence-case headings, ALL-CAPS acronyms (`AI`, `UI`, `API`, `WASM`, `SQL`),
/// mixed-case/CamelCase brands (`ChatGPT`, `macOS`, `OpenAI`, `GitHub`, `TypeScript`),
/// placeholder tokens (`XCode0`), and known proper nouns (`Rust`, `Linux`, `Ladybird`, ...)
/// completely untouched.
#[must_use]
pub fn normalize_title_case_heading(text: &str) -> String {
    // 1. Collect ASCII alphabetic word spans to test whether this line is genuinely Title-Case.
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < len {
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || (bytes[i] == b'\'' && i + 1 < len && bytes[i + 1].is_ascii_alphabetic()))
            {
                i += 1;
            }
            spans.push((start, i));
        } else {
            i += 1;
        }
    }

    let mut content_words = 0usize;
    let mut title_case_words = 0usize;
    for &(s, e) in &spans {
        let Some(w) = text.get(s..e) else {
            continue;
        };
        if is_all_caps_or_mixed_brand(w) || is_title_stopword(w) {
            continue;
        }
        content_words += 1;
        if is_plain_title_word(w) {
            title_case_words += 1;
        }
    }

    // Only normalize when at least 2 content words exist and >= 60% of them are Title-Case.
    if content_words < 2 || title_case_words * 5 < content_words * 3 {
        return String::from(text);
    }

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for (idx, &(s, e)) in spans.iter().enumerate() {
        if let Some(gap) = text.get(cursor..s) {
            out.push_str(gap);
        }
        let w = text.get(s..e).unwrap_or("");
        let keep_upper = idx == 0
            || !is_plain_title_word(w)
            || is_known_proper_noun_heading(w)
            || is_placeholder_token(w);
        if keep_upper {
            out.push_str(w);
        } else if let Some(first) = w.as_bytes().first() {
            out.push(first.to_ascii_lowercase() as char);
            if let Some(rest) = w.get(1..) {
                out.push_str(rest);
            }
        }
        cursor = e;
    }
    if let Some(tail) = text.get(cursor..) {
        out.push_str(tail);
    }
    out
}

fn is_all_caps_or_mixed_brand(w: &str) -> bool {
    let b = w.as_bytes();
    if b.is_empty() {
        return false;
    }
    // Any digit (e.g. `K8s`, `Web3`, `XCode0`, `ARM64`, `Direct3D`) or internal uppercase
    // (`ChatGPT`, `macOS`, `iOS`, `OpenAI`, `GitHub`, `TypeScript`) or ALL-CAPS (`AI`, `UI`).
    if b.iter().any(u8::is_ascii_digit) {
        return true;
    }
    let upper_cnt = b.iter().filter(|c| c.is_ascii_uppercase()).count();
    let alpha_cnt = b.iter().filter(|c| c.is_ascii_alphabetic()).count();
    if alpha_cnt >= 2 && upper_cnt == alpha_cnt {
        return true;
    }
    // Internal uppercase letter after index 0 (CamelCase / macOS / iOS / DeepSeek).
    b.iter().skip(1).any(u8::is_ascii_uppercase)
}

fn is_plain_title_word(w: &str) -> bool {
    let b = w.as_bytes();
    b.len() >= 2
        && b[0].is_ascii_uppercase()
        && b[1..].iter().all(|&c| c.is_ascii_lowercase() || c == b'\'')
}

fn is_title_stopword(w: &str) -> bool {
    matches!(
        w.to_ascii_lowercase().as_str(),
        "a" | "an"
            | "the"
            | "of"
            | "in"
            | "to"
            | "for"
            | "and"
            | "or"
            | "by"
            | "at"
            | "on"
            | "is"
            | "as"
            | "be"
            | "it"
            | "my"
            | "we"
            | "no"
            | "so"
            | "up"
            | "do"
            | "if"
            | "vs"
            | "via"
            | "with"
            | "from"
            | "into"
            | "about"
    )
}

fn is_known_proper_noun_heading(w: &str) -> bool {
    let stem = w.split('\'').next().unwrap_or(w);
    matches!(
        stem,
        "I" | "Rust"
            | "Python"
            | "Go"
            | "Java"
            | "Swift"
            | "Kotlin"
            | "Zig"
            | "Ruby"
            | "Linux"
            | "Windows"
            | "Apple"
            | "Google"
            | "Meta"
            | "Microsoft"
            | "Amazon"
            | "Nvidia"
            | "Cloudflare"
            | "Anthropic"
            | "Claude"
            | "Gemini"
            | "Ladybird"
            | "Firefox"
            | "Chrome"
            | "Safari"
            | "Electron"
            | "Docker"
            | "Kubernetes"
            | "Pulumi"
            | "Git"
            | "Redis"
            | "Kafka"
            | "Nginx"
            | "Stripe"
            | "Slack"
            | "Notion"
            | "Figma"
            | "Discord"
            | "Reddit"
            | "Twitter"
            | "Facebook"
            | "Instagram"
            | "Zhihu"
            | "Geekbang"
            | "Alibaba"
            | "Tencent"
            | "Huawei"
            | "Xiaomi"
            | "China"
            | "Chinese"
            | "English"
            | "Japan"
            | "Japanese"
            | "America"
            | "American"
            | "Europe"
            | "European"
            | "Glossa"
            | "Tensa"
            | "Operon"
            | "Monday"
            | "Tuesday"
            | "Wednesday"
            | "Thursday"
            | "Friday"
            | "Saturday"
            | "Sunday"
            | "January"
            | "February"
            | "March"
            | "April"
            | "June"
            | "July"
            | "August"
            | "September"
            | "October"
            | "November"
            | "December"
    )
}

/// Returns `true` if `units` contain explicit technical Markdown constructs (fenced code blocks
/// or YAML frontmatter) that confirm technical document context.
#[must_use]
pub fn has_fenced_code_block(units: &[DocumentUnit]) -> bool {
    units
        .iter()
        .any(|u| matches!(u, DocumentUnit::Verbatim(s) if detect_fence_open(s).is_some()))
}

/// Shields inline technical spans (`![alt](dest)`, `[label](dest)`, `` `code` ``, `<https://...>`,
/// bare URLs, config assignments, CLI commands with flags, file paths, dotfiles, technical
/// filenames, multi-dot versions, `snake_case`, and technical `kebab-case`) into
/// `XCodeN`/`XPathN`/`XUrlN`/`XVerN` placeholders **before** clause splitting.
#[must_use]
#[cold]
#[inline(never)]
pub fn shield_inline(text: &str) -> (String, InlineShield) {
    let mut shield = InlineShield::default();
    let mut out = String::with_capacity(text.len() + 32);
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let rem = text.get(i..).unwrap_or("");

        // 1. Inline Markdown image: `![alt](dest)`
        if bytes[i] == b'!'
            && bytes.get(i + 1) == Some(&b'[')
            && let Some(consumed) = match_md_image(rem)
        {
            let full = text.get(i..i + consumed).unwrap_or("");
            let ph = shield.push(ShieldKind::Code, String::from(full));
            out.push_str(&ph);
            i += consumed;
            continue;
        }

        // 2. Inline Markdown link: `[label](dest)`
        if bytes[i] == b'['
            && let Some((label, dest, consumed)) = match_md_link(rem)
        {
            let translate_label = should_translate_link_label(label);
            let ph = shield.push_link(String::from(label), String::from(dest), translate_label);
            out.push_str(&ph);
            i += consumed;
            continue;
        }

        // 3. Inline backtick code span: `` `...` `` or `` ``...`` ``
        if bytes[i] == b'`'
            && let Some(consumed) = match_backtick_span(rem)
        {
            let full = text.get(i..i + consumed).unwrap_or("");
            let ph = shield.push(ShieldKind::Code, String::from(full));
            out.push_str(&ph);
            i += consumed;
            continue;
        }

        // 4. Angle-bracket autolink: `<https://...>` or `<http://...>`
        if bytes[i] == b'<'
            && (rem.starts_with("<https://") || rem.starts_with("<http://"))
            && let Some(rel_end) = rem.find('>')
            && !rem[..rel_end].bytes().any(|b| b.is_ascii_whitespace())
        {
            let full = text.get(i..i + rel_end + 1).unwrap_or("");
            let ph = shield.push(ShieldKind::Url, String::from(full));
            out.push_str(&ph);
            i += rel_end + 1;
            continue;
        }

        // 5. Bare URL: `https://...` or `http://...`
        if (rem.starts_with("https://") || rem.starts_with("http://"))
            && is_span_start_boundary(bytes, i)
            && let Some(consumed) = match_bare_url(rem)
        {
            let full = text.get(i..i + consumed).unwrap_or("");
            let ph = shield.push(ShieldKind::Url, String::from(full));
            out.push_str(&ph);
            i += consumed;
            continue;
        }

        // 6. Config assignment: `[section] key = value` (e.g. `[analytics] enabled = false`)
        if bytes[i] == b'['
            && is_span_start_boundary(bytes, i)
            && let Some(consumed) = match_config_assignment(rem)
        {
            let full = text.get(i..i + consumed).unwrap_or("");
            let ph = shield.push(ShieldKind::Code, String::from(full));
            out.push_str(&ph);
            i += consumed;
            continue;
        }

        // 7. CLI command with `--flag` or known CLI invocation (e.g. `git status --short`)
        if bytes[i].is_ascii_lowercase()
            && is_span_start_boundary(bytes, i)
            && let Some(consumed) = match_cli_command(rem)
        {
            let full = text.get(i..i + consumed).unwrap_or("");
            let ph = shield.push(ShieldKind::Code, String::from(full));
            out.push_str(&ph);
            i += consumed;
            continue;
        }

        // 8. File path (`~/...`, `./...`, `../...`, `/a/b/c`)
        if is_span_start_boundary(bytes, i)
            && let Some(consumed) = match_file_path(rem)
        {
            let full = text.get(i..i + consumed).unwrap_or("");
            let ph = shield.push(ShieldKind::Path, String::from(full));
            out.push_str(&ph);
            i += consumed;
            continue;
        }

        // 9. Dotfile (`.gitignore`, `.env.local`, `.env`)
        if bytes[i] == b'.'
            && is_dotfile_start_boundary(bytes, i)
            && let Some(consumed) = match_dotfile(rem)
        {
            let full = text.get(i..i + consumed).unwrap_or("");
            let ph = shield.push(ShieldKind::Path, String::from(full));
            out.push_str(&ph);
            i += consumed;
            continue;
        }

        // 10. Multi-dot version number (`26.1218.102019`, `2026.53.0`, `v1.2.3`)
        if (bytes[i].is_ascii_digit() || matches!(bytes[i], b'v' | b'V'))
            && is_span_start_boundary(bytes, i)
            && let Some(consumed) = match_multidot_version(rem)
        {
            let full = text.get(i..i + consumed).unwrap_or("");
            let ph = shield.push(ShieldKind::Ver, String::from(full));
            out.push_str(&ph);
            i += consumed;
            continue;
        }

        // 11. Token starting with ASCII alphanumeric: check relative path (`src/main.rs`),
        //     technical filename (`proprietary_algo.py`, `config.toml`), `snake_case` identifier
        //     (`codex_turn_diff_event`), or technical `kebab-case` (`wx-uploader`, `css-inline`).
        if bytes[i].is_ascii_alphanumeric() && is_span_start_boundary(bytes, i) {
            if let Some(consumed) = match_relative_path_or_filename(rem) {
                let full = text.get(i..i + consumed).unwrap_or("");
                let ph = shield.push(ShieldKind::Path, String::from(full));
                out.push_str(&ph);
                i += consumed;
                continue;
            }
            if let Some(consumed) = match_snake_or_tech_kebab(rem) {
                let full = text.get(i..i + consumed).unwrap_or("");
                let ph = shield.push(ShieldKind::Code, String::from(full));
                out.push_str(&ph);
                i += consumed;
                continue;
            }
        }

        let ch_len = rem.chars().next().map_or(1, char::len_utf8);
        if let Some(ch_str) = text.get(i..i + ch_len) {
            out.push_str(ch_str);
        }
        i += ch_len;
    }

    (out, shield)
}

/// Formats a translated YAML frontmatter field back into valid single-line YAML preserving
/// its original key prefix and quoting style.
#[must_use]
#[cold]
#[inline(never)]
pub fn format_frontmatter_field(prefix: &str, quote: Option<char>, translated: &str) -> String {
    let clean = translated.trim();
    let mut out = String::with_capacity(prefix.len() + clean.len() + 8);
    out.push_str(prefix);
    match quote {
        Some('"') => {
            out.push('"');
            for ch in clean.chars() {
                if ch == '"' {
                    out.push_str("\\\"");
                } else {
                    out.push(ch);
                }
            }
            out.push('"');
        }
        Some('\'') => {
            out.push('\'');
            for ch in clean.chars() {
                if ch == '\'' {
                    out.push_str("''");
                } else {
                    out.push(ch);
                }
            }
            out.push('\'');
        }
        _ => {
            // If translated unquoted YAML scalar contains `: `, quote it cleanly so YAML stays valid.
            if clean.contains(": ") || clean.starts_with(['[', '{', '#', '*', '&', '!', '"', '\''])
            {
                out.push('"');
                for ch in clean.chars() {
                    if ch == '"' {
                        out.push_str("\\\"");
                    } else {
                        out.push(ch);
                    }
                }
                out.push('"');
            } else {
                out.push_str(clean);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Block-level Markdown helpers
// ---------------------------------------------------------------------------

fn find_frontmatter_end(lines: &[&str]) -> Option<usize> {
    let first = lines.first()?.strip_suffix('\r').unwrap_or(lines[0]);
    if first != "---" {
        return None;
    }
    for (idx, raw) in lines.iter().enumerate().skip(1) {
        let l = raw.strip_suffix('\r').unwrap_or(raw);
        if l == "---" {
            return Some(idx);
        }
    }
    None
}

#[cold]
#[inline(never)]
fn parse_frontmatter(fm_lines: &[&str], out: &mut Vec<DocumentUnit>) {
    if fm_lines.is_empty() {
        return;
    }
    // Opening `---`
    out.push(DocumentUnit::Verbatim(String::from("---")));

    let mut i = 1usize;
    let end = fm_lines.len().saturating_sub(1);
    while i < end {
        let line = fm_lines[i].strip_suffix('\r').unwrap_or(fm_lines[i]);
        if let Some((prefix, val_rest)) = match_translatable_fm_key(line) {
            let trimmed_rest = val_rest.trim();
            // Handle YAML block scalar markers (`>`, `>-`, `|`, `|-`) cleanly.
            if matches!(trimmed_rest, ">" | ">-" | ">+" | "|" | "|-" | "|+") {
                let mut cont_lines = Vec::new();
                let mut j = i + 1;
                while j < end {
                    let next = fm_lines[j].strip_suffix('\r').unwrap_or(fm_lines[j]);
                    if next.starts_with(' ') || next.starts_with('\t') {
                        cont_lines.push(next.trim());
                        j += 1;
                    } else {
                        break;
                    }
                }
                let joined = cont_lines.join(" ");
                if joined.is_empty() || should_passthrough_clause(&joined, Direction::En2Zh) {
                    for raw in &fm_lines[i..j] {
                        let clean = raw.strip_suffix('\r').unwrap_or(raw);
                        out.push(DocumentUnit::Verbatim(String::from(clean)));
                    }
                } else {
                    out.push(DocumentUnit::FrontmatterField {
                        prefix: String::from(prefix),
                        quote: None,
                        prose: joined,
                    });
                }
                i = j;
                continue;
            }

            // Collect folded multi-line scalar continuations (indented lines following the key).
            let mut combined = String::from(trimmed_rest);
            let mut j = i + 1;
            while j < end {
                let next = fm_lines[j].strip_suffix('\r').unwrap_or(fm_lines[j]);
                if (next.starts_with(' ') || next.starts_with('\t')) && !next.trim().is_empty() {
                    if !combined.is_empty() {
                        combined.push(' ');
                    }
                    combined.push_str(next.trim());
                    j += 1;
                } else {
                    break;
                }
            }

            let (quote, inner) = strip_yaml_quotes(&combined);
            if inner.is_empty() || should_passthrough_clause(inner, Direction::En2Zh) {
                for raw in &fm_lines[i..j] {
                    let clean = raw.strip_suffix('\r').unwrap_or(raw);
                    out.push(DocumentUnit::Verbatim(String::from(clean)));
                }
            } else {
                out.push(DocumentUnit::FrontmatterField {
                    prefix: String::from(prefix),
                    quote,
                    prose: String::from(inner),
                });
            }
            i = j;
            continue;
        }

        out.push(DocumentUnit::Verbatim(String::from(line)));
        i += 1;
    }

    // Closing `---`
    if fm_lines.len() >= 2 {
        out.push(DocumentUnit::Verbatim(String::from("---")));
    }
}

fn match_translatable_fm_key(line: &str) -> Option<(&str, &str)> {
    // Must be a top-level YAML key (column 0, no indentation).
    for key in ["title:", "excerpt:", "description:", "subtitle:"] {
        if let Some(rest) = line.strip_prefix(key) {
            if rest.is_empty() {
                return Some((key, ""));
            }
            if rest.starts_with(' ') || rest.starts_with('\t') {
                let ws_len = rest.len() - rest.trim_start_matches([' ', '\t']).len();
                let prefix_end = key.len() + ws_len;
                let prefix = line.get(..prefix_end)?;
                let value = line.get(prefix_end..)?;
                return Some((prefix, value));
            }
        }
    }
    None
}

fn strip_yaml_quotes(s: &str) -> (Option<char>, &str) {
    let trimmed = s.trim();
    if trimmed.len() >= 2 {
        if let Some(inner) = trimmed.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
            return (Some('"'), inner);
        }
        if let Some(inner) = trimmed
            .strip_prefix('\'')
            .and_then(|x| x.strip_suffix('\''))
        {
            return (Some('\''), inner);
        }
    }
    (None, trimmed)
}

fn detect_fence_open(line: &str) -> Option<(u8, usize)> {
    let trimmed = line.trim_start_matches([' ', '\t']);
    let bytes = trimmed.as_bytes();
    let ch = *bytes.first()?;
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let count = bytes.iter().take_while(|&&b| b == ch).count();
    if count < 3 {
        return None;
    }
    // CommonMark: backtick info strings cannot contain backticks.
    if ch == b'`' && bytes[count..].contains(&b'`') {
        return None;
    }
    Some((ch, count))
}

fn is_fence_close(line: &str, fence_ch: u8, min_len: usize) -> bool {
    let trimmed = line.trim();
    let bytes = trimmed.as_bytes();
    bytes.len() >= min_len && bytes.iter().all(|&b| b == fence_ch)
}

fn is_horizontal_rule(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.len() < 3 {
        return false;
    }
    let mut marker: Option<u8> = None;
    let mut count = 0usize;
    for b in trimmed.bytes() {
        if b == b' ' || b == b'\t' {
            continue;
        }
        if matches!(b, b'-' | b'*' | b'_') {
            if let Some(m) = marker {
                if m != b {
                    return false;
                }
            } else {
                marker = Some(b);
            }
            count += 1;
        } else {
            return false;
        }
    }
    count >= 3
}

fn is_table_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with('|') && trimmed.len() >= 2 && trimmed[1..].contains('|')
}

fn is_table_divider(line: &str) -> bool {
    let trimmed = line.trim();
    if !trimmed.contains('-') {
        return false;
    }
    trimmed
        .bytes()
        .all(|b| matches!(b, b'|' | b'-' | b':' | b' ' | b'\t'))
}

#[cold]
#[inline(never)]
fn parse_table_row(line: &str) -> Option<DocumentUnit> {
    let lead_len = line.len() - line.trim_start_matches([' ', '\t']).len();
    let leading = line.get(..lead_len)?;
    let trimmed = line.get(lead_len..)?.trim_end();
    if !trimmed.starts_with('|') {
        return None;
    }
    let trailing_pipe = trimmed.ends_with('|') && !trimmed.ends_with("\\|");
    let inner = trimmed.strip_prefix('|')?;
    let inner = if trailing_pipe {
        inner.strip_suffix('|').unwrap_or(inner)
    } else {
        inner
    };

    // Split on unescaped `|` outside backtick spans.
    let mut cells = Vec::new();
    let mut cell_start = 0usize;
    let mut in_ticks = false;
    let mut escaped = false;
    for (idx, ch) in inner.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '`' => in_ticks = !in_ticks,
            '|' if !in_ticks => {
                if let Some(seg) = inner.get(cell_start..idx) {
                    cells.push(String::from(seg.trim()));
                }
                cell_start = idx + 1;
            }
            _ => {}
        }
    }
    if let Some(last) = inner.get(cell_start..) {
        cells.push(String::from(last.trim()));
    }
    Some(DocumentUnit::TableRow {
        leading: String::from(leading),
        cells,
        trailing_pipe,
    })
}

fn parse_standalone_image(line: &str) -> Option<(&str, &str, &str)> {
    let lead_len = line.len() - line.trim_start_matches([' ', '\t']).len();
    let lead = line.get(..lead_len)?;
    let rest = line.get(lead_len..)?.trim_end();
    if !rest.starts_with("![") {
        return None;
    }
    let consumed = match_md_image(rest)?;
    if consumed != rest.len() {
        return None;
    }
    let close_bracket = find_matching_bracket(rest, 1)?;
    let alt = rest.get(2..close_bracket)?;
    let tail = rest.get(close_bracket..)?; // `](dest)`
    Some((lead, alt, tail))
}

fn should_translate_image_alt(alt: &str) -> bool {
    let trimmed = alt.trim();
    if trimmed.is_empty() || should_passthrough_clause(trimmed, Direction::En2Zh) {
        return false;
    }
    if trimmed.contains('`')
        || trimmed.contains("://")
        || trimmed.contains('/')
        || trimmed.contains('_')
    {
        return false;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() <= 3 {
        // Short TitleCase / brand / code alt labels like `Agent Forge`, `AI Comm`, `Wx Uploader`
        // stay verbatim; translate only if clearly lowercase prose (e.g. `the architecture diagram`).
        let all_brand_or_title = words.iter().all(|w| {
            let clean = w.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            clean.is_empty()
                || clean.as_bytes()[0].is_ascii_uppercase()
                || clean.as_bytes()[0].is_ascii_digit()
                || matches!(
                    clean,
                    "of" | "for" | "and" | "in" | "to" | "on" | "by" | "vs"
                )
        });
        if all_brand_or_title {
            return false;
        }
    }
    true
}

fn should_translate_link_label(label: &str) -> bool {
    let trimmed = label.trim();
    if trimmed.is_empty() || should_passthrough_clause(trimmed, Direction::En2Zh) {
        return false;
    }
    if trimmed.starts_with('`') && trimmed.ends_with('`') {
        return false;
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return false;
    }
    // Keep single-word technical/brand labels (e.g. `GitHub`, `Rust`, `wx-uploader`) verbatim.
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() == 1 {
        let w = words[0];
        if w.contains('_')
            || w.contains('/')
            || w.contains('.')
            || is_tech_kebab(w)
            || w.bytes().skip(1).any(|b| b.is_ascii_uppercase())
        {
            return false;
        }
    }
    true
}

/// Peels leading Markdown block prefixes (blockquote `> `, heading `# `, list `- ` / `1. `)
/// while keeping the exact prefix verbatim.
#[cold]
#[inline(never)]
fn split_block_prefix(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut pos = 0usize;
    let mut matched_any = false;

    // Leading spaces/tabs before block markers.
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
        pos += 1;
    }

    // 1. Repeated blockquote markers `> `.
    let mut bq_pos = pos;
    while bq_pos < bytes.len() && bytes[bq_pos] == b'>' {
        bq_pos += 1;
        while bq_pos < bytes.len() && bytes[bq_pos] == b' ' {
            bq_pos += 1;
        }
        matched_any = true;
    }
    pos = bq_pos;

    // 2. ATX Heading `#{1,6} `.
    if pos < bytes.len() && bytes[pos] == b'#' {
        let h_start = pos;
        let mut hashes = 0usize;
        while pos < bytes.len() && bytes[pos] == b'#' && hashes < 6 {
            pos += 1;
            hashes += 1;
        }
        if hashes > 0 && pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
            while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
                pos += 1;
            }
            return Some((line.get(..pos)?, line.get(pos..)?));
        }
        pos = h_start;
    }

    // 3. Unordered list marker `[-*+] ` (with optional GFM task checkbox `[ ] ` / `[x] `).
    if pos + 1 < bytes.len()
        && matches!(bytes[pos], b'-' | b'*' | b'+')
        && matches!(bytes[pos + 1], b' ' | b'\t')
    {
        pos += 1;
        while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
            pos += 1;
        }
        if let Some(rem) = line.get(pos..)
            && (rem.starts_with("[ ] ") || rem.starts_with("[x] ") || rem.starts_with("[X] "))
        {
            pos += 4;
        }
        return Some((line.get(..pos)?, line.get(pos..)?));
    }

    // 4. Ordered list marker `\d+[.)] `.
    let d_start = pos;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        pos += 1;
    }
    if pos > d_start
        && pos + 1 < bytes.len()
        && matches!(bytes[pos], b'.' | b')')
        && matches!(bytes[pos + 1], b' ' | b'\t')
    {
        pos += 1;
        while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
            pos += 1;
        }
        return Some((line.get(..pos)?, line.get(pos..)?));
    }
    pos = d_start;

    if matched_any {
        return Some((line.get(..pos)?, line.get(pos..)?));
    }
    None
}

// ---------------------------------------------------------------------------
// Inline matcher helpers
// ---------------------------------------------------------------------------

fn is_span_start_boundary(bytes: &[u8], i: usize) -> bool {
    if i == 0 {
        return true;
    }
    let prev = bytes[i - 1];
    !(prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'-' || prev == b'/')
}

fn is_dotfile_start_boundary(bytes: &[u8], i: usize) -> bool {
    if i == 0 {
        return true;
    }
    let prev = bytes[i - 1];
    prev.is_ascii_whitespace() || matches!(prev, b'(' | b'[' | b'{' | b'"' | b'\'' | b',' | b':')
}

fn find_matching_bracket(s: &str, open_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(open_idx) != Some(&b'[') {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'[' => {
                depth += 1;
                i += 1;
            }
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
                i += 1;
            }
            b'\n' => return None,
            _ => i += 1,
        }
    }
    None
}

fn find_matching_paren(s: &str, open_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(open_idx) != Some(&b'(') {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
                i += 1;
            }
            b'\n' => return None,
            _ => i += 1,
        }
    }
    None
}

#[cold]
#[inline(never)]
fn match_md_image(rem: &str) -> Option<usize> {
    if !rem.starts_with("![") {
        return None;
    }
    let close_br = find_matching_bracket(rem, 1)?;
    if rem.as_bytes().get(close_br + 1) != Some(&b'(') {
        return None;
    }
    let close_paren = find_matching_paren(rem, close_br + 1)?;
    Some(close_paren + 1)
}

#[cold]
#[inline(never)]
fn match_md_link(rem: &str) -> Option<(&str, &str, usize)> {
    if !rem.starts_with('[') {
        return None;
    }
    let close_br = find_matching_bracket(rem, 0)?;
    if rem.as_bytes().get(close_br + 1) != Some(&b'(') {
        return None;
    }
    let close_paren = find_matching_paren(rem, close_br + 1)?;
    let label = rem.get(1..close_br)?;
    let dest = rem.get(close_br + 2..close_paren)?;
    if dest.is_empty() {
        return None;
    }
    Some((label, dest, close_paren + 1))
}

#[cold]
#[inline(never)]
fn match_backtick_span(rem: &str) -> Option<usize> {
    let bytes = rem.as_bytes();
    let ticks = bytes.iter().take_while(|&&b| b == b'`').count();
    if ticks == 0 || ticks > 2 {
        return None;
    }
    let mut i = ticks;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            return None;
        }
        if bytes[i] == b'`' {
            let run = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            if run == ticks {
                let consumed = i + run;
                if consumed <= 200 {
                    return Some(consumed);
                }
                return None;
            }
            i += run;
        } else {
            i += 1;
        }
    }
    None
}

#[cold]
#[inline(never)]
fn match_bare_url(rem: &str) -> Option<usize> {
    let scheme_len = if rem.starts_with("https://") {
        8
    } else if rem.starts_with("http://") {
        7
    } else {
        return None;
    };
    let bytes = rem.as_bytes();
    let mut i = scheme_len;
    let mut paren_depth = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b'<' | b'>' | b']' | b'}') {
            break;
        }
        if b == b'(' {
            paren_depth += 1;
        } else if b == b')' {
            if paren_depth == 0 {
                break;
            }
            paren_depth -= 1;
        }
        i += 1;
    }
    while i > scheme_len && matches!(bytes[i - 1], b'.' | b',' | b';' | b':' | b'!' | b'?') {
        i -= 1;
    }
    if i > scheme_len { Some(i) } else { None }
}

/// Matches TOML/INI inline config assignments such as `[analytics] enabled = false`.
#[cold]
#[inline(never)]
fn match_config_assignment(rem: &str) -> Option<usize> {
    let bytes = rem.as_bytes();
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let mut i = 1usize;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-' | b'.'))
    {
        i += 1;
    }
    if i <= 1 || bytes.get(i) != Some(&b']') {
        return None;
    }
    i += 1;
    let ws1 = i;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    if i == ws1 {
        return None;
    }
    // Key identifier
    let k_start = i;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-' | b'.'))
    {
        i += 1;
    }
    if i == k_start {
        return None;
    }
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    if bytes.get(i) != Some(&b'=') {
        return None;
    }
    i += 1;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    // Value token (quoted or bare scalar)
    let v_start = i;
    if bytes.get(i) == Some(&b'"') {
        i += 1;
        while i < bytes.len() && bytes[i] != b'"' && bytes[i] != b'\n' {
            i += 1;
        }
        if bytes.get(i) == Some(&b'"') {
            i += 1;
        }
    } else {
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b',' | b';' | b')' | b']')
        {
            i += 1;
        }
        while i > v_start && matches!(bytes[i - 1], b'.' | b',' | b';' | b':') {
            i -= 1;
        }
    }
    if i > v_start { Some(i) } else { None }
}

/// Matches CLI commands with `--flag` or known tool invocations (e.g. `git status --short`,
/// `cargo install wx-uploader`).
#[cold]
#[inline(never)]
fn match_cli_command(rem: &str) -> Option<usize> {
    let bytes = rem.as_bytes();
    let mut t0_end = 0usize;
    while t0_end < bytes.len()
        && (bytes[t0_end].is_ascii_alphanumeric() || matches!(bytes[t0_end], b'-' | b'_'))
    {
        t0_end += 1;
    }
    let cmd = rem.get(..t0_end)?;
    if !is_known_cli_tool(cmd) {
        return None;
    }

    let mut i = t0_end;
    let mut arg_count = 0usize;
    let mut has_strong_cli_signal = false;
    let mut last_end = t0_end;

    while i < bytes.len() && arg_count < 6 {
        if bytes[i] != b' ' {
            break;
        }
        let next_start = i + 1;
        if next_start >= bytes.len() || bytes[next_start].is_ascii_whitespace() {
            break;
        }
        let mut next_end = next_start;
        while next_end < bytes.len()
            && !bytes[next_end].is_ascii_whitespace()
            && !matches!(
                bytes[next_end],
                b'(' | b')' | b'[' | b']' | b',' | b';' | b'"' | b'\''
            )
        {
            next_end += 1;
        }
        while next_end > next_start && matches!(bytes[next_end - 1], b'.' | b':' | b'!' | b'?') {
            next_end -= 1;
        }
        let arg = rem.get(next_start..next_end)?;
        if arg.is_empty() {
            break;
        }

        let is_flag =
            (arg.starts_with("--") && arg.len() >= 3 && arg.as_bytes()[2].is_ascii_alphabetic())
                || (arg.starts_with('-')
                    && arg.len() >= 2
                    && arg.len() <= 4
                    && arg.as_bytes()[1].is_ascii_alphabetic());
        let is_subcmd = arg_count == 0 && is_known_cli_subcommand(arg);
        let is_tech_arg = arg_count >= 1
            && (is_tech_kebab(arg)
                || arg.contains('/')
                || arg.contains('_')
                || has_tech_extension(arg)
                || arg.starts_with('.'));

        if is_flag {
            has_strong_cli_signal = true;
            arg_count += 1;
            last_end = next_end;
            i = next_end;
        } else if is_subcmd {
            arg_count += 1;
            last_end = next_end;
            i = next_end;
        } else if is_tech_arg {
            has_strong_cli_signal = true;
            arg_count += 1;
            last_end = next_end;
            i = next_end;
        } else {
            break;
        }
    }

    if has_strong_cli_signal && arg_count >= 1 {
        Some(last_end)
    } else {
        None
    }
}

/// Compact zero-allocation membership check in a space-padded static ASCII wordlist (`" a b c "`).
#[inline(never)]
pub(crate) fn in_wordlist(packed_with_spaces: &str, word: &str) -> bool {
    let len = word.len();
    if len == 0 || len > 32 || word.as_bytes().contains(&b' ') {
        return false;
    }
    let mut buf = [b' '; 34];
    buf[1..1 + len].copy_from_slice(word.as_bytes());
    core::str::from_utf8(&buf[..len + 2]).is_ok_and(|needle| packed_with_spaces.contains(needle))
}

const CLI_TOOLS: &str = " apt aws brew bun cargo chmod chown clade cmake colt curl deno docker \
gcloud gh git grep helm jj jq kubectl make node npm npx operon pip pip3 pnpm pulumi python \
python3 repoctl rg rsync rustc rustup scp ssh tar terraform uv wasm-bindgen wasm-opt wget wt \
yarn ";

const CLI_SUBCOMMANDS: &str = " add apply bench branch build check checkout clippy clone commit \
delete deploy describe destroy diff exec fetch fmt get images init install list log logs merge \
new plan preview ps publish pull push rebase remove reset run search set show start status stop \
switch sync test uninstall up update upgrade ";

const TECH_KEBAB_PREFIXES: &str = " api aws axum cargo chatgpt chime cilia clade claude cli \
codex css cuda deepseek dns docker gcp git glossa grpc histone html http https json jwt k8s \
kubectl ligand luomo mcp motif nginx npm npx oidc openai operon opsin pip postgres pulumi \
pytorch qwen rbuild redis repoctl rustc sdk serde sha simd sql sqlite ssh ssl tcp tensa tls \
tokio toml udp utf wasm wechat wenyan wx xml yaml ";

const TECH_KEBAB_SUFFIXES: &str = " axum bin bindgen cli cpp css ctl ffi fmt gguf grpc html \
iam inline js json jwt k8s kms lib mcp oidc onnx opt pkg py rpc rs sdk serde simd sql sqs ssh \
svg tls tokio toml ts uploader vpc wasm webp yaml ";

const TECH_EXTENSIONS: &str = " apk bash bin c cc cfg cjs cmake conf cpp css csv dll dmg dylib \
env exe gif glm glx go gradle graphql gz h hcl hpp htm html ico ini ipa ipynb java jpeg jpg js \
json jsonl jsx kt less local lock log lua md mdx mjs mk mp3 mp4 nu onnx parquet pdf php pkg png \
proto pt py rb rs safetensors scss sh so spm sql svg swift tar tf toml ts tsv tsx txt wasm wat \
wav webm webp xml xz yaml yml zig zip zsh zst ";

fn is_known_cli_tool(word: &str) -> bool {
    in_wordlist(CLI_TOOLS, word)
}

fn is_known_cli_subcommand(word: &str) -> bool {
    in_wordlist(CLI_SUBCOMMANDS, word)
}

/// Matches explicit file paths starting with `~/`, `./`, `../`, or `/`.
#[cold]
#[inline(never)]
fn match_file_path(rem: &str) -> Option<usize> {
    let prefix_len = if rem.starts_with("~/") || rem.starts_with("./") {
        2
    } else if rem.starts_with("../") {
        3
    } else if rem.starts_with('/') {
        1
    } else {
        return None;
    };

    let bytes = rem.as_bytes();
    let mut i = prefix_len;
    while i < bytes.len()
        && (is_path_char(bytes[i]) || (bytes[i] == b':' && i > 0 && bytes[i - 1] == b'/'))
    {
        i += 1;
    }
    while i > prefix_len && matches!(bytes[i - 1], b'.' | b',' | b';' | b':' | b'!' | b'?') {
        i -= 1;
    }
    if i <= prefix_len {
        return None;
    }
    let cand = rem.get(..i)?;
    if prefix_len == 1 {
        // Leading `/`: require either a second `/` (`/a/b/c`), a technical extension (`/foo.webp`),
        // or a standard Unix root directory (`/etc`, `/usr`, `/tmp`, `/var`, `/opt`, `/home`).
        let after = cand.get(1..)?;
        let has_second_slash = after.contains('/');
        let has_ext = has_tech_extension(after);
        let is_unix_root = matches!(
            after,
            "etc" | "usr" | "var" | "tmp" | "opt" | "home" | "bin" | "dev" | "proc" | "sys"
        );
        if !(has_second_slash || has_ext || is_unix_root) {
            return None;
        }
    }
    Some(i)
}

#[cold]
#[inline(never)]
fn match_dotfile(rem: &str) -> Option<usize> {
    let bytes = rem.as_bytes();
    if bytes.len() < 3 || bytes[0] != b'.' || !bytes[1].is_ascii_lowercase() {
        return None;
    }
    let mut i = 1usize;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-' | b'.'))
    {
        i += 1;
    }
    while i > 1 && bytes[i - 1] == b'.' {
        i -= 1;
    }
    let name = rem.get(1..i)?;
    if name.len() < 2 {
        return None;
    }
    // Avoid bare web TLDs like `.com` / `.org` / `.net` in general prose.
    if matches!(name, "com" | "org" | "net" | "edu" | "gov") {
        return None;
    }
    Some(i)
}

#[cold]
#[inline(never)]
fn match_multidot_version(rem: &str) -> Option<usize> {
    let bytes = rem.as_bytes();
    let mut i = 0usize;
    if matches!(bytes.first(), Some(b'v' | b'V')) {
        i = 1;
    }
    if !bytes.get(i).is_some_and(u8::is_ascii_digit) {
        return None;
    }
    let mut dots = 0usize;
    let mut digits_in_seg = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            digits_in_seg += 1;
            i += 1;
        } else if b == b'.' {
            if digits_in_seg == 0 || !bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                break;
            }
            dots += 1;
            digits_in_seg = 0;
            i += 1;
        } else {
            break;
        }
    }
    if dots < 2 || digits_in_seg == 0 {
        return None;
    }
    // Optional prerelease suffix like `-rc.1` or `-alpha`
    if bytes.get(i) == Some(&b'-') && bytes.get(i + 1).is_some_and(u8::is_ascii_alphanumeric) {
        i += 1;
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'.' | b'-'))
        {
            i += 1;
        }
        while i > 0 && matches!(bytes[i - 1], b'.' | b'-') {
            i -= 1;
        }
    }
    // Do not match if immediately followed by alphabetic identifier chars.
    if bytes
        .get(i)
        .is_some_and(|&b| b.is_ascii_alphabetic() || b == b'_')
    {
        return None;
    }
    Some(i)
}

/// Matches relative multi-segment file paths (`src/main.rs`, `images/01-cover.png`, `a/b/c`)
/// or standalone filenames with technical extensions (`proprietary_algo.py`, `config.toml`).
#[cold]
#[inline(never)]
fn match_relative_path_or_filename(rem: &str) -> Option<usize> {
    let bytes = rem.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && is_path_char(bytes[i]) {
        i += 1;
    }
    while i > 0 && matches!(bytes[i - 1], b'.' | b',' | b';' | b':' | b'!' | b'?') {
        i -= 1;
    }
    if i < 3 {
        return None;
    }
    let cand = rem.get(..i)?;
    if cand.contains('/') {
        let slash_count = cand.bytes().filter(|&b| b == b'/').count();
        let last_seg = cand.rsplit('/').next().unwrap_or("");
        if last_seg.is_empty() {
            return None;
        }
        // Require either 2+ slashes (`a/b/c` where all segments are identifier-like) or
        // a technical file extension on the final segment (`src/main.rs`, `images/01-cover.png`),
        // avoiding prose pairs like `and/or`, `client/server`, `en/zh`, `appid/secret`.
        let all_valid = cand.split('/').all(|seg| {
            !seg.is_empty()
                && seg
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        });
        if all_valid && (has_tech_extension(last_seg) || slash_count >= 2) {
            return Some(i);
        }
        return None;
    }

    if cand.contains('.') && has_tech_extension(cand) {
        return Some(i);
    }
    None
}

#[cold]
#[inline(never)]
fn match_snake_or_tech_kebab(rem: &str) -> Option<usize> {
    let bytes = rem.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-')) {
        i += 1;
    }
    while i > 0 && matches!(bytes[i - 1], b'_' | b'-') {
        i -= 1;
    }
    if i < 3 {
        return None;
    }
    let cand = rem.get(..i)?;
    // 1. `snake_case` identifier: must contain `_` with alphanumeric on both sides.
    if cand.contains('_') {
        let valid = cand
            .split('_')
            .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_alphanumeric()));
        if valid && cand.bytes().any(|b| b.is_ascii_alphabetic()) {
            return Some(i);
        }
    }
    // 2. Technical `kebab-case` package/tool/crate/repo identifier (zero false positives on prose!).
    if cand.contains('-') && is_tech_kebab(cand) {
        return Some(i);
    }
    None
}

fn is_tech_kebab(cand: &str) -> bool {
    let segs: Vec<&str> = cand.split('-').collect();
    if segs.len() < 2 || segs.iter().any(|s| s.is_empty()) {
        return false;
    }
    // Reject pure numeric ranges like `1995-2005` or `2025-08-02`.
    if segs.iter().all(|s| s.bytes().all(|b| b.is_ascii_digit())) {
        return false;
    }
    // Require lowercase segments for package/crate names (normal English hyphenated words
    // are checked strictly against technical prefixes/suffixes only).
    if !cand
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return false;
    }
    let first = segs[0];
    let last = segs[segs.len() - 1];
    is_tech_kebab_prefix(first) || is_tech_kebab_suffix(last)
}

fn is_tech_kebab_prefix(seg: &str) -> bool {
    in_wordlist(TECH_KEBAB_PREFIXES, seg)
}

fn is_tech_kebab_suffix(seg: &str) -> bool {
    in_wordlist(TECH_KEBAB_SUFFIXES, seg)
}

#[inline(never)]
fn has_tech_extension(name: &str) -> bool {
    let Some((stem, ext)) = name.rsplit_once('.') else {
        return false;
    };
    if stem.is_empty() || ext.is_empty() || ext.len() > 10 {
        return false;
    }
    if !stem.bytes().any(|b| b.is_ascii_alphanumeric()) {
        return false;
    }
    let ext_low = ext.to_ascii_lowercase();
    in_wordlist(TECH_EXTENSIONS, &ext_low)
}

const fn is_path_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~' | b'@' | b'+')
}

// ---------------------------------------------------------------------------
// Placeholder formatting & restoration helpers
// ---------------------------------------------------------------------------

fn format_placeholder(prefix: &str, idx: usize) -> String {
    let mut s = String::with_capacity(prefix.len() + 4);
    s.push_str(prefix);
    push_usize(&mut s, idx);
    s
}

fn push_usize(out: &mut String, mut n: usize) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    while n > 0 {
        digits[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    for &b in digits[..len].iter().rev() {
        out.push(b as char);
    }
}

fn contains_placeholder_exact(text: &str, ph: &str) -> bool {
    let bytes = text.as_bytes();
    let pb = ph.as_bytes();
    if pb.is_empty() || bytes.len() < pb.len() {
        return false;
    }
    let mut i = 0usize;
    while i + pb.len() <= bytes.len() {
        if &bytes[i..i + pb.len()] == pb {
            let right_ok = !bytes.get(i + pb.len()).is_some_and(u8::is_ascii_digit);
            let left_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[cold]
#[inline(never)]
fn replace_placeholder_exact(text: &str, ph: &str, replacement: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let pb = ph.as_bytes();
    if pb.is_empty() || bytes.len() < pb.len() {
        return None;
    }
    let mut out = String::with_capacity(text.len() + replacement.len());
    let mut last = 0usize;
    let mut found = false;
    let mut i = 0usize;
    while i + pb.len() <= bytes.len() {
        if &bytes[i..i + pb.len()] == pb {
            let right_ok = !bytes.get(i + pb.len()).is_some_and(u8::is_ascii_digit);
            if right_ok {
                if let Some(chunk) = text.get(last..i) {
                    out.push_str(chunk);
                }
                if i > 0 && bytes[i - 1].is_ascii_alphanumeric() {
                    out.push(' ');
                }
                out.push_str(replacement);
                i += pb.len();
                last = i;
                found = true;
                continue;
            }
        }
        let ch_len = text
            .get(i..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        i += ch_len;
    }
    if !found {
        return None;
    }
    if let Some(tail) = text.get(last..) {
        out.push_str(tail);
    }
    Some(out)
}

/// Case-insensitive fallback that also tolerates a single space or underscore between the
/// prefix (`XCode`/`XPath`/`XUrl`/`XVer`) and its digit suffix (`XCode 0`, `xcode0`, `XCode_0`).
#[cold]
#[inline(never)]
fn replace_placeholder_fuzzy(text: &str, ph: &str, replacement: &str) -> Option<String> {
    let digit_pos = ph.bytes().position(|b| b.is_ascii_digit())?;
    let prefix_low = ph.get(..digit_pos)?.to_ascii_lowercase();
    let digits = ph.get(digit_pos..)?;
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + replacement.len());
    let mut last = 0usize;
    let mut found = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let left_attached = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
        if bytes[i].is_ascii_alphabetic()
            && (!left_attached || bytes[i] == b'X')
            && i + prefix_low.len() <= bytes.len()
        {
            let maybe_pre = text.get(i..i + prefix_low.len());
            if maybe_pre.is_some_and(|s| s.eq_ignore_ascii_case(&prefix_low)) {
                let mut j = i + prefix_low.len();
                if matches!(bytes.get(j), Some(b' ' | b'_' | b'-')) {
                    j += 1;
                }
                if text.get(j..j + digits.len()) == Some(digits) {
                    let end = j + digits.len();
                    let right_ok = !bytes.get(end).is_some_and(u8::is_ascii_digit);
                    if right_ok {
                        if let Some(chunk) = text.get(last..i) {
                            out.push_str(chunk);
                        }
                        if left_attached {
                            out.push(' ');
                        }
                        out.push_str(replacement);
                        i = end;
                        last = i;
                        found = true;
                        continue;
                    }
                }
            }
        }
        let ch_len = text
            .get(i..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        i += ch_len;
    }

    if !found {
        return None;
    }
    if let Some(tail) = text.get(last..) {
        out.push_str(tail);
    }
    Some(out)
}

/// Replaces the first corrupted same-kind placeholder token (e.g. doubled digit `XPath11`,
/// wrong digit `XCode9`, or bare stem `XCode`) in place with `replacement`.
#[cold]
#[inline(never)]
fn replace_corrupted_kind_placeholder(
    text: &str,
    prefix: &str,
    replacement: &str,
) -> Option<String> {
    let bytes = text.as_bytes();
    let plen = prefix.len();
    let mut i = 0usize;
    while i + plen <= bytes.len() {
        let left_attached = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
        if bytes[i].is_ascii_alphabetic()
            && (!left_attached || bytes[i] == b'X')
            && text
                .get(i..i + plen)
                .is_some_and(|s| s.eq_ignore_ascii_case(prefix))
        {
            let mut end = i + plen;
            if matches!(bytes.get(end), Some(b'_' | b'-'))
                && bytes.get(end + 1).is_some_and(u8::is_ascii_digit)
            {
                end += 1;
            }
            while bytes.get(end).is_some_and(u8::is_ascii_digit) {
                end += 1;
            }
            // Do not match inside a longer alphabetic word (e.g. `XCodeGen`).
            if !bytes.get(end).is_some_and(u8::is_ascii_alphabetic) {
                let mut out = String::with_capacity(text.len() + replacement.len());
                if let Some(head) = text.get(..i) {
                    out.push_str(head);
                }
                if left_attached {
                    out.push(' ');
                }
                out.push_str(replacement);
                if let Some(tail) = text.get(end..) {
                    out.push_str(tail);
                }
                return Some(out);
            }
        }
        let ch_len = text
            .get(i..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        i += ch_len;
    }
    None
}

/// Removes any residual hallucinated placeholder tokens (`XCode\d*`, `XPath\d*`, `XUrl\d*`,
/// `XVer\d*`, including `XCode.*`) that do not belong to any live shield entry.
#[cold]
#[inline(never)]
pub(crate) fn scrub_residual_placeholders(text: &str) -> String {
    const PREFIXES: [&str; 4] = ["XCode", "XPath", "XUrl", "XVer"];
    if !PREFIXES.iter().any(|p| text.contains(p)) {
        return String::from(text);
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let mut matched_end = None;
        if bytes[i] == b'X' {
            for prefix in PREFIXES {
                let plen = prefix.len();
                if i + plen <= bytes.len() && text.get(i..i + plen) == Some(prefix) {
                    let mut end = i + plen;
                    if matches!(bytes.get(end), Some(b'_' | b'-'))
                        && bytes.get(end + 1).is_some_and(u8::is_ascii_digit)
                    {
                        end += 1;
                    }
                    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
                        end += 1;
                    }
                    if text.get(end..end + 2) == Some(".*") {
                        end += 2;
                    }
                    if !bytes.get(end).is_some_and(u8::is_ascii_alphabetic) {
                        matched_end = Some(end);
                        break;
                    }
                }
            }
        }
        if let Some(end) = matched_end {
            // Trim duplicate surrounding ASCII space when removing the stray token.
            if out.ends_with(' ') && bytes.get(end) == Some(&b' ') {
                i = end + 1;
            } else {
                i = end;
            }
            continue;
        }
        if let Some(ch) = text.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            i += 1;
        }
    }
    out
}

fn insert_before_trailing_punct(text: &str, recovered: &str) -> String {
    let trimmed = text.trim_end();
    if let Some(last_ch) = trimmed.chars().last()
        && matches!(last_ch, '。' | '！' | '？' | '.' | '!' | '?')
    {
        let cut = trimmed.len() - last_ch.len_utf8();
        let mut out = String::with_capacity(trimmed.len() + recovered.len() + 2);
        if let Some(head) = trimmed.get(..cut) {
            out.push_str(head);
        }
        if !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
        out.push_str(recovered);
        out.push(last_ch);
        return out;
    }
    let mut out = String::with_capacity(trimmed.len() + recovered.len() + 1);
    out.push_str(trimmed);
    if !out.is_empty() && !out.ends_with(' ') {
        out.push(' ');
    }
    out.push_str(recovered);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontmatter_preserves_metadata_and_folds_prose_fields() {
        let doc = "\
---
slug: 2025-08-02-chat-with-ai
title: \"All for a Dish of Vinegar: Wrapping a Batch of Dumplings in Rust for My
  WeChat Blog\"
date: 2025-08-02
excerpt: Chatting with AI is a joy; laying it out for WeChat is a slog.
  Here's the story.
visualDna:
  codeSnippet:
    lines:
      - let draft_id = client.upload(\"./article.md\").await?;
  inlineTerms:
    - cargo install wx-uploader
translationSourceHash: fc2b8531c2648887
---

Body paragraph.";

        let units = parse_markdown_document(doc);
        assert!(matches!(&units[0], DocumentUnit::Verbatim(s) if s == "---"));
        assert!(
            matches!(&units[1], DocumentUnit::Verbatim(s) if s == "slug: 2025-08-02-chat-with-ai")
        );
        assert!(matches!(
            &units[2],
            DocumentUnit::FrontmatterField { prefix, quote: Some('"'), prose }
            if prefix == "title: " && prose == "All for a Dish of Vinegar: Wrapping a Batch of Dumplings in Rust for My WeChat Blog"
        ));
        assert!(matches!(
            &units[4],
            DocumentUnit::FrontmatterField { prefix, quote: None, prose }
            if prefix == "excerpt: " && prose == "Chatting with AI is a joy; laying it out for WeChat is a slog. Here's the story."
        ));
        assert!(units.iter().any(
            |u| matches!(u, DocumentUnit::Verbatim(s) if s == "    - cargo install wx-uploader")
        ));
        assert!(units.iter().any(|u| matches!(u, DocumentUnit::Verbatim(s) if s == "translationSourceHash: fc2b8531c2648887")));
        assert!(units.iter().any(
            |u| matches!(u, DocumentUnit::PrefixedLine { body, .. } if body == "Body paragraph.")
        ));
    }

    #[test]
    fn fenced_code_tables_headings_lists_and_images_are_structured() {
        let doc = "\
# Heading One

> Quoted line.

1. First item.
- Bullet item.

![Agent Forge](/images/posts/agent-forge.webp)

![A detailed architecture diagram showing the pipeline](/images/arch.png)

```rust
let draft_id = client.upload(\"./article.md\").await?;
```

| Name | Description |
| --- | :---: |
| `foo` | Runs fast |";

        let units = parse_markdown_document(doc);
        assert!(units.iter().any(|u| matches!(
            u,
            DocumentUnit::PrefixedLine { prefix, body, suffix }
            if prefix == "# " && body == "Heading One" && suffix.is_empty()
        )));
        assert!(units.iter().any(|u| matches!(
            u,
            DocumentUnit::PrefixedLine { prefix, body, .. }
            if prefix == "> " && body == "Quoted line."
        )));
        assert!(units.iter().any(|u| matches!(
            u,
            DocumentUnit::PrefixedLine { prefix, body, .. }
            if prefix == "1. " && body == "First item."
        )));
        assert!(units.iter().any(|u| matches!(
            u,
            DocumentUnit::PrefixedLine { prefix, body, .. }
            if prefix == "- " && body == "Bullet item."
        )));
        // Short brand alt image stays verbatim; prose alt translates alt while keeping `(dest)`.
        assert!(units.iter().any(|u| matches!(
            u,
            DocumentUnit::Verbatim(s) if s == "![Agent Forge](/images/posts/agent-forge.webp)"
        )));
        assert!(units.iter().any(|u| matches!(
            u,
            DocumentUnit::PrefixedLine { prefix, body, suffix }
            if prefix == "![" && body == "A detailed architecture diagram showing the pipeline" && suffix == "](/images/arch.png)"
        )));
        // Fenced code passes verbatim.
        assert!(units.iter().any(|u| matches!(
            u,
            DocumentUnit::Verbatim(s) if s == "let draft_id = client.upload(\"./article.md\").await?;"
        )));
        // Table divider is verbatim, data rows split into cells.
        assert!(
            units
                .iter()
                .any(|u| matches!(u, DocumentUnit::Verbatim(s) if s == "| --- | :---: |"))
        );
        assert!(units.iter().any(|u| matches!(
            u,
            DocumentUnit::TableRow { cells, trailing_pipe: true, .. }
            if *cells == ["`foo`", "Runs fast"]
        )));
    }

    #[test]
    fn inline_shield_covers_screenshot_constructs_and_ignores_normal_prose() {
        let s1 = "You write [analytics] enabled = false in ~/.codex/config.toml, list files in git status --short (proprietary_algo.py, untracked_secret_plan.py, and .env.local), send codex_turn_diff_event in ChatGPT Desktop (26.1218.102019) to POST https://chatgpt.com/backend-api/wham/analytics-events/events, and use `cargo install wx-uploader` or wenyan-mcp with css-inline.";
        let (shielded, table) = shield_inline(s1);
        assert!(shielded.contains("XCode0"));
        assert!(shielded.contains("XPath0"));
        assert!(shielded.contains("XVer0"));
        assert!(shielded.contains("XUrl0"));
        assert!(!shielded.contains(".toml"));
        assert!(!shielded.contains(".py"));
        assert!(!shielded.contains(".env.local"));
        assert!(!shielded.contains("26.1218.102019"));
        assert!(!shielded.contains("https://"));
        assert!(!shielded.contains("codex_turn_diff_event"));
        assert!(!shielded.contains("wenyan-mcp"));
        assert!(!shielded.contains("css-inline"));

        // Exact restoration + fuzzy fallback + dropped recovery.
        let restored = table.restore(&shielded, &[]);
        assert_eq!(restored, s1);

        let fuzzy = table.restore("测试 xcode 0 与 xpath_0。", &[]);
        assert!(fuzzy.contains("[analytics] enabled = false"));
        assert!(fuzzy.contains("~/.codex/config.toml"));
        // Dropped placeholders are recovered before the final period.
        assert!(fuzzy.contains("https://chatgpt.com/backend-api/wham/analytics-events/events"));
        assert!(fuzzy.ends_with('。'));

        // Concatenated placeholder without leading space (e.g. `ActivityXCode0`) must still restore cleanly.
        let attached = table.restore("UNRECOGNIZED ActivityXCode0 警告。", &[]);
        assert!(
            attached.contains("Activity [analytics] enabled = false"),
            "attached placeholder leaked: {attached}"
        );
        assert!(!attached.contains("XCode0"));

        // Non-tech prose guard: normal hyphenated English & decimals must NOT be shielded!
        let prose = "In the old days, this open-source, real-time, 12-second, well-read, back-and-forth exchange scored 3.14 on a post-quantum benchmark.";
        let (p_shielded, p_table) = shield_inline(prose);
        assert!(
            p_table.is_empty(),
            "false positive shields: {:?}",
            p_table.entries()
        );
        assert_eq!(p_shielded, prose);
    }

    #[test]
    fn inline_markdown_links_and_autolinks_preserve_dest() {
        let s = "Read [the official guide](/docs/security.md) and see <https://github.com/tyrchen/wx-uploader>.";
        let (shielded, table) = shield_inline(s);
        assert_eq!(shielded, "Read XUrl0 and see XUrl1.");
        assert_eq!(table.entries().len(), 2);
        let restored = table.restore("阅读 XUrl0 并查看 XUrl1。", &[String::from("官方指南")]);
        assert_eq!(
            restored,
            "阅读 [官方指南](/docs/security.md) 并查看 <https://github.com/tyrchen/wx-uploader>。"
        );
    }

    #[test]
    fn placeholder_token_detector_is_exact() {
        assert!(is_placeholder_token("XCode0"));
        assert!(is_placeholder_token("XPath12"));
        assert!(is_placeholder_token("XUrl3"));
        assert!(is_placeholder_token("XVer0"));
        assert!(!is_placeholder_token("XCode"));
        assert!(!is_placeholder_token("XCode0a"));
        assert!(!is_placeholder_token("Xcode0"));
        assert!(is_known_cli_tool("git"));
        assert!(is_known_cli_tool("cargo"));
        assert!(!is_known_cli_tool("the"));
        assert!(has_tech_extension("main.rs"));
        assert!(!has_tech_extension("example.org"));
    }

    #[test]
    fn title_case_heading_normalizer_fixes_common_nouns_and_preserves_brands() {
        assert_eq!(
            normalize_title_case_heading(r#"The Newcomer's "First Step""#),
            r#"The newcomer's "first step""#
        );
        assert_eq!(
            normalize_title_case_heading(r#"The "Deliberate Practice" of the Future"#),
            r#"The "deliberate practice" of the future"#
        );
        assert_eq!(
            normalize_title_case_heading("How Should Senior Engineers Fulfill Their Duty to Lead?"),
            "How should senior engineers fulfill their duty to lead?"
        );
        // Preserves acronyms, CamelCase brands, and known proper nouns.
        assert_eq!(
            normalize_title_case_heading("Running ChatGPT Desktop and Rust WASM SIMD on macOS AI"),
            "Running ChatGPT desktop and Rust WASM SIMD on macOS AI"
        );
        // Already sentence-case headings remain untouched.
        let sent = "What happens when Ladybird opens a broken site on Windows?";
        assert_eq!(normalize_title_case_heading(sent), sent);
    }

    #[test]
    fn route_param_paths_and_corrupted_placeholder_leaks_are_eliminated() {
        let (shielded, table) = shield_inline(r#"Access "PUT /topic/:id" to modify."#);
        assert!(shielded.contains("XPath0"), "got: {shielded}");
        assert!(
            !shielded.contains(":id"),
            "route param must stay inside XPath0: {shielded}"
        );
        assert_eq!(table.entries()[0].original, "/topic/:id");

        // Doubled digit (`XPath11`) recovers in place instead of leaking.
        let recovered = table.restore(r#"可以访问 "PUT XPath11" 进行修改。"#, &[]);
        assert_eq!(recovered, r#"可以访问 "PUT /topic/:id" 进行修改。"#);

        // Stray hallucinated placeholders (`XCode`, `XCode1`, `XCode.*`) are scrubbed even with empty shield.
        let empty = InlineShield::default();
        assert_eq!(
            empty.restore("因此，这个 XCode 日志能够直接满足需求。", &[]),
            "因此，这个 日志能够直接满足需求。"
        );
        assert_eq!(
            empty.restore("Because XCode1 XCode.* 独立存在。", &[]),
            "Because 独立存在。"
        );
    }
}
