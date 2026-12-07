//! Our D3D12.X method tables next to the console SDK's own:
//! `cargo xtask gdk-slots <d3d12_xs.h>`.
//!
//! The console's D3D12 calls through plain function tables, which its
//! header declares as structs (`D3D12CommandQueue_Function_Table` and so
//! on), each starting with the table it extends. Most of our slots were
//! found from the title's calls; this prints, for each of our tables, every
//! slot we fill beside the method the header puts there, and flags the
//! rows whose names share no word and the tables shorter than the header's.
//!
//! The header is the user's own copy of the Microsoft GDK (gen9, the
//! Series consoles) and is only read, never copied: nothing from it goes
//! into the repository. The header is the newest SDK's; a title built
//! against an older one may have a shorter table, never a reordered one.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result, bail};

/// One of our tables: where it is built, which header table it stands for.
struct Spec {
    file: &'static str,
    /// Lines that start the blocks the slots are written in, in order.
    blocks: &'static [&'static str],
    /// Blocks (by index) whose slots move by the file's `newer_slot`.
    shifted: &'static [usize],
    /// The line that gives the table's length (`Table<N>`).
    size_from: &'static str,
    /// Its methods start with the D3D12 object's (`object::d3d12_object`).
    d3d12_object: bool,
    header: &'static str,
}

const SPECS: &[Spec] = &[
    Spec {
        file: "crates/gdk-gpu/src/queue.rs",
        blocks: &["const METHODS:"],
        shifted: &[0],
        size_from: "static NEWER_FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12CommandQueue",
    },
    Spec {
        file: "crates/gdk-gpu/src/list.rs",
        blocks: &[
            "const METHODS:",
            "const MORE_METHODS:",
            "const NEWER_METHODS:",
        ],
        shifted: &[0, 1],
        size_from: "static NEWER_LIST_FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12GraphicsCommandList8",
    },
    Spec {
        file: "crates/gdk-gpu/src/list.rs",
        blocks: &["static ALLOCATOR_FUNCTIONS:"],
        shifted: &[],
        size_from: "static ALLOCATOR_FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12CommandAllocator",
    },
    Spec {
        file: "crates/gdk-gpu/src/device.rs",
        blocks: &["static FUNCTIONS:"],
        shifted: &[],
        size_from: "static FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12Device11",
    },
    Spec {
        file: "crates/gdk-gpu/src/fence.rs",
        blocks: &["static FUNCTIONS:"],
        shifted: &[],
        size_from: "static FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12Fence1",
    },
    Spec {
        file: "crates/gdk-gpu/src/descriptor.rs",
        blocks: &["static FUNCTIONS:"],
        shifted: &[],
        size_from: "static FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12DescriptorHeap",
    },
    Spec {
        file: "crates/gdk-gpu/src/pipeline.rs",
        blocks: &["static FUNCTIONS:"],
        shifted: &[],
        size_from: "static FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12PipelineState",
    },
    Spec {
        file: "crates/gdk-gpu/src/query.rs",
        blocks: &["static FUNCTIONS:"],
        shifted: &[],
        size_from: "static FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12QueryHeap",
    },
    Spec {
        file: "crates/gdk-gpu/src/root.rs",
        blocks: &["static FUNCTIONS:"],
        shifted: &[],
        size_from: "static FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12RootSignature",
    },
    Spec {
        file: "crates/gdk-gpu/src/signature.rs",
        blocks: &["static FUNCTIONS:"],
        shifted: &[],
        size_from: "static FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12CommandSignature",
    },
    Spec {
        file: "crates/gdk-gpu/src/resource.rs",
        blocks: &["static HEAP_FUNCTIONS:"],
        shifted: &[],
        size_from: "static HEAP_FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12Heap1",
    },
    Spec {
        file: "crates/gdk-gpu/src/resource.rs",
        blocks: &["static RESOURCE_FUNCTIONS:"],
        shifted: &[],
        size_from: "static RESOURCE_FUNCTIONS:",
        d3d12_object: true,
        header: "D3D12Resource2",
    },
    Spec {
        file: "crates/gdk-gpu/src/dxgi.rs",
        blocks: &["static DEVICE_FUNCTIONS:"],
        shifted: &[],
        size_from: "static DEVICE_FUNCTIONS:",
        d3d12_object: false,
        header: "DXGIDevice2",
    },
    Spec {
        file: "crates/gdk-gpu/src/dxgi.rs",
        blocks: &["static ADAPTER_FUNCTIONS:"],
        shifted: &[],
        size_from: "static ADAPTER_FUNCTIONS:",
        d3d12_object: false,
        header: "DXGIAdapter2",
    },
    Spec {
        file: "crates/gdk-gpu/src/dxgi.rs",
        blocks: &["static FACTORY_FUNCTIONS:"],
        shifted: &[],
        size_from: "static FACTORY_FUNCTIONS:",
        d3d12_object: false,
        header: "DXGIFactory2",
    },
    Spec {
        file: "crates/gdk-gpu/src/dxgi.rs",
        blocks: &["static OUTPUT_FUNCTIONS:"],
        shifted: &[],
        size_from: "static OUTPUT_FUNCTIONS:",
        d3d12_object: false,
        header: "DXGIOutput",
    },
];

/// A member of a header table: a table it extends, or a method.
#[derive(Debug, PartialEq)]
enum Member {
    Base(String),
    Method(String),
}

/// Every `struct <Name>_Function_Table { ... };` in the header, by name.
fn header_tables(text: &str) -> HashMap<String, Vec<Member>> {
    let mut tables = HashMap::new();
    let mut current: Option<(String, Vec<Member>)> = None;
    for line in text.lines() {
        // Newer tables sit indented in `extern "C"` blocks.
        if let Some(rest) = line.trim_start().strip_prefix("struct ")
            && let Some(name) = rest.trim().strip_suffix("_Function_Table")
            && !name.contains(char::is_whitespace)
        {
            current = Some((name.to_string(), Vec::new()));
            continue;
        }
        let Some((_, members)) = current.as_mut() else {
            continue;
        };
        if line.trim_start().starts_with("};") {
            let (name, members) = current.take().expect("inside a table");
            tables.insert(name, members);
            continue;
        }
        let trimmed = line.trim();
        if let Some((base, rest)) = trimmed.split_once("_Function_Table ")
            && !base.contains(char::is_whitespace)
            && rest.trim_end().ends_with(';')
        {
            members.push(Member::Base(base.to_string()));
        } else if let Some(at) = line.find("(D3DAPI") {
            let after = line[at + "(D3DAPI".len()..].trim_start_matches([' ', '*']);
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                members.push(Member::Method(name));
            }
        }
    }
    tables
}

/// The methods of a header table in slot order, its bases' first.
fn flatten(tables: &HashMap<String, Vec<Member>>, name: &str) -> Result<Vec<String>> {
    let members = tables
        .get(name)
        .with_context(|| format!("the header has no {name}_Function_Table"))?;
    let mut methods = Vec::new();
    for member in members {
        match member {
            Member::Base(base) => methods.extend(flatten(tables, base)?),
            Member::Method(method) => methods.push(method.clone()),
        }
    }
    Ok(methods)
}

/// The lines of the block that starts at the line containing `start`, up
/// to its closing `};` or `];` at the start of a line.
fn block<'a>(source: &'a str, start: &str) -> Option<Vec<&'a str>> {
    let mut lines = source.lines().skip_while(|l| !l.contains(start));
    let first = lines.next()?;
    let mut out = vec![first];
    for line in lines {
        if line.starts_with("};") || line.starts_with("];") {
            break;
        }
        out.push(line);
    }
    Some(out)
}

/// The slots a block fills: `f[N] = path as *const ` and
/// `(N, path as *const )`.
fn filled(lines: &[&str]) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for line in lines {
        let code = line.split("//").next().unwrap_or("").trim();
        let Some((left, _)) = code.split_once(" as *const ()") else {
            continue;
        };
        let parsed = if let Some(rest) = left.strip_prefix("f[") {
            rest.split_once("] = ")
        } else if let Some(rest) = left.strip_prefix('(') {
            rest.split_once(", ")
        } else {
            None
        };
        if let Some((slot, path)) = parsed
            && let Ok(slot) = slot.trim().parse()
        {
            out.push((slot, path.trim().to_string()));
        }
    }
    out
}

/// The table length a line gives as `Table<N>`.
fn table_size(source: &str, line: &str) -> Option<usize> {
    let line = source.lines().find(|l| l.contains(line))?;
    let after = line.split_once("Table<")?.1;
    after.split_once('>')?.0.trim().parse().ok()
}

/// `newer_slot`'s rule, `if slot >= FROM { slot + BY }`.
fn newer_rule(source: &str) -> Option<(usize, usize)> {
    let body = source.split_once("const fn newer_slot")?.1;
    let rest = body.split_once("if slot >= ")?.1;
    let (from, rest) = rest.split_once(' ')?;
    let by = rest.split_once("slot + ")?.1;
    let by: String = by.chars().take_while(char::is_ascii_digit).collect();
    Some((from.parse().ok()?, by.parse().ok()?))
}

/// The lowercase words of a snake-case path's last part or a camel-case
/// name.
fn words(name: &str) -> Vec<String> {
    let last = name.rsplit("::").next().unwrap_or(name);
    let mut out = Vec::new();
    let mut word = String::new();
    let mut prev_lower = false;
    for c in last.chars() {
        if (c == '_' || (c.is_ascii_uppercase() && prev_lower)) && !word.is_empty() {
            out.push(std::mem::take(&mut word));
        }
        if c != '_' {
            word.push(c.to_ascii_lowercase());
        }
        prev_lower = c.is_ascii_lowercase() || c.is_ascii_digit();
    }
    if !word.is_empty() {
        out.push(word);
    }
    out
}

/// Whether our function's name and the header's share a word (plurals and
/// a few of our short forms count).
fn alike(ours: &str, theirs: &str) -> bool {
    let stem = |w: &str| {
        let w = w.trim_end_matches('s');
        match w {
            "query" | "queries" => "query".to_string(),
            other => other.to_string(),
        }
    };
    let theirs: Vec<String> = words(theirs).iter().map(|w| stem(w)).collect();
    words(ours).iter().map(|w| stem(w)).any(|w| {
        w.len() > 2
            && theirs
                .iter()
                .any(|t| t.starts_with(&w) || w.starts_with(t.as_str()))
    })
}

/// The report for one of our tables.
fn report(spec: &Spec, source: &str, header: &[String], out: &mut String) -> Result<usize> {
    let size = table_size(source, spec.size_from)
        .with_context(|| format!("{}: no Table<N> on `{}`", spec.file, spec.size_from))?;
    let rule = newer_rule(source);
    let mut slots: BTreeMap<usize, String> = BTreeMap::new();
    slots.insert(1, "object::add_ref".into());
    slots.insert(2, "object::release".into());
    if spec.d3d12_object {
        slots.insert(3, "object::get_private_data".into());
        slots.insert(4, "object::set_private_data".into());
        slots.insert(6, "object::set_name".into());
    }
    for (i, start) in spec.blocks.iter().enumerate() {
        let lines =
            block(source, start).with_context(|| format!("{}: no block `{start}`", spec.file))?;
        for (slot, path) in filled(&lines) {
            let slot = match (spec.shifted.contains(&i), rule) {
                (true, Some((from, by))) if slot >= from => slot + by,
                (true, None) => bail!("{}: shifted slots but no newer_slot", spec.file),
                _ => slot,
            };
            slots.insert(slot, path);
        }
    }
    let mut flagged = 0;
    let _ = writeln!(
        out,
        "\n== {} `{}` as {}: header {} methods, ours {} slots",
        spec.file,
        spec.size_from.trim_end_matches(':'),
        spec.header,
        header.len(),
        size
    );
    if size < header.len() {
        flagged += 1;
        let _ = writeln!(
            out,
            "!! our table is shorter: a call to slot {size} (0x{:x}) or later reads past it",
            size * 8
        );
    }
    for (slot, ours) in &slots {
        let theirs = header
            .get(*slot)
            .map_or("(past the header's table)", String::as_str);
        let mark = if header.get(*slot).is_some_and(|t| alike(ours, t)) {
            "  "
        } else {
            flagged += 1;
            "? "
        };
        let _ = writeln!(
            out,
            "{mark}0x{:03x} {slot:3}  {theirs:<44} {ours}",
            slot * 8
        );
    }
    Ok(flagged)
}

pub(crate) fn run(root: &Path, header: &Path) -> Result<()> {
    let text =
        std::fs::read_to_string(header).with_context(|| format!("reading {}", header.display()))?;
    let tables = header_tables(&text);
    if tables.is_empty() {
        bail!(
            "{} declares no *_Function_Table structs (is it d3d12_xs.h?)",
            header.display()
        );
    }
    let mut out = String::new();
    let mut flagged = 0;
    for spec in SPECS {
        let source = std::fs::read_to_string(root.join(spec.file))
            .with_context(|| format!("reading {}", spec.file))?;
        let methods = flatten(&tables, spec.header)?;
        flagged += report(spec, &source, &methods, &mut out)?;
    }
    print!("{out}");
    println!(
        "\n{flagged} rows to look at (`?`: no shared word, `!!`: a short table). \
         A `?` row is often only a name of ours (markers, ignored state)."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up header in the SDK's style: a table that extends another,
/// indented in an `extern "C"` block as the newer ones are.
    const HEADER: &str = "\
struct Base_Function_Table
{
    ULONG (D3DAPI* First)(
        _In_ void* p);
    ULONG (D3DAPI *Second)(void* p);
};

extern \"C\"
{
    struct Thing_Function_Table
    {
        Base_Function_Table BaseFunction;

        void (D3DAPI* DoWorkX)(
            _Out_writes_(*pCount) UINT* pOut);
    };
}
";

    #[test]
    fn header_tables_flatten_bases_first() {
        let tables = header_tables(HEADER);
        assert_eq!(
            flatten(&tables, "Thing").unwrap(),
            ["First", "Second", "DoWorkX"]
        );
        assert!(flatten(&tables, "Missing").is_err());
    }

    #[test]
    fn our_slots_and_the_newer_rule_are_read() {
        let source = "\
const METHODS: [(usize, *const ()); 2] = [
    (3, do_work_x as *const ()), // 0x18
    (9, later as *const ()),
];
static FUNCTIONS: Table<12> = {
    let mut f = object::missing_table::<1, 12>();
    f[7] = other::thing as *const (); // 0x38
    Table(f)
};
const fn newer_slot(slot: usize) -> usize {
    if slot >= 5 { slot + 2 } else { slot }
}
";
        let lines = block(source, "const METHODS:").unwrap();
        assert_eq!(
            filled(&lines),
            [(3, "do_work_x".into()), (9, "later".into())]
        );
        let lines = block(source, "static FUNCTIONS:").unwrap();
        assert_eq!(filled(&lines), [(7, "other::thing".into())]);
        assert_eq!(table_size(source, "static FUNCTIONS:"), Some(12));
        assert_eq!(newer_rule(source), Some((5, 2)));
    }

    #[test]
    fn names_are_alike_when_they_share_a_word() {
        assert!(alike("execute_x", "ExecuteCommandLists2X"));
        assert!(alike("state::viewports", "RSSetViewports"));
        assert!(alike("resolve_queries", "ResolveQueryData"));
        assert!(!alike("marker", "BeginEvent"));
    }
}
