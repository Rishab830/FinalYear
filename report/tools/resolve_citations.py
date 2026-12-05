#!/usr/bin/env python3
"""
Resolve fact IDs from knowledge.md and facts/facts.jsonl into a compact reference file.

Keeps each [ID] and adds only the fact's "claim = value" after it.
No quotes, no locators, no source paths. Goal: compact traceability.
"""

import json
import re
from pathlib import Path

def main():
    base = Path(__file__).parent.parent.parent
    knowledge_file = base / "knowledge.md"
    facts_file = base / "facts" / "facts.jsonl"
    decisions_file = base / "decisions.md"
    output_file = base / "report" / "tools" / "knowledge_resolved.md"

    # Load facts into a dict keyed by ID
    facts = {}
    if facts_file.exists():
        with open(facts_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    fact_id = record.get("id", "")
                    claim = record.get("claim", "")
                    value = record.get("value", "")
                    facts[fact_id] = f"{claim} = {value}"
                except json.JSONDecodeError:
                    continue

    # Load decisions
    decisions = {}
    if decisions_file.exists():
        with open(decisions_file, "r") as f:
            content = f.read()
            # Extract D-XX decision sections
            pattern = r'## (D-\d+)\s+Decision:\s*([^\n]+)'
            for match in re.finditer(pattern, content):
                d_id = match.group(1)
                decision = match.group(2).strip()
                decisions[d_id] = decision

    # Process knowledge.md
    output_lines = []
    if knowledge_file.exists():
        with open(knowledge_file, "r") as f:
            for line in f:
                # Find all [ID] patterns in the line
                # Match patterns like [DS-001], [FS-020], [balanced_qkvo_r16-043], [D-01], etc.
                matches = re.finditer(r'\[([A-Za-z_0-9-]+)\]', line)

                resolved_line = line
                for match in matches:
                    fact_id = match.group(1)

                    # Check if it's a fact ID
                    if fact_id in facts:
                        # Don't expand inline - keep the ID as is
                        # We'll create a separate resolution section
                        pass
                    elif fact_id in decisions:
                        # Same for decisions
                        pass

                output_lines.append(line)

    # Now add resolution sections
    output_lines.append("\n\n---\n\n")
    output_lines.append("# FACT ID RESOLUTIONS\n\n")

    # Sort fact IDs for readability
    sorted_facts = sorted(facts.items(), key=lambda x: x[0])

    for fact_id, resolution in sorted_facts:
        output_lines.append(f"[{fact_id}] {resolution}\n")

    output_lines.append("\n\n# DECISION ID RESOLUTIONS\n\n")

    sorted_decisions = sorted(decisions.items(), key=lambda x: x[0])

    for d_id, decision in sorted_decisions:
        output_lines.append(f"[{d_id}] {decision}\n")

    # Write output
    with open(output_file, "w") as f:
        f.writelines(output_lines)

    print(f"✓ Resolved {len(facts)} fact IDs and {len(decisions)} decision IDs")
    print(f"✓ Written to {output_file}")

if __name__ == "__main__":
    main()
