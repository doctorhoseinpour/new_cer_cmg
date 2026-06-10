# CER (Changed Event Representation) Format

## Overview

CER is an optimized JSON format for representing code changes extracted from srcDiff XML output. It's designed for LLM training, commit message generation (CMG), and hallucination detection.

### Design Goals

- **Concise**: Minimal noise (XML 50-100 lines → CER 15-20 lines)
- **Semantic**: Captures atomic change events with proper context
- **Traceable**: Anchors and IDs enable debugging and attribution
- **Granular**: Multi-level events (token/expr/stmt/function/type) for flexible filtering
- **Grouped**: Related changes (like renames) share group_id to avoid double-counting

## Format Structure

```json
{
  "file_old": "path/to/old/file.cpp",
  "file_new": "path/to/new/file.cpp",
  "events": [
    {
      "event_id": "e1",
      "op": "replace|insert|delete",
      "node": "operator|function|struct|...",
      "level": "token|expr|stmt|decl|function|type",
      "group_id": "g1",
      "old": "previous value",
      "new": "new value",
      "enclosing": {
        "class": "ClassName",
        "function": "functionName",
        "statement": "return|if_stmt|..."
      },
      "anchor": "unit/function[name=foo]/block/return"
    }
  ]
}
```

## Field Definitions

### Required Fields

- **event_id**: Unique identifier (e1, e2, ...) for tracing
- **op**: Operation type - `insert`, `delete`, or `replace`
- **node**: Code element type (see Node Types below)
- **level**: Granularity classification (see Levels below)
- **enclosing**: Context dict (class/function/statement)
- **anchor**: AST path string for location tracing

### Optional Fields

- **group_id**: Links related events (e.g., g1 for function rename + call site updates)
- **old**: Previous value (for `delete` and `replace`)
- **new**: New value (for `insert` and `replace`)
- **scope**: For renamed definitions (function/class), contains old/new names for identification

### Node Types

Standardized vocabulary for code elements:

| Category       | Node Types                                                                |
| -------------- | ------------------------------------------------------------------------- |
| **Structure**  | `function`, `function_name`, `struct`, `class`, `class_name`, `parameter` |
| **Statement**  | `decl_stmt`, `expr_stmt`, `if_stmt`, `return`, `for`, `while`, `switch`   |
| **Expression** | `operator`, `name`, `call`, `condition`, `argument`, `argument_list`      |
| **Literal**    | `literal`, `literal_string`, `literal_number`                             |
| **Other**      | `decl_init`, `block_content` (fallback only)                              |

### Granularity Levels

Events are classified by level for filtering:

| Level        | Use Case                             | Examples                         |
| ------------ | ------------------------------------ | -------------------------------- |
| **token**    | Attribution, precise alignment       | `operator`, `literal`, `name`    |
| **expr**     | Balance between detail and semantics | `condition`, `call`, `expr`      |
| **stmt**     | Preferred for CMG prompts            | `if_stmt`, `return`, `decl_stmt` |
| **decl**     | Declarations and parameters          | `parameter`, `decl_init`         |
| **function** | Function-level changes               | `function`, `function_name`      |
| **type**     | Type definitions                     | `struct`, `class`, `enum`        |

**Filtering recommendation:**

- For CMG: Use levels `["stmt", "function", "type"]`
- For hallucination detection: Include all levels
- For high-level summaries: Use `["function", "type"]` only

## Usage

### Basic Conversion

```bash
python tools/extract_changes.py <input_diff.xml>
```

Output filename: `<input>_CER.json` (e.g., `example_diff.xml` → `example_CER.json`)

### Custom Output

```bash
python tools/extract_changes.py <input_diff.xml> <output.json>
```

### Examples

```bash
# Convert demo example
python tools/extract_changes.py demo/example_diff.xml
# Output: demo/example_CER.json with 14 events

# Convert calculator example
python tools/extract_changes.py demo2/calc_diff.xml
# Output: demo2/calc_CER.json with 1 event
```

## Key Features

### 1. Deduplication with group_id

Function renames create a definition event and multiple call site events. All share the same group_id:

```json
{ "event_id": "e1", "group_id": "g1", "node": "function_name", "old": "sum_even", "new": "sum_non_negative" }
{ "event_id": "e12", "group_id": "g1", "node": "name", "old": "sum_even", "new": "sum_non_negative" }
```

**Benefits:** Prevents double-counting in metrics, enables semantic grouping.

### 2. Complete Insert/Delete Detection

Captures all changes:

- New functions, structs, parameters
- Deleted expressions, statements
- Not just replacements

### 3. Block Content Decomposition

Attempts to decompose coarse `block_content` changes into atomic events. Falls back only when decomposition isn't reliable.

### 4. Anchor Traceability

Each event has an AST path for debugging and validation:

```json
{
  "anchor": "unit/class[name=Calculator]/function[name=compute]/return/operator"
}
```

### 5. Normalized Whitespace

Code snippets have consistent formatting: `double clamp(double value, ...)` instead of `doubleclamp(doublevalue,...)`

### 6. Level-Based Filtering

Filter by granularity for different use cases:

```python
# For CMG: Focus on semantic changes
cmg_events = [e for e in events if e['level'] in ['stmt', 'function', 'type']]
```

## Size Comparison

| Format       | Lines     | Noise   |
| ------------ | --------- | ------- |
| XML          | 50-100    | High    |
| Generic JSON | 196       | High    |
| **CER**      | **15-20** | **Low** |

## Use Cases

1. **LLM Training**: Clean dataset with granularity control
2. **Commit Message Generation**: Source of truth for what changed
3. **Hallucination Detection**: Cross-reference with CER events
4. **Change Analysis**: Structured queries and metrics
5. **Code Review**: Semantic-level change presentation

## Best Practices

### Filtering by Level

| Scenario            | Recommended Levels         |
| ------------------- | -------------------------- |
| CMG training        | `stmt`, `function`, `type` |
| Hallucination check | All levels                 |
| Code review summary | `function`, `type, `stmt`  |
| Metrics/analytics   | All levels                 |

### Quality Validation

```python
# Check extraction quality
block_ratio = len([e for e in events if e['node'] == 'block_content']) / len(events)
if block_ratio > 0.3:
    print("Warning: High ratio of block_content (poor decomposition)")
```

## Limitations

- Some complex refactorings still use coarse `block_content`
- Whitespace normalization may not preserve intentional formatting
- Currently optimized for C/C++

## Future Work

- Layer B events (grouped semantic descriptions)
- Change pattern detection (refactoring identification)
- Impact analysis (track downstream effects)
- Multi-file CER aggregation

## Summary

CER provides a **production-ready format** with:

✅ Deduplication via group_id  
✅ Complete coverage (insert/delete/replace)  
✅ Atomic granularity (decomposed when possible)  
✅ Traceability (anchors + event IDs)  
✅ Flexibility (level-based filtering)  
✅ Context preservation (enclosing scope)

**Ready for:** CMG training, hallucination detection, code review, diff visualization, change analytics.
