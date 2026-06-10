#!/usr/bin/env python3
"""
Commit Message Generation System v5 (Ablation Study)
Generates commit messages using multiple prompting strategies and model variants
with three prompting approaches: zero-shot, one-shot, and few-shot.

Variants:
1. Diff-only: Uses raw unified diffs
2. CER-only: Uses structured Change Event Records
3. Combined (CER + Diff): Uses both representations

Prompting strategies for each variant:
- Zero-shot: No examples
- One-shot: 1 example from one-shot JSON files
- Few-shot: 3 examples from few-shot JSON files

Enhancement: Includes PR title and issue title in prompts for better context.

Models:
- llama3:8b
- mistral:7b-instruct
- codeqwen:7b-chat
- llama3:70b-instruct
- deepseek-coder:6.7b

Output files:
- output5/variant1_zeroshot_output.json
- output5/variant1_oneshot_output.json
- output5/variant1_fewshot_output.json
- output5/variant2_zeroshot_output.json
- output5/variant2_oneshot_output.json
- output5/variant2_fewshot_output.json
- output5/variant3_zeroshot_output.json
- output5/variant3_oneshot_output.json
- output5/variant3_fewshot_output.json
"""

import json
import os
import requests
import argparse
import sys
from pathlib import Path
from datetime import datetime

# Configuration
MODELS = [
    "llama3:8b",
    "mistral:7b-instruct",
    "codeqwen:7b-chat",
    "llama3:70b-instruct",
    "deepseek-coder:6.7b"
]

OLLAMA_API_URL = "http://localhost:11434/api/generate"
TIMEOUT_SECONDS = 300  # 5 minutes

# Base paths for Ablation Study
SCRIPT_DIR = Path(__file__).parent
DATASET_PATH = SCRIPT_DIR / "datasets" / "processed_dataset.json"
PROMPTS_DIR = SCRIPT_DIR / "prompts"
OUTPUTS_DIR = SCRIPT_DIR / "output5"

# Create outputs directory if it doesn't exist
OUTPUTS_DIR.mkdir(exist_ok=True)


def load_json(file_path):
    """Load JSON file safely."""
    file_path = Path(file_path)
    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        return None
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"ERROR loading {file_path}: {e}")
        return None


def load_prompt_templates_as_strings():
    """Load only variant2 (CER-only) templates as raw text strings from prompt files."""
    templates = {}
    prompt_files = {
        'zero_shot_CER_only.txt': 'variant2_zeroshot',
        'one_shot_CER_only.txt': 'variant2_oneshot',
        'few_shot_CER_only.txt': 'variant2_fewshot',
    }
    for file_name, key in prompt_files.items():
        file_path = PROMPTS_DIR / file_name
        try:
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    templates[key] = content
                    print(f"  Loaded template: {file_name}")
            else:
                print(f"  WARNING: Template not found: {file_path}")
                templates[key] = ""
        except Exception as e:
            print(f"  ERROR loading template {file_name}: {e}")
            templates[key] = ""
    return templates


def format_cer_for_prompt(cer_data):
    """Format CER data for prompt injection."""
    if not cer_data or 'events' not in cer_data:
        return "No CER data available"
    
    events = cer_data['events']
    formatted = "Change Event Records:\n"
    
    for event in events:
        event_id = event.get('event_id', '')
        op = event.get('op', '')
        node = event.get('node', '')
        level = event.get('level', '')
        old = event.get('old', '')
        new = event.get('new', '')
        enclosing = event.get('enclosing', {})
        
        formatted += f"\n[{event_id}] {op.upper()} - {node} (level: {level})\n"
        
        if old:
            formatted += f"  OLD: {old}\n"
        if new:
            formatted += f"  NEW: {new}\n"
        
        if enclosing:
            enclosing_str = ", ".join([f"{k}: {v}" for k, v in enclosing.items()])
            formatted += f"  CONTEXT: {enclosing_str}\n"
    
    return formatted


def load_dataset(dataset_path):
    """Load the processed dataset."""
    data = load_json(dataset_path)
    if not data:
        print("ERROR: Could not load processed_dataset.json")
        sys.exit(1)
    return data


def load_cer_from_entry(entry, dataset_base):
    """Load CER data from file paths specified in entry."""
    cer_all = {}
    
    if 'cer_files' not in entry or not entry['cer_files']:
        return cer_all
    
    for cer_file_info in entry['cer_files']:
        cer_path = cer_file_info.get('cer_path', '')
        file_name = cer_file_info.get('file_name', '')
        
        # Construct full path
        full_path = dataset_base / cer_path
        
        # Load CER data
        cer_data = load_json(full_path)
        if cer_data:
            cer_all[file_name] = cer_data
    
    return cer_all


def extract_pr_title(entry):
    """Extract PR title from entry."""
    if 'pr_title' in entry:
        return entry['pr_title'] if entry['pr_title'] else ''
    return ''


def extract_issue_title(entry):
    """Extract issue title from entry."""
    if 'issue_title' in entry:
        return entry['issue_title'] if entry['issue_title'] else ''
    return ''


def generate_prompt_variant2_zeroshot(templates, cer_all, pr_title, issue_title):
    """Variant 2: CER-only, Zero-shot"""
    # Format all CER data
    cer_str = ""
    for file_name, cer_data in cer_all.items():
        cer_str += f"\n--- FILE: {file_name} ---\n"
        cer_str += format_cer_for_prompt(cer_data)
    
    template = templates['variant2_zeroshot']
    prompt = template.replace('{pr_title}', pr_title if pr_title else '')
    prompt = prompt.replace('{issue_title}', issue_title if issue_title else '')
    prompt = prompt.replace('{input}', cer_str)
    return prompt


def generate_prompt_variant2_oneshot(templates, cer_all, pr_title, issue_title, examples_data):
    """Variant 2: CER-only, One-shot"""
    # Format all CER data
    cer_str = ""
    for file_name, cer_data in cer_all.items():
        cer_str += f"\n--- FILE: {file_name} ---\n"
        cer_str += format_cer_for_prompt(cer_data)
    
    # Format examples (1 example)
    example_str = ""
    if examples_data and 'example' in examples_data:
        ex = examples_data['example']
        example_cer = ex.get('cer', {})
        example_msg = ex.get('commit_message', '')
        example_str = f"CER:\n{format_cer_for_prompt(example_cer)}\n\nCommit Message: {example_msg}"
    
    template = templates['variant2_oneshot']
    prompt = template.replace('{examples}', example_str)
    prompt = prompt.replace('{pr_title}', pr_title if pr_title else '')
    prompt = prompt.replace('{issue_title}', issue_title if issue_title else '')
    prompt = prompt.replace('{input}', cer_str)
    return prompt


def generate_prompt_variant2_fewshot(templates, cer_all, pr_title, issue_title, examples_data):
    """Variant 2: CER-only, Few-shot"""
    # Format all CER data
    cer_str = ""
    for file_name, cer_data in cer_all.items():
        cer_str += f"\n--- FILE: {file_name} ---\n"
        cer_str += format_cer_for_prompt(cer_data)
    
    # Format examples (3 examples)
    example_str = ""
    if examples_data and 'examples' in examples_data:
        examples = examples_data['examples'][:3]
        for idx, ex in enumerate(examples, 1):
            example_cer = ex.get('cer', {})
            example_msg = ex.get('commit_message', '')
            example_str += f"Example {idx}:\n"
            example_str += f"CER:\n{format_cer_for_prompt(example_cer)}\n"
            example_str += f"Commit Message: {example_msg}\n\n"
    
    template = templates['variant2_fewshot']
    prompt = template.replace('{examples}', example_str)
    prompt = prompt.replace('{pr_title}', pr_title if pr_title else '')
    prompt = prompt.replace('{issue_title}', issue_title if issue_title else '')
    prompt = prompt.replace('{input}', cer_str)


def query_ollama(prompt, model):
    """Query Ollama API for commit message generation."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "temperature": 0.7,
    }
    
    try:
        # Ensure prompt is not empty
        if not prompt or len(prompt.strip()) == 0:
            return "ERROR: Empty prompt provided"
        
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
        return data.get('response', '').strip()
    except requests.exceptions.Timeout:
        return f"ERROR: Timeout after {TIMEOUT_SECONDS}s"
    except requests.exceptions.ConnectionError as e:
        return f"ERROR: Connection failed - {str(e)}"
    except requests.exceptions.RequestException as e:
        return f"ERROR: Request failed - {str(e)}"
    except Exception as e:
        return f"ERROR: {str(e)}"


def run_generation(test_entries=None):
    """Run the commit message generation pipeline for variant2 only."""
    print(f"\n{'='*80}")
    print(f"Commit Message Generator v5 - Ablation Study (Variant 2 Only)")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset(DATASET_PATH)
    print(f"Loaded {len(dataset)} total entries")

    # Limit to test entries if specified
    if test_entries and test_entries > 0:
        dataset = dataset[:test_entries]
        print(f"Using first {test_entries} entries for testing")

    # Load templates
    print("Loading templates and examples...")
    templates = load_prompt_templates_as_strings()

    # Load example data for variant2 from datasets directory
    examples_v2_oneshot = load_json(SCRIPT_DIR / "datasets" / "examples_one_shot_CER_only.json")
    examples_v2_fewshot = load_json(SCRIPT_DIR / "datasets" / "examples_few_shot_CER_only.json")

    print(f"Loaded examples for variant2\n")

    # Initialize output structure
    outputs = {
        'variant2_zeroshot': [],
        'variant2_oneshot': [],
        'variant2_fewshot': [],
    }

    # Get the dataset base directory for CER path resolution
    dataset_base = SCRIPT_DIR / "datasets"

    # Process each entry
    for entry_idx, entry in enumerate(dataset, 1):
        print(f"\n[Entry {entry_idx}/{len(dataset)}] Processing {entry.get('commit_id', 'unknown')[:12]}...")

        commit_id = entry.get('commit_id', '')
        repo = entry.get('repo', '')
        true_message = entry.get('commit_message', '')
        pr_title = extract_pr_title(entry)
        issue_title = extract_issue_title(entry)

        # Load CER data
        cer_all = load_cer_from_entry(entry, dataset_base)

        # Query each model for each prompting strategy
        for model_idx, model in enumerate(MODELS, 1):
            prompts = {
                'zeroshot': generate_prompt_variant2_zeroshot(templates, cer_all, pr_title, issue_title),
                'oneshot': generate_prompt_variant2_oneshot(templates, cer_all, pr_title, issue_title, examples_v2_oneshot),
                'fewshot': generate_prompt_variant2_fewshot(templates, cer_all, pr_title, issue_title, examples_v2_fewshot),
            }

            for strategy in ['zeroshot', 'oneshot', 'fewshot']:
                output_key = f"variant2_{strategy}"
                prompt = prompts.get(strategy, '')

                print(f"    {model:25s} ({strategy:8s})...", end=' ', flush=True)

                response = query_ollama(prompt, model)

                # Check if response is an error
                if response.startswith('ERROR'):
                    print("FAIL")
                else:
                    print("OK")

                # Store result
                outputs[output_key].append({
                    'entry_index': entry_idx,
                    'commit_id': commit_id,
                    'repo': repo,
                    'pr_title': pr_title,
                    'issue_title': issue_title,
                    'model': model,
                    'true_message': true_message,
                    'generated_message': response,
                })

    # Save outputs
    print(f"\n{'='*80}")
    print("Saving results...")
    for variant_name, data in outputs.items():
        output_file = OUTPUTS_DIR / f"{variant_name}_output.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {output_file.name} ({len(data)} entries)")

    print(f"\n{'='*80}")
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Commit Message Generator v5 (Variant 2 Only)"
    )
    parser.add_argument(
        '--test-entries',
        type=int,
        default=None,
        help='Number of entries to use for testing (default: use all)'
    )
    args = parser.parse_args()
    run_generation(args.test_entries)

if __name__ == "__main__":
    main()
