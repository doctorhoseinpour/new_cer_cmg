#!/usr/bin/env python3
"""
Evaluation Metrics for Commit Message Generation v5 (Ablation Study) - By Model
Computes BLEU, ROUGE, and METEOR scores broken down by individual models.
"""

import json
import os
from pathlib import Path
from collections import defaultdict
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from datetime import datetime

# Configuration
SCRIPT_DIR = Path(__file__).parent
OUTPUTS_DIR = SCRIPT_DIR / "output5"

# Metrics output
METRICS_OUTPUT_FILE = OUTPUTS_DIR / "evaluation_results_by_model_v5.json"


def load_json(file_path):
    """Load JSON file safely."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"ERROR loading {file_path}: {e}")
        return []


def calculate_bleu(reference, hypothesis):
    """Calculate BLEU-1 score."""
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    
    if len(hyp_tokens) == 0:
        return 0.0
    
    # Use sentence_bleu with weights for unigrams
    smoothing = SmoothingFunction().method1
    weights = (0.5, 0.5, 0, 0)  # Only unigrams and bigrams
    
    try:
        score = sentence_bleu([ref_tokens], hyp_tokens, weights=weights, smoothing_function=smoothing)
        return score
    except:
        return 0.0


def calculate_rouge(reference, hypothesis):
    """Calculate ROUGE-1 and ROUGE-L scores."""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    
    try:
        scores = scorer.score(reference, hypothesis)
        rouge1_f = scores['rouge1'].fmeasure
        rougeL_f = scores['rougeL'].fmeasure
        return rouge1_f, rougeL_f
    except:
        return 0.0, 0.0


def calculate_meteor(reference, hypothesis):
    """Calculate METEOR-like score using word overlap F-score."""
    ref_words = set(reference.lower().split())
    hyp_words = set(hypothesis.lower().split())
    
    if len(ref_words) == 0 or len(hyp_words) == 0:
        return 0.0
    
    overlap = len(ref_words & hyp_words)
    
    # Precision and Recall
    precision = overlap / len(hyp_words) if hyp_words else 0
    recall = overlap / len(ref_words) if ref_words else 0
    
    # F-score
    if precision + recall == 0:
        return 0.0
    
    f_score = 2 * (precision * recall) / (precision + recall)
    return f_score


def evaluate_file_by_model(file_path):
    """Evaluate a single output file, broken down by model."""
    data = load_json(file_path)
    
    if not data:
        return None
    
    # Group by model
    model_data = defaultdict(lambda: {
        'bleu1': [],
        'rouge1': [],
        'rougeL': [],
        'meteor': [],
    })
    
    for entry in data:
        true_msg = entry.get('true_message', '')
        gen_msg = entry.get('generated_message', '')
        model = entry.get('model', 'unknown')
        
        # Skip if either message is empty or error
        if not true_msg or not gen_msg or gen_msg.startswith('ERROR'):
            continue
        
        # Calculate metrics
        bleu = calculate_bleu(true_msg, gen_msg)
        rouge1, rougeL = calculate_rouge(true_msg, gen_msg)
        meteor = calculate_meteor(true_msg, gen_msg)
        
        model_data[model]['bleu1'].append(bleu)
        model_data[model]['rouge1'].append(rouge1)
        model_data[model]['rougeL'].append(rougeL)
        model_data[model]['meteor'].append(meteor)
    
    # Calculate statistics for each model
    results = {}
    for model, metrics in model_data.items():
        results[model] = {}
        for metric_name, scores in metrics.items():
            if scores:
                results[model][metric_name] = {
                    'min': min(scores),
                    'max': max(scores),
                    'avg': sum(scores) / len(scores),
                    'count': len(scores),
                }
            else:
                results[model][metric_name] = {
                    'min': 0.0,
                    'max': 0.0,
                    'avg': 0.0,
                    'count': 0,
                }
    
    return results


def main():
    print(f"\n{'='*120}")
    print(f"Evaluation Metrics for Commit Message Generation v5 (Ablation Study) - By Model")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*120}\n")
    
    # Only evaluate variant2 output files
    output_files = sorted(OUTPUTS_DIR.glob("variant2*_output.json"))

    if not output_files:
        print(f"ERROR: No variant2 output files found in {OUTPUTS_DIR}/")
        return

    print(f"Found {len(output_files)} variant2 output files\n")

    # Evaluate each file
    all_results = {}

    for file_path in output_files:
        file_name = file_path.stem.replace('_output', '')
        print(f"Evaluating {file_name}...", end=' ', flush=True)

        results = evaluate_file_by_model(file_path)
        if results:
            all_results[file_name] = results
            print(f"OK (Models: {len(results)})")
        else:
            print("FAILED")

    # Save comprehensive results
    print(f"\nSaving results to {METRICS_OUTPUT_FILE.name}...")
    with open(METRICS_OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    # Reorganize data by variant, then by model, then by strategy
    print(f"\n{'='*130}")
    print("📊 RESULTS BY VARIANT → MODEL → STRATEGY")
    print(f"{'='*130}\n")

    variant_model_strategy_data = {}
    for file_name, model_results in all_results.items():
        parts = file_name.split('_')
        # Format: variant2_zeroshot, variant2_oneshot, variant2_fewshot
        strategy = parts[-1]  # zeroshot, oneshot, fewshot
        variant = '_'.join(parts[:-1])  # variant2

        if variant not in variant_model_strategy_data:
            variant_model_strategy_data[variant] = {}

        for model, results in model_results.items():
            if model not in variant_model_strategy_data[variant]:
                variant_model_strategy_data[variant][model] = {}

            if strategy not in variant_model_strategy_data[variant][model]:
                variant_model_strategy_data[variant][model][strategy] = {
                    'bleu': results['bleu1']['avg'],
                    'rouge1': results['rouge1']['avg'],
                    'rougeL': results['rougeL']['avg'],
                    'meteor': results['meteor']['avg'],
                }

    # Print results by variant2 → model → strategy
    headers = ['Model + Strategy', 'BLEU-1', 'ROUGE-1', 'ROUGE-L', 'METEOR']
    col_widths = [35, 15, 15, 15, 15]

    header_line = '| ' + ' | '.join(h.center(w-2) for h, w in zip(headers, col_widths)) + ' |'
    separator = '|' + '|'.join('-' * w for w in col_widths) + '|'

    variant_order = sorted(variant_model_strategy_data.keys())
    for variant_idx, variant in enumerate(variant_order):
        print(f"\n🔹 {variant.upper()}")
        print(header_line)
        print(separator)

        # Calculate average BLEU for each model across all strategies for sorting
        model_avg_bleu = {}
        for model, strategies_data in variant_model_strategy_data[variant].items():
            bleu_scores = [s['bleu'] for s in strategies_data.values()]
            model_avg_bleu[model] = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0

        sorted_models = sorted(model_avg_bleu.items(), key=lambda x: x[1], reverse=True)

        for model_idx, (model, _) in enumerate(sorted_models):
            strategies_data = variant_model_strategy_data[variant][model]
            model_emoji = '⭐' if model_idx == 0 else ''

            # Sort strategies: zeroshot, oneshot, fewshot
            strategy_order = ['zeroshot', 'oneshot', 'fewshot']

            for strategy_idx, strategy in enumerate(strategy_order):
                if strategy in strategies_data:
                    data = strategies_data[strategy]

                    # Show model name only on first strategy row
                    if strategy_idx == 0:
                        model_display = f"{model} {model_emoji}".ljust(33)
                    else:
                        model_display = "".ljust(33)

                    # Format strategy name
                    strategy_display = f" ({strategy})"

                    row = [
                        (model_display + strategy_display).ljust(33),
                        f"{data['bleu']:.4f}".center(13),
                        f"{data['rouge1']:.4f}".center(13),
                        f"{data['rougeL']:.4f}".center(13),
                        f"{data['meteor']:.4f}".center(13),
                    ]
                    row_line = '| ' + ' | '.join(row) + ' |'
                    print(row_line)

    print(f"\n{'='*130}")
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results saved to: {METRICS_OUTPUT_FILE}")
    print(f"{'='*130}\n")


if __name__ == "__main__":
    main()
