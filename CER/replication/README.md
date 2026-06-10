# Replication Package

This folder contains the source needed to rerun the experiment code for the paper.

Included:

- `CMG/CMG_omega_data/scripts/prepare_omega_samples.py`
- `CMG/CMG_omega_data/scripts/run_llama3_awq.py`
- `CMG/CMG_omega_data/scripts/evaluate_predictions.py`
- `CMG/CMG_omega_data/scripts/evaluate_predictions_paper_style.py`
- `CMG/CMG_omega_data/prompts/cer_prompt_template.txt`
- `CMG/CMG_omega_data/prompts/cer_prompt_template_context.txt`
- `CMG/CMG_omega_data/prompts/cer_prompt_template_context12_no_file_importance.txt`
- `CMG/CMG_explainer/scripts/generate_cer_explanations.py`
- `CMG/CMG_explainer/scripts/generate_commit_from_explanations.py`
- `CMG/CMG_explainer/scripts/run_explainer_v2_pipeline_stage1_stage2_fewshot3.sh`
- `CMG/CMG_explainer/scripts/run_explainer_v2_pipeline_fewshot_v6_375samples.sh`
- `CMG/CMG_explainer/prompts_fewshot_v2/*`
- `CMG/CMG_explainer/prompts_fewshot_v6/*`
- `CMG/CMG_explainer/prompts_zeroshot/*`
- `CMG/CMG_omega_data/README.md`
- `CMG/CMG_explainer/README.md`
- `CMG/CMG_omega_data/requirements_awq.txt`

Intentionally excluded:

- Generated `outputs_*` folders
- Notebook checkpoints
- The GPT-4 LLM-as-a-judge implementation, because no local script for that step exists in this checkout

If you want a smaller submission package, the two launcher scripts are the only files you need to rerun the exact RQ3 and RQ4 experiment flows.