Replication package for Commit Message Generation (CMG) paper

This folder contains the minimal set of scripts, configs, and sample data to
reproduce dataset generation and evaluation steps from the paper.

Key points:
- Do NOT include the full srcDiff C++ repository. Instead, clone the upstream
  repo at the exact commit used in our experiments:

  git clone https://github.com/srcDiff/srcDiff.git
  git checkout 5d22f54ddb39dd5c2c330402a19eaca713566d8d

- Sanitize API keys in `CMG_and_evaluation/configs/model_config.json` before use.
  Replace `api_key` values with environment-variable references.

Setup instructions (Windows):

1. Create a Python environment and install requirements:
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r CMG_and_evaluation\requirements.txt

2. Clone srcDiff and build per its README.

3. Run the small sample pipeline using provided sample datasets in
   `datasets_sample/` to verify environment.

4. When ready to regenerate full datasets, follow the steps in
   MD files/03_DATASET_GENERATION_PIPELINE.md for full commands and ordering.

Contact: repository maintainers for dataset hosting and large-file transfer.
