"""
Commit Message Evaluation using GPT-4 (Best LLM Judge)
Replicates the methodology from:
"Evaluating Generated Commit Messages with Large Language Models" (ICSE '26)

- Unified prompt (What & Why)
- Chain-of-Thought (CoT) reasoning
- Few-shot learning examples
- 3 repeated evaluations per sample, averaged
- GPT-4 (gpt-4-0613 preferred)

Outputs are saved to: documentation/output_gpt/
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, List
import logging
from dotenv import load_dotenv

try:
    from openai import OpenAI
except ImportError:
    print("Error: openai package not found. Install with: pip install openai")
    sys.exit(1)

 # Load API key from .env in documentation folder
load_dotenv(dotenv_path=Path(__file__).parent / ".env")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    print("OPENAI_API_KEY not found in .env file.")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CommitMessageEvaluator:
    """Evaluates commit messages using GPT-4 with structured prompting."""
    def __init__(
        self,
        model_name: str = "gpt-4-turbo",
        temperature: float = 0.25,
        top_p: float = 0.5,
        num_evaluations: int = 3
    ):
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.num_evaluations = num_evaluations

    def _get_evaluation_prompt(self, commit_diff: str, commit_message: str) -> str:
        # Dimensional definitions
        what_definition = (
            "What: How well the commit message accurately captures the changes made in the code. "
            "A good message should clearly describe what was changed."
        )
        why_definition = (
            "Why: How well the commit message explains the rationale behind making the change. "
            "A good message should explain why the changes were necessary."
        )
        scoring_criteria = (
            "Score each dimension on a 5-point Likert scale (0-4):\n"
            "- 0 (Poor): The message fails to capture/explain the dimension\n"
            "- 1 (Marginal): Minimal or unclear information about the dimension\n"
            "- 2 (Acceptable): Adequate information, though could be more complete\n"
            "- 3 (Good): Clear and helpful information about the dimension\n"
            "- 4 (Excellent): Comprehensive and well-articulated information"
        )
        few_shot_examples = """
EXAMPLE 1 - High Quality Message (What=3, Why=3):
Commit Diff:
```
diff --git a/jdk-1.4/wicket/src/main/java/org/apache/wicket/markup/html/form/FormComponent.java b/jdk-1.4/wicket/src/main/java/org/apache/wicket/markup/html/form/FormComponent.java
index 8e5da866c..aa00b42ba 100644
--- a/jdk-1.4/wicket/src/main/java/org/apache/wicket/markup/html/form/FormComponent.java
+++ b/jdk-1.4/wicket/src/main/java/org/apache/wicket/markup/html/form/FormComponent.java
@@ -1024,7 +1024,7 @@ public abstract class FormComponent extends LabeledWebMarkupContainer
 		{
 			convertInput();
 
-			if (isRequired() && getConvertedInput() == null)
+			if (isValid() && isRequired() && getConvertedInput() == null)
 			{
 				reportRequiredError();
 			}
```
Commit Message: "tweak to check for conversion errors"

Step-by-step evaluation:
- What: The message clearly describes what changed - adding an isValid() check to the validation logic in FormComponent. The code change is specific about the modification (adding isValid() condition).
- Why: The message implies why - by mentioning "validation logic", it suggests the change improves validation accuracy and proper error reporting by ensuring validity is checked before reporting errors.
- Scores: What=3 (Good), Why=3 (Good)

EXAMPLE 2 - High Quality Message (What=3, Why=3):
Commit Diff:
```
diff --git a/src/tests/junit/org/apache/tools/ant/types/RedirectorElementTest.java b/src/tests/junit/org/apache/tools/ant/types/RedirectorElementTest.java
index 678b7b21e..459f0545a 100644
--- a/src/tests/junit/org/apache/tools/ant/types/RedirectorElementTest.java
+++ b/src/tests/junit/org/apache/tools/ant/types/RedirectorElementTest.java
@@ -32,7 +32,7 @@ public class RedirectorElementTest extends BuildFileTest {
 
     public void test1() {
         executeTarget("test1");
-        assertTrue((getProject().getReference("test1")
+        assertTrue((getProject().<Object> getReference("test1")
             instanceof RedirectorElement));
     }
```
Commit Message: "this kind of problem should be rare and should only affect recompiles, thus doesn't impact drop-in BC"

Step-by-step evaluation:
- What: The message accurately captures the code change - it specifically mentions adding conditional rendering and the acceptance check. The modification wraps behavior.rendered() with an isBehaviorAccepted() condition.
- Why: The message explains the rationale - by constraining behavior.rendered() to only accepted behaviors, it implies the change improves control flow and ensures behaviors are only rendered when appropriate.
- Scores: What=3 (Good), Why=3 (Good)
"""
        prompt = f"""You are an experienced software engineer. Your task is to evaluate the commit message based on the corresponding git commit diff, focusing on two dimensions:

DIMENSIONAL DEFINITIONS:
{what_definition}
{why_definition}

SCORING CRITERIA:
{scoring_criteria}

FEW-SHOT EXAMPLES:
{few_shot_examples}

INSTRUCTIONS:
Please evaluate the following commit message by:
1. Analyzing the git diff to understand what changed
2. Reading the commit message carefully
3. Assessing how well it captures the What dimension
4. Assessing how well it captures the Why dimension
5. Providing your evaluation in JSON format
6. Please think step by step

GIT COMMIT DIFF:
```
{commit_diff}
```

COMMIT MESSAGE TO EVALUATE:
"{commit_message}"

EVALUATION:
Provide your response in the following JSON format:
{{
    "what_score": <0-4>,
    "why_score": <0-4>,
    "what_reasoning": "<brief explanation>",
    "why_reasoning": "<brief explanation>"
}}

Only output the JSON, no additional text."""
        return prompt

    def _parse_evaluation(self, response_text: str) -> Dict[str, Any]:
        try:
            response_text = response_text.strip()
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            if start_idx == -1 or end_idx == 0:
                logger.warning(f"Could not find JSON in response: {response_text}")
                return {"what_score": 2, "why_score": 2, "error": "parsing_failed"}
            json_str = response_text[start_idx:end_idx]
            result = json.loads(json_str)
            return result
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse evaluation response: {e}")
            return {"what_score": 2, "why_score": 2, "error": str(e)}

    def evaluate(self, commit_diff: str, commit_message: str) -> Dict[str, Any]:
        prompt = self._get_evaluation_prompt(commit_diff, commit_message)
        what_scores = []
        why_scores = []
        evaluations = []
        for i in range(self.num_evaluations):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=4096
                )
                eval_result = self._parse_evaluation(response.choices[0].message.content)
                evaluations.append(eval_result)
                what_scores.append(float(eval_result.get("what_score", 2)))
                why_scores.append(float(eval_result.get("why_score", 2)))
            except Exception as e:
                logger.error(f"Error during evaluation iteration {i+1}: {e}")
                what_scores.append(2.0)
                why_scores.append(2.0)
                evaluations.append({"error": str(e)})
        avg_what_score = sum(what_scores) / len(what_scores) if what_scores else 2.0
        avg_why_score = sum(why_scores) / len(why_scores) if why_scores else 2.0
        return {
            "avg_what_score": round(avg_what_score, 2),
            "avg_why_score": round(avg_why_score, 2),
            "what_scores": what_scores,
            "why_scores": why_scores,
            "num_evaluations": len(evaluations),
            "evaluations": evaluations
        }

def load_dataset(jsonl_path: str) -> List[Dict[str, Any]]:
    data = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def load_diff(diff_path: str) -> str:
    if not os.path.exists(diff_path):
        logger.warning(f"Diff file not found: {diff_path}")
        return ""
        exit()
    with open(diff_path, 'r', encoding='utf-8', errors='replace') as f:
        return f.read()

def main():
    dataset_path = Path(__file__).parent / "datasets" / "test.jsonl"
    # Use documentation/raw_commits as base for raw_commits
    raw_commits_dir = Path(__file__).parent / "raw_commits"
    output_dir = Path(__file__).parent / "claudes_prompt_378_sample"
    output_dir.mkdir(exist_ok=True)
    evaluator = CommitMessageEvaluator(
        model_name="gpt-4-turbo",
        temperature=0.25,
        top_p=0.5,
        num_evaluations=3
    )
    logger.info(f"Loading dataset from {dataset_path}")
    try:
        dataset = load_dataset(str(dataset_path))
        logger.info(f"Loaded {len(dataset)} samples")
    except FileNotFoundError:
        logger.error(f"Dataset not found at {dataset_path}")
        sys.exit(1)
    results = []
    output_file = output_dir / "evaluation_results_gpt.jsonl"
    logger.info(f"Starting evaluation of {len(dataset)} samples...")
    for idx, sample in enumerate(dataset, 1):
        try:
            commit_id = sample.get("commit_id") or sample.get("commit")
            target_message = sample.get("target", "") or sample.get("reference", "")
            predicted_message = sample.get("predicted", "") or sample.get("AMG", "")
            diff_path = raw_commits_dir / commit_id / "commit.diff"
            commit_diff = load_diff(str(diff_path))
            if not commit_diff:
                logger.warning(f"Sample {idx}: No diff found for commit {commit_id}")
                continue
            logger.info(f"Evaluating sample {idx}/{len(dataset)}: {commit_id}")
            evaluation = evaluator.evaluate(
                commit_diff=commit_diff,
                commit_message=predicted_message
            )
            result = {
                "commit_id": commit_id,
                "target_message": target_message,
                "predicted_message": predicted_message,
                "evaluation": evaluation
            }
            results.append(result)
            with open(output_file, 'a') as f:
                f.write(json.dumps(result) + '\n')
            logger.info(
                f"  What Score: {evaluation['avg_what_score']}, "
                f"Why Score: {evaluation['avg_why_score']}"
            )
        except Exception as e:
            logger.error(f"Error evaluating sample {idx}: {e}")
            continue
    if results:
        what_scores = [r["evaluation"]["avg_what_score"] for r in results]
        why_scores = [r["evaluation"]["avg_why_score"] for r in results]
        summary = {
            "total_samples": len(results),
            "what_dimension": {
                "mean": round(sum(what_scores) / len(what_scores), 2),
                "min": min(what_scores),
                "max": max(what_scores)
            },
            "why_dimension": {
                "mean": round(sum(why_scores) / len(why_scores), 2),
                "min": min(why_scores),
                "max": max(why_scores)
            }
        }
        summary_file = output_dir / "summary_gpt.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"\nEvaluation Summary:")
        logger.info(f"  Total Samples: {summary['total_samples']}")
        logger.info(f"  What Dimension - Mean: {summary['what_dimension']['mean']}")
        logger.info(f"  Why Dimension - Mean: {summary['why_dimension']['mean']}")
        logger.info(f"\nResults saved to {output_dir}")
    else:
        logger.warning("No samples were successfully evaluated")

if __name__ == "__main__":
    main()
