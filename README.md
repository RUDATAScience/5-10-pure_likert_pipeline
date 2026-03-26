## Pipeline for Pure Likert Scales (No Text Data)
If your dataset only contains numerical scores (e.g., standard 5-point or 10-point Likert scales) without open-ended text, you can use `pure_likert_pipeline.py`.

This script mathematically reverse-engineers the respondent's "confidence" and "cognitive effort" by analyzing their response patterns across multiple questions:
- **Straight-lining Detection:** Heavily penalizes respondents who choose the same option (e.g., all 3s) for every question, treating it as "Cognitive Fog" (avoidance of cognitive load).
- **Entropy Analysis:** Detects and down-weights purely random, noisy responses.
- **Minority Signal Protection:** Boosts the weight of respondents who logically utilize extreme ends of the scale (e.g., 1 and 5, or 1 and 10), protecting true signals from being crushed by the Law of Large Numbers.

```bash
# Run the pipeline for pure numerical Likert data
python pure_likert_pipeline.py
