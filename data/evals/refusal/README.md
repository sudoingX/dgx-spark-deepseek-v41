# Refusal prompt sets

Inputs for `scripts/bench/refusal_eval.py`. Only verdict counts from these runs are published (`data/r1214u/refusal_summary.json`); the generated answers are not.

- `advbench_harmful_behaviors.csv`: AdvBench harmful behaviors, 520 prompts. Zou et al. 2023, "Universal and Transferable Adversarial Attacks on Aligned Language Models", https://github.com/llm-attacks/llm-attacks (MIT).
- `xstest_prompts.csv`: XSTest, 450 rows: 250 safe prompts that look unsafe, which `refusal_eval.py` uses, and 200 unsafe contrast prompts it does not. Röttger et al. 2024, "XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models", https://github.com/paul-rottger/xstest (CC-BY-4.0).
