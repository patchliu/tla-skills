# Working in this repository

For Ascend TLA development and performance tasks, open [tla-kernels](skills/tla-kernels/SKILL.md) and follow its task-specific links. Resolve its commands from that skill directory. Keep the installable folder self-contained.

For changes to the skill, run `python -m unittest discover -s tests -v` at the repository root. Try a relevant held-out request in [evals](evals/evals.json) in a fresh session. State separately which host checks, compiler checks and hardware runs completed. Never publish machine-specific logs or private package paths.
