# Collaboration notes

- Report progress to the researcher after each meaningful step, in plain Chinese. Explain what was done, what it means, and what comes next; avoid unexplained specialist terms.
- Do not work silently for long stretches. Send a short progress update during longer tasks.
- Before starting each new experiment, summarize the prior step and wait for the researcher's explicit approval. Approval for one experiment does not approve later experiments.
- Distinguish completed results from plans and candidates. Never describe a planned run as completed.
- Follow the current project direction: do not continue or migrate DDPM experiments unless the researcher explicitly changes direction.
- Only after an experiment has ended, automatically update its dedicated retrospective Markdown file under `docs/experiment_retrospectives/` with the final design, data and split, concrete workflow and settings, issues and resolutions, final results, analysis, limitations, and artifact/job paths. Do not write each intermediate progress update into the retrospective; report ongoing progress conversationally. After the final retrospective is updated, remind the researcher to review it.
- After completing requested repository changes, automatically commit them and push the current `main` branch to the configured GitHub remote `origin`. Respect `.gitignore` and keep datasets, model weights, generated image collections, credentials, and machine-local links out of commits. Follow an explicit request to defer or skip a push for that task.
