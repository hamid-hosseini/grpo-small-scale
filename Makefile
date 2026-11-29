# Entry points for every result in this repository; run from the repository root.
# PYTHON and HF_HOME default to this project's paths on the Explorer cluster.
# Override them on the command line, for example:
#   make smoke PYTHON=python HF_HOME=$HOME/hf_cache
PYTHON ?= /projects/ImaniLab/hosseini.ha/grpo-small-scale/venv/bin/python
HF_HOME ?= /projects/ImaniLab/hosseini.ha/grpo-small-scale/hf_cache

# Recipe lines start with ">" instead of a tab, so a file whose tabs were turned
# into spaces by pasting or by an editor cannot silently break.
.RECIPEPREFIX = >

# Same environment as the Jupyter kernel: LD_LIBRARY_PATH cleared, so torch loads
# the CUDA libraries bundled with it, and HF_HOME pointing at the model cache.
RUN = env LD_LIBRARY_PATH= HF_HOME=$(HF_HOME) $(PYTHON)

.PHONY: smoke

# Step 2: the pinned stack end to end on one GPU; writes results/runs/<UTC>_smoke/.
smoke:
> $(RUN) -m src.smoke_test