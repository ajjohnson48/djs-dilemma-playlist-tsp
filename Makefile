# The DJ's Dilemma: build and run targets.
# Run every target from the repository root. To use another interpreter, e.g. a
# virtual environment's: `make test PYTHON=.venv/bin/python`.
PYTHON ?= python3

EXAMPLE := tests/test_inputs/example4.json

.PHONY: help setup data instances test example pilot experiments rq3 tsplib plots

help:
	@echo "make setup        install the Python dependencies (requirements.txt)"
	@echo "make data         download the Spotify Songs CSV to data/raw/ and verify it"
	@echo "make instances    regenerate the shared test instances (same seeds, same files)"
	@echo "make test         run the test suite"
	@echo "make example      solve the 4-song example from the proposal with every algorithm"
	@echo "make pilot        GA pilot study (tunes mutation rate and patience)"
	@echo "make experiments  main scaling experiment (RQ1, RQ2)"
	@echo "make rq3          GA population size / mutation rate experiment (RQ3)"
	@echo "make tsplib       check Held-Karp against TSPLIB optimal tours"
	@echo "make plots        draw the graphs in results/graphs/ from results/raw_data/"

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) data/fetch_dataset.py

instances: data
	$(PYTHON) experiments/make_instances.py

test:
	$(PYTHON) -m pytest -q

example:
	$(PYTHON) -m src.solve --algorithm brute-force --instance $(EXAMPLE)
	$(PYTHON) -m src.solve --algorithm held-karp --instance $(EXAMPLE) --quiet
	$(PYTHON) -m src.solve --algorithm genetic --instance $(EXAMPLE) --seed 1 --quiet
	$(PYTHON) -m src.solve --algorithm greedy --instance $(EXAMPLE) --quiet
	$(PYTHON) -m src.solve --algorithm shuffle --instance $(EXAMPLE) --seed 1 --quiet

pilot:
	$(PYTHON) experiments/ga_pilot.py

experiments:
	$(PYTHON) experiments/run_scaling.py

rq3:
	$(PYTHON) experiments/ga_parameters.py

tsplib:
	$(PYTHON) experiments/tsplib_check.py

plots:
	$(PYTHON) experiments/make_plots.py

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
