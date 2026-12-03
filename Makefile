PYTHON ?= python
export PYTHONPATH := src

.PHONY: install train synthetic test clean

install:  ## install dependencies
	$(PYTHON) -m pip install -r requirements.txt

train:  ## train on data/ and write output/submission.csv
	$(PYTHON) -m homecredit --data-dir data --out-dir output

synthetic:  ## create schema-identical fake data in data/
	$(PYTHON) scripts/make_synthetic_data.py --out data

test:  ## run unit and pipeline tests
	$(PYTHON) -m pytest -q

clean:
	rm -rf output .pytest_cache
