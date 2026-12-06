# Data and renders for the gallery. COFFEE_GR is a checkout of
# https://github.com/coffee-gr/coffee (for its systems/LinearisedSpin2).

COFFEE_GR ?= ../coffee-gr
CREMA ?= crema
PYTHON ?= python

SPIN2 = scattering piecewise bumps exact

.PHONY: help data gallery test lint

help:
	@echo "make data     run the COFFEE evolutions into data/"
	@echo "make gallery  render videos and stills into out/ and docs/media/"
	@echo "make test     run the tests (set COFFEE_GR to include the spin-2 run)"
	@echo "make lint     ruff check and format check"

data: $(SPIN2:%=data/%.h5) data/wave2d.hdf

data/%.h5:
	$(CREMA) spin2 $* --coffee-gr $(COFFEE_GR) --out $@

data/wave2d.hdf:
	$(PYTHON) examples/wave2d.py --out $@ --t-end 5

gallery: data
	mkdir -p out docs/media
	$(CREMA) render data/scattering.h5 --out out/scattering-hero.mp4 \
		--poster docs/media/scattering-hero.png --poster-at 2.6 --seconds 16 \
		--gif docs/media/scattering-hero.gif --gif-width 800
	$(CREMA) render data/piecewise.h5 --out out/piecewise-hero.mp4 \
		--poster docs/media/piecewise-hero.png --poster-at 2.4 --seconds 18
	$(CREMA) render data/bumps.h5 --out out/bumps-hero.mp4 \
		--poster docs/media/bumps-hero.png --poster-at 1.6
	$(CREMA) render data/exact.h5 --scene diagram --component 2 --out out/exact-diagram.mp4 \
		--poster docs/media/exact-diagram.png --poster-at 0.8 --seconds 12
	$(CREMA) render data/wave2d.hdf --labels '\pi,\psi_x,\psi_y' --title "Two pulses in a box" \
		--out out/wave2d.mp4 --poster docs/media/wave2d.png --poster-at 1.5 \
		--gif docs/media/wave2d.gif --gif-width 720
	for d in $(SPIN2); do $(CREMA) figure data/$$d.h5 --out docs/media/$$d-components.png; done

test:
	COFFEE_GR=$(COFFEE_GR) $(PYTHON) -m pytest -q

lint:
	ruff check src tests examples
	ruff format --check src tests examples
