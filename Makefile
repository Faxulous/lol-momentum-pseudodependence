# data/oe_games.parquet (Oracle's Elixir match records) -> sample -> every estimate -> tables, figures, findings.
#   make all            (about four hours on 6 processes, most of it the stacking and simulation stages)
# Stages can be run one at a time (make build, make independence, ...).  Everything is written inside this repository.
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
PY      ?= python
NSIM    ?= 500
NPROC   ?= 6
CUTOFF  ?= 2026-11-15
ENV      = OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 IID_NPROC=$(NPROC) IID_CUTOFF=$(CUTOFF)
RUN      = mkdir -p log out/tables out/fig && cd src && env $(ENV) $(PY)

.PHONY: all build sample independence identical simulation forecast formula ratios boosting stacking tables findings
all: build sample independence identical simulation forecast formula ratios boosting stacking tables findings

build:        ; @$(RUN) build.py CUTOFF=$(CUTOFF) > ../log/build.log 2>&1 && tail -4 ../log/build.log | cut -c1-200
sample:       ; @$(RUN) sample.py > ../log/sample.log 2>&1 && tail -1 ../log/sample.log | cut -c1-200
independence: ; @$(RUN) independence.py > ../log/independence.log 2>&1 && grep "paper sample" ../log/independence.log
identical:    ; @$(RUN) identical.py > ../log/identical.log 2>&1 && grep "Wald" ../log/identical.log
simulation:   ; @$(RUN) simulation.py $(NSIM) > ../log/simulation.log 2>&1 && tail -3 ../log/simulation.log | cut -c1-300
forecast:     ; @$(RUN) forecast.py > ../log/forecast.log 2>&1 && head -1 ../log/forecast.log
formula:      ; @$(RUN) formula.py > ../log/formula.log 2>&1 && head -1 ../log/formula.log
ratios:       ; @$(RUN) ratios.py > ../log/ratios.log 2>&1 && head -2 ../log/ratios.log
boosting:     ; @$(RUN) boosting.py > ../log/boosting.log 2>&1 && tail -1 ../log/boosting.log
stacking:     ; @$(RUN) stacking.py > ../log/stacking.log 2>&1 && grep -c fitted ../log/stacking.log
tables:       ; @$(RUN) tables_figures.py > ../log/tables.log 2>&1 && tail -1 ../log/tables.log
findings:     ; @$(RUN) findings.py > ../log/findings.log 2>&1 && head -12 ../FINDINGS.txt
