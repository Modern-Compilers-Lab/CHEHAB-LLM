# Build the canonical comparison set into a date-stamped folder.
#
# Usage:
#   make all          # full rebuild + flip `latest` symlink
#   make merge        # only regenerate all_methods.csv
#   make failures     # regenerate failures.csv (cheap; run after each re-run)
#   make slice
#   make verify       # sanity checks; fails if schema drifts or rows go missing
#   make latest       # repoint `latest` symlink at $(DATE)
#
# Override DATE to build into a non-today folder:
#   make all DATE=2026-05-02

DATE ?= $(shell date +%F)
PY   ?= python3

.PHONY: all merge failures slice verify latest clean

all: merge failures slice verify latest

merge:
	$(PY) -m src.merge --date $(DATE)

failures: merge
	$(PY) -m src.failures --date $(DATE)

slice: merge
	$(PY) -m src.slice --date $(DATE)

verify: merge
	$(PY) -m src.verify --date $(DATE)

latest:
	@rm -f latest
	@ln -s $(DATE) latest
	@echo "latest -> $(DATE)"

clean:
	@echo "Refusing to delete date folders. To retire one, mv to archive/ manually."
