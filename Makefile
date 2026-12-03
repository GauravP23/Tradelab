PYTHON ?= python3

.PHONY: help install native test demo api verify clean

help:
	@echo "make install  - install Python dependencies"
	@echo "make native   - build the C++ pybind11 kernel"
	@echo "make test     - run the test suite"
	@echo "make demo     - end-to-end research demo"
	@echo "make api      - start FastAPI on :8000"
	@echo "make clean    - remove build artifacts"

install:
	$(PYTHON) -m pip install --user -r requirements.txt

native:
	bash scripts/build_cpp.sh

test:
	$(PYTHON) -m pytest

demo:
	$(PYTHON) -m tradelab demo

api:
	$(PYTHON) -m tradelab serve --host 0.0.0.0 --port 8000

clean:
	rm -rf build artifacts/*.json reports/*.html .pytest_cache
