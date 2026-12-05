.PHONY: check train test onnx site
check:        ## dataset integrity report
	python src/data/check_data.py data
train:        ## CPU baseline
	python src/models/train.py --data data --mode head
test:
	python -m pytest -q
onnx:         ## rebuild the browser model after retraining
	python scripts/export_onnx.py
site:         ## preview the site at http://localhost:8000
	python -m http.server 8000 --directory docs
