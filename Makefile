.PHONY: data features study verify test demo
PY=.venv/bin/python
URL=https://storage.googleapis.com/public-datasets-lila/caltechcameratraps
data:
	mkdir -p data/annotations
	curl -L -C - -o data/annotations/eccv.tgz $(URL)/eccv_18_annotations.tar.gz
	tar xzf data/annotations/eccv.tgz -C data/annotations
	$(PY) -m wildwatch.fetch data/cct20_images.tar.gz
features:
	$(PY) scripts/pick_demo.py
	$(PY) -m wildwatch.extract data/cct20_images.tar.gz data/features_0.npz --thumbs data/thumbs --keep data/demo_files.txt
study:
	$(PY) -W ignore -m wildwatch.cli study
verify:
	$(PY) scripts/verify.py
test:
	$(PY) -m pytest -q
demo:
	$(PY) scripts/build_demo.py
.PHONY: detect species round2 web
detect:
	mkdir -p models
	curl -L -C - -o models/md_sorrel.pt https://github.com/agentmorris/MegaDetector/releases/download/v1000.0/md_v1000.0.0-sorrel.pt
	$(PY) -m wildwatch.detect
species:
	$(PY) -m wildwatch.species
round2:
	$(PY) -m wildwatch.round2
web:
	$(PY) scripts/export_web.py detector
	$(PY) scripts/export_web.py species
	$(PY) scripts/pick_samples.py
