PY := .runtime/bin/python
.PHONY: setup studio demo native test verify web models quick stress
setup:
	uv venv --allow-existing --python 3.12 .runtime
	uv pip install --python $(PY) -r requirements-dev.txt
	touch .runtime/install.ok
	$(MAKE) native
native:
	$(PY) benchmark/build.py
	$(PY) predictor/handheld.py
	$(PY) predictor/rapid.py
demo:
	@test -f demo/example.h5 && test -f demo/open.h5 || $(PY) make_demo.py
studio: demo
	$(PY) server.py --open
quick:
	$(PY) -c "import kinetic; print(kinetic.record())"
test:
	$(PY) -m unittest tools.test_paired_audit
	cd benchmark/tabletop && ../../$(PY) -m unittest test_tabletop
	$(PY) -m unittest studio_engine.test_engine test_workflow test_service
	$(PY) control_lab/test_control.py
	$(PY) lerobot_agent/test_export.py
	cd benchmark/research && ../../$(PY) -m unittest test_real3 test_score
	cd benchmark/pilots/robot_v2 && ../../../$(PY) -m unittest test_revised
	cd benchmark/pilots/emg_v2 && ../../../$(PY) -m unittest test_pilot
	cd benchmark/pilots/phone && ../../../$(PY) -m unittest test_project
verify:
	$(PY) benchmark/tabletop/verify.py
	$(PY) tools/paired_audit.py --output .derived/paired_audit.json
	$(PY) benchmark/verify.py
	$(PY) benchmark/wide/verify.py
	$(PY) -m control_lab.check_precision
	$(PY) benchmark/research/paired.py --check
	$(PY) benchmark/research/verify_scores.py
	$(PY) -m memory_lab.verify
	$(PY) -m memory_lab.check_action
	cd benchmark/pilots/phone && ../../../$(PY) verify_scores.py
	cd benchmark/pilots/emg_v2 && ../../../$(PY) verify_scores.py
	$(PY) tools/check.py
web:
	cd websrc && npm ci --no-audit --no-fund && sh build.sh && node guide.mjs
models:
	$(PY) tools/models.py
stress:
	$(PY) -m control_lab.precision --out rerun/precision

.PHONY: episodes physics browser check-browser serve-browser

episodes:
	@test -f .derived/episodes/manifest.json || $(PY) tools/episode_pack.py
	$(PY) tools/episode_pack.py --verify

physics:
	cd wasm && npm ci --ignore-scripts --no-audit --no-fund && npm run build && npm test
	node websrc/test-browser-client.mjs

browser: web physics episodes
	$(PY) tools/static_data.py
	$(PY) tools/static_site.py

check-browser:
	uv run --no-project --with playwright --with pillow tools/browser_smoke.py --url http://127.0.0.1:8798/

serve-browser:
	$(PY) -m http.server 8798 --bind 127.0.0.1 --directory .derived/browser

.PHONY: check-policies
check-policies:
	uv run --python 3.12 --with-requirements rl/requirements.txt python -m unittest \
		robots_lab.rover_rl.test_rover control_lab.grip_rl.test_grip \
		robots_lab.rover_il.test_study control_lab.risk.test_risk tests.test_tactile_capture
