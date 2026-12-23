.PHONY: all native llm cuda vulkan check offline resident strict dense27
# Default build only needs this checkout, SDKs and the Python environment.
all: core
.PHONY: core extended check-python check-cuda check-vulkan check-guard check-extended check-quantize doctor
core: native resident cuda vulkan
extended: core strict dense27 llm
doctor:
	python3 -B scripts/doctor.py
check-guard:
	python3 -B -m unittest -v tests.test_guard tests.test_text_cli
check-cuda:
	$(MAKE) -C cuda check
check-vulkan:
	$(MAKE) -C vulkan check
dense27:
	./dense27/check-deps
	./dense27/quant/build-lib.sh
	./dense27/quant/build test
	./dense27/compile
resident:
	./native/build-resident
strict:
	python3 -B qwen4_analysis/build.py
	./qwen4_runner/build
native:
	./build
llm:
	./llm/build-sdnn
cuda: native
	$(MAKE) -C cuda all
vulkan: native
	$(MAKE) -C vulkan all
offline: check-python check-cuda check-vulkan
check-python: export OMP_NUM_THREADS=1
check-python: export MKL_NUM_THREADS=1
check-python: export OPENBLAS_NUM_THREADS=1
check-python: export HF_HUB_OFFLINE=1
check-python: export PYTHONDONTWRITEBYTECODE=1
check-python:
	.venv/bin/python -m pip check
	.venv/bin/python -m unittest -v llm.test_qwen media.test_media onnx_backend.test_onnx tests.test_guard
	OMP_NUM_THREADS=1 .venv/bin/python -m unittest -v resident_llm.test_graph resident_media.test_graph onnx_backend.test_resident onnx_backend.test_operators onnx_backend.test_external onnx_backend.test_diffusion onnx_backend.test_session onnx_backend.test_extensions tests.test_layout_ops tests.test_solo_torch tests.test_graph_ops tests.test_export tests.test_dynamo resident_llm.test_local k200.test_sampling k200.test_grouped k200.test_vision
	.venv/bin/python -B -m unittest -v tests.test_text_cli
check-quantize:
	cd dense_quantize && ../.venv/bin/python -B -m unittest -v test_requantize test_gguf
check-extended: check-quantize
	.venv/bin/python -m unittest -v qwen4_runner.test_offline
	.venv/bin/python -B -m unittest -v dense27.test_offline dense27.test_chat dense27.test_document dense27.test_snapshot dense27.test_server dense27.test_lookup dense27.test_ollama dense_fast.test_dense
	./dense27/check-cl
	./dense27/compile --mtp-offline
	./dense27/compile --resnorm-offline
	./dense27/compile --kvbf-offline
	./dense27/compile --kvq8-offline
	./dense27/compile --draftbf-offline
	./dense27/compile --lifetime-offline
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror dense27/test_snapshot.cpp -o dense27/build/test-snapshot
	./dense27/build/test-snapshot
	$(CXX) -std=c++17 -O2 -fopenmp -ffp-contract=off -Wall -Wextra -Werror dense27/test_packets.cpp -o dense27/build/test-packets
	./dense27/build/test-packets
	./qwen4_analysis/check
check: core offline
	./k200ctl check
	./k200ctl solo check
