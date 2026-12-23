SDK ?= ../.vk/usr
K200_HOME ?= $(HOME)/k200
XRE ?= $(K200_HOME)/sdk/xpu-4.33.0
XDNN ?= $(K200_HOME)/sdk/xdnn
CXXFLAGS ?= -O3
FLAGS = -std=c++17 -Wall -Wextra -I$(SDK)/include -I../native -Ibuild -pthread
VKLIBS = -L$(SDK)/lib/x86_64-linux-gnu -lvulkan
XPUFLAGS = -isystem $(XRE)/include -isystem $(XDNN)/include
XPULIBS = -L$(XRE)/lib64 -L$(XDNN)/so -lxpuapi -lxpurt
COMMON = bridge.cpp spirv.cpp kl1_vk.h executor.h catalog.h ../native/kl1.h build/linear_bytes.inc build/gemm_bytes.inc build/catalog.inc
TESTS = test.cpp test_cases.inc test_import.inc test_cache.inc test_gqa.inc test_portable.inc test_prepared.inc test_rows.inc
IMPORT = build/import_linear.spv build/import_gemm.spv build/import_gated.spv build/import_grouped.spv build/scores.spv \
    build/portable_linear.spv build/portable_gemm.spv
.PHONY: all check sanitize
all: build/libk200_vk.so build/test_vk build/linear.spv build/gemm.spv $(IMPORT)

build:
	mkdir -p $@

build/%.spv: %.comp | build
	$(SDK)/bin/glslangValidator -V $< -o $@

build/%_bytes.inc: build/%.spv
	xxd -i -n kl1_$* $< > $@

build/catalog.inc: catalog.py linear.comp gemm.comp scores.comp | build
	python3 -B $< $(SDK)/bin/glslangValidator $@

build/portable.inc: catalog.py linear.comp gemm.comp scores.comp | build
	python3 -B $< $(SDK)/bin/glslangValidator $@ $(SDK)/bin/spirv-remap

build/portable_linear.spv: linear.comp | build
	$(SDK)/bin/glslangValidator -V -g -Os -DKL1_TILE=16 -DKL1_RIGHT_KN $< -o $@.tmp
	$(SDK)/bin/spirv-remap --map all -i $@.tmp -o $@
	rm -f -- $@.tmp

build/portable_gemm.spv: gemm.comp | build
	$(SDK)/bin/glslangValidator -V -g -Os -DKL1_TILE=16 $< -o $@.tmp
	$(SDK)/bin/spirv-remap --map all -i $@.tmp -o $@
	rm -f -- $@.tmp

build/import_linear.spv: linear.comp | build
	$(SDK)/bin/glslangValidator -V -g0 -Os -DKL1_TILE=16 -DKL1_RIGHT_KN $< -o $@

build/import_gemm.spv: gemm.comp | build
	$(SDK)/bin/glslangValidator -V -Os -DKL1_TILE=16 $< -o $@

build/import_gated.spv: gemm.comp | build
	$(SDK)/bin/glslangValidator -V -Os -g0 -DKL1_GATED $< -o $@

build/import_grouped.spv: gemm.comp | build
	$(SDK)/bin/glslangValidator -V -Os -g0 -DKL1_GROUPED -DKL1_TILE=16 $< -o $@

.SECONDARY: build/linear.spv build/gemm.spv

build/libk200_vk.so: $(COMMON) accelerator.cpp ../k200/libk200.so
	$(CXX) $(FLAGS) $(CXXFLAGS) $(XPUFLAGS) -fPIC -shared bridge.cpp spirv.cpp accelerator.cpp -o $@.new \
	    -L../k200 -lk200 $(XPULIBS) -Wl,-z,defs,-rpath,'$$ORIGIN/../../k200:$(XRE)/lib64:$(XDNN)/so'
	mv $@.new $@

build/test_vk: $(TESTS) kl1_vk.h build/libk200_vk.so
	$(CXX) $(FLAGS) $(CXXFLAGS) $< -o $@.new -Lbuild -lk200_vk $(VKLIBS) -Wl,-rpath,'$$ORIGIN',-rpath-link,$(XRE)/lib64,-rpath-link,$(XDNN)/so
	mv $@.new $@

build/test_mock: $(COMMON) mock.cpp $(TESTS) build/portable.inc
	$(CXX) $(FLAGS) $(CXXFLAGS) -DKL1_VK_MOCK_TEST bridge.cpp spirv.cpp mock.cpp test.cpp -o $@ $(VKLIBS)

build/test_sanitize: $(COMMON) mock.cpp $(TESTS) build/portable.inc
	$(CXX) $(FLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
	    -DKL1_VK_MOCK_TEST bridge.cpp spirv.cpp mock.cpp test.cpp -o $@ $(VKLIBS)

check: build/test_mock build/linear.spv build/gemm.spv $(IMPORT)
	./check --mock

sanitize: build/test_sanitize build/linear.spv build/gemm.spv $(IMPORT)
	./check --sanitize
