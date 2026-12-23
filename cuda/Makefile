CXX ?= c++
CXXFLAGS ?= -O3
K200_HOME ?= $(HOME)/k200
XRE ?= $(K200_HOME)/sdk/xpu-4.33.0
XDNN ?= $(K200_HOME)/sdk/xdnn
FLAGS = -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -I../native -pthread
C11 = -std=c11 -Iinclude -Wall -Wextra -Wpedantic -Werror
HEADERS = $(wildcard include/*.h) runtime.inc context.inc packing.inc output_layout.inc gemv.inc grouped.inc lt.inc ../native/kl1.h \
          dnn.inc dnn_descriptors.inc dnn_forward.inc dnn_backward.inc dnn_tensor_ops.inc dnn_executor.h
XPUFLAGS = -isystem $(XRE)/include -isystem $(XDNN)/include
XPULIBS = -L$(XRE)/lib64 -L$(XDNN)/so -lxpuapi -lxpurt
SAN = -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie

SUITES := ex lt dnn ops gemv grouped mixed scaled decoder
DEVICE_TESTS := build/test_cuda $(addprefix build/test_cuda_,$(SUITES))
CPU_TESTS := build/test_cpu $(addprefix build/test_cpu_,$(SUITES))
SAN_TESTS := build/sanitize $(addprefix build/sanitize_,$(SUITES))

.PHONY: all check sanitize audit
all: build/libk200_cuda.so $(DEVICE_TESTS) build/example_cuda_dnn

build:
	mkdir -p $@

build/libk200_cuda.so: bridge.cpp dnn_device.cpp $(HEADERS) ../k200/libk200.so | build
	$(CXX) $(CXXFLAGS) $(FLAGS) $(XPUFLAGS) -fPIC -shared bridge.cpp dnn_device.cpp \
	    -L../k200 -lk200 $(XPULIBS) -Wl,-z,defs,-rpath,'$$ORIGIN/../../k200:$(XRE)/lib64:$(XDNN)/so' -o $@.new
	mv $@.new $@

build/test_cuda build/test_cpu build/sanitize: test.cpp
build/test_cuda_ex build/test_cpu_ex build/sanitize_ex: test_extensions.cpp test_support.h
build/test_cuda_lt build/test_cpu_lt build/sanitize_lt: test_lt.cpp test_support.h test_lt_support.h
build/test_cuda_dnn build/test_cpu_dnn build/sanitize_dnn: test_dnn.cpp test_support.h test_dnn_support.h
build/test_cuda_decoder build/test_cpu_decoder build/sanitize_decoder: test_decoder.cpp test_support.h test_dnn_support.h
build/test_cuda_ops build/test_cpu_ops build/sanitize_ops: test_tensor_ops.cpp test_support.h
build/test_cuda_gemv build/test_cpu_gemv build/sanitize_gemv: test_gemv.cpp test_support.h
build/test_cuda_grouped build/test_cpu_grouped build/sanitize_grouped: test_grouped.cpp test_support.h test_gemm_support.h
build/test_cuda_mixed build/test_cpu_mixed build/sanitize_mixed: test_mixed.cpp test_support.h test_gemm_support.h test_lt_support.h
build/test_cuda_scaled build/test_cpu_scaled build/sanitize_scaled: test_scaled.cpp test_support.h test_gemm_support.h test_lt_support.h
$(DEVICE_TESTS): $(HEADERS) build/libk200_cuda.so | build
	$(CXX) $(CXXFLAGS) $(FLAGS) $(filter %.cpp,$^) -Lbuild -lk200_cuda \
	    -Wl,-rpath,'$$ORIGIN',-rpath-link,$(XRE)/lib64,-rpath-link,$(XDNN)/so -o $@.new
	mv $@.new $@

build/cpu_%.o: %.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(FLAGS) -DCPU_TEST_ONLY -c $< -o $@
$(CPU_TESTS): $(HEADERS) build/cpu_bridge.o build/cpu_mock.o build/cpu_dnn_mock.o | build
	$(CXX) $(CXXFLAGS) $(FLAGS) -DCPU_TEST_ONLY $(filter %.cpp %.o,$^) -o $@.new
	mv $@.new $@

build/example_dnn.o: example_dnn.c $(wildcard include/*.h) | build
	$(CC) $(CFLAGS) $(C11) -c $< -o $@
build/example_cuda_dnn: build/example_dnn.o build/libk200_cuda.so
	$(CC) $< -Lbuild -lk200_cuda -lm -Wl,-rpath,'$$ORIGIN',-rpath-link,$(XRE)/lib64,-rpath-link,$(XDNN)/so -o $@.new
	mv $@.new $@
build/example_cpu_dnn: build/example_dnn.o build/cpu_bridge.o build/cpu_mock.o build/cpu_dnn_mock.o
	$(CXX) -pthread $^ -o $@.new
	mv $@.new $@

audit: build/libk200_cuda.so $(CPU_TESTS) build/example_cpu_dnn
	python3 audit.py

check: $(CPU_TESTS) build/example_cpu_dnn
	$(CC) $(C11) -x c -fsyntax-only test_header.inc
	$(CC) $(C11) -x c -fsyntax-only test_header_aliases.inc
	$(CXX) $(FLAGS) -Werror -x c++ -fsyntax-only test_header_aliases.inc
	$(CC) $(C11) -x c -fsyntax-only test_dnn_header.inc
	@set -e; for exe in $(CPU_TESTS); do echo ./$$exe; ./$$exe; done
	./build/test_cpu_decoder --boundary
	./build/example_cpu_dnn

build/san_%.o: %.cpp $(HEADERS) | build
	$(CXX) $(FLAGS) $(SAN) -DCPU_TEST_ONLY -c $< -o $@
$(SAN_TESTS): $(HEADERS) build/san_bridge.o build/san_mock.o build/san_dnn_mock.o | build
	$(CXX) $(FLAGS) $(SAN) -DCPU_TEST_ONLY $(filter %.cpp %.o,$^) -o $@.new
	mv $@.new $@

build/san_example_dnn.o: example_dnn.c $(wildcard include/*.h) | build
	$(CC) $(C11) $(SAN) -c $< -o $@
build/sanitize_example_dnn: build/san_example_dnn.o build/san_bridge.o build/san_mock.o build/san_dnn_mock.o
	$(CXX) -pthread $(SAN) $^ -o $@.new
	mv $@.new $@

sanitize: $(SAN_TESTS) build/sanitize_example_dnn
	@set -e; for exe in $(SAN_TESTS); do echo ./$$exe; ./$$exe; done
	./build/sanitize_decoder --boundary
	./build/sanitize_example_dnn
