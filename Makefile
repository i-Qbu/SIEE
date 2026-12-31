SHELL := /bin/bash
CXX ?= g++
CUDA ?= /usr/local/cuda
CUDA_ARCH ?= sm_61

CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -Isrc
NVCCFLAGS := -std=c++20 --fmad=false -arch=$(CUDA_ARCH) -O3 \
             -Wno-deprecated-gpu-targets -Werror all-warnings \
             -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off

CORE_HEADERS := src/core/siee_types.hpp \
                src/core/siee_math.hpp \
                src/core/siee_market.hpp \
                src/core/siee_core.hpp \
                src/core/siee_ref.hpp \
                src/arena/api.hpp \
                src/arena/siee_agent.hpp \
                src/compositional_world.hpp \
                src/cuda/siee_decoder.cuh

TARGET := build/siee_demo

.PHONY: all cpu cuda clean

all: cpu

cpu: $(TARGET)

$(TARGET): src/siee_demo.cpp src/siee_cpu_stub.cpp $(CORE_HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/siee_demo.cpp src/siee_cpu_stub.cpp -o $@

build/siee_decoder.o: src/cuda/siee_decoder.cu src/cuda/siee_decoder.cuh src/cuda/cuda_check.hpp src/core/siee_types.hpp
	@mkdir -p build
	$(CUDA)/bin/nvcc $(NVCCFLAGS) -Isrc -c src/cuda/siee_decoder.cu -o $@

cuda: build/siee_decoder.o src/siee_demo.cpp $(CORE_HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DSIEE_WITH_CUDA -I$(CUDA)/include src/siee_demo.cpp build/siee_decoder.o \
		-L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -o $(TARGET)

clean:
	rm -rf build
