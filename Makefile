# Makefile - matmul_bench (C + OpenMP)
#
# Targets:
#   make all     build ./matmul_bench
#   make run     build and run the full benchmark -> results.csv
#   make plot    render speedup_benchmark.png and refresh the README results table
#   make clean   remove binary, objects, CSV, figure
#
# Tunables (override on the command line), e.g.:
#   make run SIZES=1024,2048 THREADS=1,2,4,8,10 BLOCK=32 REPS=5

SIZES   ?= 512,1024,2048
THREADS ?= 1,2,4,8
BLOCK   ?= 64
REPS    ?= 3
PYTHON  ?= python3

TARGET := matmul_bench
SRC    := matmul_bench.c

UNAME_S := $(shell uname -s)

# ---- Compiler and OpenMP flags per platform --------------------------------
ifeq ($(UNAME_S),Darwin)
  # Apple clang has no built-in OpenMP: use Homebrew's libomp (brew install libomp).
  # libomp is keg-only, so its headers/libs are not on the default search path.
  ifeq ($(origin CC),default)
    CC := clang
  endif
  LIBOMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null)
  ifeq ($(LIBOMP_PREFIX),)
    LIBOMP_PREFIX := /opt/homebrew/opt/libomp
  endif
  OMP_CFLAGS  := -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
  OMP_LDFLAGS := -L$(LIBOMP_PREFIX)/lib -lomp -Wl,-rpath,$(LIBOMP_PREFIX)/lib
else
  # Linux (and others): GCC/Clang with native OpenMP support.
  ifeq ($(origin CC),default)
    CC := gcc
  endif
  OMP_CFLAGS  := -fopenmp
  OMP_LDFLAGS := -fopenmp
endif

# ---- Optimisation flags ----------------------------------------------------
# -O3            full optimisation incl. auto-vectorisation (NEON on Apple Silicon,
#                AVX2/AVX-512 on x86). No -ffast-math: results keep IEEE semantics,
#                which is why the naive reduction stays scalar (an honest baseline).
# -march=native  tune for the build machine's CPU. Apple clang on arm64 may only
#                accept -mcpu=native, so probe for whichever the compiler supports.
ARCH_FLAG := $(shell echo 'int main(void){return 0;}' | $(CC) -march=native -x c - -o /dev/null 2>/dev/null && echo -march=native || \
                     (echo 'int main(void){return 0;}' | $(CC) -mcpu=native -x c - -o /dev/null 2>/dev/null && echo -mcpu=native))

CFLAGS  ?= -O3 $(ARCH_FLAG) -std=c11 -Wall -Wextra
CFLAGS  += $(OMP_CFLAGS)
LDFLAGS += $(OMP_LDFLAGS)
LDLIBS  += -lm

.PHONY: all run plot clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

run: $(TARGET)
	./$(TARGET) -n $(SIZES) -t $(THREADS) -b $(BLOCK) -r $(REPS) -o results.csv

plot: results.csv
	$(PYTHON) plot_results.py --csv results.csv --out speedup_benchmark.png --update-readme README.md

results.csv:
	@echo "results.csv not found - run 'make run' first" && false

clean:
	rm -f $(TARGET) *.o results.csv speedup_benchmark.png
	rm -rf $(TARGET).dSYM __pycache__
