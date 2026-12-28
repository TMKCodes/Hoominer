## blake3

# cmake -S c -B c/build "-DCMAKE_INSTALL_PREFIX=/usr/local"
# sudo cmake --build c/build --target install

# .PHONY: json-c json-c-clean

# json-c:
# 	cd external/json-c && mkdir -p build && cd build && cmake .. -DBUILD_SHARED_LIBS=OFF  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && make && sudo make install && cd ../../..
# json-c-clean:
# 	rm -rf external/json-c/build external/json-c/install

# .PHONY: microhttpd

# microhttpd:
#   cd external/libmicrohttpd && ./autogen.sh && ./configure --enable-static --disable-shared --prefix=/usr/local --disable-https && make && sudo make install && cd ../..

# .PHONY: pciaccess pciaccess-clean

# pciaccess:
# 	meson setup --reconfigure ./external/libpciaccess/build ./external/libpciaccess --default-library=static --buildtype=release --prefix=/usr/local
# 	meson compile -C ./external/libpciaccess/build
#   meson install -C ./external/libpciaccess/build

# pciaccess-clean:
# 	rm -rf external/libpciaccess/build external/libpciaccess/install

# Compiler
# Of several installed toolkits, the oldest: its runtime accepts the oldest
# drivers (CUDA 11.8: 450+, CUDA 12: 525+) and still runs the newest GPUs.
NVCC := $(or $(shell command -v nvcc 2>/dev/null),$(firstword $(sort $(wildcard /usr/local/cuda*/bin/nvcc /opt/cuda/bin/nvcc))),nvcc)

# CUDA=1 builds the CUDA backend and needs nvcc; CUDA=0 builds with $(CC) for
# OpenCL GPUs and the CPU only. Default: whichever this machine can build.
CUDA ?= $(if $(shell command -v $(NVCC) 2>/dev/null),1,0)

# Flags
# Set STATIC=0 for a dynamically-linked build (useful for Valgrind/ASan and systems
# that don't have static archives for all deps).
STATIC ?= 1

# If STATIC=1 is requested but required static archives are missing, automatically
# fall back to a dynamic link to keep builds working on typical distros.
STATIC_EFFECTIVE := $(STATIC)

SSL_STATIC_CANDIDATES = /usr/lib/x86_64-linux-gnu/libssl.a /usr/lib/libssl.a /usr/local/lib/libssl.a
CRYPTO_STATIC_CANDIDATES = /usr/lib/x86_64-linux-gnu/libcrypto.a /usr/lib/libcrypto.a /usr/local/lib/libcrypto.a
GMP_STATIC_CANDIDATES = /usr/lib/x86_64-linux-gnu/libgmp.a /usr/lib/libgmp.a /usr/local/lib/libgmp.a
PCIACCESS_STATIC_CANDIDATES = /usr/local/lib/x86_64-linux-gnu/libpciaccess.a /usr/local/lib/libpciaccess.a /usr/lib/x86_64-linux-gnu/libpciaccess.a /usr/lib/libpciaccess.a

SSL_STATIC = $(firstword $(wildcard $(SSL_STATIC_CANDIDATES)))
CRYPTO_STATIC = $(firstword $(wildcard $(CRYPTO_STATIC_CANDIDATES)))
GMP_STATIC = $(firstword $(wildcard $(GMP_STATIC_CANDIDATES)))
PCIACCESS_STATIC = $(firstword $(wildcard $(PCIACCESS_STATIC_CANDIDATES)))

ifeq ($(STATIC),1)
ifeq ($(SSL_STATIC),)
STATIC_EFFECTIVE := 0
endif
ifeq ($(CRYPTO_STATIC),)
STATIC_EFFECTIVE := 0
endif
ifeq ($(GMP_STATIC),)
STATIC_EFFECTIVE := 0
endif
ifeq ($(PCIACCESS_STATIC),)
STATIC_EFFECTIVE := 0
endif
ifeq ($(STATIC_EFFECTIVE),0)
$(warning STATIC=1 requested but one or more static archives are missing; falling back to STATIC=0. Install libssl-dev/libgmp-dev and static pciaccess to enable full static builds.)
endif
endif

CFLAGS = -Xcompiler "-fPIC -g -O2 -Wall -Wextra -fcommon"
INCLUDES = -Ialgorithms/blake3/c -I/opt/cuda/include -I/usr/local/include -I/usr/include
NVCCFLAGS = $(CFLAGS) $(INCLUDES)
LDFLAGS = -lcudart_static -lm -lOpenCL

ifeq ($(STATIC),1)
	# Keep this block for backwards compatibility, but gate actual static linking
	# on STATIC_EFFECTIVE below.
else
PCIACCESS_LIB = -lpciaccess
endif

ifeq ($(STATIC_EFFECTIVE),1)
CFLAGS += -Xcompiler "-static-libgcc -static-libstdc++"
NVCCFLAGS += --linker-options "-static"
SSL_LIB = $(SSL_STATIC)
CRYPTO_LIB = $(CRYPTO_STATIC)
GMP_LIB = $(GMP_STATIC)
PCIACCESS_LIB = $(PCIACCESS_STATIC)
else
SSL_LIB = -lssl
CRYPTO_LIB = -lcrypto
GMP_LIB = -lgmp
PCIACCESS_LIB = -lpciaccess
endif

ifneq ($(CUDA),1)
$(info Building without CUDA (OpenCL and CPU only))
COMPILE = $(CC)
CFLAGS = -fPIC -g -O2 -Wall -Wextra -fcommon -pthread -DHOOMINER_DISABLE_CUDA -DCL_TARGET_OPENCL_VERSION=200
NVCCFLAGS = $(CFLAGS) $(INCLUDES)
LDFLAGS = -lOpenCL -lm -ldl -pthread
NO_CONTRACT = -ffp-contract=off
HOOHASH_ARGS = CC="$(CC)" CFLAGS="-fPIC -g -O2 -ffp-contract=off -I$(CURDIR)/algorithms/blake3/c"
else
COMPILE = $(NVCC)
NO_CONTRACT = -Xcompiler -ffp-contract=off
HOOHASH_ARGS = CC="$(NVCC)" CFLAGS="-Xcompiler -fPIC,-O2,-ffp-contract=off -g -I$(CURDIR)/algorithms/blake3/c"
endif

# BLAKE3, libmicrohttpd and json-c: the static archive in /usr/local/lib when
# it is installed, otherwise built from the git submodule into build-deps/.
DEPS_DIR = $(CURDIR)/build-deps
DEP_CMAKE_FLAGS = -DCMAKE_INSTALL_PREFIX=$(DEPS_DIR) -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release \
	-DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
dep_lib = $(or $(wildcard /usr/local/lib/$(1)),$(DEPS_DIR)/lib/$(1))
BLAKE3_LIB = $(call dep_lib,libblake3.a)
MICROHTTPD_LIB = $(call dep_lib,libmicrohttpd.a)
JSONC_LIB = $(call dep_lib,libjson-c.a)
DEP_LIBS = $(BLAKE3_LIB) $(MICROHTTPD_LIB) $(JSONC_LIB)
INCLUDES := -I$(DEPS_DIR)/include $(INCLUDES)

# Directories
SRC_DIR = src
BUILD_DIR = build

# Output binary
MINER_BIN = $(BUILD_DIR)/hoominer

# Source files
C_SRCS = $(wildcard $(SRC_DIR)/*.c)
CU_SRCS = $(if $(filter 1,$(CUDA)),$(wildcard $(SRC_DIR)/*.cu))

ALL_SRCS = $(C_SRCS) $(CU_SRCS)

OBJS = $(patsubst $(SRC_DIR)/%.c, $(BUILD_DIR)/%.o, $(C_SRCS)) \
       $(patsubst $(SRC_DIR)/%.cu, $(BUILD_DIR)/%.cu.o, $(CU_SRCS))

# Default rule
all: hoohash $(MINER_BIN)

# Build static libs
.PHONY: hoohash hoohash-clean
hoohash:
	$(MAKE) -C algorithms/hoohash $(HOOHASH_ARGS)

# Dependencies from the submodules
$(DEPS_DIR)/lib/libblake3.a:
	cmake -S algorithms/blake3/c -B $(DEPS_DIR)/src/blake3 $(DEP_CMAKE_FLAGS)
	cmake --build $(DEPS_DIR)/src/blake3 --target install

$(DEPS_DIR)/lib/libjson-c.a:
	cmake -S external/json-c -B $(DEPS_DIR)/src/json-c $(DEP_CMAKE_FLAGS) -DBUILD_TESTING=OFF -DBUILD_APPS=OFF -DDISABLE_EXTRA_LIBS=ON
	cmake --build $(DEPS_DIR)/src/json-c --target install

# Built from a copy: autogen.sh writes into the source tree. The pinned commit
# lacks src/microhttpd_ws/Makefile.am, which its configure.ac asks for.
$(DEPS_DIR)/lib/libmicrohttpd.a:
	rm -rf $(DEPS_DIR)/src/libmicrohttpd
	mkdir -p $(DEPS_DIR)/src
	cp -r external/libmicrohttpd $(DEPS_DIR)/src/libmicrohttpd
	rm -f $(DEPS_DIR)/src/libmicrohttpd/.git
	mkdir -p $(DEPS_DIR)/src/libmicrohttpd/src/microhttpd_ws
	touch $(DEPS_DIR)/src/libmicrohttpd/src/microhttpd_ws/Makefile.am
	cd $(DEPS_DIR)/src/libmicrohttpd && ./autogen.sh && \
		./configure --prefix=$(DEPS_DIR) --libdir=$(DEPS_DIR)/lib --enable-static --disable-shared \
			--disable-https --disable-doc --disable-examples --disable-tools --with-pic
	$(MAKE) -C $(DEPS_DIR)/src/libmicrohttpd install

.PHONY: deps deps-clean
deps: $(DEP_LIBS)

deps-clean:
	rm -rf $(DEPS_DIR)

hoohash-clean:
	$(MAKE) -C algorithms/hoohash clean

# Ensure build dir exists
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Compile .c files (with nvcc in a CUDA build)
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR) $(DEP_LIBS)
	$(COMPILE) $(NVCCFLAGS) -c $< -o $@

# Hoohash v2 must be bit-exact FP64: never contract a*b+c into an FMA
$(BUILD_DIR)/hoohash_v2.o: NVCCFLAGS += $(NO_CONTRACT)

# CUDA kernels, which the miner loads from cubins/ next to it
.PHONY: cubins
cubins:
	NVCC="$(NVCC)" algorithms/GPU/CUDA/compile.sh

# Compile .cu files with nvcc
$(BUILD_DIR)/%.cu.o: $(SRC_DIR)/%.cu | $(BUILD_DIR) $(DEP_LIBS)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Link final binary
$(MINER_BIN): hoohash $(OBJS) | $(BUILD_DIR) $(DEP_LIBS)
	$(COMPILE) -o $@ $(OBJS) \
		algorithms/hoohash/build/lib-hoohash.a \
		$(DEP_LIBS) \
		$(SSL_LIB) \
		$(CRYPTO_LIB) \
		$(GMP_LIB) \
		$(PCIACCESS_LIB) \
		$(LDFLAGS)
	chmod +x $@

# Clean everything
clean: hoohash-clean
	rm -rf $(BUILD_DIR)