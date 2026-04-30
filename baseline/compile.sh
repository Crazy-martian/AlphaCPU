#!/bin/bash

echo "编译 FP32 版本的矩阵乘法程序..."

# 1. 尝试自动加载 Intel oneAPI 环境变量
if [ -z "$MKLROOT" ]; then
    for ONEAPI_PATH in "/opt/intel/oneapi" "$HOME/intel/oneapi" "/usr/local/intel/oneapi"; do
        if [ -f "$ONEAPI_PATH/setvars.sh" ]; then
            echo "加载 oneAPI 环境: $ONEAPI_PATH/setvars.sh"
            source "$ONEAPI_PATH/setvars.sh" > /dev/null 2>&1
            break
        fi
    done
fi

# 2. 如果环境中依然没有，搜索常见默认路径
MKL_ROOT="${MKLROOT:-/opt/intel/oneapi/mkl/latest}"
TBB_ROOT="${TBBROOT:-/opt/intel/oneapi/tbb/latest}"

if [ ! -d "$MKL_ROOT" ] && [ -d "$HOME/intel/oneapi/mkl/latest" ]; then
    MKL_ROOT="$HOME/intel/oneapi/mkl/latest"
fi
if [ ! -d "$TBB_ROOT" ] && [ -d "$HOME/intel/oneapi/tbb/latest" ]; then
    TBB_ROOT="$HOME/intel/oneapi/tbb/latest"
fi

echo "使用 MKL_ROOT = $MKL_ROOT"
echo "使用 TBB_ROOT = $TBB_ROOT"

# 3. 动态检查是否安装了 NUMA 开发库，实现跨机器兼容
NUMA_FLAG=""
NUMA_LIB=""
if [ -f "/usr/include/numa.h" ] || ldconfig -p | grep -q libnuma; then
    echo "✔ 检测到 libnuma (numa.h)，启用 NUMA 支持"
    NUMA_FLAG="-DHAVE_NUMA"
    NUMA_LIB="-lnuma"
else
    echo "⚠ 未检测到 libnuma，编译将禁用 NUMA 绑定 (如果在其他机器运行不报错)"
fi

# 4. 设置编译器和参数
CXX=${CXX:-g++}

# 编译优化开关
CXXFLAGS="-std=c++17 -O3 -march=native -mtune=native -mavx512f -mavx512dq"
CXXFLAGS="$CXXFLAGS -fopenmp -funroll-loops -ffast-math -DMKL_ILP64 $NUMA_FLAG"

# include
INCLUDES="-I${MKL_ROOT}/include -I${TBB_ROOT}/include"

# lib 路径处理 (oneAPI 不同版本由于系统不同可能在 lib 或 lib/intel64 下)
MKL_LIB_DIR="${MKL_ROOT}/lib"
if [ ! -d "$MKL_LIB_DIR" ] && [ -d "${MKL_ROOT}/lib/intel64" ]; then
    MKL_LIB_DIR="${MKL_ROOT}/lib/intel64"
fi

TBB_LIB_DIR="${TBB_ROOT}/lib"
if [ ! -d "$TBB_LIB_DIR" ] && [ -d "${TBB_ROOT}/lib/intel64" ]; then
    TBB_LIB_DIR="${TBB_ROOT}/lib/intel64"
fi

# 链接库
LIBS="-L${MKL_LIB_DIR} -L${TBB_LIB_DIR}"
LIBS="$LIBS -lmkl_intel_ilp64 -lmkl_gnu_thread -lmkl_core"
LIBS="$LIBS -ltbb -lgomp $NUMA_LIB -lpthread -lm -ldl"

# rpath（运行时找库，避免执行时找不到 libmkl_intel_ilp64.so 等错误）
RPATH_FLAGS="-Wl,-rpath,${MKL_LIB_DIR} -Wl,-rpath,${TBB_LIB_DIR}"

# 5. 执行编译
echo ""
echo "编译命令:"
echo "$CXX $CXXFLAGS \\"
echo "  $INCLUDES \\"
echo "  alphaCPU.cpp -o alphaCPU \\"
echo "  $RPATH_FLAGS \\"
echo "  $LIBS"
echo ""

$CXX $CXXFLAGS $INCLUDES alphaCPU.cpp -o alphaCPU $RPATH_FLAGS $LIBS

if [ $? -eq 0 ]; then
    echo "编译成功！生成可执行文件: alphaCPU"
else
    echo "编译失败！请检查 oneAPI 路径和依赖库"
    exit 1
fi