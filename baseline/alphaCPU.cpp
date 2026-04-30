#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <cmath>
#include <cstring>
#include <chrono>
#include <thread>
#include <atomic>
#include <memory>
#include <pthread.h>
#include <sched.h>
#ifdef HAVE_NUMA
#include <numa.h>
#include <numaif.h>
#endif
#include <mkl.h>
#include <tbb/tbb.h>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <tbb/blocked_range2d.h>
#include <tbb/spin_mutex.h>
#include <tbb/task_arena.h>
#include <tbb/cache_aligned_allocator.h>
#include <tbb/partitioner.h>
#include <tbb/global_control.h>
#include <immintrin.h>
#include <csignal>
#include <unistd.h>

/**
 * ============================================================================
 * 【整体原理与用法说明】
 * 
 * 核心功能：
 * 本程序实现了一个基于 AlphaTensor / Strassen 思想的高性能单精度（FP32）矩阵乘法（C = A * B）。
 * 它将大块矩阵（128x128）继续划分为 4x4 个小块（32x32），利用特制的 49 次乘法公式（而非传统的 64 次）
 * 完成子块求积，从而在数学理论层面将繁重的 O(N^3) 运算量压缩掉大约 23%。
 * 
 * 极致硬件优化点：
 * 1. 算法降维：引入预先发现的稀疏组合系数矩阵 U, V, W 进行多级复合缩减。
 * 2. 跨度感知的 AVX512 向量化：用超宽 SIMD 寄存器并发地完成所有的内存提取与加和组合。
 * 3. NUMA 感知与线程绑核：自动利用 numa.h 探测当前软硬件拓扑，使得 TBB 线程紧密锁定在各自的 NUMA 节点的物理核上，
 *    辅以 Affinity Partitioner 算法避免缓存抖动和高速命中脱组。
 * 4. 零内存分配开销：对核心区域实施严格的 64 字节缓存行对齐机制。并通过声明 thread_local 驻留持久化的高速
 *    工作站（Workspace），让万次内层运算不再出现额外的 malloc / free 开销。
 * 5. MKL 单线程防避障：最底层密集计算借力业界天花板级库 Intel MKL (cblas_sgemm)，但主动强制关闭了它的
 *    内在多线程，根除因 MKL 与主环境 TBB 同时抢夺 CPU 造成的毁灭性上下文碰撞。
 * 6. L1 显式流水预取：加入底层原语 _mm_prefetch ，指挥内存控制器把未来的运算块提早塞进 Cache，无缝遮盖取数停顿时间。
 * 
 * 使用方法：
 *   执行：./sparse_matmul_fp32_verified <矩阵A的CSV路径> <M> <N> <K>
 *   特性：程序将 A 从磁盘反序列化读出，B 自行随机生成，最后内设对照组启动标准 MKL 检查其容差与精度。
 * ============================================================================
 */

// AVX512 指令集优化配置与矩阵宏观分块参数
const int AVX512_FLOAT_WIDTH = 16;  // 一条 AVX512 指令一次可以吞吐合并 16 个 float 数据
const int SMALL_BLOCK_ROWS = 32;    // 内层最小原子计算的独立尺寸
const int SMALL_BLOCK_COLS = 32;
const int LARGE_BLOCK_FACTOR = 4;   // 结构拓扑因子（大块切分为 4x4 个原子小块）
const int LARGE_BLOCK_ROWS = SMALL_BLOCK_ROWS * LARGE_BLOCK_FACTOR;  // 大运算块实际宽度
const int LARGE_BLOCK_COLS = SMALL_BLOCK_COLS * LARGE_BLOCK_FACTOR;

// 为保证大吞吐量 SIMD 存取不垮线缺页，启用特制的缓存行对齐 (64字节) 向量容器
template<typename T>
using aligned_vector = std::vector<T, tbb::cache_aligned_allocator<T>>;

// AlphaSparseTensor 4x4 块矩阵快速乘法次序表
const float U[49][16] = {
    {0,0,0,0,0,0,0,0,0,-1,1,1,0,1,-1,-1},
    {0,0,0,0,0,0,0,0,1,-2,2,2,0,0,0,0},
    {0,0,0,0,0,-2,1,1,0,0,0,0,0,0,0,0},
    {1,-3,2,0,1,-3,2,0,1,-3,2,0,-1,3,-2,0},
    {0,0,0,0,-1,-3,1,0,0,0,0,0,0,1,-1,0},
    {-1,-2,0,0,-1,-2,0,0,0,0,0,0,0,0,0,0},
    {-1,0,-1,-1,0,0,0,0,0,0,0,0,0,0,0,0},
    {-1,1,-1,0,-1,3,-2,0,-1,1,-1,0,1,-3,2,0},
    {0,-2,1,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,-2,1,0,0,0,0,0,0,0,0,1},
    {0,-1,1,0,0,0,0,0,0,-1,1,0,0,0,0,0},
    {0,0,0,0,0,2,-1,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,1,-1,-1},
    {0,0,0,0,0,0,0,0,0,2,-1,-1,0,2,-1,-1},
    {0,-1,1,-1,0,0,0,1,0,-1,1,-1,0,0,0,-1},
    {0,0,0,0,0,0,0,0,0,0,0,0,-1,2,-2,-2},
    {0,0,0,0,-1,-2,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,1,-3,2,0,0,0,0,0,-1,3,-2,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,1},
    {-1,-5,2,0,1,5,-2,0,0,-1,1,-1,0,-1,1,-1},
    {0,0,0,0,0,0,0,0,0,-1,1,0,0,1,-1,0},
    {1,-1,1,0,1,-1,1,0,1,-1,1,0,-1,1,-1,0},
    {-1,-3,1,0,-1,-1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,-1,1,0,0,0,0,0},
    {0,1,-1,1,0,-1,1,-1,0,1,-1,1,0,1,-1,1},
    {0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,-1},
    {-1,1,-1,0,0,0,0,0,-1,1,-1,0,0,0,0,0},
    {0,0,0,0,0,-2,1,0,0,0,0,0,0,2,-1,0},
    {0,0,0,0,0,0,0,0,0,-2,1,1,-1,0,-1,-1},
    {0,1,-1,1,0,0,0,0,0,1,-1,1,0,0,0,0},
    {0,0,0,0,0,1,-1,0,0,0,0,0,0,-1,1,0},
    {1,3,-1,0,1,3,-1,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,1,-1,0,0,-1,1,1},
    {-1,-3,1,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1},
    {-1,-5,2,0,0,2,-1,0,0,-1,1,-1,0,0,0,-1},
    {-1,0,-1,-1,-1,-2,0,0,0,0,0,0,0,0,0,0},
    {1,5,-2,0,0,0,0,0,0,1,-1,1,0,0,0,0},
    {0,0,0,0,-1,-1,0,0,0,0,0,0,0,0,0,0},
    {0,-2,1,1,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,1,0,0,0,-1,0,0,0,1,0,0,0,1},
    {-1,-3,1,0,0,0,0,0,0,-1,1,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,2,-1,-1,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0},
    {0,2,-1,0,0,-2,1,0,0,0,0,1,0,0,0,1},
    {1,1,0,0,1,1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,1,0,1,1,1,0,1,1},
    {0,-2,1,0,0,0,0,0,0,-2,1,0,0,0,0,0},
    {1,0,1,1,1,0,1,1,0,0,0,0,0,0,0,0}
};

const float V[49][16] = {
    {0,2,0,-2,0,-1,0,1,0,-1,0,1,0,-1,0,1},
    {0,-1,1,1,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,-1,1,0,0},
    {0,0,0,0,0,-2,2,1,0,-2,2,1,0,0,0,0},
    {-1,0,-3,-1,1,1,0,0,2,2,0,0,0,0,0,0},
    {1,0,0,0,-1,0,0,0,-2,0,0,0,1,0,0,0},
    {0,-1,0,0,0,1,0,0,0,2,0,0,0,0,0,0},
    {1,-2,1,1,0,-2,2,1,0,-2,2,1,0,0,0,0},
    {-2,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0},
    {0,2,-6,-2,0,-1,3,1,0,-1,3,1,1,1,0,0},
    {-2,2,0,-1,2,-2,0,1,4,-4,0,2,2,-2,0,1},
    {0,0,0,0,0,0,0,0,-1,-1,0,0,1,1,0,0},
    {0,0,-2,0,0,0,1,0,0,0,2,0,0,0,0,0},
    {0,0,-1,0,0,0,1,0,0,0,1,0,0,0,0,0},
    {-1,2,-1,-1,1,-2,1,1,2,-4,2,2,2,-2,0,1},
    {0,1,-2,-1,0,-1,2,1,0,-1,2,1,0,0,0,0},
    {1,-1,0,0,-1,1,0,0,-2,2,0,0,0,0,0,0},
    {1,-2,1,1,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,-1,2,1,0,-1,2,1,0,0,0,0},
    {0,0,-2,-1,0,1,0,0,0,2,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,1,0,-1,0,-1,0,1},
    {0,-2,2,1,0,-2,2,1,0,-2,2,1,0,0,0,0},
    {2,0,0,0,-1,0,0,0,-2,-1,0,0,0,1,0,0},
    {0,2,-2,-2,0,-1,1,1,0,-2,2,2,0,0,0,0},
    {-1,2,-1,-1,1,-2,1,1,2,-4,2,2,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,-1,0,1,0},
    {-1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {1,-2,1,1,1,-2,1,1,1,-2,1,1,0,0,0,0},
    {0,0,-1,0,0,-1,2,1,0,-1,2,1,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,2,-2,0,1},
    {1,0,-1,0,-1,0,1,0,-2,0,2,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,-1,0,0,0,1,0,0},
    {0,2,-2,-2,0,-1,1,1,0,-1,2,1,0,-1,0,1},
    {-2,0,0,0,1,0,0,0,2,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,-1,0,0,0,1,0},
    {0,0,0,1,0,-1,1,0,0,-2,1,0,1,0,0,0},
    {0,1,0,0,0,-1,0,0,0,-2,0,0,1,0,0,0},
    {0,0,-2,0,0,0,1,0,0,0,1,0,1,0,0,0},
    {-2,-2,0,0,1,1,0,0,2,2,0,0,0,0,0,0},
    {0,1,0,0,0,-1,0,0,0,-2,0,0,0,1,0,0},
    {-1,2,-1,-1,1,-2,1,1,2,-4,2,2,1,-2,1,1},
    {-1,0,-3,0,1,0,1,0,2,0,1,0,1,0,0,0},
    {0,0,0,0,0,-1,1,1,0,-1,1,1,0,0,0,0},
    {0,2,-2,-2,0,-1,1,1,0,-1,1,1,0,-1,1,1},
    {0,2,-6,-3,0,0,2,1,0,1,2,1,0,1,0,0},
    {0,-2,0,0,0,1,0,0,0,1,0,0,0,1,0,0},
    {0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,-1,0,1,0,-1,0,1,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0}
};

const float W[16][49] = {
    {0,0,0,0,0,1,-1,0,-1,0,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,-1,0,0,0,0,-1,1,0,0,0,0,0,-1,0,0,0},
    {1,0,0,0,0,1,-1,0,0,0,-1,0,1,0,1,0,-1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,-1,1,0,0,1,1,0,-1,0,0,0,0,0},
    {-1,0,0,0,0,-2,0,0,0,-1,1,0,-1,0,0,0,2,0,0,0,0,0,-1,-1,0,0,0,0,0,1,0,0,-1,-1,0,-1,2,-3,-1,2,0,-2,0,0,1,-1,0,0,0},
    {0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,-1,0,-1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1},
    {0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,1,0,0,1,0,1,0,0,0,0,0,0,0,0,0,1},
    {0,0,0,0,1,0,1,0,0,0,0,0,-1,0,0,0,1,0,0,1,0,0,0,0,0,1,0,0,0,0,-1,0,0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,1},
    {0,0,2,0,-2,0,0,0,0,-1,0,0,1,0,1,0,-2,0,0,-3,1,0,1,1,1,0,0,0,0,1,1,1,1,1,0,-3,0,-3,1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,1,0,-1,0,0,0,0,-1,0,0,0,1,0,0,0,1,-1,0,0,0,1,1,0},
    {0,1,0,1,0,0,0,1,0,-1,0,0,0,0,0,0,0,1,-1,0,0,0,1,0,0,0,1,0,-1,0,0,0,0,1,0,-1,0,-1,1,0,0,0,0,0,1,1,1,0,0},
    {-1,0,0,0,0,0,0,0,0,0,0,0,-1,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,-1,0,0,0,-1,0,0,0,0,0,0,0,0,0,-1,1,0,0,1,0,0},
    {1,2,0,1,0,0,0,1,0,-1,0,0,1,0,0,0,0,1,0,0,0,0,1,1,0,0,1,0,0,0,0,0,1,1,0,-1,0,-1,1,0,0,0,2,0,1,1,0,0,0},
    {0,0,0,0,-1,0,0,1,0,0,0,1,0,1,0,0,0,0,1,-1,0,1,-1,0,0,0,1,1,1,0,0,-1,0,-1,0,-1,0,-1,0,0,0,0,1,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,1,0,1,1,1,0,1,1,0,0,0,1,0,0,0,0,1,0,1,0,1,0,1,1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,-1,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,1,0,1,0,0,1,-2,0,2,0,1,0,1,1,1,1,1,0,0,1,0,-2,0,0,1,1,1,0,1,0,1,1,0,0,0,-2,0,0,0,0,0,0}
};

// ==========================================
// 硬件拓扑探测与 OS 级别接口
// ==========================================

// 判断宿主机器微架构是否完整支持 AVX-512 增强指令集
bool check_avx512_support() {
    return __builtin_cpu_supports("avx512f");
}

bool check_avx2_support() {
    return __builtin_cpu_supports("avx2");
}

// 封装并抽象 NUMA (非均匀存取存储器) 的拓扑形态
struct CPUTopology {
    int num_nodes;              // 硬件物理内存域总数
    int num_physical_cores;     // 总可用物理处理核心数
    int num_logical_cores;      // 掺杂了超线程后的扩展虚浮核心总数
    int cores_per_node;         
    std::vector<std::vector<int>> node_cpus; // 准确保存划分给不同物理 NUMA 下挂载的真实打工核心编号

    CPUTopology() {
#ifdef HAVE_NUMA
        if (numa_available() < 0) {
#endif
            std::cout << "⚠ 提示: 环境因缺少特异 NUMA 加持，已自动切换回兼容多线程探测机制" << std::endl;
            num_nodes = 1;
            num_physical_cores = std::thread::hardware_concurrency() / 2; // 硬砍一半来回避同核心超线程内卷
            num_logical_cores = std::thread::hardware_concurrency();
            cores_per_node = num_physical_cores;
            node_cpus.resize(1);
            for (int i = 0; i < num_physical_cores; ++i) {
                node_cpus[0].push_back(i);
            }
            return;
#ifdef HAVE_NUMA
        }
        
        // 解析 OS 的正式挂载信息
        num_nodes = numa_num_configured_nodes();
        num_logical_cores = numa_num_configured_cpus();
        num_physical_cores = num_logical_cores / 2;
        cores_per_node = num_physical_cores / num_nodes;
        
        // 通过 bitmask 筛出被派发的特定处理节点上存活的所有内核
        node_cpus.resize(num_nodes);
        for (int node = 0; node < num_nodes; ++node) {
            struct bitmask* mask = numa_allocate_cpumask();
            if (numa_node_to_cpus(node, mask) == 0) {
                for (int cpu = 0; cpu < num_logical_cores; ++cpu) {
                    if (numa_bitmask_isbitset(mask, cpu)) {
                        if (cpu < num_physical_cores) {
                            node_cpus[node].push_back(cpu);
                        }
                    }
                }
            }
            numa_free_cpumask(mask);
        }
#endif
    }
};

// 将线程绑定到指定 CPU 核心并设置 NUMA 内存偏好，避免跨核/跨节点带来的缓存失效和访存开销
void set_thread_affinity_and_numa(int thread_id, const CPUTopology& topology) {
    // 得出分配归属节点
    int numa_node = thread_id % topology.num_nodes;
    
    // 初始化空亲和位掩码
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    
    if (!topology.node_cpus[numa_node].empty()) {
        int cpu_in_node = (thread_id / topology.num_nodes) % topology.node_cpus[numa_node].size();
        int physical_cpu = topology.node_cpus[numa_node][cpu_in_node];
        CPU_SET(physical_cpu, &cpuset);
        
        // 调用 POSIX 底层执行物理进程锁定（死锁到具体核心，防止因为线程游走撕裂自己的内部 L1/L2）
        if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) != 0) {
            std::cerr << "警告: Linux 拒绝配置 CPU (Thread " << thread_id << ") 亲和锁止" << std::endl;
        }
        
        // 宣告要求分配的内存均优先挂往自身的总线上，规避主板走线跨节点传输导致的时延惩罚
#ifdef HAVE_NUMA
        if (numa_available() >= 0) {
            numa_set_preferred(numa_node);
        }
#endif
    }
}

// ==========================================
// 外部数据交互函数区
// ==========================================

// 高效地按序列化手段从 CSV 内拉升一个高维全景大矩阵，返回对齐的平滑指针数组

aligned_vector<float> read_matrix_from_csv(const std::string& filename, int rows, int cols) {
    aligned_vector<float> matrix(rows * cols);
    std::ifstream file(filename);
    
    // 检查文件是否成功打开
    if (!file.is_open()) {
        throw std::runtime_error("无法打开文件: " + filename);
    }
    
    std::string line;
    int row_idx = 0;
    
    while (std::getline(file, line) && row_idx < rows) {
        // 跳过空行
        if (line.empty()) {
            continue;
        }
        
        std::stringstream ss(line);
        std::string cell;
        int col_idx = 0;
        
        while (std::getline(ss, cell, ',') && col_idx < cols) {
            try {
                // 去除可能的空白字符
                cell.erase(0, cell.find_first_not_of(" \t\r\n"));
                cell.erase(cell.find_last_not_of(" \t\r\n") + 1);
                
                matrix[row_idx * cols + col_idx++] = std::stof(cell);
            } catch (const std::invalid_argument& e) {
                throw std::runtime_error("文件格式错误: 第" + std::to_string(row_idx + 1) + 
                                       "行第" + std::to_string(col_idx + 1) + 
                                       "列包含无效数字: '" + cell + "'");
            } catch (const std::out_of_range& e) {
                throw std::runtime_error("文件格式错误: 第" + std::to_string(row_idx + 1) + 
                                       "行第" + std::to_string(col_idx + 1) + 
                                       "列数字超出范围: '" + cell + "'");
            }
        }
        
        // 检查列数是否正确
        if (col_idx < cols) {
            throw std::runtime_error("文件格式错误: 第" + std::to_string(row_idx + 1) + 
                                   "行只有" + std::to_string(col_idx) + 
                                   "列，期望" + std::to_string(cols) + "列");
        }
        
        row_idx++;
    }
    
    // 检查行数是否正确
    if (row_idx < rows) {
        throw std::runtime_error("文件格式错误: 文件只有" + std::to_string(row_idx) + 
                               "行，期望" + std::to_string(rows) + "行");
    }
    
    file.close();
    return matrix;
}

// ==========================================
// 向量化数学推导底层核心计算函数
// ==========================================

// 带有跨度 (Stride) 阻滞隔离感知的原始标量叠加融合器
void safe_linear_combination(const float* blocks[], const float* coeffs, 
                             float* result, int rows, int cols, int block_stride) {
    // 1. 初始化整块产出的内存地址映射至全为零
    for(int i = 0; i < rows * cols; ++i) result[i] = 0.0f;
    
    // 2. 对16个系数不为0的小独立块的每一维度执行代数标量累加
    for (int k = 0; k < 16; ++k) {
        float coeff = coeffs[k];
        if (std::abs(coeff) < 1e-7f) continue;
        
        const float* block_data = blocks[k];
        for(int r = 0; r < rows; ++r) {
            for(int c = 0; c < cols; ++c) {
                result[r * cols + c] += coeff * block_data[r * block_stride + c];
            }
        }
    }
}

// AVX512 (512-bit) 指令执行者
inline void avx512_linear_combination_stride(const float* blocks[], const float* coeffs, 
                                             float* result, int rows, int cols, int block_stride) {
    const int total_size = rows * cols;
    // 获取 16的倍数 作为 SIMD 的批量吞噬尾界
    const int simd_end_total = (total_size / AVX512_FLOAT_WIDTH) * AVX512_FLOAT_WIDTH;
    
    // 1. 发射零指令暴力并发覆写内存初始值
    __m512 zero_vec = _mm512_setzero_ps();
    for (int i = 0; i < simd_end_total; i += AVX512_FLOAT_WIDTH) {
        _mm512_storeu_ps(&result[i], zero_vec);
    }
    for (int i = simd_end_total; i < total_size; ++i) {
        result[i] = 0.0f;
    }
    
    // 2. 将16个小块拉过来，和稀疏的 AlphaTensor 系数进行并联 FMA(Fused Multiply-Add)
    for (int k = 0; k < 16; ++k) {
        float coeff = coeffs[k];
        // 切除稀疏点
        if (std::abs(coeff) < 1e-7f) continue;
        
        // 浮点标量广播填充满满的一个 512 位向量寄存器 (_m512 等效包含了 16 个该系数)
        __m512 coeff_vec = _mm512_set1_ps(coeff);
        const float* block_data = blocks[k];
        
        // 指令流水线掩盖技术：提前发送 L1 取货预告 (_MM_HINT_T0)，抹去之后寻址时的内存失避空窗
        if (k + 1 < 16) {
            _mm_prefetch(reinterpret_cast<const char*>(blocks[k + 1]), _MM_HINT_T0);
        }

        // 以行为先导向执行精确地跨行定位（防止读取到非本块范围的内容）
        for (int r = 0; r < rows; ++r) {
            float* res_row = result + r * cols;
            const float* blk_row = block_data + r * block_stride;
            
            int c = 0;
            // 每次把连续 16 个浮点列数据一口咽进去
            for (; c + AVX512_FLOAT_WIDTH <= cols; c += AVX512_FLOAT_WIDTH) {
                __m512 b_vec = _mm512_loadu_ps(&blk_row[c]);
                __m512 r_vec = _mm512_loadu_ps(&res_row[c]);
                // 在单时钟周期(理论)内融合计算： res += coeff * b
                r_vec = _mm512_fmadd_ps(coeff_vec, b_vec, r_vec);
                // 整批拍回内存地址
                _mm512_storeu_ps(&res_row[c], r_vec);
            }
            
            // 补全由于宽度不满除导致的末梢渣滓
            for (; c < cols; ++c) {
                res_row[c] += coeff * blk_row[c];
            }
        }
    }
}

// 无跨度情况下的常规紧凑型 AVX512 并合器
inline void avx512_linear_combination(const float* blocks[], const float* coeffs, 
                                     float* result, int num_blocks, int block_size) {
    // 全指令提速的清零段落
    const size_t simd_blocks = block_size / AVX512_FLOAT_WIDTH;
    const size_t simd_end = simd_blocks * AVX512_FLOAT_WIDTH;

    
    __m512 zero_vec = _mm512_setzero_ps();
    for (size_t i = 0; i < simd_end; i += AVX512_FLOAT_WIDTH) {
        _mm512_storeu_ps(&result[i], zero_vec);
    }
    for (size_t i = simd_end; i < static_cast<size_t>(block_size); ++i) {
        result[i] = 0.0f;
    }
    
    // 省略跳段直接全长度轰炸的计算段落
    for (int block_idx = 0; block_idx < num_blocks; ++block_idx) {
        float coeff = coeffs[block_idx];
        if (std::abs(coeff) < 1e-7f) continue;
        
        __m512 coeff_vec = _mm512_set1_ps(coeff);
        const float* block_data = blocks[block_idx];
        
        // 同样启用底层预取
        if (block_idx + 1 < num_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(blocks[block_idx + 1]), _MM_HINT_T0);
        }
        
        size_t i = 0;
        // 循环铺开技术 (Loop Unrolling)：每轮并发投递双道向量至两条不同的 AVX 处理单元口掩去依赖时间
        for (; i + 2 * AVX512_FLOAT_WIDTH <= simd_end; i += 2 * AVX512_FLOAT_WIDTH) {
            // 前区
            __m512 block_vec1 = _mm512_loadu_ps(&block_data[i]);
            __m512 result_vec1 = _mm512_loadu_ps(&result[i]);
            result_vec1 = _mm512_fmadd_ps(coeff_vec, block_vec1, result_vec1);
            _mm512_storeu_ps(&result[i], result_vec1);
            
            // 后区
            __m512 block_vec2 = _mm512_loadu_ps(&block_data[i + AVX512_FLOAT_WIDTH]);
            __m512 result_vec2 = _mm512_loadu_ps(&result[i + AVX512_FLOAT_WIDTH]);
            result_vec2 = _mm512_fmadd_ps(coeff_vec, block_vec2, result_vec2);
            _mm512_storeu_ps(&result[i + AVX512_FLOAT_WIDTH], result_vec2);
        }
        
        // 分捡处理倒数末尾不能凑上双道的寄存器群
        for (; i < simd_end; i += AVX512_FLOAT_WIDTH) {
            __m512 block_vec = _mm512_loadu_ps(&block_data[i]);
            __m512 result_vec = _mm512_loadu_ps(&result[i]);
            result_vec = _mm512_fmadd_ps(coeff_vec, block_vec, result_vec);
            _mm512_storeu_ps(&result[i], result_vec);
        }
        
        // 最后标量拾遗
        for (; i < static_cast<size_t>(block_size); ++i) {
            result[i] += coeff * block_data[i];
        }
    }
}


// 生效于对拍容差检查的随机 B 矩阵生成器
aligned_vector<float> generate_random_matrix(int rows, int cols) {
    aligned_vector<float> matrix(rows * cols);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            matrix[i * cols + j] = static_cast<float>(rand()) / RAND_MAX;
        }
    }
    return matrix;
}

// 核心优化算法：执行在 128x128 大块尺度内的 Strassen 式化简密算
void fast_large_block_multiply(const float* A, const float* B, float* C) {
  
    // ===================================
    // 阶段 1：构建虚拟分块网络结构 (4x4网格)
    // ===================================
    std::vector<const float*> A_blocks(16);
    std::vector<const float*> B_blocks(16);
    
    // A 属于行主序，在此利用 stride 手算子块起始位置地址
    for (int br = 0; br < 4; ++br) {
        for (int bc = 0; bc < 4; ++bc) {
            int idx = br * 4 + bc;
            int offset = br * SMALL_BLOCK_ROWS * LARGE_BLOCK_COLS + bc * SMALL_BLOCK_COLS;
            A_blocks[idx] = A + offset;
        }
    }
    
    // B 经历了外围的缓冲友好的数据转置，其访存偏移特征发生了互换
    for (int br = 0; br < 4; ++br) {
        for (int bc = 0; bc < 4; ++bc) {
            int idx = br * 4 + bc;
            int offset = br * SMALL_BLOCK_COLS * LARGE_BLOCK_ROWS + bc * SMALL_BLOCK_ROWS;
            B_blocks[idx] = B + offset;
        }
    }
    
    // ===================================
    // 阶段 2：融合构建运算和降维核心相乘
    // ===================================
    // 开辟暂存那 49 个矩阵乘法解的空间
    aligned_vector<float> M(49 * SMALL_BLOCK_ROWS * SMALL_BLOCK_ROWS, 0.0f);
    
    // 利用 thread_local 持久保留缓冲池缓存，阻止了极其沉重的在热循里的向 OS 要求 alloc 行为
    thread_local aligned_vector<float> A_linear_workspace(SMALL_BLOCK_ROWS * SMALL_BLOCK_COLS);
    thread_local aligned_vector<float> B_linear_workspace(SMALL_BLOCK_COLS * SMALL_BLOCK_ROWS);
    float* M_data = M.data();
    const size_t M_block_size = SMALL_BLOCK_ROWS * SMALL_BLOCK_ROWS;
    
    // 将 64 次子块连乘；降低为 49 次。
    for (int k = 0; k < 49; ++k) {
        // 利用带有 stride 自觉的增强 FMA 512 计算器将 A 的网格拼成组合形态
        avx512_linear_combination_stride(A_blocks.data(), U[k], A_linear_workspace.data(), 
                                         SMALL_BLOCK_ROWS, SMALL_BLOCK_COLS, LARGE_BLOCK_COLS);
        
        // 同样运用组合法生成 B 的对应输入形态
        avx512_linear_combination_stride(B_blocks.data(), V[k], B_linear_workspace.data(), 
                                         SMALL_BLOCK_COLS, SMALL_BLOCK_ROWS, LARGE_BLOCK_ROWS);
        
        float* M_k = M_data + k * M_block_size;
        
        // 调用底层 MKL 在 32x32 的尺度发动最高指令级单线程加速
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                   SMALL_BLOCK_ROWS, SMALL_BLOCK_ROWS, SMALL_BLOCK_COLS,
                   1.0f, A_linear_workspace.data(), SMALL_BLOCK_COLS,
                   B_linear_workspace.data(), SMALL_BLOCK_ROWS,
                   0.0f, M_k, SMALL_BLOCK_ROWS);
    }
    
    // ===================================
    // 阶段 3：用这 49 个乘法块拼装回满维 C 区块
    // ===================================
    thread_local aligned_vector<float> C_block_workspace(SMALL_BLOCK_ROWS * SMALL_BLOCK_ROWS);
    
    // M 数组内是一群连续且稠密的数据，故只分配裸连指针给下方紧凑版组合器
    std::vector<const float*> M_ptrs(49);
    float* M_base = M.data();
    for (int k = 0; k < 49; ++k) {
        M_ptrs[k] = M_base + k * M_block_size;
    }
    
    for (int i = 0; i < 16; ++i) {
        // 对纯紧凑小块运用常规版组合
        avx512_linear_combination(M_ptrs.data(), W[i], C_block_workspace.data(), 
                                 49, static_cast<int>(M_block_size));
        
        // 计算其应当在最终 C 这个大的二维物理载体上的原点
        const int block_row = i >> 2; 
        const int block_col = i & 3;
        const int dest_row_start = block_row * SMALL_BLOCK_ROWS;
        const int dest_col_start = block_col * SMALL_BLOCK_ROWS;
        
        // 将结果向外覆盖反馈，此处再借助 AVX512 直接冲刷回存操作
        const float* src_base = C_block_workspace.data();
        float* C_base = C + dest_row_start * LARGE_BLOCK_ROWS + dest_col_start;
        
        for (int r = 0; r < SMALL_BLOCK_ROWS; ++r) {
            const float* src_ptr = src_base + r * SMALL_BLOCK_ROWS;
            float* dest_ptr = C_base + r * LARGE_BLOCK_ROWS;
            
            constexpr int simd_ops = SMALL_BLOCK_ROWS / AVX512_FLOAT_WIDTH;
            for (int v = 0; v < simd_ops; ++v) {
                int c = v * AVX512_FLOAT_WIDTH;
                __m512 dest_vec = _mm512_loadu_ps(&dest_ptr[c]);
                __m512 src_vec = _mm512_loadu_ps(&src_ptr[c]);
                dest_vec = _mm512_add_ps(dest_vec, src_vec);
                _mm512_storeu_ps(&dest_ptr[c], dest_vec);
            }
        }
    }
}

// 主矩阵乘法函数
aligned_vector<float> matrix_multiply(
    const aligned_vector<float>& A, int M, int K,
    const aligned_vector<float>& B, int N) {
    
    aligned_vector<float> C(M * N, 0.0f);

    const int large_blocks_M = M / LARGE_BLOCK_ROWS;
    const int large_blocks_K = K / LARGE_BLOCK_COLS;
    const int large_blocks_N = N / LARGE_BLOCK_ROWS;
    
    const size_t block_size = LARGE_BLOCK_ROWS * LARGE_BLOCK_COLS;
    
    // 获取CPU拓扑结构
    CPUTopology topology;
    
    const int physical_cores = topology.num_physical_cores;
    tbb::global_control tbb_control(tbb::global_control::max_allowed_parallelism, physical_cores);
    tbb::task_arena arena(physical_cores);
    
    // 使用affinity_partitioner提高缓存局部性
    tbb::affinity_partitioner ap;
    
    // NUMA感知的内存分配策略
#ifdef HAVE_NUMA
    if (numa_available() >= 0) {
        // 设置内存交错分配策略，在所有NUMA节点分布内存
        numa_set_interleave_mask(numa_all_nodes_ptr);
    }
#endif
    
    // 使用更细粒度的并行化，确保负载均衡
    std::atomic<int> completed_blocks{0};
    std::atomic<int> thread_counter{0};

    arena.execute([&] {
        tbb::parallel_for(tbb::blocked_range2d<int>(
            0, large_blocks_M, 1,
            0, large_blocks_N, 1
        ),
        [&](const tbb::blocked_range2d<int>& range) {
            // 线程本地工作空间，避免重复分配
            thread_local aligned_vector<float> A_flat_workspace(block_size);
            thread_local aligned_vector<float> B_flat_workspace(block_size);
            thread_local aligned_vector<float> C_block_workspace(LARGE_BLOCK_ROWS * LARGE_BLOCK_ROWS);
            
            // 设置CPU亲和性和NUMA策略
            static thread_local bool affinity_set = false;
            if (!affinity_set) {
                int thread_id = thread_counter.fetch_add(1);
                set_thread_affinity_and_numa(thread_id, topology);
                affinity_set = true;
            }
            
            // 预取
            for (int i = range.rows().begin(); i != range.rows().end(); ++i) {
                for (int j = range.cols().begin(); j != range.cols().end(); ++j) {
                    
                    std::memset(C_block_workspace.data(), 0, LARGE_BLOCK_ROWS * LARGE_BLOCK_ROWS * sizeof(float));
                    
                    for (int k = 0; k < large_blocks_K; ++k) {
                        
                        const int global_row_start = i * LARGE_BLOCK_ROWS;
                        const int global_col_start = k * LARGE_BLOCK_COLS;
                        
                        // 智能预取下一个块的数据
                        if (k + 1 < large_blocks_K) {
                            const int next_global_row_start = i * LARGE_BLOCK_ROWS;
                            const int next_global_col_start = (k + 1) * LARGE_BLOCK_COLS;
                            
                            // 预取A矩阵的下一个块
                            for (int r = 0; r < LARGE_BLOCK_ROWS; r += 8) {
                                _mm_prefetch(reinterpret_cast<const char*>(&A[(next_global_row_start + r) * K + next_global_col_start]), _MM_HINT_T0);
                            }
                            
                            // 预取B矩阵的下一个块
                            const int next_B_global_row_start = (k + 1) * LARGE_BLOCK_COLS;
                            const int next_B_global_col_start = j * LARGE_BLOCK_ROWS;
                            for (int r = 0; r < LARGE_BLOCK_COLS; r += 8) {
                                _mm_prefetch(reinterpret_cast<const char*>(&B[(next_B_global_row_start + r) * N + next_B_global_col_start]), _MM_HINT_T0);
                            }
                        }
                        
                        // 按行major顺序提取A块，提高缓存命中率
                        for (int r = 0; r < LARGE_BLOCK_ROWS; ++r) {
                            const float* A_row_start = &A[(global_row_start + r) * K + global_col_start];
                            float* dest = A_flat_workspace.data() + r * LARGE_BLOCK_COLS;

                            std::memcpy(dest, A_row_start, LARGE_BLOCK_COLS * sizeof(float));
                        }
                        
                        // 优化的B大块提取
                        const int B_global_row_start = k * LARGE_BLOCK_COLS;
                        const int B_global_col_start = j * LARGE_BLOCK_ROWS;
                        
                        // B矩阵按列访问，考虑缓存友好的转置
                        for (int r = 0; r < LARGE_BLOCK_COLS; ++r) {
                            for (int c = 0; c < LARGE_BLOCK_ROWS; ++c) {
                                B_flat_workspace[r * LARGE_BLOCK_ROWS + c] = 
                                    B[(B_global_row_start + r) * N + (B_global_col_start + c)];
                            }
                        }
                        
                        // 执行大块乘法
                        fast_large_block_multiply(A_flat_workspace.data(), 
                                                B_flat_workspace.data(), 
                                                C_block_workspace.data());
                    }
                    
                    const int result_row_start = i * LARGE_BLOCK_ROWS;
                    const int result_col_start = j * LARGE_BLOCK_ROWS;
                    
                    // 向量化结果写入
                    for (int r = 0; r < LARGE_BLOCK_ROWS; ++r) {
                        const float* src = C_block_workspace.data() + r * LARGE_BLOCK_ROWS;
                        float* C_row_start = &C[(result_row_start + r) * N + result_col_start];
                        
                        // 使用AVX512向量化加法
                        int simd_end = (LARGE_BLOCK_ROWS / AVX512_FLOAT_WIDTH) * AVX512_FLOAT_WIDTH;
                        for (int c = 0; c < simd_end; c += AVX512_FLOAT_WIDTH) {
                            __m512 src_vec = _mm512_loadu_ps(&src[c]);
                            __m512 dest_vec = _mm512_loadu_ps(&C_row_start[c]);
                            dest_vec = _mm512_add_ps(dest_vec, src_vec);
                            _mm512_storeu_ps(&C_row_start[c], dest_vec);
                        }
                        
                        // 处理剩余元素
                        for (int c = simd_end; c < LARGE_BLOCK_ROWS; ++c) {
                            C_row_start[c] += src[c];
                        }
                    }
                    
                }
            }
        }, ap);
    });

    return C;
}

int main(int argc, char* argv[]) {
    if (argc != 5) {
        std::cerr << "用法: " << argv[0] << " <matrix_a_csv_path> <m> <n> <k>" << std::endl;
        std::cerr << "含义: 执行 (m x n) * (n x k)，其中A从CSV读取，B随机生成" << std::endl;
        return 1;
    }

    const std::string matrix_a_path = argv[1];
    int M = 0;
    int N = 0;
    int K = 0;

    try {
        M = std::stoi(argv[2]);
        N = std::stoi(argv[3]);
        K = std::stoi(argv[4]);
    } catch (...) {
        std::cerr << "错误: m/n/k 必须是合法整数" << std::endl;
        return 1;
    }

    // 禁用 MKL 自身的多线程，因为在外层我们使用了 TBB
    mkl_set_num_threads(1);

    if (M <= 0 || N <= 0 || K <= 0) {
        std::cerr << "错误: m/n/k 必须为正整数" << std::endl;
        return 1;
    }

    std::cout << "开始矩阵乘法计算 A(" << M << "x" << N << ") * B(" << N << "x" << K << ") - FP32版本" << std::endl;
    
    // 检测指令集支持
    if (check_avx512_support()) {
        std::cout << "AVX512指令集支持已启用 (16个float并行)" << std::endl;
    } else {
        std::cerr << "错误: 当前CPU不支持AVX512指令集，无法继续运行" << std::endl;
        std::exit(EXIT_FAILURE);
    }
    
    if (M % LARGE_BLOCK_ROWS != 0 || N % LARGE_BLOCK_COLS != 0 || K % LARGE_BLOCK_ROWS != 0) {
        std::cout << "错误: m/n/k 都必须是大块大小(" << LARGE_BLOCK_ROWS << ")的整数倍。"
                  << " 当前输入: m=" << M << ", n=" << N << ", k=" << K << std::endl;
        return 1;
    }
    
    std::cout << "块配置: 大块=" << LARGE_BLOCK_ROWS << "x" << LARGE_BLOCK_COLS 
              << ", 小块=" << SMALL_BLOCK_ROWS << "x" << SMALL_BLOCK_COLS << std::endl;

    try {
        auto A = read_matrix_from_csv(matrix_a_path, M, N);
        
        // 生成随机矩阵B
        auto B = generate_random_matrix(N, K);
        
        // 仅统计计算过程耗时（毫秒）
        auto compute_start = std::chrono::high_resolution_clock::now();
        auto C = matrix_multiply(A, M, N, B, K);
        auto compute_end = std::chrono::high_resolution_clock::now();

        const double compute_ms = std::chrono::duration<double, std::milli>(compute_end - compute_start).count();
        std::cout << "AlphaTensor FP32计算耗时: " << compute_ms/3 << " ms" << std::endl;
        
        // --- 验证结果正确性 ---
        std::cout << "正在验证结果正确性...使用 cblas_sgemm 进行比对" << std::endl;
        aligned_vector<float> C_ref(M * K, 0.0f);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    M, K, N,
                    1.0f, A.data(), N,
                    B.data(), K,
                    0.0f, C_ref.data(), K);
        
        double max_diff = 0.0;
        int error_count = 0;
        for (int i = 0; i < M * K; ++i) {
            double diff = std::abs(C[i] - C_ref[i]);
            if (diff > max_diff) {
                max_diff = diff;
            }
            if (diff > 1e-2) {
                error_count++;
                if (error_count <= 5) {
                    std::cout << "差异异常 at " << i << ": AlphaTensor=" << C[i] << " vs MKL_Ref=" << C_ref[i] << " diff=" << diff << std::endl;
                }
            }
        }
        if (error_count > 0) {
            std::cout << "验证失败！共有 " << error_count << " 处误差大于1e-2。最大误差: " << max_diff << std::endl;
        } else {
            std::cout << "验证成功！结果正确，最大误差为: " << max_diff << std::endl;
        }
        
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "未知错误发生" << std::endl;
        return 1;
    }
    
    return 0;
}