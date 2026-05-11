#pragma once
#include <omp.h>

inline int get_num_threads() {
    return omp_get_max_threads();
}

template<typename Func>
void parallel_for_2d(int m_begin, int m_end, int n_begin, int n_end, Func&& f) {
    #pragma omp parallel for collapse(2) schedule(static,1)
    for (int i = m_begin; i < m_end; ++i) {
        for (int j = n_begin; j < n_end; ++j) {
            f(i, j);
        }
    }
}
