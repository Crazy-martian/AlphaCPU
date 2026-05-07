#include <iostream>
#include <immintrin.h>

int main() {
    __m512 test = _mm512_set1_ps(1.0f);
    float out[16];
    _mm512_storeu_ps(out, test);
    std::cout << "AVX-512 stub OK, sum=" << out[0] * 16 << std::endl;
    return 0;
}
