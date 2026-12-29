// Host placement for the projection evaluator (gemm.h). Both A and the
// transposed B have rank rows; a base row cut becomes a column cut on B.
#pragma once
#include "cards.h"
#include "gguf_file.h"

namespace g9 {

struct PackedLora {
    int K, N, r;
    float s;
    std::vector<uint16_t> A, B4;
};

inline PackedLora pack_lora(const LowRank & l, const TensorInfo & t, const TensorSlice & c, int rank, int cards) {
    auto keep = [&](const std::vector<uint16_t> & v, int64_t width, int dim) {
        if (c.dim != dim) return v;
        const auto part = slice_part(c, t.ne, ggml_blck_size(t.type), rank, cards, t.name);
        const int64_t ne[] = {width, l.r, 1, 1};
        std::vector<uint16_t> out(v.size() / part.parts);
        slice_copy({0, c.chunk}, part, ne, 1, sizeof(uint16_t), (const uint8_t *) v.data(), (uint8_t *) out.data());
        return out;
    };
    auto A = keep(l.A, l.K, 0);
    const auto B = keep(l.B, l.N, 1);
    const int K = (int) (A.size() / l.r), N = (int) (B.size() / l.r), r4 = (int) ((l.r + 3) / 4 * 4);
    if (K % 4) throw std::runtime_error("adapter: row length not a multiple of 4 in " + t.name);
    A.resize((size_t) r4 * K, 0);
    std::vector<uint16_t> B4((size_t) r4 * N, 0);
    for (int64_t i = 0; i < l.r; ++i)
        for (int n = 0; n < N; ++n) B4[(size_t) ((i / 4 * N + n) * 4 + i % 4)] = B[(size_t) (i * N + n)];
    return {K, N, r4, l.s, std::move(A), std::move(B4)};
}

} // namespace g9
