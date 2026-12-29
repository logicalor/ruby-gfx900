// Compare the engine's packed full and split projections with a double
// reference read directly from an F16 adapter. No model weights on the GPU.
#include "adapter.h"
#include "fit.h"
#include "gemm.h"
#include "lora_pack.h"
#include "tsplit_cut.h"
#include <cmath>
#include <cstdio>
#include <random>

using namespace g9;

static void evaluate(const PackedLora & p, const float * x, float * y, int rows, bool cpu, Gemm * gemm) {
    if (cpu) {
        for (int t = 0; t < rows; ++t) {
            std::vector<double> z(p.r);
            for (int r = 0; r < p.r; ++r)
                for (int k = 0; k < p.K; ++k) z[r] += double(ggml_fp16_to_fp32(p.A[r*p.K+k])) * x[t*p.K+k];
            for (int n = 0; n < p.N; ++n) {
                double delta = 0;
                for (int r = 0; r < p.r; ++r) delta += z[r] * ggml_fp16_to_fp32(p.B4[(r/4*p.N+n)*4+r%4]);
                y[t*p.N+n] += p.s * delta;
            }
        }
        return;
    }
    DevBuf A(p.A.size()*2), B(p.B4.size()*2), X(rows*p.K*4), Y(rows*p.N*4), ax(rows*p.r*4);
    G9_CK(hipMemcpy(A.p, p.A.data(), A.n, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(B.p, p.B4.data(), B.n, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(X.p, x, X.n, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(Y.p, y, Y.n, hipMemcpyHostToDevice));
    LowRankMul m{};
    m.n = 1; m.K = p.K; m.N[0] = p.N; m.s[0] = p.s; m.r0[1] = p.r; m.g0[1] = (p.N+255)/256;
    m.A[0] = A.p; m.B[0] = B.p; m.y[0] = Y.as<float>();
    if (gemm) gemm->low_rank(m, X.as<float>(), rows);
    else low_rank_mv(m, X.as<float>(), ax.as<float>(), rows, nullptr);
    G9_CK(hipMemcpy(y, Y.p, Y.n, hipMemcpyDeviceToHost));
}

int main(int argc, char ** argv) try {
    const bool cpu = argc == 4 && std::string(argv[3]) == "--cpu";
    if (argc != 3 && !cpu) throw std::runtime_error("usage: g9-lora-test MODEL.gguf ADAPTER-F16.gguf [--cpu]");
    setenv("G9_RSPLIT", "0,1", 1);
    GGUFFile base, a;
    base.open(argv[1]); a.open(argv[2]);
    const auto c = load_config(base).qwen;
    const auto fit = [&] {
        return fit_qwen_cards(base, c, false, false, 0, "", 4, 2, [](int, FitPlan &) {});
    };
    const std::vector<AdapterSpec> specs = {{argv[2], 1}};
    const auto before = fit();
    adapter_stack_plan(base, specs);
    const auto planned = fit();
    apply_adapter_stack(base, specs);
    const auto loaded = fit();
    if (base.low_rank.empty() || base.replaced() || loaded.c.size() != 2) throw std::runtime_error("expected unmerged Qwen4");
    const bool ko = !getenv("G9_RS_KO") || atoi(getenv("G9_RS_KO")) != 0;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> random(-1, 1);
    std::unique_ptr<Gemm> gemm;
    if (!cpu) gemm = std::make_unique<Gemm>(nullptr);
    constexpr int rows = 5;
    double worst = 0;
    size_t resident[2] = {};
    for (const auto & [name, terms] : base.low_rank) {
        const auto & t = base.at(name), & u = a.at(name+".lora_a"), & v = a.at(name+".lora_b");
        if (u.type != GGML_TYPE_F16 || v.type != GGML_TYPE_F16 || terms.size() != 1)
            throw std::runtime_error("expected one F16 adapter");
        const int K = u.ne[0], N = v.ne[1], R = u.ne[1];
        const auto * A = (const uint16_t *) a.data(u), * B = (const uint16_t *) a.data(v);
        const double alpha = a.get_f("adapter.lora.alpha", 0), scale = alpha ? alpha / R : 1;
        std::vector<float> x(rows*K), y(rows*N);
        for (float & f : x) f = random(rng);
        for (float & f : y) f = random(rng);
        std::vector<double> ref(y.begin(), y.end());
        for (int i = 0; i < rows; ++i)
            for (int r = 0; r < R; ++r) {
                double z = 0;
                for (int k = 0; k < K; ++k) z += double(ggml_fp16_to_fp32(A[r*K+k])) * x[i*K+k];
                for (int n = 0; n < N; ++n) ref[i*N+n] += scale * z * ggml_fp16_to_fp32(B[n*R+r]);
            }
        const auto cut = ts_slice(c, t);
        const bool output = name.find(".attn_output.") != std::string::npos;
        if (cut.dim != (output ? 0 : 1)) throw std::runtime_error("unexpected cut: " + name);
        const auto full = pack_lora(terms[0], t, {}, 0, 1);
        for (int pass = 0; pass < (cpu ? 1 : 2); ++pass) {
            Gemm * g = pass ? gemm.get() : nullptr;
            auto whole = y;
            evaluate(full, x.data(), whole.data(), rows, cpu, g);
            std::vector<float> split(rows*N);
            for (int rank = 0; rank < 2; ++rank) {
                const auto p = pack_lora(terms[0], t, cut, rank, 2);
                const auto & m = output && !ko ? full : p;
                if (!pass) resident[rank] += 2 * (m.A.size() + m.B4.size());
                std::vector<float> in(rows*p.K), out(rows*p.N);
                for (int i = 0; i < rows; ++i) {
                    std::copy_n(x.data()+i*K+rank*(K-p.K), p.K, in.data()+i*p.K);
                    if (!output || !rank) std::copy_n(y.data()+i*N+rank*(N-p.N), p.N, out.data()+i*p.N);
                }
                evaluate(p, in.data(), out.data(), rows, cpu, g);
                for (int i = 0; i < rows; ++i)
                    for (int j = 0; j < p.N; ++j) split[i*N+rank*(N-p.N)+j] += out[i*p.N+j];
            }
            for (int i = 0; i < rows*N; ++i) for (float got : {whole[i], split[i]}) {
                const double err = std::abs(got - ref[i]) / (1 + std::abs(ref[i]));
                if (!(err < 1e-5)) throw std::runtime_error(name + " mismatch at " + std::to_string(i));
                worst = std::max(worst, err);
            }
        }
    }
    for (int rank = 0; rank < 2; ++rank) {
        const size_t bytes = planned.c[rank].p.weights - before.c[rank].p.weights;
        if (planned.c[rank].p.weights != loaded.c[rank].p.weights || bytes < resident[rank] + (8u << 20))
            throw std::runtime_error("planned/loaded bytes disagree");
        printf("rank %d: %zu resident, %zu planned including scratch\n", rank, resident[rank], bytes);
    }
    printf("%zu projections, %s full and two halves vs double, worst scaled error %.3g\n",
           base.low_rank.size(), cpu ? "CPU" : "HIP matvec/GEMM", worst);
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "g9-lora-test: %s\n", e.what());
    return 1;
}
