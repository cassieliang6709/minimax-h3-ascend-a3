// Indexed gated residual kernel for MiniMax-H3-Image DiT:
//   out = bf16( fp32(x) + fp32(gate[indices]) * fp32(other) )
//
// Precasts gate[0..M-1] into FP32 UB once per core (64.5 KB) and uses full depth-2
// double buffering on x, other, and out (total UB ~176 KB < 192 KB).
#include "kernel_operator.h"

constexpr int32_t MAX_H = 5376;
constexpr int32_t MAX_M = 3;
constexpr int32_t IDX_CHUNK = 512;

class KernelIndexedGate {
public:
    __aicore__ inline KernelIndexedGate() {}

    __aicore__ inline void Init(GM_ADDR out, GM_ADDR x, GM_ADDR gate, GM_ADDR other,
                                GM_ADDR indices, uint32_t rowBegin, uint32_t rowCount,
                                uint32_t h, uint32_t m, uint32_t strideGate)
    {
        h_ = h; m_ = m; rowCount_ = rowCount; rowBegin_ = rowBegin; strideGate_ = strideGate;
        gy_.SetGlobalBuffer((__gm__ bfloat16_t *)out + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gx_.SetGlobalBuffer((__gm__ bfloat16_t *)x + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        go_.SetGlobalBuffer((__gm__ bfloat16_t *)other + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gg_.SetGlobalBuffer((__gm__ bfloat16_t *)gate, (uint64_t)m * strideGate);
        gIdx_.SetGlobalBuffer((__gm__ int32_t *)indices, (uint64_t)(rowBegin + rowCount) * 2);

        // Total UB budget:
        //   bGateF_(64.5) + qx_(21.5) + qo_(21.5) + qy_(21.5) + bA_(21.5) + bB_(21.5) + bIdx_(4.1) = 176.1 KB < 192 KB
        pipe_.InitBuffer(bGateF_, MAX_M * MAX_H * sizeof(float));
        pipe_.InitBuffer(qx_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(qo_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(qy_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(bA_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bB_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bIdx_, (IDX_CHUNK * 2 + 16) * sizeof(int32_t));

        gateF_ = bGateF_.Get<float>();
        fa_ = bA_.Get<float>();
        fb_ = bB_.Get<float>();
        idxL_ = bIdx_.Get<int32_t>();
    }

    __aicore__ inline void Process()
    {
        for (uint32_t k = 0; k < m_; ++k) {
            AscendC::LocalTensor<bfloat16_t> st = qx_.AllocTensor<bfloat16_t>();
            AscendC::DataCopy(st, gg_[(uint64_t)k * strideGate_], h_);
            qx_.EnQue(st);
            st = qx_.DeQue<bfloat16_t>();
            AscendC::Cast(gateF_[(uint64_t)k * h_], st, AscendC::RoundMode::CAST_NONE, h_);
            qx_.FreeTensor(st);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t base = 0; base < rowCount_; base += IDX_CHUNK) {
            uint32_t n = (rowCount_ - base) < IDX_CHUNK ? (rowCount_ - base) : IDX_CHUNK;
            uint64_t want = (uint64_t)(rowBegin_ + base) * 2;
            uint64_t from = want / 8 * 8;
            uint32_t lead = (uint32_t)(want - from);
            AscendC::DataCopy(idxL_, gIdx_[from], (lead + n * 2 + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < n; ++r) {
                Row(base + r, (uint32_t)idxL_.GetValue(lead + r * 2));
            }
        }
    }

private:
    __aicore__ inline void Row(uint32_t row, uint32_t sel)
    {
        uint64_t rowOff = (uint64_t)row * h_;
        AscendC::LocalTensor<bfloat16_t> xl = qx_.AllocTensor<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> ol = qo_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(xl, gx_[rowOff], h_);
        AscendC::DataCopy(ol, go_[rowOff], h_);
        qx_.EnQue(xl);
        qo_.EnQue(ol);
        xl = qx_.DeQue<bfloat16_t>();
        ol = qo_.DeQue<bfloat16_t>();

        AscendC::Cast(fa_, ol, AscendC::RoundMode::CAST_NONE, h_);
        AscendC::Cast(fb_, xl, AscendC::RoundMode::CAST_NONE, h_);
        qx_.FreeTensor(xl);
        qo_.FreeTensor(ol);
        AscendC::Mul(fa_, fa_, gateF_[(uint64_t)sel * h_], h_);
        AscendC::Add(fa_, fa_, fb_, h_);

        AscendC::LocalTensor<bfloat16_t> yl = qy_.AllocTensor<bfloat16_t>();
        AscendC::Cast(yl, fa_, AscendC::RoundMode::CAST_RINT, h_);
        qy_.EnQue<bfloat16_t>(yl);
        yl = qy_.DeQue<bfloat16_t>();
        AscendC::DataCopy(gy_[rowOff], yl, h_);
        qy_.FreeTensor(yl);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> qx_, qo_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qy_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bGateF_, bA_, bB_, bIdx_;
    AscendC::LocalTensor<float> gateF_, fa_, fb_;
    AscendC::LocalTensor<int32_t> idxL_;
    AscendC::GlobalTensor<bfloat16_t> gy_, gx_, go_, gg_;
    AscendC::GlobalTensor<int32_t> gIdx_;
    uint32_t h_, m_, rowCount_, rowBegin_, strideGate_;
};

extern "C" __global__ __aicore__ void indexed_gate_kernel(GM_ADDR out, GM_ADDR x, GM_ADDR gate,
                                                          GM_ADDR other, GM_ADDR indices,
                                                          uint32_t rows, uint32_t h, uint32_t m,
                                                          uint32_t strideGate)
{
    uint32_t cores = AscendC::GetBlockNum();
    uint32_t id = AscendC::GetBlockIdx();
    uint32_t base = rows / cores;
    uint32_t rem = rows % cores;
    uint32_t begin = id < rem ? id * (base + 1) : rem * (base + 1) + (id - rem) * base;
    uint32_t count = id < rem ? base + 1 : base;
    if (count == 0) {
        return;
    }
    KernelIndexedGate op;
    op.Init(out, x, gate, other, indices, begin, count, h, m, strideGate);
    op.Process();
}

extern "C" void indexed_gate_launch(uint32_t blockDim, void *stream, void *out, void *x,
                                    void *gate, void *other, void *indices,
                                    uint32_t rows, uint32_t h, uint32_t m, uint32_t strideGate)
{
    indexed_gate_kernel<<<blockDim, nullptr, stream>>>((GM_ADDR)out, (GM_ADDR)x, (GM_ADDR)gate,
                                                       (GM_ADDR)other, (GM_ADDR)indices,
                                                       rows, h, m, strideGate);
}
