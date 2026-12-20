// RMSNorm + indexed AdaLN modulation (v2: full-row double-buffered + vector-pipe sync fix).
//
// Fixes the 12/16 vector-pipe precision bug in h3_mod.cpp (max_abs=36 -> rel_rms=0.001658):
//   1) Zero-initializes red_[0..7] before ReduceSum so lanes 1..7 never hold negative/NaN garbage.
//   2) Replaces all 4x PipeBarrier<PIPE_ALL>() per row with targeted PipeBarrier<PIPE_V>()
//      around the 8-lane Muls/Adds/Sqrt chain + single V_S / S_V handshake, so MTE2/MTE3
//      double buffering stays active across rows without whole-pipeline drains.
#include "kernel_operator.h"

constexpr int32_t MAX_H = 5376;
constexpr int32_t MAX_M = 3;
constexpr int32_t IDX_CHUNK = 512;

class KernelRmsNormIndexedV2 {
public:
    __aicore__ inline KernelRmsNormIndexedV2() {}

    __aicore__ inline void Init(GM_ADDR out, GM_ADDR x, GM_ADDR weight, GM_ADDR shift,
                                GM_ADDR scale, GM_ADDR indices, uint32_t rowBegin,
                                uint32_t rowCount, uint32_t h, uint32_t m, float eps, float invH,
                                uint32_t strideSh, uint32_t strideSc)
    {
        h_ = h; m_ = m; eps_ = eps; invH_ = invH; rowCount_ = rowCount; rowBegin_ = rowBegin;
        gx_.SetGlobalBuffer((__gm__ bfloat16_t *)x + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gy_.SetGlobalBuffer((__gm__ bfloat16_t *)out + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gw_.SetGlobalBuffer((__gm__ bfloat16_t *)weight, h);
        gsh_.SetGlobalBuffer((__gm__ bfloat16_t *)shift, (uint64_t)m * strideSh);
        gsc_.SetGlobalBuffer((__gm__ bfloat16_t *)scale, (uint64_t)m * strideSc);
        gidx_.SetGlobalBuffer((__gm__ int32_t *)indices, (uint64_t)(rowBegin + rowCount) * 2);

        pipe_.InitBuffer(qx_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(qy_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(bTab_, MAX_M * 2 * MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(bW_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bA_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bB_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bRed_, 2048 * sizeof(float));
        pipe_.InitBuffer(bIdx_, (IDX_CHUNK * 2 + 16) * sizeof(int32_t));

        tab_ = bTab_.Get<bfloat16_t>();
        for (uint32_t k = 0; k < m_; ++k) {
            AscendC::DataCopy(tab_[(uint64_t)k * h_], gsh_[(uint64_t)k * strideSh], h_);
            AscendC::DataCopy(tab_[MAX_M * MAX_H + (uint64_t)k * h_], gsc_[(uint64_t)k * strideSc], h_);
        }
        wF_ = bW_.Get<float>();
        fa_ = bA_.Get<float>();
        fb_ = bB_.Get<float>();
        red_ = bRed_.Get<float>();
        idxL_ = bIdx_.Get<int32_t>();
    }

    __aicore__ inline void Process()
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        {
            AscendC::LocalTensor<bfloat16_t> wb = qx_.AllocTensor<bfloat16_t>();
            AscendC::DataCopy(wb, gw_, h_);
            qx_.EnQue(wb);
            wb = qx_.DeQue<bfloat16_t>();
            AscendC::Cast(wF_, wb, AscendC::RoundMode::CAST_NONE, h_);
            qx_.FreeTensor(wb);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t base = 0; base < rowCount_; base += IDX_CHUNK) {
            uint32_t n = (rowCount_ - base) < IDX_CHUNK ? (rowCount_ - base) : IDX_CHUNK;
            uint64_t want = (uint64_t)(rowBegin_ + base) * 2;
            uint64_t from = want / 8 * 8;
            uint32_t lead = (uint32_t)(want - from);
            AscendC::DataCopy(idxL_, gidx_[from], (lead + n * 2 + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < n; ++r) {
                Row(base + r, (uint32_t)idxL_.GetValue(lead + r * 2));
            }
        }
    }

private:
    __aicore__ inline void Row(uint32_t row, uint32_t sel)
    {
        AscendC::LocalTensor<bfloat16_t> xl = qx_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(xl, gx_[(uint64_t)row * h_], h_);
        qx_.EnQue(xl);
        xl = qx_.DeQue<bfloat16_t>();

        AscendC::Cast(fa_, xl, AscendC::RoundMode::CAST_NONE, h_);
        AscendC::Mul(fb_, fa_, fa_, h_);
        AscendC::Duplicate(red_, 0.0f, 8);
        AscendC::ReduceSum<float>(red_, fb_, red_[1024], h_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(red_, red_, invH_, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(red_, red_, eps_, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(red_, red_, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVT_VS_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVT_VS_);
        float inv = 1.0f / red_.GetValue(0);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVT_SV_);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVT_SV_);

        AscendC::Muls(fa_, fa_, inv, h_);
        AscendC::Mul(fa_, fa_, wF_, h_);

        AscendC::LocalTensor<bfloat16_t> yl = qy_.AllocTensor<bfloat16_t>();
        AscendC::Cast(yl, fa_, AscendC::RoundMode::CAST_RINT, h_);
        qx_.FreeTensor(xl);
        AscendC::Cast(fa_, yl, AscendC::RoundMode::CAST_NONE, h_);

        AscendC::Cast(fb_, tab_[MAX_M * MAX_H + sel * h_], AscendC::RoundMode::CAST_NONE, h_);
        AscendC::Adds(fb_, fb_, 1.0f, h_);
        AscendC::Mul(fa_, fa_, fb_, h_);
        AscendC::Cast(fb_, tab_[sel * h_], AscendC::RoundMode::CAST_NONE, h_);
        AscendC::Add(fa_, fa_, fb_, h_);
        AscendC::Cast(yl, fa_, AscendC::RoundMode::CAST_RINT, h_);

        qy_.EnQue<bfloat16_t>(yl);
        yl = qy_.DeQue<bfloat16_t>();
        AscendC::DataCopy(gy_[(uint64_t)row * h_], yl, h_);
        qy_.FreeTensor(yl);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> qx_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qy_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bTab_, bW_, bA_, bB_, bRed_, bIdx_;
    AscendC::LocalTensor<bfloat16_t> tab_;
    AscendC::LocalTensor<float> fa_, fb_, red_, wF_;
    AscendC::LocalTensor<int32_t> idxL_;
    AscendC::GlobalTensor<bfloat16_t> gx_, gy_, gw_, gsh_, gsc_;
    AscendC::GlobalTensor<int32_t> gidx_;
    static constexpr AscendC::TEventID EVT_VS_ = EVENT_ID2;
    static constexpr AscendC::TEventID EVT_SV_ = EVENT_ID3;
    uint32_t h_, m_, rowCount_, rowBegin_;
    float eps_, invH_;
};

extern "C" __global__ __aicore__ void rms_norm_indexed_v2(GM_ADDR out, GM_ADDR x, GM_ADDR weight,
                                                          GM_ADDR shift, GM_ADDR scale, GM_ADDR indices,
                                                          uint32_t rows, uint32_t h, uint32_t m, float eps, float invH,
                                                          uint32_t strideSh, uint32_t strideSc)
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
    KernelRmsNormIndexedV2 op;
    op.Init(out, x, weight, shift, scale, indices, begin, count, h, m, eps, invH, strideSh, strideSc);
    op.Process();
}

extern "C" void rms_norm_indexed_v2_launch(uint32_t blockDim, void *stream, void *out, void *x,
                                           void *weight, void *shift, void *scale, void *indices,
                                           uint32_t rows, uint32_t h, uint32_t m, float eps, float invH,
                                           uint32_t strideSh, uint32_t strideSc)
{
    rms_norm_indexed_v2<<<blockDim, nullptr, stream>>>((GM_ADDR)out, (GM_ADDR)x, (GM_ADDR)weight,
                                                       (GM_ADDR)shift, (GM_ADDR)scale, (GM_ADDR)indices,
                                                       rows, h, m, eps, invH, strideSh, strideSc);
}
