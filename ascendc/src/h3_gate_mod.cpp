// Fused indexed_gate_rms_norm_scale_shift for MiniMax-H3-Image DiT (cross-block fusion).
//
// Semantics (exact PyTorch/vLLM-Omni rounding contract):
//   residual_out  = bf16( fp32(residual) + fp32(gate[i]) * fp32(branch) )
//   norm          = bf16( fp32(weight) * (fp32(residual_out) * inv_rms) )
//   modulated_out = bf16( fp32(norm) * (1 + fp32(scale[i])) + fp32(shift[i]) )
//
// Architecture (UB = 182.6 KB < 192 KB):
//   - Caches ONLY active index's gate / (1 + scale) / shift in FP32 (63 KB) + weight in BF16 (10.5 KB),
//     reloading only when sel != curSel (1-2 times per core across 16K tokens).
//   - Depth-2 double-buffered VECIN/VECOUT queues (qRes_, qBr_, qResOut_, qModOut_, 84 KB) with
//     explicit MTE2 prefetch of row r+1 before Pass 2 of row r to overlap MTE2, Vector, and MTE3.
#include "kernel_operator.h"

constexpr int32_t MAX_H = 5376;
constexpr int32_t HALF_H = 2688;       // 2688 fp32 = 10752 B == 5376 bf16
constexpr int32_t IDX_CHUNK = 256;

class KernelGateRmsNormIndexed {
public:
    __aicore__ inline KernelGateRmsNormIndexed() {}

    __aicore__ inline void Init(GM_ADDR resOut, GM_ADDR modOut, GM_ADDR residual, GM_ADDR gate,
                                GM_ADDR branch, GM_ADDR weight, GM_ADDR shift, GM_ADDR scale,
                                GM_ADDR indices, uint32_t rowBegin, uint32_t rowCount,
                                uint32_t h, uint32_t m, float eps, float invH,
                                uint32_t strideGate, uint32_t strideSh, uint32_t strideSc)
    {
        h_ = h; m_ = m; eps_ = eps; invH_ = invH; rowCount_ = rowCount; rowBegin_ = rowBegin;
        strideGate_ = strideGate; strideSh_ = strideSh; strideSc_ = strideSc;
        curSel_ = 0xFFFFFFFFu;
        gResOut_.SetGlobalBuffer((__gm__ bfloat16_t *)resOut + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gModOut_.SetGlobalBuffer((__gm__ bfloat16_t *)modOut + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gRes_.SetGlobalBuffer((__gm__ bfloat16_t *)residual + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gBr_.SetGlobalBuffer((__gm__ bfloat16_t *)branch + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gGate_.SetGlobalBuffer((__gm__ bfloat16_t *)gate, (uint64_t)m * strideGate);
        gW_.SetGlobalBuffer((__gm__ bfloat16_t *)weight, h);
        gSh_.SetGlobalBuffer((__gm__ bfloat16_t *)shift, (uint64_t)m * strideSh);
        gSc_.SetGlobalBuffer((__gm__ bfloat16_t *)scale, (uint64_t)m * strideSc);
        gIdx_.SetGlobalBuffer((__gm__ int32_t *)indices, (uint64_t)(rowBegin + rowCount) * 2);

        // Exact UB budget:
        //   bGateF_(21504) + bSc1F_(21504) + bShF_(21504) + bWB_(10752) = 75,264 B
        //   qRes_(2*10752) + qBr_(2*10752) + qResOut_(2*10752) + qModOut_(2*10752) = 86,016 B
        //   bA_(10752) + bB_(10752) + bRed_(2048) + bIdx_(2112) = 25,664 B
        //   Grand total = 186,944 B (182.56 KB < 192 KB)
        pipe_.InitBuffer(bGateF_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bSc1F_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bShF_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bWB_, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(qRes_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(qBr_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(qResOut_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(qModOut_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(bA_, HALF_H * sizeof(float));
        pipe_.InitBuffer(bB_, HALF_H * sizeof(float));
        pipe_.InitBuffer(bRed_, 512 * sizeof(float));
        pipe_.InitBuffer(bIdx_, (IDX_CHUNK * 2 + 16) * sizeof(int32_t));

        gateF_ = bGateF_.Get<float>();
        sc1F_ = bSc1F_.Get<float>();
        shF_ = bShF_.Get<float>();
        wB_ = bWB_.Get<bfloat16_t>();
        fa_ = bA_.Get<float>();
        fb_ = bB_.Get<float>();
        red_ = bRed_.Get<float>();
        idxL_ = bIdx_.Get<int32_t>();

        AscendC::DataCopy(wB_, gW_, h_);
    }

    __aicore__ inline void Process()
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t base = 0; base < rowCount_; base += IDX_CHUNK) {
            uint32_t n = (rowCount_ - base) < IDX_CHUNK ? (rowCount_ - base) : IDX_CHUNK;
            uint64_t want = (uint64_t)(rowBegin_ + base) * 2;
            uint64_t from = want / 8 * 8;
            uint32_t lead = (uint32_t)(want - from);
            AscendC::DataCopy(idxL_, gIdx_[from], (lead + n * 2 + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();

            // Prefetch first row in chunk into depth-2 VECIN queues
            CopyIn(base);
            for (uint32_t r = 0; r < n; ++r) {
                uint32_t sel = (uint32_t)idxL_.GetValue(lead + r * 2);
                if (sel != curSel_) {
                    LoadParams(sel);
                }
                Row(base + r, (r + 1 < n) ? (base + r + 1) : 0xFFFFFFFFu);
            }
        }
    }

private:
    __aicore__ inline void LoadParams(uint32_t sel)
    {
        // bA_ is 2688*4 = 10752 B == 5376 bf16, safe to reuse as temp MTE2 staging buffer
        // because vector ops on bA_ are finished before LoadParams runs.
        AscendC::LocalTensor<bfloat16_t> tmpB = bA_.Get<bfloat16_t>();

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(tmpB, gGate_[(uint64_t)sel * strideGate_], h_);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(gateF_, tmpB, AscendC::RoundMode::CAST_NONE, h_);

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(tmpB, gSc_[(uint64_t)sel * strideSc_], h_);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(sc1F_, tmpB, AscendC::RoundMode::CAST_NONE, h_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(sc1F_, sc1F_, 1.0f, h_);

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(tmpB, gSh_[(uint64_t)sel * strideSh_], h_);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(shF_, tmpB, AscendC::RoundMode::CAST_NONE, h_);
        AscendC::PipeBarrier<PIPE_ALL>();
        curSel_ = sel;
    }

    __aicore__ inline void CopyIn(uint32_t row)
    {
        uint64_t rowOff = (uint64_t)row * h_;
        AscendC::LocalTensor<bfloat16_t> rl = qRes_.AllocTensor<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> bl = qBr_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(rl, gRes_[rowOff], h_);
        AscendC::DataCopy(bl, gBr_[rowOff], h_);
        qRes_.EnQue(rl);
        qBr_.EnQue(bl);
    }

    __aicore__ inline void Row(uint32_t row, uint32_t nextRow)
    {
        uint64_t rowOff = (uint64_t)row * h_;
        AscendC::LocalTensor<bfloat16_t> rl = qRes_.DeQue<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> bl = qBr_.DeQue<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> resOutL = qResOut_.AllocTensor<bfloat16_t>();

        // Pass 1: residual_out = bf16(residual + gate[sel] * branch), accumulate sum(residual_out^2)
        AscendC::Duplicate(red_, 0.0f, 16);
        for (uint32_t half = 0; half < 2; ++half) {
            uint32_t off = half * HALF_H;
            AscendC::Cast(fa_, bl[off], AscendC::RoundMode::CAST_NONE, HALF_H);
            AscendC::Mul(fa_, fa_, gateF_[off], HALF_H);
            AscendC::Cast(fb_, rl[off], AscendC::RoundMode::CAST_NONE, HALF_H);
            AscendC::Add(fa_, fa_, fb_, HALF_H);
            AscendC::Cast(resOutL[off], fa_, AscendC::RoundMode::CAST_RINT, HALF_H);
            AscendC::Cast(fa_, resOutL[off], AscendC::RoundMode::CAST_NONE, HALF_H);
            AscendC::Mul(fb_, fa_, fa_, HALF_H);
            AscendC::ReduceSum<float>(red_[half * 8], fb_, red_[256], HALF_H);
        }
        qRes_.FreeTensor(rl);
        qBr_.FreeTensor(bl);

        // Immediately prefetch nextRow into the second slot of qRes_/qBr_ while Pass 2 computes
        if (nextRow != 0xFFFFFFFFu) {
            CopyIn(nextRow);
        }

        // Combine 2 half sums -> mean + eps -> Sqrt on vector pipe
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(red_[0], red_[0], red_[8], 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(red_[0], red_[0], invH_, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(red_[0], red_[0], eps_, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(red_[0], red_[0], 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVT_VS_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVT_VS_);
        float inv = 1.0f / red_.GetValue(0);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVT_SV_);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVT_SV_);

        // Pass 2: RMSNorm + AdaLN modulation on residual_out -> modulated_out
        AscendC::LocalTensor<bfloat16_t> modOutL = qModOut_.AllocTensor<bfloat16_t>();
        for (uint32_t half = 0; half < 2; ++half) {
            uint32_t off = half * HALF_H;
            AscendC::Cast(fa_, resOutL[off], AscendC::RoundMode::CAST_NONE, HALF_H);
            AscendC::Muls(fa_, fa_, inv, HALF_H);
            AscendC::Cast(fb_, wB_[off], AscendC::RoundMode::CAST_NONE, HALF_H);
            AscendC::Mul(fa_, fa_, fb_, HALF_H);
            AscendC::Cast(modOutL[off], fa_, AscendC::RoundMode::CAST_RINT, HALF_H);
            AscendC::Cast(fa_, modOutL[off], AscendC::RoundMode::CAST_NONE, HALF_H);
            AscendC::Mul(fa_, fa_, sc1F_[off], HALF_H);
            AscendC::Add(fa_, fa_, shF_[off], HALF_H);
            AscendC::Cast(modOutL[off], fa_, AscendC::RoundMode::CAST_RINT, HALF_H);
        }

        // Write both outputs back to GM asynchronously (depth=2 hides MTE3 latency)
        qResOut_.EnQue<bfloat16_t>(resOutL);
        qModOut_.EnQue<bfloat16_t>(modOutL);
        resOutL = qResOut_.DeQue<bfloat16_t>();
        modOutL = qModOut_.DeQue<bfloat16_t>();
        AscendC::DataCopy(gResOut_[rowOff], resOutL, h_);
        AscendC::DataCopy(gModOut_[rowOff], modOutL, h_);
        qResOut_.FreeTensor(resOutL);
        qModOut_.FreeTensor(modOutL);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> qRes_, qBr_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qResOut_, qModOut_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bGateF_, bSc1F_, bShF_, bWB_, bA_, bB_, bRed_, bIdx_;
    AscendC::LocalTensor<float> gateF_, sc1F_, shF_, fa_, fb_, red_;
    AscendC::LocalTensor<bfloat16_t> wB_;
    AscendC::LocalTensor<int32_t> idxL_;
    AscendC::GlobalTensor<bfloat16_t> gResOut_, gModOut_, gRes_, gBr_, gGate_, gW_, gSh_, gSc_;
    AscendC::GlobalTensor<int32_t> gIdx_;
    static constexpr AscendC::TEventID EVT_VS_ = EVENT_ID2;
    static constexpr AscendC::TEventID EVT_SV_ = EVENT_ID3;
    uint32_t h_, m_, rowCount_, rowBegin_, curSel_;
    uint32_t strideGate_, strideSh_, strideSc_;
    float eps_, invH_;
};

extern "C" __global__ __aicore__ void indexed_gate_rms_norm(GM_ADDR resOut, GM_ADDR modOut,
                                                            GM_ADDR residual, GM_ADDR gate,
                                                            GM_ADDR branch, GM_ADDR weight,
                                                            GM_ADDR shift, GM_ADDR scale,
                                                            GM_ADDR indices, uint32_t rows,
                                                            uint32_t h, uint32_t m, float eps, float invH,
                                                            uint32_t strideGate, uint32_t strideSh,
                                                            uint32_t strideSc)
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
    KernelGateRmsNormIndexed op;
    op.Init(resOut, modOut, residual, gate, branch, weight, shift, scale, indices, begin, count,
            h, m, eps, invH, strideGate, strideSh, strideSc);
    op.Process();
}

extern "C" void indexed_gate_rms_norm_launch(uint32_t blockDim, void *stream, void *resOut, void *modOut,
                                             void *residual, void *gate, void *branch, void *weight,
                                             void *shift, void *scale, void *indices, uint32_t rows,
                                             uint32_t h, uint32_t m, float eps, float invH,
                                             uint32_t strideGate, uint32_t strideSh, uint32_t strideSc)
{
    indexed_gate_rms_norm<<<blockDim, nullptr, stream>>>((GM_ADDR)resOut, (GM_ADDR)modOut,
                                                         (GM_ADDR)residual, (GM_ADDR)gate,
                                                         (GM_ADDR)branch, (GM_ADDR)weight,
                                                         (GM_ADDR)shift, (GM_ADDR)scale,
                                                         (GM_ADDR)indices, rows, h, m, eps, invH,
                                                         strideGate, strideSh, strideSc);
}
