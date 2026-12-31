#include "siee_decoder.cuh"
#include "cuda_check.hpp"


#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SIEE_CPU_PAUSE() _mm_pause()
#else
#define SIEE_CPU_PAUSE() ((void)0)
#endif



namespace {

constexpr int kGridBlocks = 1;
constexpr int kBlockThreads = 256;
constexpr int kAbc = field::ABC;          // 256
constexpr int kNumHeads = field::NumHeads; // 64
constexpr int kMaxVotes = field::MaxVotes; // 64
constexpr int kDim = field::Dim;          // 7
constexpr int kHeadStride = 8;            // padded for 2x float4 __ldg

constexpr double kTail = field::tail;     // 0x1p-20
constexpr double kOneMinusTail = 1.0 - kTail;
constexpr double kTailUnif = kTail / kAbc;
constexpr double kW0 = 1.0 / kAbc;

static_assert(offsetof(field::MultiWire, votes) % 16 == 0, "MultiWire::votes must be 16B aligned");
static_assert(sizeof(field::VoteTransport) % 16 == 0, "VoteTransport must be 16B aligned");

enum MailboxCmd : uint32_t {
    CMD_NONE = 0,
    CMD_PREDICT = 1,
    CMD_OBSERVE = 2,
    CMD_STOP = 3
};

struct alignas(64) MailboxH2D {
    volatile uint32_t seq;
    uint32_t cmd;
    uint8_t y_obs;
    uint8_t pad[7];
    double lambda_dec;
    field::MultiWire wire;
};

struct alignas(64) MailboxD2H {
    volatile uint32_t ack_seq;
    uint32_t pad0;
    double p_final[kAbc];
    double receipts[kMaxVotes];
};

struct DeviceWorkspace {
    float *d_theta, *d_dot_tx, *d_z_k, *d_u_cf;
    double *d_p_final, *d_receipts;
    field::MultiWire* d_wire;
};
constexpr int tile=20;
struct Shared {
    float p[tile][kAbc], dot[tile][kAbc], w[kMaxVotes], u[kAbc];
    double inv, final_loss;
    uint32_t cmd,seq,n;
    uint8_t y;
    double lambda;
};

__device__ __forceinline__ double sum32(double v) {
    for(int m=16;m;m>>=1) v+=__shfl_down_sync(0xffffffff,v,m);
    return __shfl_sync(0xffffffff,v,0);
}
__device__ __forceinline__ double normp(double v, double inv) {
    return kOneMinusTail*(v*inv)+kTailUnif;
}
// A single warp owns the whole 256-way reduction. Same lanes and order on host.
__device__ __forceinline__ double brier(const float* u, int y) {
    const int lane=threadIdx.x%32;
    double sum=0,ss=0;
    #pragma unroll
    for(int i=0;i<8;++i) sum+=double(u[i*32+lane]);
    const double inv=1.0/sum32(sum);
    #pragma unroll
    for(int i=0;i<8;++i){
        const double p=normp(double(u[i*32+lane]),inv);
        ss+=p*p;
    }
    return 0.5*(1.0+sum32(ss))-normp(double(u[y]),inv);
}
__device__ __forceinline__ float weight(const Shared& s,int m,int toggle) {
    const float w=s.w[m];
    return m==toggle ? (w>0.f?0.f:1.f) : w;
}
template<bool Main>
__device__ __forceinline__ float replay(const DeviceWorkspace& ws,Shared& s,int n,int y,int toggle) {
    const auto& w=*ws.d_wire;
    const float init=float(kW0)*float(w.prior[y]);
    float b=init,u=init,W=float(kW0);
    for(int m=0;m<n;++m){
        const float wm=weight(s,m,toggle);
        if(wm<=0.f) continue;
        W+=wm;
        b+=wm*(m<tile?s.p[m][y]:w.votes[m].p[y]);
    }
    const float base=b*(1.f/W);
    for(int m=0;m<n;++m){
        const float wm=weight(s,m,toggle);
        if(wm<=0.f) continue;
        const float z=base+(m<tile?s.dot[m][y]:ws.d_dot_tx[m*kAbc+y]);
        if(Main) ws.d_z_k[m*kAbc+y]=z;
        const float p=m<tile?s.p[m][y]:w.votes[m].p[y];
        u+=wm*(p+(z>0.f?z:0.f));
    }
    return u;
}
__device__ __forceinline__ void stage(const DeviceWorkspace& ws,Shared& s,int n,bool pred){
    const int y=threadIdx.x;
    const auto& w=*ws.d_wire;
    if(y<n) s.w[y]=w.votes[y].weight;
    for(int m=0;m<n;++m){
        const auto& v=w.votes[m];
        const int off=m*kAbc+y;
        float d=0;
        if(pred){
            const float* a=ws.d_theta+((v.head_id%kNumHeads)*kAbc+y)*8;
            #pragma unroll
            for(int j=0;j<kDim;++j) d+=a[j]*v.x[j];
            ws.d_dot_tx[off]=d;
        }else if(m<tile) d=ws.d_dot_tx[off];
        if(m<tile) { s.p[m][y]=v.p[y]; s.dot[m][y]=d; }
    }
    __syncthreads();
}
__device__ void predict_device(const DeviceWorkspace& ws,Shared& s,double* out){
    const int n=ws.d_wire->n_votes,y=threadIdx.x;
    stage(ws,s,n,true);
    s.u[y]=replay<true>(ws,s,n,y,-1);
    __syncthreads();
    if(y<32){
        double sum=0;
        for(int i=0;i<8;++i) sum+=s.u[32*i+y];
        const double total=sum32(sum);
        if(!y) s.inv=1.0/total;
    }
    __syncthreads();
    const double p=normp(s.u[y],s.inv);
    ws.d_p_final[y]=p;
    if(out) out[y]=p;
}
// One lane owns a vocabulary entry. Static indexing keeps all columns in
// registers for ordinary wire sizes. Zero-weight padding never reads the tail.
template<int N>
__device__ __forceinline__ void tiled_toggle(const DeviceWorkspace& ws,const Shared& s,int n,int y) {
    float w[N],p[N],d[N];
    #pragma unroll
    for(int j=0;j<N;++j){
        w[j]=p[j]=d[j]=0.f;
        if(j<n){
            w[j]=s.w[j];
            p[j]=j<tile?s.p[j][y]:ws.d_wire->votes[j].p[y];
            d[j]=j<tile?s.dot[j][y]:ws.d_dot_tx[j*kAbc+y];
        }
    }
    const float init=float(kW0)*float(ws.d_wire->prior[y]);
    #pragma unroll 1
    for(int k=0;k<n;++k){
        float W=float(kW0),b=init,u=init;
        #pragma unroll
        for(int j=0;j<N;++j){
            const float x=j!=k?w[j]:float(w[j]<=0.f);
            W+=x;
            b+=x*p[j];
        }
        const float base=b*(1.f/W);
        #pragma unroll
        for(int j=0;j<N;++j){
            const float x=j!=k?w[j]:float(w[j]<=0.f);
            u+=x*(p[j]+fmaxf(0.f,base+d[j]));
        }
        ws.d_u_cf[k*kAbc+y]=u;
    }
}
template<bool Resident>
__device__ void observe_device(const DeviceWorkspace& ws,Shared& s,int obs,double lambda,double* out){
    const int n=ws.d_wire->n_votes,y=threadIdx.x;
    if(!Resident) stage(ws,s,n,false);
    if(n<=16) tiled_toggle<16>(ws,s,n,y);
    else if(n<=32) tiled_toggle<32>(ws,s,n,y);
    else for(int k=0;k<n;++k)
        ws.d_u_cf[k*kAbc+y]=replay<false>(ws,s,n,y,k);
    if(y<32){
        double ss=0;
        for(int i=0;i<8;++i){
            const double p=ws.d_p_final[32*i+y];
            ss+=p*p;
        }
        const double h=.5*(1+sum32(ss))-ws.d_p_final[obs];
        if(!y) s.final_loss=h;
    }
    __syncthreads();
    for(int k=y/32;k<n;k+=8){
        const double h=brier(ws.d_u_cf+k*kAbc,obs);
        if(y%32==0){
            const double r=s.w[k]>0.f?h-s.final_loss:s.final_loss-h;
            ws.d_receipts[k]=r;
            if(out) out[k]=r;
        }
    }
    static_assert(kNumHeads<=64);
    unsigned long long seen=0;
    for(int k=0;k<n;++k){
        if(s.w[k]<=0.f) continue;
        const auto& v=ws.d_wire->votes[k];
        const unsigned h=v.head_id%kNumHeads;
        const unsigned long long bit=1ull<<h;
        float* a=ws.d_theta+(h*kAbc+y)*8;
        const float err=(y==obs?1.f:0.f)-ws.d_z_k[k*kAbc+y];
        #pragma unroll
        for(int j=0;j<kDim;++j){
            float t=a[j];
            if(lambda<1.0 && !(seen&bit)) t*=float(lambda);
            a[j]=t+v.step[j]*err;
        }
        seen|=bit;
    }
}

__global__ void siee_sync_predict_kernel(DeviceWorkspace ws){
    __shared__ Shared s;
    predict_device(ws,s,nullptr);
}
__global__ void siee_sync_observe_kernel(DeviceWorkspace ws,uint8_t y,double lambda){
    __shared__ Shared s;
    observe_device<false>(ws,s,y,lambda,nullptr);
}
__global__ void siee_resident_kernel(DeviceWorkspace ws,MailboxH2D* in,MailboxD2H* out){
    __shared__ Shared s;
    const int tid=threadIdx.x;
    uint32_t last=0;
    bool staged=false;
    for(;;){
        if(!tid){
            uint32_t next;
            do { next=in->seq; } while(next==last);
            __threadfence_system();
            s.seq=next; s.cmd=in->cmd;
            s.n=in->wire.n_votes; s.y=in->y_obs; s.lambda=in->lambda_dec;
        }
        __syncthreads();
        last=s.seq;
        const uint32_t cmd=s.cmd;
        if(cmd==CMD_PREDICT){
            const int n=(offsetof(field::MultiWire,votes)+s.n*sizeof(field::VoteTransport))/16;
            for(int i=tid;i<n;i+=256)
                reinterpret_cast<uint4*>(ws.d_wire)[i]=reinterpret_cast<const uint4*>(&in->wire)[i];
            __syncthreads();
            predict_device(ws,s,out->p_final);
            staged=true;
        }else if(cmd==CMD_OBSERVE){
            if(!staged) stage(ws,s,int(ws.d_wire->n_votes),false);
            observe_device<true>(ws,s,s.y,s.lambda,out->receipts);
        }
        __threadfence_system();
        __syncthreads();
        if(!tid){ out->ack_seq=last; __threadfence_system(); }
        if(cmd==CMD_STOP) break;
        __syncthreads();
    }
}

struct SieeCudaContext {
    int gpu_id{};
    int use_resident{};
    int resident_running{};
    double lambda_dec{0.9995};
    uint32_t last_n_votes{};
    uint32_t seq{};
    int sync_blocks_per_sm{};
    int resident_blocks_per_sm{};
    cudaStream_t stream{};
    DeviceWorkspace ws{};
    MailboxH2D* h_mbox_h2d{};
    MailboxH2D* d_mbox_h2d{};
    MailboxD2H* h_mbox_d2h{};
    MailboxD2H* d_mbox_d2h{};
};

void wait_resident_ack(SieeCudaContext* ctx, uint32_t target_seq) {
    uint32_t spins = 0;
    while (__atomic_load_n(&ctx->h_mbox_d2h->ack_seq, __ATOMIC_ACQUIRE) != target_seq) {
        ++spins;
        if (spins < 100000u) {
            SIEE_CPU_PAUSE();
        } else {
            if ((spins & 0x3fffu) == 0u) {
                cudaError_t q = cudaStreamQuery(ctx->stream);
                if (q != cudaErrorNotReady && q != cudaSuccess) {
                    SIEE_CUDA_CHECK(q);
                }
            }
            std::this_thread::yield();
        }
    }
}

void send_resident_cmd(SieeCudaContext* ctx, uint32_t cmd, uint8_t y_obs) {
    const uint32_t next_seq = ++ctx->seq;
    ctx->h_mbox_h2d->cmd = cmd;
    ctx->h_mbox_h2d->y_obs = y_obs;
    ctx->h_mbox_h2d->lambda_dec = ctx->lambda_dec;
    std::atomic_thread_fence(std::memory_order_release);
    __atomic_store_n(&ctx->h_mbox_h2d->seq, next_seq, __ATOMIC_RELEASE);
    wait_resident_ack(ctx, next_seq);
}

}  // namespace

extern "C" {

void* siee_cuda_create(int gpu_id, int use_resident, double lambda_dec) {
    auto* ctx = new SieeCudaContext{};
    try {
        siee_cuda::DeviceInfo dev = siee_cuda::verify_sm61_device(gpu_id);
        ctx->gpu_id = gpu_id;
        ctx->use_resident = (use_resident != 0) ? 1 : 0;
        ctx->lambda_dec = lambda_dec;

        ctx->sync_blocks_per_sm = siee_cuda::verify_occupancy(
            reinterpret_cast<const void*>(siee_sync_observe_kernel),
            kBlockThreads, 0, kGridBlocks, dev.sm_count);
        ctx->resident_blocks_per_sm = siee_cuda::verify_occupancy(
            reinterpret_cast<const void*>(siee_resident_kernel),
            kBlockThreads, 0, kGridBlocks, dev.sm_count);

        SIEE_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));

        constexpr size_t theta_elems = size_t(kNumHeads) * kAbc * kHeadStride;
        SIEE_CUDA_CHECK(cudaMalloc(&ctx->ws.d_theta, theta_elems * sizeof(float)));
        SIEE_CUDA_CHECK(cudaMemsetAsync(ctx->ws.d_theta, 0, theta_elems * sizeof(float), ctx->stream));

        SIEE_CUDA_CHECK(cudaMalloc(&ctx->ws.d_dot_tx, size_t(kAbc) * kMaxVotes * sizeof(float)));
        SIEE_CUDA_CHECK(cudaMalloc(&ctx->ws.d_z_k, size_t(kAbc) * kMaxVotes * sizeof(float)));
        SIEE_CUDA_CHECK(cudaMalloc(&ctx->ws.d_p_final, size_t(kAbc) * sizeof(double)));
        SIEE_CUDA_CHECK(cudaMalloc(&ctx->ws.d_u_cf, size_t(kAbc) * kMaxVotes * sizeof(float)));
        SIEE_CUDA_CHECK(cudaMalloc(&ctx->ws.d_receipts, size_t(kMaxVotes) * sizeof(double)));
        SIEE_CUDA_CHECK(cudaMalloc(&ctx->ws.d_wire, sizeof(field::MultiWire)));

        SIEE_CUDA_CHECK(cudaMemsetAsync(ctx->ws.d_dot_tx, 0, size_t(kAbc) * kMaxVotes * sizeof(float), ctx->stream));
        SIEE_CUDA_CHECK(cudaMemsetAsync(ctx->ws.d_z_k, 0, size_t(kAbc) * kMaxVotes * sizeof(float), ctx->stream));
        SIEE_CUDA_CHECK(cudaMemsetAsync(ctx->ws.d_u_cf, 0, size_t(kAbc) * kMaxVotes * sizeof(float), ctx->stream));
        SIEE_CUDA_CHECK(cudaMemsetAsync(ctx->ws.d_p_final,0,kAbc*sizeof(double),ctx->stream));
        SIEE_CUDA_CHECK(cudaMemsetAsync(ctx->ws.d_receipts,0,kMaxVotes*sizeof(double),ctx->stream));
        SIEE_CUDA_CHECK(cudaMemsetAsync(ctx->ws.d_wire, 0, sizeof(field::MultiWire), ctx->stream));

        SIEE_CUDA_CHECK(cudaHostAlloc(&ctx->h_mbox_h2d, sizeof(MailboxH2D), cudaHostAllocMapped));
        SIEE_CUDA_CHECK(cudaHostAlloc(&ctx->h_mbox_d2h, sizeof(MailboxD2H), cudaHostAllocMapped));
        new (ctx->h_mbox_h2d) MailboxH2D{};
        new (ctx->h_mbox_d2h) MailboxD2H{};
        SIEE_CUDA_CHECK(cudaHostGetDevicePointer(&ctx->d_mbox_h2d, ctx->h_mbox_h2d, 0));
        SIEE_CUDA_CHECK(cudaHostGetDevicePointer(&ctx->d_mbox_d2h, ctx->h_mbox_d2h, 0));

        SIEE_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

        if (ctx->use_resident) {
            siee_cuda_resident_start(ctx);
        }
    } catch (...) {
        siee_cuda_destroy(ctx);
        throw;
    }
    return ctx;
}

void siee_cuda_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<SieeCudaContext*>(handle);
    try {
        cudaSetDevice(ctx->gpu_id);
        if (ctx->resident_running) {
            siee_cuda_resident_stop(ctx);
        }
    } catch (...) {
        // Best-effort shutdown in destructor.
    }
    if (ctx->h_mbox_h2d) cudaFreeHost(ctx->h_mbox_h2d);
    if (ctx->h_mbox_d2h) cudaFreeHost(ctx->h_mbox_d2h);
    if (ctx->ws.d_theta) cudaFree(ctx->ws.d_theta);
    if (ctx->ws.d_dot_tx) cudaFree(ctx->ws.d_dot_tx);
    if (ctx->ws.d_z_k) cudaFree(ctx->ws.d_z_k);
    if (ctx->ws.d_p_final) cudaFree(ctx->ws.d_p_final);
    if (ctx->ws.d_u_cf) cudaFree(ctx->ws.d_u_cf);
    if (ctx->ws.d_receipts) cudaFree(ctx->ws.d_receipts);
    if (ctx->ws.d_wire) cudaFree(ctx->ws.d_wire);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

void siee_cuda_resident_start(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<SieeCudaContext*>(handle);
    if (!ctx->use_resident || ctx->resident_running) return;
    SIEE_CUDA_CHECK(cudaSetDevice(ctx->gpu_id));
    ctx->seq = 0;
    ctx->h_mbox_h2d->seq = 0;
    ctx->h_mbox_h2d->cmd = CMD_NONE;
    ctx->h_mbox_d2h->ack_seq = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);

    void* args[] = {&ctx->ws, &ctx->d_mbox_h2d, &ctx->d_mbox_d2h};
    dim3 grid(kGridBlocks, 1, 1);
    dim3 block(kBlockThreads, 1, 1);
    SIEE_CUDA_CHECK(cudaLaunchKernel(
        reinterpret_cast<const void*>(siee_resident_kernel),
        grid, block, args, 0, ctx->stream));
    ctx->resident_running = 1;
}

void siee_cuda_resident_stop(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<SieeCudaContext*>(handle);
    if (!ctx->use_resident || !ctx->resident_running) return;
    SIEE_CUDA_CHECK(cudaSetDevice(ctx->gpu_id));
    send_resident_cmd(ctx, CMD_STOP, 0);
    SIEE_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    ctx->resident_running = 0;
}

void siee_cuda_step_predict(void* handle, const field::MultiWire* wire, double* out_p_final) {
    if (!handle || !wire || !out_p_final) {
        throw std::invalid_argument("Null argument to siee_cuda_step_predict");
    }
    auto* ctx = static_cast<SieeCudaContext*>(handle);
    SIEE_CUDA_CHECK(cudaSetDevice(ctx->gpu_id));

    const uint32_t k_votes = std::min<uint32_t>(wire->n_votes, static_cast<uint32_t>(kMaxVotes));
    ctx->last_n_votes = k_votes;
    const size_t copy_bytes =
        offsetof(field::MultiWire, votes) + size_t(k_votes) * sizeof(field::VoteTransport);

    if (ctx->resident_running) {
        std::memcpy(&ctx->h_mbox_h2d->wire, wire, copy_bytes);
        ctx->h_mbox_h2d->wire.n_votes = k_votes;
        send_resident_cmd(ctx, CMD_PREDICT, 0);
        std::memcpy(out_p_final, ctx->h_mbox_d2h->p_final, size_t(kAbc) * sizeof(double));
    } else {
        SIEE_CUDA_CHECK(cudaMemcpyAsync(
            ctx->ws.d_wire, wire, copy_bytes, cudaMemcpyHostToDevice, ctx->stream));
        if (wire->n_votes != k_votes) {
            SIEE_CUDA_CHECK(cudaMemcpyAsync(
                &ctx->ws.d_wire->n_votes, &k_votes, sizeof(uint32_t),
                cudaMemcpyHostToDevice, ctx->stream));
        }
        void* args[] = {&ctx->ws};
        dim3 grid(kGridBlocks, 1, 1);
        dim3 block(kBlockThreads, 1, 1);
        SIEE_CUDA_CHECK(cudaLaunchKernel(
            reinterpret_cast<const void*>(siee_sync_predict_kernel),
            grid, block, args, 0, ctx->stream));
        SIEE_CUDA_CHECK(cudaMemcpyAsync(
            out_p_final, ctx->ws.d_p_final, size_t(kAbc) * sizeof(double),
            cudaMemcpyDeviceToHost, ctx->stream));
        SIEE_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    }
}

void siee_cuda_step_observe(void* handle, uint8_t y_obs, double* out_receipts) {
    if (!handle) {
        throw std::invalid_argument("Null handle in siee_cuda_step_observe");
    }
    auto* ctx = static_cast<SieeCudaContext*>(handle);
    SIEE_CUDA_CHECK(cudaSetDevice(ctx->gpu_id));
    const uint32_t k_votes = ctx->last_n_votes;

    if (ctx->resident_running) {
        send_resident_cmd(ctx, CMD_OBSERVE, y_obs);
        if (k_votes > 0 && out_receipts != nullptr) {
            std::memcpy(out_receipts, ctx->h_mbox_d2h->receipts, size_t(k_votes) * sizeof(double));
        }
    } else {
        void* args[] = {&ctx->ws, &y_obs, &ctx->lambda_dec};
        dim3 grid(kGridBlocks, 1, 1);
        dim3 block(kBlockThreads, 1, 1);
        SIEE_CUDA_CHECK(cudaLaunchKernel(
            reinterpret_cast<const void*>(siee_sync_observe_kernel),
            grid, block, args, 0, ctx->stream));
        if (k_votes > 0 && out_receipts != nullptr) {
            SIEE_CUDA_CHECK(cudaMemcpyAsync(
                out_receipts, ctx->ws.d_receipts, size_t(k_votes) * sizeof(double),
                cudaMemcpyDeviceToHost, ctx->stream));
        }
        SIEE_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    }
}

size_t siee_cuda_snapshot_bytes(void* /*handle*/) {
    return size_t(kNumHeads) * kAbc * kHeadStride * sizeof(float);
}

void siee_cuda_save(void* handle, void* dst, size_t bytes) {
    if (!handle || !dst) {
        throw std::invalid_argument("Null argument to siee_cuda_save");
    }
    const size_t expected = siee_cuda_snapshot_bytes(handle);
    if (bytes != expected) {
        throw std::invalid_argument("Snapshot byte size mismatch in siee_cuda_save");
    }
    auto* ctx = static_cast<SieeCudaContext*>(handle);
    SIEE_CUDA_CHECK(cudaSetDevice(ctx->gpu_id));
    const int was_running = ctx->resident_running;
    if (was_running) siee_cuda_resident_stop(ctx);
    SIEE_CUDA_CHECK(cudaMemcpyAsync(
        dst, ctx->ws.d_theta, expected, cudaMemcpyDeviceToHost, ctx->stream));
    SIEE_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (was_running) siee_cuda_resident_start(ctx);
}

void siee_cuda_restore(void* handle, const void* src, size_t bytes) {
    if (!handle || !src) {
        throw std::invalid_argument("Null argument to siee_cuda_restore");
    }
    const size_t expected = siee_cuda_snapshot_bytes(handle);
    if (bytes != expected) {
        throw std::invalid_argument("Snapshot byte size mismatch in siee_cuda_restore");
    }
    auto* ctx = static_cast<SieeCudaContext*>(handle);
    SIEE_CUDA_CHECK(cudaSetDevice(ctx->gpu_id));
    const int was_running = ctx->resident_running;
    if (was_running) siee_cuda_resident_stop(ctx);
    SIEE_CUDA_CHECK(cudaMemcpyAsync(
        ctx->ws.d_theta, src, expected, cudaMemcpyHostToDevice, ctx->stream));
    SIEE_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (was_running) siee_cuda_resident_start(ctx);
}

void siee_cuda_reset(void* handle, double lambda_dec) {
    if (!handle) {
        throw std::invalid_argument("Null handle in siee_cuda_reset");
    }
    auto* ctx = static_cast<SieeCudaContext*>(handle);
    SIEE_CUDA_CHECK(cudaSetDevice(ctx->gpu_id));
    const int was_running = ctx->resident_running;
    if (was_running) siee_cuda_resident_stop(ctx);
    ctx->lambda_dec = lambda_dec;
    ctx->last_n_votes = 0;
    const size_t expected = siee_cuda_snapshot_bytes(handle);
    SIEE_CUDA_CHECK(cudaMemsetAsync(ctx->ws.d_theta, 0, expected, ctx->stream));
    SIEE_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (was_running) siee_cuda_resident_start(ctx);
}

int siee_cuda_is_resident(void* handle) {
    if (!handle) return 0;
    return static_cast<SieeCudaContext*>(handle)->resident_running;
}

int siee_cuda_occupancy_info(void* handle, int* out_sync_blocks_per_sm, int* out_resident_blocks_per_sm) {
    if (!handle) return -1;
    auto* ctx = static_cast<SieeCudaContext*>(handle);
    if (out_sync_blocks_per_sm) *out_sync_blocks_per_sm = ctx->sync_blocks_per_sm;
    if (out_resident_blocks_per_sm) *out_resident_blocks_per_sm = ctx->resident_blocks_per_sm;
    return 0;
}

}  // extern "C"
