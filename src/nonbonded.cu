#include "nonbonded.hpp"
#include "bonded_correction.cuh"
#include "compact_lj_c2_eval.hpp"
#include "hilbert_order.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <limits>
#include <type_traits>

namespace acemd {
namespace {

constexpr int kCap = Nonbonded::kCellCap;
constexpr int kStencil = Nonbonded::kStencil;
// Staged forces are 32-bit fixed point: shared-memory integer atomics are native, float ones are
// not (measured faster). Contributions above kFixMax go to the float global path instead, so a
// staged total stays far inside the range; intermediate wrap-around is harmless (modular sums).
constexpr float kFix = 32768.0f, kInvFix = 1.0f / 32768.0f, kFixMax = 4096.0f;
constexpr int kStage = 320;   // allocated shared-force entries per pair block
constexpr int kStageEnd = kStage - 1;  // packed sentinel: direct float atomics at or above this index
constexpr int kTower = Nonbonded::kTower;
constexpr int kHome = Nonbonded::kHomeSlot;
constexpr int kIsets = Nonbonded::kIsets;
constexpr int kPairs = Nonbonded::kPairsPerIset;
constexpr int kMaxSharedTypes = 32;  // packed J type and dynamic shared LJ table
static_assert(kCap == 64 && kStage <= 512 && kStage % 4 == 0);
static_assert(0 < kHome && kHome < kTower && kTower <= 16 && kStencil == 17);
static_assert(kMaxSharedTypes <= 32);
// Tiles of 8 i atoms x 32 j entries: the pair kernel works on i-sets of kW = 8 tower atoms with
// 8-bit masks (ACEMD used 32; 8 cuts the masked-out slots from 68% to 47% of the work: 32, 16
// and 4 measured slower). bpairs still scans 32 tower atoms at a time and splits each 32-bit mask
// into kSub = 4 lists. Each 32-bit entry holds its rank [5:0], compressed
// stencil slot [9:6], flattened force-stage index [18:10], optional LJ type
// [23:19], and rotated mask [31:24].
constexpr int kW = 8;
constexpr int kSub = 32 / kW;
constexpr int kLists = kIsets * kSub;  // pair lists per home cell

// A z tower stays within one x/y column. Equal columns always hash to
// the same bit; a collision permits the exact CSR test, never a delete.
__host__ __device__ constexpr unsigned column_bit(unsigned c) { return 1u << (c & 31u); }

// status_[]: overflow flags, then the per-step rebuild flag and the rebuild counter
enum Status {
  kCellOverflow = 0, kIsetOverflow = 1, kPairOverflow = 2, kNonFinite = 3, kRebuild = 4, kBuilds = 5, kCoverMismatch = 6, kRefillMismatch = 7, kNumStatus = 8
};

__device__ __forceinline__ float3 add3(float4 p, float4 s) { return make_float3(p.x + s.x, p.y + s.y, p.z + s.z); }

// ---------------------------------------------------------------- hashing

// Update live cell positions and mark the exact same rebuild predicate.
// The preceding kick-drift clears the flag; forced initialization/minimizer
// updates set it directly. No reader uses it before this kernel finishes.
template<bool RoleTravel=false>
__global__ void displacement_decide_kernel(int n, const float4* __restrict__ pos, const float4* __restrict__ ref,
                                           const float4* __restrict__ shift, const int* __restrict__ cellSlot,
                                           const float* __restrict__ charge, float4* cellPos,
                                           float half2, bool force, int* status) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  bool trigger = false;
  if (i < n) {
    const float4 p = pos[i];
    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) status[kNonFinite] = 1;
    const int k = cellSlot[i];
    if (k >= 0) {
      const float4 sh = shift[i];
      cellPos[k] = make_float4(p.x + sh.x, p.y + sh.y, p.z + sh.z, charge[i]);
    }
    if (!force) {
      const float4 r = ref[i];
      const float3 d = sub(p,r);
      trigger = dot(d,d) > (RoleTravel ? r.w : half2);
    }
  }
  if (force) {
    if (i==0) status[kRebuild] = 1;
  } else {
    const bool any = __any_sync(0xffffffffu,trigger);
    if (any && !(threadIdx.x & 31)) atomicOr(status+kRebuild,1);
  }
}

constexpr unsigned kSortAtomMask = (1u << 26) - 1;
constexpr unsigned kNoSortKey = ~0u;
constexpr int kCellSortWarps = 4;
static_assert(kCap == 64);

// This is Ibis's descending-z serpentine bin (not Pika's Hilbert LUT).
__device__ __forceinline__ bool lj_active(unsigned rows, int type) {
  // rows=~0 when more than 32 types are present, so all rows conservatively count.
  return ((rows >> (unsigned(type) & 31u)) & 1u) != 0;
}
__device__ __forceinline__ unsigned cell_sort_code(const float4 r, const float4 s, int3 c, float3 invEdge,
                                                   bool split=false, bool active=false) {
  const float w[3] = {(r.x+s.x)*invEdge.x-c.x, (r.y+s.y)*invEdge.y-c.y, (r.z+s.z)*invEdge.z-c.z};
  const int qx = min(max((int)(w[0]*4.f),0),3);
  const int qy = min(max((int)(w[1]*4.f),0),3);
  const int qz = min(max((int)(w[2]*4.f),0),3);
  const int sx = (qy & 1) ? 3-qx : qx;
  const int xy = qy*4 + sx;
  const unsigned code=(3-qz)*16+((qz&1)?15-xy:xy);
  // Adjacent tower cells run in opposite role order. This concatenates
  // adjacent like-role runs rather than cutting them at every cell seam.
  return split ? ((code>>1)|((unsigned(active)^(c.z&1u))<<5)) : code;
}

// Mode 0 is the original hash, 1 writes keys into existing/arrival slots,
// and 2 full-hashes keys as an independent control for the sort change.
template<int Mode=0, bool RoleTravel=false, bool Role3=false>
__global__ void hash_kernel(int n, const float4* __restrict__ pos, Box box, int3 nc, int* count, int* cellAtom,
                            float4* shift, float4* posRef, int* cellSlot, unsigned int* atomColumn, int* status,
                            const float4* __restrict__ driftVel, float tau, float dmax,
                            unsigned int* arrivalKeys, float3 invEdge, bool morton,
                            const int* __restrict__ type, unsigned ljRows,
                            float3 roleSafe2, float3 roleClip, float3 roleTau, unsigned oxygenRows, bool roleSort) {
  if (!status[kRebuild]) return;
  int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= n) return;
  if (a==0) ++status[kBuilds];
  const float4 x = pos[a];
  float4 p = x;
  float safe2=0.f;
  if constexpr (RoleTravel) {
    const bool active = ((ljRows >> (unsigned(type[a]) & 31u)) & 1u) != 0;
    const bool oxygen = Role3 && ((oxygenRows >> (unsigned(type[a]) & 31u)) & 1u) != 0;
    safe2 = active ? (oxygen ? roleSafe2.z : roleSafe2.y) : roleSafe2.x;
    dmax = active ? (oxygen ? roleClip.z : roleClip.y) : roleClip.x;
    tau = active ? (oxygen ? roleTau.z : roleTau.y) : roleTau.x;
  }
  if (driftVel) {
    const float4 v = driftVel[a];
    const float3 d = make_float3(v.x*tau,v.y*tau,v.z*tau);
    const float d2=dot(d,d);
    if(isfinite(d2)) {
      const float c=fminf(1.f,dmax*rsqrtf(fmaxf(d2,1e-20f)));
      p.x=fmaf(c,d.x,x.x);p.y=fmaf(c,d.y,x.y);p.z=fmaf(c,d.z,x.z);
      const float3 actual=sub(p,x);
      if (!(dot(actual,actual)<=1.001f*dmax*dmax)) p=x;
    }
  }
  float f[3] = {p.x * box.invL.x, p.y * box.invL.y, p.z * box.invL.z};
  float L[3] = {box.L.x, box.L.y, box.L.z};
  int N[3] = {nc.x, nc.y, nc.z}, c[3];
  float w[3];
  for (int d = 0; d < 3; ++d) {
    float fr = f[d] - floorf(f[d]);
    c[d] = min((int)(fr * N[d]), N[d] - 1);
    w[d] = fr * L[d];
  }
  const unsigned int col = c[0] + nc.x * c[1];
  const int cell = col + nc.x * nc.y * c[2];
  atomColumn[a] = column_bit(col);
  const float4 sh = make_float4(w[0] - p.x, w[1] - p.y, w[2] - p.z, 0.0f);
  shift[a] = sh;
  if constexpr (RoleTravel) p.w=safe2;
  posRef[a] = p;
  unsigned key = (unsigned)a;
  if constexpr (Mode != 0) {
    // As in the original reorder, reference geometry is predictive only
    // when enabled. When absent p == x, including the forced/no-velocity path.
    if (morton) key |= cell_sort_code(p, sh, make_int3(c[0],c[1],c[2]), invEdge, roleSort,
                                      roleSort&&lj_active(ljRows,type[a])) << 26;
  }
  if constexpr (Mode == 1) {
    const int prior = cellSlot[a];
    auto* keysAtSlot = reinterpret_cast<unsigned int*>(cellAtom);
    if (prior >= 0 && prior / kCap == cell) {
      keysAtSlot[prior] = key;
    } else {
      if (prior >= 0) keysAtSlot[prior] = kNoSortKey;
      const int slot = atomicAdd(count+cell,1);
      if (slot < kCap) arrivalKeys[cell*kCap+slot] = key;
      else { cellSlot[a] = -1; status[kCellOverflow] = 1; }
    }
    return;
  }
  cellSlot[a] = -1;  // set by reorder (stays -1 for an atom lost to a cell overflow)
  int slot = atomicAdd(count + cell, 1);
  if (slot < kCap) reinterpret_cast<unsigned int*>(cellAtom)[cell * kCap + slot] = key;
  else status[kCellOverflow] = 1;
}

// One block (kCap threads) per cell: order the cell's atoms by index (deterministic), then
// fill wrapped positions, charges and types.
__global__ void order_cells_kernel(int* count, int* hashCount, int* cellAtom, int* cellType, float4* cellPos,
                                   const float4* __restrict__ pos, const float4* __restrict__ shift,
                                   const float* __restrict__ charge, const int* __restrict__ type,
                                   int* cellSlot, const int* __restrict__ status, int3 nc, float3 invEdge,
                                   int morton, const unsigned int* __restrict__ atomColumn,
                                   const int* __restrict__ exclStart, const int* __restrict__ excl,
                                   unsigned int* __restrict__ columnFilter,
                                   const float4* __restrict__ posRef, float4* cellAnchor,
                                   unsigned ljRows,bool roleSort) {
  if (!status[kRebuild]) return;
  __shared__ unsigned long long keys[kCap];
  const int t = threadIdx.x;
  const int cell = blockIdx.x;
  int cnt = min(hashCount[cell], kCap);
  int a = t < cnt ? cellAtom[cell * kCap + t] : 0x7fffffff;
  float4 p = make_float4(0.0f, 0.0f, 0.0f, 0.0f), s = p;
  unsigned int code = 0;
  if (t < cnt) {
    p = pos[a];
    s = shift[a];
    if (morton) {  // 4 x 4 x 4 sub-boxes of the cell, Morton (Z-curve) order
      const int3 c = make_int3(cell % nc.x, (cell / nc.x) % nc.y, cell / (nc.x * nc.y));
      code=cell_sort_code(cellAnchor?posRef[a]:p,s,c,invEdge,roleSort,roleSort&&lj_active(ljRows,type[a]));
    }
  }
  const unsigned long long key = ((unsigned long long)code << 32) | (unsigned int)a;
  keys[t] = key;
  __syncthreads();
  if (t < cnt) {
    int rank = 0;
    for (int u = 0; u < cnt; ++u) rank += keys[u] < key;
    cellAtom[cell * kCap + rank] = a;
    cellSlot[a] = cell * kCap + rank;
    cellType[cell * kCap + rank] = type[a];
    unsigned int mask = 0;
    for (int j = exclStart[a], end = exclStart[a+1]; j < end; ++j) mask |= atomColumn[excl[j]];
    columnFilter[cell * kCap + rank] = mask;
    cellPos[cell * kCap + rank] = make_float4(p.x + s.x, p.y + s.y, p.z + s.z, charge[a]);
    if (cellAnchor) {
      const float4 r=posRef[a];
      cellAnchor[cell*kCap+rank]=make_float4(r.x+s.x,r.y+s.y,r.z+s.z,0.f);
    }
  }
  if (t == 0) { count[cell] = cnt; hashCount[cell] = 0; }
}

__device__ __forceinline__ void warp_sort_cell(int lane, bool big, unsigned& k0, unsigned& k1) {
#pragma unroll
  for(int span=2;span<=32;span<<=1) {
    const bool down0 = (lane & span) != 0;
    const bool down1 = ((lane+32) & span) != 0;
#pragma unroll
    for(int hop=span/2;hop;hop>>=1) {
      const bool high = (lane & hop) != 0;
      const unsigned q0 = __shfl_xor_sync(0xffffffffu,k0,hop);
      k0 = high != down0 ? max(k0,q0) : min(k0,q0);
      if (big) {
        const unsigned q1 = __shfl_xor_sync(0xffffffffu,k1,hop);
        k1 = high != down1 ? max(k1,q1) : min(k1,q1);
      }
    }
  }
  if (big) {
    const unsigned lo=min(k0,k1), hi=max(k0,k1);
    k0=lo; k1=hi;
#pragma unroll
    for (int hop=16;hop;hop>>=1) {
      const bool high = (lane & hop) != 0;
      const unsigned q0=__shfl_xor_sync(0xffffffffu,k0,hop), q1=__shfl_xor_sync(0xffffffffu,k1,hop);
      k0=high ? max(k0,q0) : min(k0,q0);
      k1=high ? max(k1,q1) : min(k1,q1);
    }
  }
}

// Merge old occupied slots (some may be tombstones) with appended arrivals.
// Normally the padded total fits one 32-lane network. Dense cells retain the
// 64-key network; a shared-memory fallback removes tombstones if the combined
// padded total exceeds capacity. Only the resulting live occupancy counts.
template<bool Refill>
__global__ void order_merged_cells(int nCells, int* __restrict__ count, int* __restrict__ inCount,
                                     const unsigned* __restrict__ inKey, int* __restrict__ cellAtom,
                                     int* __restrict__ cellType, float4* __restrict__ cellPos,
                                     const float4* __restrict__ pos, const float4* __restrict__ shift,
                                     const float* __restrict__ charge, const int* __restrict__ type,
                                     int* __restrict__ cellSlot, int* __restrict__ status,
                                     const unsigned* __restrict__ atomColumn, const int* __restrict__ exclStart,
                                     const int* __restrict__ excl, unsigned* __restrict__ columnFilter,
                                     const float4* __restrict__ posRef, float4* __restrict__ cellAnchor) {
  if (!status[kRebuild]) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cell = blockIdx.x * kCellSortWarps + warp;
  if (cell >= nCells) return;
  const int rawOld = Refill && lane == 0 ? count[cell] : 0;
  const int rawIn = lane == 0 ? inCount[cell] : 0;
  const int old = min(kCap, __shfl_sync(0xffffffffu, rawOld, 0));
  const int incoming = min(kCap, __shfl_sync(0xffffffffu, rawIn, 0));
  const int span = old + incoming;
  const bool big = span > 32;
  const auto* prior = reinterpret_cast<const unsigned*>(cellAtom) + cell*kCap;
  const unsigned* arrive = Refill ? inKey + cell*kCap : prior;
  unsigned k0=kNoSortKey, k1=kNoSortKey;
  int cnt;
  if (!Refill || span <= kCap) {
    auto key_for = [&](int s) {
      return s < old ? prior[s] : s < span ? arrive[s-old] : kNoSortKey;
    };
    k0 = key_for(lane);
    if (big) k1 = key_for(lane+32);
    cnt = __popc(__ballot_sync(0xffffffffu, k0 != kNoSortKey));
    if (big) cnt += __popc(__ballot_sync(0xffffffffu, k1 != kNoSortKey));
  } else {
    __shared__ unsigned scratch[kCellSortWarps][kCap];
    const unsigned p0 = lane < old ? prior[lane] : kNoSortKey;
    const unsigned p1 = lane+32 < old ? prior[lane+32] : kNoSortKey;
    const unsigned m0 = __ballot_sync(0xffffffffu, p0 != kNoSortKey);
    const unsigned m1 = __ballot_sync(0xffffffffu, p1 != kNoSortKey);
    const unsigned earlier = (1u << lane) - 1u;
    const int p0Count = __popc(m0), retained = p0Count + __popc(m1);
    if (p0 != kNoSortKey) scratch[warp][__popc(m0 & earlier)] = p0;
    if (p1 != kNoSortKey) scratch[warp][p0Count + __popc(m1 & earlier)] = p1;
    if (retained + incoming > kCap && lane == 0) atomicExch(status + kCellOverflow, 1);
    for (int k=lane; k<incoming; k+=32) {
      const unsigned a = arrive[k];
      if (retained + k < kCap) scratch[warp][retained + k] = a;
      else cellSlot[a & kSortAtomMask] = -1;
    }
    __syncwarp();
    cnt = min(kCap, retained + incoming);
    if (lane < cnt) k0 = scratch[warp][lane];
    if (lane+32 < cnt) k1 = scratch[warp][lane+32];
  }
  // No lane can overwrite a prior key until all lanes have loaded theirs.
  __syncwarp();
  if (lane == 0) {
    count[cell] = cnt;
    inCount[cell] = 0;
  }
  if (!cnt) return;
  warp_sort_cell(lane, big, k0, k1);
  auto writeKey = [&](int slot, unsigned key) {
    if (slot >= cnt) return;
    const int a = key & kSortAtomMask, dst = cell*kCap+slot;
    const float4 p=pos[a], sh=shift[a];
    cellAtom[dst]=a;
    cellSlot[a]=dst;
    cellType[dst]=type[a];
    unsigned int mask = 0;
    for (int j = exclStart[a], end = exclStart[a+1]; j < end; ++j) mask |= atomColumn[excl[j]];
    columnFilter[dst] = mask;
    cellPos[dst]=make_float4(p.x+sh.x,p.y+sh.y,p.z+sh.z,charge[a]);
    if (cellAnchor) {
      const float4 r = posRef[a];
      cellAnchor[dst]=make_float4(r.x+sh.x,r.y+sh.y,r.z+sh.z,0.f);
    }
  };
  writeKey(lane,k0);
  if (big) writeKey(lane+32,k1);
}

// Optional independent audit of all inverse mappings, membership, exact
// order, images, charges, types and exclusion columns after every rebuild.
__global__ void audit_refill_kernel(int n, int ncells, int3 nc, Box box, float3 invEdge, bool morton,
                                    const float4* pos, const float4* ref, const float4* shift,
                                    const int* count, const int* atom, const int* slot,
                                    const float4* cellPos, const float4* anchors, const float* charge,
                                    const int* type, const int* cellType, const unsigned* columns,
                                    const int* exclStart, const int* excl, const unsigned* filter,
                                    int* status,unsigned ljRows,bool roleSort) {
  if (!status[kRebuild]) return;
  const int a = blockIdx.x*blockDim.x+threadIdx.x;
  if (a>=n) return;
  bool ok = true;
  for (long long k=a; k<(long long)ncells*kCap; k+=n) {
    if (k%kCap >= count[k/kCap]) continue;
    const int ai=atom[k];
    if (ai<0 || ai>=n || slot[ai]!=k) ok=false;
  }
  const int k = slot[a];
  if (k<0 || (long long)k>=(long long)ncells*kCap) ok=false;
  else {
    const int cell=k/kCap, t=k%kCap;
    ok &= t<count[cell] && atom[k]==a;
    const float4 p=pos[a], r=ref[a], sh=shift[a], live=cellPos[k];
    const float hx=r.x*box.invL.x,hy=r.y*box.invL.y,hz=r.z*box.invL.z;
    const float fx=hx-floorf(hx),fy=hy-floorf(hy),fz=hz-floorf(hz);
    const int3 c=make_int3(min((int)(fx*nc.x),nc.x-1),min((int)(fy*nc.y),nc.y-1),min((int)(fz*nc.z),nc.z-1));
    ok &= cell==c.x+nc.x*(c.y+nc.y*c.z);
    ok &= sh.x==fmaf(fx,box.L.x,-r.x) && sh.y==fmaf(fy,box.L.y,-r.y) && sh.z==fmaf(fz,box.L.z,-r.z);
    ok &= columns[a]==column_bit(c.x+nc.x*c.y);
    ok &= live.x==p.x+sh.x && live.y==p.y+sh.y && live.z==p.z+sh.z && live.w==charge[a];
    ok &= cellType[k]==type[a];
    if (anchors) {
      const float4 x=anchors[k];
      ok &= x.x==r.x+sh.x && x.y==r.y+sh.y && x.z==r.z+sh.z && x.w==0.f;
    } else ok &= r.x==p.x && r.y==p.y && r.z==p.z;
    unsigned mask=0;
    for (int q=exclStart[a]; q<exclStart[a+1]; ++q) mask|=columns[excl[q]];
    ok &= mask==filter[k];
    if (t>0) {
      const int b=atom[k-1];
      if (b<0 || b>=n) ok=false;
      else {
        const unsigned ca=morton ? cell_sort_code(r,sh,c,invEdge,roleSort,roleSort&&lj_active(ljRows,type[a])) : 0;
        const unsigned cb=morton ? cell_sort_code(ref[b],shift[b],c,invEdge,roleSort,roleSort&&lj_active(ljRows,type[b])) : 0;
        ok &= cb<ca || (cb==ca && b<a);
      }
    }
  }
  if (!ok) atomicExch(status+kRefillMismatch,1);
}

// ---------------------------------------------------------------- stencil helpers

struct StencilShared {
  int cum[kStencil + 1];  // cumulative atom counts over the 17 stencil slots
  // One aligned shared load supplies both a cell's base and its periodic shift.
  float4 geom[kStencil];  // xyz = image shift, w = encoded physical cell index
  __device__ __forceinline__ int cell(int s) const { return __float_as_int(geom[s].w); }
};

// Load the stencil of `home` into shared memory (one warp).
__device__ __forceinline__ void load_stencil(StencilShared& sh, int home, const int* __restrict__ count,
                                             const int* __restrict__ stencilCell,
                                             const float4* __restrict__ stencilShift) {
  int lane = threadIdx.x;
  int cnt = 0;
  if (lane < kStencil) {
    int c = stencilCell[home * kStencil + lane];
    float4 p = stencilShift[home * kStencil + lane];
    p.w = __int_as_float(c);
    sh.geom[lane] = p;
    cnt = min(count[c], kCap);  // an overflowing cell is reported by check(); never index past it
  }
  // inclusive scan over the warp
  int v = cnt;
  for (int o = 1; o < 32; o <<= 1) {
    int u = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += u;
  }
  if (lane < kStencil) sh.cum[lane + 1] = v;
  if (lane == 0) sh.cum[0] = 0;
  __syncwarp();
}

// Stencil slot containing flat index ii, searching slots [first, last).
__device__ __forceinline__ int slot_of(const StencilShared& sh, int ii, int first, int last) {
  int c = first;
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    if (delta <= last - first) {
      const int m = min(c + delta, last);
      if (ii >= sh.cum[m]) c = m;
    }
  }
  return c;
}

// ---------------------------------------------------------------- bpairs

// One block per home cell; each warp scans 32 tower atoms (four 8-atom i-sets) against the j atoms.
// J uses only home [2] and plate [5..16]. Re-encode 16 as the unused 0.
__device__ __forceinline__ int j_slot(unsigned pp) {
  const int c = (pp >> 6) & 15u;
  return c ? c : 16;
}

constexpr int kBpairsWarps = 4;  // 2 and 3 measured slower

struct BuildPairArgs {
  const int* cellSlot;
  const int* exclStart;
  const int* excl;
  float3 listR2;
  int* status;
  const unsigned int* columnFilter;
  const unsigned int* homeColumn;
  const float4* anchor;
  unsigned ljRows;
  const float4* homeCenter;
  Role3List role3;
};




// A_j * B_i = |Q(p_j)-Q(p_i)|^2, with Q the RN binary16 grid in
// coordinates local to the home-cell center. The two norm terms each
// use a high half plus its low half residual. Input entries are exact
// halves and the SM accumulates in FP32 or higher. Eligibility is padded
// by the local coordinate rounding bound, then a separate FP margin.
struct TensorPairStage { uint4 mat[kBpairsWarps][32]; };
__device__ __forceinline__ unsigned join16(unsigned a, unsigned b) { return (a & 65535u) | (b << 16); }
__device__ __forceinline__ unsigned half_word(float x) { return __half_as_ushort(__float2half_rn(x)); }
__device__ __forceinline__ bool inside_half_domain(float3 p) {
  return fabsf(p.x) <= 16.f && fabsf(p.y) <= 16.f && fabsf(p.z) <= 16.f;
}
__device__ __forceinline__ float3 center_tensor(float3 p, float4 o) {
  return make_float3(p.x-o.x, p.y-o.y, p.z-o.z);
}
template<bool J>
__device__ __forceinline__ uint4 pack_tensor(float3 p,float base2,unsigned last) {
  const __half x=__float2half_rn(p.x), y=__float2half_rn(p.y), z=__float2half_rn(p.z);
  const float xq=__half2float(x), yq=__half2float(y), zq=__half2float(z);
  const float n=fmaf(xq,xq,fmaf(yq,yq,zq*zq))-base2;
  const __half hn=__float2half_rn(n);
  const unsigned hi=__half_as_ushort(hn), lo=half_word(n-__half2float(hn));
  constexpr unsigned one=0x3c00u;
  if constexpr (J) {
    return make_uint4(join16(half_word(-2.f*xq),half_word(-2.f*yq)),
                      join16(half_word(-2.f*zq),hi), join16(lo,one), join16(one,last));
  } else {
    return make_uint4(join16(__half_as_ushort(x),__half_as_ushort(y)),
                      join16(__half_as_ushort(z),one), join16(one,hi), join16(lo,last));
  }
}
__device__ __forceinline__ float4 tensor_squared(unsigned a0,unsigned a1,unsigned b) {
  float4 d{};
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
      : "=f"(d.x),"=f"(d.y),"=f"(d.z),"=f"(d.w)
      : "r"(a0),"r"(a1),"r"(b),"f"(0.f));
#endif
  return d;
}

// For a_i=1 iff atom i has an active LJ row the squared list radius is
// E + (M-E)(a_i+a_j) + (L+E-2*M)a_i*a_j, with E,M,L squared limits.
// Fold the linear terms into the existing split norms and the product into
// the eighth feature. Uniform skin is the case M=E, identical to the old fit.
// Keep negative zero as a harmless extra candidate. All inputs finite.
__device__ __forceinline__ unsigned pack_tensor_signs(float4 d) {
  return (__float_as_uint(d.x)>>31) | ((__float_as_uint(d.y)&0x80000000u)>>30) |
         ((__float_as_uint(d.z)&0x80000000u)>>23) | ((__float_as_uint(d.w)&0x80000000u)>>22);
}
__device__ __forceinline__ unsigned tensor_masks(const unsigned *mat,const unsigned *b,int lane) {
  const unsigned a0=mat[lane], a1=mat[lane+32], a2=mat[lane+64], a3=mat[lane+96];
  unsigned bits=0;
#pragma unroll
  for(int group=0;group<4;++group) {
    const float4 lo=tensor_squared(a0,a1,b[group]);
    const float4 hi=tensor_squared(a2,a3,b[group]);
    const unsigned m0=pack_tensor_signs(lo);
    const unsigned m1=pack_tensor_signs(hi);
    unsigned u=(m0 | (m1<<16)) << (2*(lane&3));
    u |= __shfl_xor_sync(0xffffffffu,u,1);
    u |= __shfl_xor_sync(0xffffffffu,u,2);
    const unsigned v=__shfl_sync(0xffffffffu,u,4*(lane&7));
    const unsigned tag=(v>>(8*(lane>>3)))&255u;
    bits |= tag<<(8*group);
  }
  return bits;
}

__device__ __forceinline__ float pick_role3(float3 v, int r) {
  return r==0 ? v.x : (r==1 ? v.y : v.z);
}
__device__ __forceinline__ unsigned role3_product(unsigned t,int r) {
  return r==0 ? 0u : (r==1 ? (t&65535u) : (t>>16));
}

template<bool ShortCoulomb, bool Tensor=false, bool Role3=false>
__device__ __forceinline__ void build_cell_pairs(const StencilShared& sh,
    int home, int warp, int lane, float4* ipos,
    const int* __restrict__ cellAtom, const int* __restrict__ cellSlot, const int* __restrict__ cellType,
    const float4* __restrict__ cellPos, bool packType,
    const int* __restrict__ exclStart, const int* __restrict__ excl,
    float3 listR2, unsigned int* __restrict__ bpairs, int* __restrict__ pairsSize,
    int* status, const unsigned int* __restrict__ columnFilter,
    const unsigned int* __restrict__ homeColumn, unsigned ljRows,
    const float4* homeCenter, uint4* mat, const Role3List& role3) {
  const unsigned int homeBit = homeColumn[home];
  const int towerSize = sh.cum[kTower];
  const int homeBegin = sh.cum[kHome], homeCount = sh.cum[kHome+1]-homeBegin;
  const int jEnd = homeCount + sh.cum[kStencil] - towerSize;
  const int nIsets = (towerSize + 31) / 32;
  if (nIsets > kIsets) {
    if (lane == 0 && warp == 0) status[kIsetOverflow] = 1;
    return;
  }
  float4 o{};
  const float rlist2=listR2.z;
  float tensorL=0.f, tensorM=0.f, tensorE=0.f, linear=0.f;
  unsigned delta=0;
  if constexpr (Tensor) {
    o=homeCenter[home];
    auto padded=[](float r2){return r2 + .0272f*sqrtf(r2) + .04f;};
    tensorL=padded(rlist2);
    if constexpr (!Role3) {
      tensorM=ShortCoulomb?padded(listR2.y):tensorL;
      tensorE=ShortCoulomb?padded(listR2.x):tensorL;
      linear=tensorM-tensorE;
      delta=__half_as_ushort(__float2half_rd((tensorM-tensorL)+linear));
    }
  }
  for (int s = warp; s < kIsets; s += kBpairsWarps) {
    if (s >= nIsets) {
      if (lane < kSub) pairsSize[home * kLists + s * kSub + lane] = 0;
      continue;
    }
    // i atoms: 32 consecutive tower atoms
    int ii = s * 32 + lane;
    float3 local{};
    bool ljI=false;
    int iRole=0;
    __syncwarp();
    if (ii < towerSize) {
      int c = slot_of(sh, ii, 0, kTower);
      int src = sh.cell(c) * kCap + (ii - sh.cum[c]);
      float3 p = add3(cellPos[src], sh.geom[c]);
      const int type=ShortCoulomb?cellType[src]:0;
      ljI= !ShortCoulomb || lj_active(ljRows,type);
      if constexpr (Role3) iRole=ljI ? (lj_active(role3.oxygenRows,type)?1:2):0;
      ipos[lane] = make_float4(p.x,p.y,p.z,Role3?float(iRole):(ljI?1.f:0.f));
      if constexpr (Tensor) local=center_tensor(p,o);
    }
    bool iDomain=false;
    unsigned bs[4]{};
    if constexpr (Tensor) {
      iDomain=fmaxf(fmaxf(tensorL,tensorE),tensorM)<4000.f && __all_sync(0xffffffffu,inside_half_domain(local));
#if __CUDA_ARCH__ < 800
      iDomain=false;
#endif
      if (iDomain) {
        if constexpr (Role3) mat[lane]=pack_tensor<false>(local,pick_role3(role3.squaredOffsets,iRole),role3_product(role3.halfProduct,iRole));
        else mat[lane]=pack_tensor<false>(local,ljI?linear:0.f,ljI?0x3c00u:0u);
      }
    }
    __syncwarp();
    if constexpr (Tensor) if (iDomain) {
      const unsigned *m=reinterpret_cast<unsigned*>(mat);
#pragma unroll
      for (int i=0;i<4;++i) bs[i]=m[lane+32*i];
      __syncwarp();
    }
    const int iCount = min(32, towerSize - s * 32);
    int n[kSub];
#pragma unroll
    for (int q = 0; q < kSub; ++q) n[q] = 0;
    for (int jbase = 0; jbase < jEnd; jbase += 32) {
      int jj = jbase + lane;
      unsigned int bits = 0, packed = 0;
      int cj=0,jtid=0,jphys=0,src=0,aj=0,iHi=0;
      float3 pj{};
      bool ljJ=!ShortCoulomb;
      int jRole=0;
      if (jj < jEnd) {
        // j spans the home cell followed by the plate, not the two
        // negative towers lying between them in the shared stencil.
        jphys = jj + (jj < homeCount ? homeBegin : towerSize-homeCount);
        cj = jj < homeCount ? kHome : slot_of(sh, jphys, kTower, kStencil);
        jtid = jphys - sh.cum[cj];
        src = sh.cell(cj) * kCap + jtid;
        pj = add3(cellPos[src], sh.geom[cj]);
        aj = cellAtom[src];
        if constexpr (ShortCoulomb) {
          const int type=cellType[src];
          ljJ=lj_active(ljRows,type);
          if constexpr (Role3) jRole=ljJ ? (lj_active(role3.oxygenRows,type)?1:2):0;
        }
        // home-cell j atoms pair only with upper-tower/home i atoms of lower index
        // The positive tower and earlier atoms of the home cell are
        // precisely the prefix [0,jphys) of this continuous ordering.
        iHi = cj == kHome ? min(iCount, jphys - s * 32) : iCount;
        // Form the geometric mask without topology-dependent branches or
        // exclusion bitmap loads in the distance loop.
      }
      bool usedTensor=false;
      if constexpr (Tensor) {
        const float3 jp=jj<jEnd ? center_tensor(pj,o) : float3{};
        if (iDomain && __all_sync(0xffffffffu,inside_half_domain(jp))) {
          if constexpr (Role3) mat[lane]=pack_tensor<true>(jp,pick_role3(role3.squaredOffsets,jRole),role3_product(role3.halfProduct,jRole)^0x8000u);
          else mat[lane]=pack_tensor<true>(jp,ljJ?tensorM:tensorE,ljJ?delta:0u);
          __syncwarp();
          bits=tensor_masks(reinterpret_cast<unsigned*>(mat),bs,lane);
          bits=iHi>0 ? bits & (0xffffffffu>>(32-iHi)) : 0u;
          __syncwarp();
          usedTensor=true;
        }
      }
      if (jj < jEnd) {
        if (iHi > 0) {
          if (!usedTensor) {
#pragma unroll 8
            for (int b=0; b<iHi; ++b) {
              const float4 pi=ipos[b];
              const float dx=pj.x-pi.x,dy=pj.y-pi.y,dz=pj.z-pi.z;
              const float r2=dx*dx+dy*dy+dz*dz;
              float lim;
              if constexpr (Role3) {
                const float r=(ljJ && pi.w!=0.f?role3.support.y:role3.support.x)+
                              pick_role3(role3.budget,int(pi.w))+pick_role3(role3.budget,jRole);
                lim=r*r;
              } else {
                lim = !ShortCoulomb ? rlist2 :
                      ljJ ? (pi.w!=0.f?rlist2:listR2.y) : (pi.w!=0.f?listR2.y:listR2.x);
              }
              bits |= (unsigned)(r2<lim)<<b;
            }
          }
          // Exclusions are symmetric. Map each excluded partner of j
          // directly to this tile's i bit through its current cell slot.
          // This only gates the partner lookup. The exact cell and lane
          // tests below remain the sole authority for removing mask bits.
          if (bits && (columnFilter[src] & homeBit)) for (int x=exclStart[aj],end=exclStart[aj+1]; x<end; ++x) {
            const int physical=cellSlot[excl[x]];
            if (physical<0) continue;
            const int c=physical/kCap,t=physical%kCap;
#pragma unroll
            for (int ci=0;ci<kTower;++ci) if (sh.cell(ci)==c) {
              const unsigned b=sh.cum[ci]+t-s*32;
              if (b<32) bits&=~(1u<<b);
            }
          }
        }
        // Stencil counts and ranks do not change while the list is retained.
        // jphys = sh.cum[cj] + jtid, so cache that exact index here.
        packed = ((unsigned(cj) & 15u) << 6) | unsigned(jtid) |
                 (unsigned(min(jphys, kStageEnd)) << 10);
        if (packType) packed |= unsigned(cellType[src]) << 19;
      }
#pragma unroll
      for (int q = 0; q < kSub; ++q) {
        const unsigned int sub = (bits >> (q * kW)) & 0xFFu;
        unsigned int vote = __ballot_sync(0xffffffffu, sub != 0);
        if (sub) {
          int idx = n[q] + __popc(vote & ((1u << lane) - 1u));
          if (idx < kPairs) {
            // pre-rotate so that bit ur of the stored mask refers to i (idx + ur) % kW of the i-set
            const int r = idx & (kW - 1);
            unsigned int rot = ((sub >> r) | (sub << (kW - r))) & 0xFFu;
            bpairs[((size_t)home * kLists + s * kSub + q) * kPairs + idx] = (rot << 24) | packed;
          } else {
            status[kPairOverflow] = 1;
          }
        }
        n[q] += __popc(vote);
      }
    }
    if (lane == 0)
      for (int q = 0; q < kSub; ++q) pairsSize[home * kLists + s * kSub + q] = min(n[q], kPairs);
  }
}

// On the cache path every CTA warp consumes the same J anchor fragment.
// I has at most one 32-atom set per warp. First transpose I into each
// warp's B registers, then reuse all of the ordinary 4 KiB build scratch
// for shared J fragments. If either side leaves the baseline tensor
// numeric domain, rebuild using the original implementation. Packed J
// metadata borrows the block's LJ shared storage before that table is loaded.
constexpr int kJAnchorCapacity=256;
__device__ __forceinline__ unsigned two_sign_bytes(float x,float y) {
  unsigned r;
  // All-ones low byte iff sign bit of x is set, similarly byte 1 for y.
  // Upper bytes unused; x/y are consumed as raw 32-bit register contents.
  asm("prmt.b32 %0,%1,%2,0x00fb;" : "=r"(r) : "f"(x), "f"(y));
  return r;
}
__device__ __forceinline__ unsigned pack_sign_bytes(float4 lo,float4 hi) {
  const unsigned even=__byte_perm(two_sign_bytes(lo.x,lo.z),two_sign_bytes(hi.x,hi.z),0x5410);
  const unsigned odd=__byte_perm(two_sign_bytes(lo.y,lo.w),two_sign_bytes(hi.y,hi.w),0x5410);
  return (even&0x01010101u)|(odd&0x02020202u);
}
__device__ __forceinline__ unsigned cached_tensor_masks(const unsigned *mat,const unsigned *b,int lane) {
  const unsigned a0=mat[lane], a1=mat[lane+32], a2=mat[lane+64], a3=mat[lane+96];
  unsigned bits=0;
#pragma unroll
  for(int group=0;group<4;++group) {
    const float4 lo=tensor_squared(a0,a1,b[group]);
    const float4 hi=tensor_squared(a2,a3,b[group]);
    const unsigned signs=pack_sign_bytes(lo,hi);
    unsigned u=signs<<(2*(lane&3));
    u |= __shfl_xor_sync(0xffffffffu,u,1);
    u |= __shfl_xor_sync(0xffffffffu,u,2);
    // In lanes (4*jpair+rowgroup), gather the matching byte of all
    // four I groups. One final full-warp gather transposes to each J.
    const unsigned tag=(u>>(8*(lane&3)))&255u;
    bits |= tag<<(8*group);
  }
  bits=__shfl_sync(0xffffffffu,bits,4*(lane&7)+(lane>>3));
  return bits;
}

__device__ __forceinline__ bool build_cell_pairs_cached(const StencilShared& sh,
    int home,int warp,int lane,uint4* cache,unsigned* meta,int metaCapacity,const int* __restrict__ cellAtom,
    const int* __restrict__ cellSlot,const int* __restrict__ cellType,
    const float4* __restrict__ cellPos,const int* __restrict__ exclStart,
    const int* __restrict__ excl,float3 listR2,unsigned* __restrict__ bpairs,
    int* __restrict__ pairsSize,int* status,const unsigned* __restrict__ columnFilter,
    const unsigned* __restrict__ homeColumn,unsigned ljRows,const float4* homeCenter,
    const Role3List& role3) {
  const int towerSize=sh.cum[kTower], nIsets=(towerSize+31)/32;
  const int homeBegin=sh.cum[kHome],homeCount=sh.cum[kHome+1]-homeBegin;
  const int jEnd=homeCount+sh.cum[kStencil]-towerSize;
  if (nIsets<2 || nIsets>kBpairsWarps || jEnd>kJAnchorCapacity) return false;
  if (jEnd>metaCapacity) return false;
#if __CUDA_ARCH__ < 800
  return false;
#endif
  const float4 o=homeCenter[home];
  const float r2=listR2.z+.0272f*sqrtf(listR2.z)+.04f;
  if (!(r2<4000.f)) return false;
  const int tid=warp*32+lane;
  float3 local{};
  int role=0;
  if (tid<towerSize) {
    const int slot=slot_of(sh,tid,0,kTower),src=sh.cell(slot)*kCap+tid-sh.cum[slot];
    local=center_tensor(add3(cellPos[src],sh.geom[slot]),o);
    const int type=cellType[src];
    role=lj_active(ljRows,type)?(lj_active(role3.oxygenRows,type)?1:2):0;
  }
  if (!__syncthreads_and(inside_half_domain(local))) return false;
  cache[tid]=pack_tensor<false>(local,pick_role3(role3.squaredOffsets,role),role3_product(role3.halfProduct,role));
  __syncwarp();
  unsigned bs[4];
#pragma unroll
  for(int q=0;q<4;++q) bs[q]=reinterpret_cast<unsigned*>(cache+32*warp)[lane+32*q];
  __syncthreads();
  auto makeJ=[&](int jj) {
    float3 jp{};
    int r=0;
    if (jj<jEnd) {
      const int jphys=jj+(jj<homeCount?homeBegin:towerSize-homeCount);
      const int slot=jj<homeCount?kHome:slot_of(sh,jphys,kTower,kStencil);
      const int src=sh.cell(slot)*kCap+jphys-sh.cum[slot];
      jp=center_tensor(add3(cellPos[src],sh.geom[slot]),o);
      const int type=cellType[src];
      meta[jj]=((unsigned(slot)&15u)<<6)|unsigned(jphys-sh.cum[slot])|
                                      (unsigned(min(jphys,kStageEnd))<<10)|(unsigned(type)<<19);
      r=lj_active(ljRows,type)?(lj_active(role3.oxygenRows,type)?1:2):0;
    }
    const bool valid=inside_half_domain(jp);
    if (valid) cache[jj]=pack_tensor<true>(jp,pick_role3(role3.squaredOffsets,r),role3_product(role3.halfProduct,r)^0x8000u);
    return valid;
  };
  // Threads of a warp agree whether their 32-element chunk exists. The
  // last chunk fills its invalid lanes with the baseline padding vector.
  bool validJ=true;
  if (32*warp<jEnd) validJ=makeJ(tid);
  if (32*(warp+kBpairsWarps)<jEnd) validJ=makeJ(tid+32*kBpairsWarps) && validJ;
  if (!__syncthreads_and(validJ)) return false;
  // First write zeros to every unused I row, including overflow reserve.
  // No used size is touched by these stores (disjoint intervals).
  const int liveRows=nIsets*kSub;
  if (tid>=liveRows && tid<kLists) pairsSize[home*kLists+tid]=0;
  if (warp>=nIsets) return true;
  const unsigned homeBit=homeColumn[home];
  const int s=warp, iCount=min(32,towerSize-s*32);
  int n[kSub];
#pragma unroll
  for (int q = 0; q < kSub; ++q) n[q] = 0;
  for (int jbase = 0; jbase < jEnd; jbase += 32) {
    int jj = jbase + lane;
    unsigned packed=0;
    int src=0,aj=0,iHi=0;
    if (jj < jEnd) {
      packed=meta[jj];
      const int cj=j_slot(packed), jtid=packed&63u;
      src=sh.cell(cj)*kCap+jtid;
      aj=cellAtom[src];
      iHi=cj==kHome ? min(iCount,sh.cum[cj]+jtid-s*32) : iCount;
    }
    unsigned bits=cached_tensor_masks(reinterpret_cast<unsigned*>(cache+jbase),bs,lane);
    bits=iHi>0 ? bits & (0xffffffffu>>(32-iHi)) : 0u;
    if (jj < jEnd && iHi > 0) {
      // Exclusions are symmetric. Map each excluded partner of j
      // directly to this tile's i bit through its current cell slot.
      // This only gates the partner lookup. The exact cell and lane
      // tests below remain the sole authority for removing mask bits.
      if (bits && (columnFilter[src] & homeBit)) for (int x=exclStart[aj],end=exclStart[aj+1]; x<end; ++x) {
        const int physical=cellSlot[excl[x]];
        if (physical<0) continue;
        const int c=physical/kCap,t=physical%kCap;
#pragma unroll
        for (int ci=0;ci<kTower;++ci) if (sh.cell(ci)==c) {
          const unsigned b=sh.cum[ci]+t-s*32;
          if (b<32) bits&=~(1u<<b);
        }
      }
    }
#pragma unroll
    for (int q = 0; q < kSub; ++q) {
      const unsigned int sub = (bits >> (q * kW)) & 0xFFu;
      unsigned int vote = __ballot_sync(0xffffffffu, sub != 0);
      if (sub) {
        int idx = n[q] + __popc(vote & ((1u << lane) - 1u));
        if (idx < kPairs) {
          // pre-rotate so that bit ur of the stored mask refers to i (idx + ur) % kW of the i-set
          const int r = idx & (kW - 1);
          unsigned int rot = ((sub >> r) | (sub << (kW - r))) & 0xFFu;
          bpairs[((size_t)home * kLists + s * kSub + q) * kPairs + idx] = (rot << 24) | packed;
        } else {
          status[kPairOverflow] = 1;
        }
      }
      n[q] += __popc(vote);
    }
  }
  if (lane == 0)
    for (int q = 0; q < kSub; ++q) pairsSize[home * kLists + s * kSub + q] = min(n[q], kPairs);
  return true;
}

template<bool CheckCurrent = false, bool ShortCoulomb = false, bool Tensor=false, bool Role3=false>
__global__ void __launch_bounds__(32 * kBpairsWarps)
    bpairs_kernel(int nCells, const int* __restrict__ cellOrder, const int* __restrict__ count, const int* __restrict__ cellAtom, const int* __restrict__ cellSlot,
                  const int* __restrict__ cellType, bool packType,
                  const float4* __restrict__ cellPos, const int* __restrict__ stencilCell,
                  const float4* __restrict__ stencilShift, const int* __restrict__ exclStart,
                  const int* __restrict__ excl,
                  float3 listR2, unsigned int* bpairs, int* pairsSize, int* status,
                  const unsigned int* columnFilter, const unsigned int* homeColumn, unsigned ljRows,
                  const float4* homeCenter, Role3List role3) {
  if (!CheckCurrent && !status[kRebuild]) return;
  __shared__ StencilShared sh;
  // Each warp stages the coordinates of its own group of up to 32 i atoms.
  __shared__ float4 iposAll[kBpairsWarps][32];
  const int lane = threadIdx.x, warp = threadIdx.y;
  float4* ipos = iposAll[warp];
  const int home = cellOrder ? cellOrder[blockIdx.x] : blockIdx.x;
  if (warp == 0) load_stencil(sh, home, count, stencilCell, stencilShift);
  __syncthreads();

  __shared__ typename std::conditional<Tensor,TensorPairStage,int>::type ts;
  uint4* mat=nullptr;
  if constexpr (Tensor) mat=ts.mat[warp];
  build_cell_pairs<ShortCoulomb,Tensor,Role3>(sh, home, warp, lane, ipos, cellAtom, cellSlot, cellType, cellPos,
                   packType, exclStart, excl, listR2, bpairs, pairsSize, status, columnFilter, homeColumn, ljRows,homeCenter,mat,role3);
}

// Diagnostic only: all physical-cutoff entries must occur in the retained
// list, even on steps reusing an anchor from an earlier rebuild. Both lists
// use the same stencil and atom slots but the check uses current positions.
__global__ void check_cover_kernel(const int* nPred, const int* nCurrent,
                                   const unsigned* pred, const unsigned* current,
                                   int* status) {
  const int idx=blockIdx.x;
  const unsigned* src=pred+(size_t)idx*kPairs;
  const unsigned* ref=current+(size_t)idx*kPairs;
  const int n=nPred[idx], m=nCurrent[idx];
  // Decode the monotone logical (cell, rank) key, not the physical bit order.
  auto key=[](unsigned w){ return (unsigned(j_slot(w)) << 6) | (w & 63u); };
  auto unrot=[](unsigned w,int i) {
    unsigned v=w>>24;
    int r=i&7;
    return ((v<<r)|(v>>(8-r)))&255u;
  };
  bool bad=false;
  for(int j=threadIdx.x;j<m;j+=32) {
    const unsigned r=ref[j], k=key(r);
    int a=0,b=n;
    while(a<b) {
      int c=a+(b-a)/2;
      if(key(src[c])<k) a=c+1;else b=c;
    }
    if (a==n || key(src[a])!=k || (unrot(r,j)&~unrot(src[a],a))) bad=true;
  }
  if(__any_sync(0xffffffffu,bad) && threadIdx.x==0) atomicExch(status+kCoverMismatch,1);
}

// ---------------------------------------------------------------- pair forces

// One block per home cell, one warp per 8-atom i-set (i-sets beyond the block's warps are taken in
// turn); within a warp the i-set rotates through 8-lane segments by shuffles, as ACEMD did over 32.
// The warps share the cell's stencil; forces for the 17 x 64 stencil slots accumulate in shared
// memory and are added to the atoms' forces with global atomics once, at the end.
constexpr int kPairWarps = 4;
constexpr int kJ = 3;  // j entries per lane

struct JEntry {
  unsigned int pp;  // packed list word (one register)
  int type;
  float3 pos;
  float q;
  float3 f;
};

template <bool PACKED,bool CoulombOnly=false>
__device__ __forceinline__ JEntry load_j(const unsigned int* __restrict__ list, int idx, int psize, const StencilShared& sh,
                                         const float4* __restrict__ cellPos, const int* __restrict__ cellType) {
  JEntry j;
  unsigned int pp = idx < psize ? list[idx] : 0u;
  j.pp = pp;
  j.pos = make_float3(0.0f, 0.0f, 0.0f);
  j.q = 0.0f;
  j.type = 0;
  j.f = make_float3(0.0f, 0.0f, 0.0f);
  if (pp) {
    const int cj = j_slot(pp);
    const float4 image = sh.geom[cj];
    const int src = __float_as_int(image.w) * kCap + (pp & 63u);
    float4 p = cellPos[src];
    j.pos = add3(p, image);
    j.q = p.w;
    if constexpr(!CoulombOnly) {
      if constexpr(PACKED)j.type=(pp>>19)&31u;else j.type=cellType[src];
    }
  }
  return j;
}

// Interaction parameters: Ewald coefficient and the CHARMM switch (sw2 = switchdist^2,
// ids = 1 / (rc^2 - sw2)^3).
#ifndef ESP_DEG
#define ESP_DEG 7
#endif
constexpr int kEspA = ESP_DEG + 1, kEspDA = ESP_DEG;  // coefficients of A (degree ESP_DEG) and dA/dx
struct KernelParams {
  float alpha, sw2, corrRc2, ec2, corrIds, corrSw2, invd;
  float krf, crf;      // reaction field (no PME): E = qq (1/r + krf r^2 - crf); zero otherwise
  float ljSwA, ljSwB;
  int switching, esp;
  int swPoly;          // OpenMM's switch S(x) = 1 - 10x^3 + 15x^4 - 6x^5, x = (r - rsw)/(rc - rsw); 1-4 pairs unswitched
  float swR, swInvW;   // rsw, 1/(rc - rsw)
  float irc, irc2, irc3;                  // 1/rc, 1/rc^2, 1/rc^3 (ESP)
  // (2/rc) A(x) and (4/rc^3) dA/dx as power series in r^2 (x = r^2/rc^2), constants folded in
  float espA[kEspA], espDA[kEspDA];
  int sharedRamp;
  float nearSquare[4], nearSquareConst;
  float ljRamp[2][3], ljRampCut[2], ljRampShift[2];
  float c2A, c2InvWidth, c2C0, c2C1;
  float c2B,c2Id,c2Poly[2][9],c2Shift[2];
  // LJ-PME: C6_ij = c_i c_j (geometric), direct-space correction C6 (1 - g(beta r)) / r^6
  int ljpme;
  float ljpmeBeta2;
  float ljpmeIc6, ljpmeIc12, ljpmeCut;  // 1/rc^6, 1/rc^12, (1 - g(beta rc))/rc^6: OpenMM's per-pair potential shift
  float c6type[32];
  const float* c6atom;
  float c2VOrigin, c2VPoly[4];
};
__constant__ KernelParams cK;

// Power series sum c_k y^k (Horner), fixed length N
template <int N>
__device__ __forceinline__ float horner(const float* c, float y) {
  float s = c[N - 1];
#pragma unroll
  for (int k = N - 2; k >= 0; --k) s = fmaf(s, y, c[k]);
  return s;
}

// Power series sum c_k u^k with u = 2x - 1 (Horner, one FMA per term), fixed length N
template <int N>
__device__ __forceinline__ float cheb(const float* c, float x) {
  const float u = 2.0f * x - 1.0f;
  float s = c[N - 1];
#pragma unroll
  for (int k = N - 2; k >= 0; --k) s = fmaf(s, u, c[k]);
  return s;
}

// One pair: LJ (CHARMM switch) + erfc Coulomb, with the LJ table pre-scaled to (12A, 6B):
//   unswitched (dE/dr)/r = r^-2 L,  L = r^-6 (6B - 12A r^-6);  E_LJ = r^-6 (A r^-6 - B)
//   switched: S r^-2 L + (dS/dr)/r E_LJ, energy S E_LJ
// Horner in 1/r^2, then the lowest power. Only energy observers use this. Float: near the cutoff the primitive and
// its constant cancel, an absolute error of order the pair's (tiny) energy there, far below the limits; double ran on
// the FP64 pipe (1/64 of the FP32 rate on consumer GPUs) and made every energy evaluation of a switched System slow.
__device__ __forceinline__ float ramp_primitive(const float* t,float y,float yn) {
  return yn*fmaf(fmaf(t[0],y,t[1]),y,t[2]);
}

template <bool Square>
__device__ __forceinline__ float near_coulomb_coefficient(float r2,float ir,float ir2) {
  if constexpr(Square) {
    const float v=horner<4>(cK.nearSquare,r2);
    return fmaf(-v,v,fmaf(ir,ir2,cK.nearSquareConst));
  } else return ir * ir2 + horner<kEspDA>(cK.espDA,r2);
}

// Ext: the OpenMM switch (swPoly) and LJ-PME paths. Without them the force-only kernel fits in 64 registers with
// no stack (their runtime branches alone cost ~10% on TYK2), so they get their own instantiation. They never meet:
// with SWITCH, Ext is the OpenMM switch alone (LJ-PME is unswitched, the shared ramp replaces the OpenMM switch;
// set_kernel_params checks both); without SWITCH, Ext is LJ-PME alone.
// CoulombOnly: rows certified LJ-free (no table access); Triangle: lower-triangle LJ table; Square: composed near split.
template <bool E, bool ESP, bool SWITCH, bool ShortCoulomb, int SharedRamp, bool Ext, bool CoulombOnly = false,
          bool Triangle = false, bool Square = false, bool C2V = false>
__device__ __forceinline__ void interact(JEntry& j, unsigned int urBit, float3 posI, float qI, int typeI,
                                         const float2* __restrict__ lj, int nTypes, float rc2, float3& fI,
                                         float& eVdw, float& eElec) {
  float dx = j.pos.x - posI.x, dy = j.pos.y - posI.y, dz = j.pos.z - posI.z;
  float r2 = dx * dx + dy * dy + dz * dz;
  if constexpr (CoulombOnly) {
    static_assert(!E && ESP && ShortCoulomb);
    if ((j.pp&urBit) && r2<cK.ec2) {
      const float ir=rsqrtf(r2), ir2=ir*ir;
      const float g=near_coulomb_coefficient<Square>(r2,ir,ir2);
      const float dw=-(qI*j.q)*g;
      fI.x+=dx*dw; fI.y+=dy*dw; fI.z+=dz*dw;
      j.f.x-=dx*dw; j.f.y-=dy*dw; j.f.z-=dz*dw;
    }
    return;
  }
  if ((j.pp & urBit) && r2 < rc2) {
    int k;
    if constexpr (Triangle) {
      const int hi=max(typeI,j.type), lo=min(typeI,j.type);
      k=hi*(hi+1)/2+lo;
    } else {
      k=typeI*nTypes+j.type;
    }
    const float2 ab=lj[k];  // 12A, 6B
    const float ir = rsqrtf(r2), ir2 = ir * ir, ir6 = ir2 * ir2 * ir2;
    float eLJ = 0.f, dwLJ = 0.f;
    constexpr bool mayReportRamp = E && ESP && SWITCH && ShortCoulomb && !Ext;
    if constexpr (SWITCH && Ext) {  // OpenMM switch in r
      const float L = ir6 * (ab.y - ab.x * ir6);                       // 6B r^-6 - 12A r^-12
      const float elj = ir6 * (ab.x * (1.f / 12.f) * ir6 - ab.y * (1.f / 6.f));
      const float x = fmaxf(fmaf(r2, ir, -cK.swR), 0.f) * cK.swInvW;
      const float S = fmaf(x * x * x, fmaf(x, fmaf(-6.f, x, 15.f), -10.f), 1.f);
      const float dS = x * x * fmaf(x, fmaf(-30.f, x, 60.f), -30.f) * cK.swInvW;  // dS/dr
      dwLJ = S * ir2 * L + dS * ir * elj;
      eLJ = S * elj;
    } else if (SharedRamp || (mayReportRamp && cK.sharedRamp)) {
      // Reuse ir2 for the C2 force switch. Both exact primitives are evaluated
      // only on energy observations; force launches specialize on the switch.
      if (SharedRamp==2 || (mayReportRamp && cK.sharedRamp==2)) {
        if constexpr (C2V) {
          // Same C2 force in v=1-u. Parameters passed the host error
          // bound. Fold r^-8 * v^2 into a single square.
          float v;
          // Keep clamping on the FMA instead of issuing a second instruction.
          asm("fma.rn.ftz.sat.f32 %0, %1, %2, %3;" : "=f"(v) : "f"(ir2), "f"(cK.c2InvWidth), "f"(cK.c2VOrigin));
          const float scale=(ir2*ir2)*v;
          dwLJ=((scale*scale)*horner<4>(cK.c2VPoly,v))*fmaf(-ab.x,ir6,ab.y);
        } else {
          const float u=__saturatef(fmaf(-ir2,cK.c2InvWidth,cK.c2A)), v=1.f-u;
          const float phi=(v*v)*fmaf(u,fmaf(u,fmaf(cK.c2C1,u,cK.c2C0),2.f),1.f);
          dwLJ=(ir2*ir6)*phi*fmaf(-ab.x,ir6,ab.y);
        }
        if constexpr (E) {
          // Float, as ramp_primitive: near the cutoff the primitive is v^3 t(v), so the cancellation in v costs an
          // absolute error of order the pair's (tiny) energy there
          const float y=1.f/r2, y3=y*y*y, v=(y-cK.c2B)*cK.c2Id;
          auto primitive=[&](int k, int n) {
            float t=cK.c2Poly[k][n-1];
            for (int i=n-2;i>=0;--i) t=fmaf(v,t,cK.c2Poly[k][i]);
            return r2<=cK.sw2 ? (k==0?y3*y3:y3)+cK.c2Shift[k] : (v*v*v)*t;
          };
          eLJ=(ab.x/12.f)*primitive(0,9)-(ab.y/6.f)*primitive(1,6);
        }
      } else {
        const float u=fmaxf(r2-cK.sw2,0.f)*cK.invd;
        const float phi=(1.f-u)*fmaf(u,cK.ljSwA,1.f);
        dwLJ=(ir2*ir6)*phi*fmaf(-ab.x,ir6,ab.y);
        if constexpr (E) {
          const float y=1.f/r2, y3=y*y*y;
          const float A=r2<=cK.sw2 ? y3*y3+cK.ljRampShift[0] :
              ramp_primitive(cK.ljRamp[0],y,y3*y)+cK.ljRampCut[0];
          const float B=r2<=cK.sw2 ? y3+cK.ljRampShift[1] :
              ramp_primitive(cK.ljRamp[1],y,y)+cK.ljRampCut[1];
          eLJ=(ab.x/12.f)*A-(ab.y/6.f)*B;
        }
      }
    } else if constexpr (!E && ESP && SWITCH) {
      const float u = fmaxf(r2-cK.sw2,0.f)*cK.invd;
      const float fa = fmaf(u,cK.ljSwA-u,1.f);
      const float fb = fmaf(u,cK.ljSwB,1.f);
      const float lsw = ((1.f-u)*ir6)*fmaf(-ab.x*ir6,fa,ab.y*fb);
      dwLJ = ir2*lsw;
    } else {
      const float t = ab.x * ir6;               // 12 A r^-6
      const float L = ir6 * (ab.y - t);         // 6B r^-6 - 12A r^-12
      const float e12 = fmaf(-ab.y,ir6,-L);  // 12 E_LJ
      eLJ = (1.0f / 12.0f) * e12;
      dwLJ = ir2 * L;  // unswitched (dE/dr)/r
      if (SWITCH) {  // branch-free: S = 1, dS = 0 inside the switching distance
        // Exact normalized CHARMM switch: S=v^2(1+2u), (dS/dr)/r/12=-u*v/(rc2-sw2).
        // e12=-L-6B*r^-6 folds the switch derivative into the force-only LJ path.
        const float u = fmaxf(r2-cK.sw2,0.f)*cK.invd, v = 1.f-u;
        const float S = v*v*fmaf(2.f,u,1.f);
        const float a=u*cK.invd,b=fmaf(v*fmaf(2.f,u,1.f),ir2,a);
        dwLJ=v*fmaf(a*ab.y,ir6,b*L);
        eLJ *= S;
      }
    }
    if (Ext && !SWITCH && cK.ljpme) {  // + C6 (1 - g)/r^6, g = e^-x (1 + x + x^2/2), x = beta^2 r^2
      const float c6 = cK.c6type[typeI] * cK.c6type[j.type];
      const float x = r2 * cK.ljpmeBeta2, ex = __expf(-x), omg = 1.f - ex * fmaf(0.5f * x, x, 1.f + x);
      dwLJ += c6 * ir6 * (ex * x * x * cK.ljpmeBeta2 - 6.f * omg * ir2);
      // energy shifted to zero at the cutoff, as OpenMM's LJPME (LB value and the multiplicative term at rc)
      if (E) eLJ += c6 * ir6 * omg - (ab.x * (1.f / 12.f) * cK.ljpmeIc12 - ab.y * (1.f / 6.f) * cK.ljpmeIc6) - c6 * cK.ljpmeCut;
    }
    const float c = qI * j.q;
    if (ESP) {  // ESP split: c [1/r - (2/rc) A(x)], (dE/dr)/r = -c [1/r^3 + (4/rc^3) A'(x)]
      float g = near_coulomb_coefficient<Square>(r2,ir,ir2);
      if constexpr (ShortCoulomb) g = r2 < cK.ec2 ? g : 0.f;
      const float dw = dwLJ - c * g;
      if (E) {
        eVdw += eLJ;
        if (!ShortCoulomb || r2 < cK.ec2) eElec += c * (ir - horner<kEspA>(cK.espA, r2));
      }
      fI.x += dx * dw; fI.y += dy * dw; fI.z += dz * dw;
      j.f.x -= dx * dw; j.f.y -= dy * dw; j.f.z -= dz * dw;
      return;
    }
    // Gaussian (Ewald) split: erfc to full single precision (the 1.5e-7 absolute error of the Abramowitz-Stegun
    // approximation biased totals of large systems by ~1 kcal/mol)
    const float a = r2 * ir * cK.alpha, ex = __expf(-a * a);
    const float erfcA = erfcf(a);
    const float cw = c * erfcA * ir;  // Coulomb energy (plus the reaction field without PME)
    const float dw = dwLJ - ir2 * (c * ex * (1.1283791671f * cK.alpha) + cw) + 2.f * c * cK.krf;  // (dE/dr)/r
    if (E) {
      eVdw += eLJ;
      eElec += cw + c * fmaf(cK.krf, r2, -cK.crf);
    }
    fI.x += dx * dw; fI.y += dy * dw; fI.z += dz * dw;
    j.f.x -= dx * dw; j.f.y -= dy * dw; j.f.z -= dz * dw;
  }
}

// s14/excl_bond_pme: one atom's exclusion and 1-4 corrections (per-atom lists, both directions,
// applied inside the cutoff as ACEMD). Shared by the original home-cell loop and the sparse
// force-only kernel.
template <bool E, bool ShortCoulomb, bool BccSplit = false>
__device__ __forceinline__ float3 corrections_for(int i, const int* __restrict__ corrStart,
                                                  const int* __restrict__ corrRigid, const int* __restrict__ corrAtom,
                                                  const float4* __restrict__ corrParam, const float4* __restrict__ pos,
                                                  const Box& box, float& eVdw, float& eElec) {
  float3 f = make_float3(0.0f, 0.0f, 0.0f);
  const float4 pi = pos[i];
  for (int k = corrStart[i], e = E ? corrStart[i + 1] : corrRigid[i]; k < e; ++k) {
    float3 dr = min_image(sub(pos[corrAtom[k]], pi), box);
    float r2 = dot(dr, dr);
    if (r2 >= cK.corrRc2) continue;
    float4 q = corrParam[k];  // c, s (1/scee or 0), A14, B14
    float ir = rsqrtf(r2), ir2 = ir * ir, el, dw;
    if (BccSplit || cK.esp) {  // c (s/r - S(r)), S = (2/rc) A(x)
      correction_bcc<ShortCoulomb>(cK, q, r2, ir, ir2, el, dw);
    } else {  // c (erfc - (1 - s)) / r = c (s - erf(alpha r)) / r (no cancellation at bonded distances)
      float a = r2 * ir * cK.alpha;
      el = q.x * (q.y - erff(a)) * ir;
      dw = -(q.x * 1.1283791671f * cK.alpha * __expf(-a * a) + el) * ir2;
    }
    if (E) eElec += 0.5f * el;
    if (q.z != 0.0f || q.w != 0.0f) {  // 1-4 pair: scaled LJ
      float lx, ly;
      float2 te;
      correction_lj<E>(cK, r2, ir2, lx, ly, te);
      dw += q.z * lx + q.w * ly;
      if (E) eVdw += 0.5f * (q.z * te.x + q.w * te.y);
    }
    if (!BccSplit && cK.ljpme) {  // excluded and 1-4 pairs: remove the mesh's dispersion for the pair, C6 (1 - g)/r^6
      const float c6 = cK.c6atom[i] * cK.c6atom[corrAtom[k]];
      const float ir6 = ir2 * ir2 * ir2;
      const float x = r2 * cK.ljpmeBeta2, ex = __expf(-x), omg = 1.f - ex * fmaf(0.5f * x, x, 1.f + x);
      dw += c6 * ir6 * (ex * x * x * cK.ljpmeBeta2 - 6.f * omg * ir2);
      if (E) eVdw += 0.5f * c6 * ir6 * omg;
    }
    f.x += dw * dr.x; f.y += dw * dr.y; f.z += dw * dr.z;
  }
  return f;
}

// Ordinary (non-rigid) exclusions and 1-4 corrections, counted in both
// directions as in pair_kernel. The cell order and clear precede this
// launch; summation of the total waits for both nonbonded kernels.
template <bool ShortCoulomb>
__global__ void split_corrections_kernel(int n, const int* __restrict__ active, const int* __restrict__ slot,
                                         const int* __restrict__ corrStart, const int* __restrict__ corrRigid,
                                         const int* __restrict__ corrAtom, const float4* __restrict__ corrParam,
                                         const float4* __restrict__ pos, Box box, float* force, int stride) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const int i = active[t], a = slot[i];
  if (a < 0) return;  // overflow diagnosed by check()
  float v = 0.f, e = 0.f;
  const float3 f = corrections_for<false, ShortCoulomb, true>(i, corrStart, corrRigid, corrAtom, corrParam, pos, box, v, e);
  atomicAdd(force + a, f.x);
  atomicAdd(force + stride + a, f.y);
  atomicAdd(force + 2 * stride + a, f.z);
}

// Small boxes (fewer than 5 cells per axis): all pairs, one thread per atom, minimum image, Gaussian Ewald split
// (erfc), switched LJ, then the atom's exclusion / 1-4 corrections. Force on the atom only (no atomics).
template <bool E>
__global__ void small_pairs_kernel(int n, const float4* __restrict__ pos, const float* __restrict__ charge,
                                   const int* __restrict__ type, const float2* __restrict__ lj, int nTypes,
                                   const int* __restrict__ exclStart, const int* __restrict__ excl, float rc2, Box box,
                                   const int* __restrict__ corrStart, const int* __restrict__ corrRigid,
                                   const int* __restrict__ corrAtom, const float4* __restrict__ corrParam, float* force,
                                   double* energy) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float4 pi = pos[i];
  const float qi = charge[i];
  const int ti = type[i];
  int ex = exclStart[i];
  const int exEnd = exclStart[i + 1];
  float3 f = make_float3(0.f, 0.f, 0.f);
  float eVdw = 0.f, eElec = 0.f;
  for (int j = 0; j < n; ++j) {
    if (j == i) continue;
    while (ex < exEnd && excl[ex] < j) ++ex;
    if (ex < exEnd && excl[ex] == j) continue;
    const float3 dr = min_image(sub(pos[j], pi), box);
    const float r2 = dot(dr, dr);
    if (r2 >= rc2) continue;
    const float ir = rsqrtf(r2), ir2 = ir * ir, ir6 = ir2 * ir2 * ir2, r = r2 * ir;
    const float c = qi * charge[j];
    const float a = cK.alpha * r;
    float el = c * erfcf(a) * ir;
    float dw = -(c * 1.1283791671f * cK.alpha * __expf(-a * a) + el) * ir2 + 2.f * c * cK.krf;
    el += c * fmaf(cK.krf, r2, -cK.crf);
    const float2 ab = lj[ti * nTypes + type[j]];   // 12A, 6B
    const float L = ir6 * (ab.y - ab.x * ir6);
    float elj = ir6 * (ab.x * (1.f / 12.f) * ir6 - ab.y * (1.f / 6.f));
    float dwLJ = ir2 * L;
    if (cK.switching) {
      if (cK.swPoly) {
        const float x = fmaxf(r - cK.swR, 0.f) * cK.swInvW;
        const float S = fmaf(x * x * x, fmaf(x, fmaf(-6.f, x, 15.f), -10.f), 1.f);
        const float dS = x * x * fmaf(x, fmaf(-30.f, x, 60.f), -30.f) * cK.swInvW;
        dwLJ = S * dwLJ + dS * ir * elj;
        elj *= S;
      } else {
        const float u = fmaxf(r2 - cK.sw2, 0.f) * cK.invd, v = 1.f - u;
        const float S = v * v * fmaf(2.f, u, 1.f), dSr = -12.f * u * v * cK.invd * (1.f / 12.f) * 12.f;  // (dS/dr)/r
        dwLJ = S * dwLJ + dSr * elj;
        elj *= S;
      }
    }
    dw += dwLJ;
    f.x += dw * dr.x; f.y += dw * dr.y; f.z += dw * dr.z;
    if (E) { eElec += 0.5f * el; eVdw += 0.5f * elj; }
  }
  const float3 fc = corrections_for<E, false>(i, corrStart, corrRigid, corrAtom, corrParam, pos, box, eVdw, eElec);
  force[i] = f.x + fc.x;
  force[n + i] = f.y + fc.y;
  force[2 * n + i] = f.z + fc.z;
  if (E) {
    atomicAdd(energy + kEElec, (double)eElec);
    atomicAdd(energy + kEVdw, (double)eVdw);
  }
}

template <bool E, bool ESP, bool SWITCH, bool LJS, bool Fused = false, bool ShortCoulomb = false, bool Tensor=false, int SharedRamp=0, bool Ext=true,
          bool Role3=false, bool QRows=false, bool Triangle=false, bool Square=false, bool SkipInlineCorr=false, bool CacheJAnchors=false, bool C2V=false>
__global__ void __launch_bounds__(32 * kPairWarps, 8)
    pair_kernel(int nCells, const int* __restrict__ cellOrder, const int* __restrict__ count, const int* __restrict__ cellType,
                const float4* __restrict__ cellPos, const int* __restrict__ stencilCell,
                const float4* __restrict__ stencilShift, unsigned int* __restrict__ bpairs,
                int* __restrict__ pairsSize, const float2* __restrict__ ljGlobal, int nTypes, float rc2,
                const int* __restrict__ cellAtom, const int* __restrict__ corrStart,
                const int* __restrict__ corrRigid, const int* __restrict__ corrAtom,
                const float4* __restrict__ corrParam, const float4* __restrict__ pos, Box box, float3* force, int forceN,
                double* energy, BuildPairArgs build) {
  float* dst=reinterpret_cast<float*>(force);
  __shared__ StencilShared sh;
  // Forces staged in shared memory, packed by stencil position (sh.cum[slot] + t), then added to
  // the atoms' forces with global atomics at the end (atoms beyond the stage prefix go straight
  // to global atomics). `force` holds the exclusion/1-4 corrections on entry.
  struct alignas(16) ForceStage { int fx[kStage], fy[kStage], fz[kStage]; };
  struct alignas(16) PairBuildStage { float4 ipos[kPairWarps][32]; };
  static_assert(kPairWarps == kBpairsWarps && sizeof(ForceStage) >= sizeof(PairBuildStage));
  struct TensorBuildStage { PairBuildStage p; TensorPairStage t; };
  static_assert(kJAnchorCapacity*sizeof(uint4)==sizeof(TensorBuildStage));
  union Scratch {
    ForceStage f;
    PairBuildStage b;
    typename std::conditional<Tensor,TensorBuildStage,int>::type tb;
    typename std::conditional<CacheJAnchors,uint4[kJAnchorCapacity],int>::type j;
  };
  __shared__ Scratch ss;
  int* fx = ss.f.fx;
  int* fy = ss.f.fy;
  int* fz = ss.f.fz;
  static_assert(!Triangle || (LJS && !E));
  static_assert(!C2V || (CacheJAnchors && SkipInlineCorr && QRows && Fused && !Ext && !E && ESP && SWITCH));
  extern __shared__ float2 ljShared[];  // square or lower-triangle shared LJ table
  const int home = cellOrder ? cellOrder[blockIdx.x] : blockIdx.x;
  const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
  bool rebuild = false;
  if constexpr (Fused) {
    rebuild = build.status[kRebuild] != 0;
    if (rebuild) {
      if (warp == 0) load_stencil(sh, home, count, stencilCell, stencilShift);
      __syncthreads();
      float4* ip=ss.b.ipos[warp];
      uint4* mat=nullptr;
      if constexpr (Tensor) { ip=ss.tb.p.ipos[warp]; mat=ss.tb.t.mat[warp]; }
      bool cached=false;
      if constexpr (CacheJAnchors) {
        static_assert(Tensor && Role3 && ShortCoulomb && LJS && !Triangle && SharedRamp==2);
        cached=build_cell_pairs_cached(sh,home,warp,lane,ss.j,
            reinterpret_cast<unsigned*>(ljShared),2*nTypes*nTypes,cellAtom,
            build.cellSlot,cellType,build.anchor,build.exclStart,build.excl,build.listR2,bpairs,pairsSize,
            build.status,build.columnFilter,build.homeColumn,build.ljRows,build.homeCenter,build.role3);
      }
      if (!cached) build_cell_pairs<ShortCoulomb,Tensor,Role3>(sh, home, warp, lane, ip, cellAtom, build.cellSlot, cellType, build.anchor,
                       LJS, build.exclStart, build.excl,
                       build.listR2, bpairs, pairsSize, build.status, build.columnFilter, build.homeColumn,
                       build.ljRows,build.homeCenter,mat,build.role3);
      __syncthreads();  // lists are produced and consumed exclusively by our own CTA
    }
  }
  for (int k = tid; k < kStage/4; k += 32*kPairWarps) {
    reinterpret_cast<int4*>(fx)[k]=make_int4(0,0,0,0);
    reinterpret_cast<int4*>(fy)[k]=make_int4(0,0,0,0);
    reinterpret_cast<int4*>(fz)[k]=make_int4(0,0,0,0);
  }
  const bool ljInShared = LJS;
  if (ljInShared) {
    const int entries=Triangle ? nTypes*(nTypes+1)/2 : nTypes*nTypes;
    for (int k=tid; k<entries; k+=32*kPairWarps) ljShared[k]=ljGlobal[k];
  }
  const float2* lj = ljInShared ? ljShared : ljGlobal;
  __shared__ int setCursor;
  if (tid == 0) setCursor = kPairWarps;
  if (!rebuild && warp == 0) load_stencil(sh, home, count, stencilCell, stencilShift);
  __syncthreads();
  const int towerSize = sh.cum[kTower];
  auto addAt = [&](int k, int slot, int t, float3 f) {
    if (k < kStageEnd && fabsf(f.x) < kFixMax && fabsf(f.y) < kFixMax && fabsf(f.z) < kFixMax) {
      atomicAdd(fx + k, __float2int_rn(f.x * kFix));
      atomicAdd(fy + k, __float2int_rn(f.y * kFix));
      atomicAdd(fz + k, __float2int_rn(f.z * kFix));
    } else {
      const int g = sh.cell(slot) * kCap + t;
      atomicAdd(dst+g, f.x); atomicAdd(dst+forceN+g, f.y); atomicAdd(dst+2*forceN+g, f.z);
    }
  };
  auto addForce = [&](int slot, int t, float3 f) {
    addAt(sh.cum[slot]+t,slot,t,f);
  };
  float eVdw = 0.0f, eElec = 0.0f;
  // exclusion / 1-4 corrections of the home cell's atoms
  if constexpr (!SkipInlineCorr) {
    for (int t = tid, cnt = sh.cum[kHome + 1] - sh.cum[kHome]; t < cnt; t += 32 * kPairWarps)
      addForce(kHome, t, corrections_for<E,ShortCoulomb>(cellAtom[home * kCap + t], corrStart, corrRigid, corrAtom,
                                                       corrParam, pos, box, eVdw, eElec));
  }

  // never read past the pair-list storage (an i-set overflow is reported by check())
  // kSub copies of a kW-atom i-set per warp; lane holds i atom (lane % kW)
  const int nSets = min((towerSize + kW - 1) / kW, kLists);
  for (int s = warp; s < nSets;) {
    int ii = s * kW + (lane & (kW - 1));
    int ci = 0, tidI = 0, typeI = 0;
    float3 posI = make_float3(0.0f, 0.0f, 0.0f);
    float qI = 0.0f;
    if (ii < towerSize) {
      ci = slot_of(sh, ii, 0, kTower);
      tidI = ii - sh.cum[ci];
      int src = sh.cell(ci) * kCap + tidI;
      float4 p = cellPos[src];
      posI = add3(p, sh.geom[ci]);
      qI = p.w;
      typeI = cellType[src];
    }
    float3 fI = make_float3(0.0f, 0.0f, 0.0f);
    const int psize = pairsSize[home * kLists + s];
    const unsigned int* list = bpairs + (size_t)(home * kLists + s) * kPairs;
    // Each lane takes kJ j entries, p + 32 m + lane: all their masks were rotated by the same
    // lane offset, so at step ur they pair with the same rotated i atom and share the shuffles.
    auto processRow = [&](auto tag) {
      constexpr bool CoulombOnly=decltype(tag)::value;
      auto process = [&](auto width, int p) {
        constexpr int batch = decltype(width)::value;
        JEntry j[batch];
#pragma unroll
        for (int m = 0; m < batch; ++m) j[m] = load_j<LJS,CoulombOnly>(list, p + 32 * m + lane, psize, sh, cellPos, cellType);
        for (unsigned int urBit = 1u << 24; urBit; urBit <<= 1) {
#pragma unroll
          for (int m = 0; m < batch; ++m)
            interact<E, ESP, SWITCH, ShortCoulomb, SharedRamp,Ext,CoulombOnly,Triangle,Square,C2V>(j[m], urBit, posI, qI, typeI, lj, nTypes, rc2, fI, eVdw, eElec);
          // rotate the i-set down by one lane within its kW-lane segment (ACEMD nonbonded_nt_pair)
          int src = (lane & ~(kW - 1)) | ((lane + 1) & (kW - 1));
          qI = __shfl_sync(0xffffffffu, qI, src);
          if constexpr (!CoulombOnly) typeI = __shfl_sync(0xffffffffu, typeI, src);
          posI.x = __shfl_sync(0xffffffffu, posI.x, src);
          posI.y = __shfl_sync(0xffffffffu, posI.y, src);
          posI.z = __shfl_sync(0xffffffffu, posI.z, src);
          fI.x = __shfl_sync(0xffffffffu, fI.x, src);
          fI.y = __shfl_sync(0xffffffffu, fI.y, src);
          fI.z = __shfl_sync(0xffffffffu, fI.z, src);
        }
#pragma unroll
        for (int m = 0; m < batch; ++m)
          if (const unsigned pp=j[m].pp) addAt((pp >> 10) & 511u, j_slot(pp), pp & 63u, j[m].f);
      };
      int p = 0;
      for (; p + 32*(kJ-1) < psize; p += 32*kJ) process(std::integral_constant<int,kJ>{},p);
      if (p+32 < psize) { process(std::integral_constant<int,2>{},p); p+=64; }
      if (p < psize) {
        // The final chunk has at most 32 J entries. When at most 16 are
        // left, assign two lanes to each J rather than leaving half the
        // warp unused. Within each 8-lane I set, even and odd lanes visit
        // the even and odd I indices in two independent, four-step cycles.
        constexpr bool kShortTail = !E && ESP && SWITCH && LJS && ShortCoulomb;
        if (kShortTail && psize - p <= 16) {
          static_assert(kW == 8);
          const int idx = p + (lane >> 1);
          JEntry j = load_j<LJS,CoulombOnly>(list,idx,psize,sh,cellPos,cellType);
          // Recover the lane's starting bit for the new rotation. The list
          // builder packed bit r for I=(idx+r)%8, but this lane first visits
          // I=lane%8. Later rounds visit I=(lane+2*r)%8.
          const int rot = (lane - idx) & (kW-1);
          const unsigned mask = j.pp >> 24;
          j.pp = (j.pp & 0xFFFFFFu) | (((mask >> rot) | (mask << (kW-rot))) << 24);
          const int src = (lane & ~(kW-1)) | ((lane+2) & (kW-1));
          for (int r=0;r<kW;r+=2) {
            interact<E,ESP,SWITCH,ShortCoulomb,SharedRamp,Ext,CoulombOnly,Triangle,Square,C2V>(j,1u<<(24+r),posI,qI,typeI,lj,nTypes,rc2,fI,eVdw,eElec);
            qI = __shfl_sync(0xffffffffu,qI,src);
            if constexpr (!CoulombOnly) typeI = __shfl_sync(0xffffffffu,typeI,src);
            posI.x = __shfl_sync(0xffffffffu,posI.x,src);
            posI.y = __shfl_sync(0xffffffffu,posI.y,src);
            posI.z = __shfl_sync(0xffffffffu,posI.z,src);
            fI.x = __shfl_sync(0xffffffffu,fI.x,src);
            fI.y = __shfl_sync(0xffffffffu,fI.y,src);
            fI.z = __shfl_sync(0xffffffffu,fI.z,src);
          }
          j.f.x += __shfl_xor_sync(0xffffffffu,j.f.x,1);
          j.f.y += __shfl_xor_sync(0xffffffffu,j.f.y,1);
          j.f.z += __shfl_xor_sync(0xffffffffu,j.f.z,1);
          // Both lanes share the J, but only one writes; I forces remain in
          // the established I-set layout, including the four-way reduction.
          if (!(lane & 1) && j.pp) addAt((j.pp>>10)&511u,j_slot(j.pp),j.pp&63u,j.f);
        } else {
          process(std::integral_constant<int,1>{},p);
        }
      }
    };
    if constexpr (QRows) {
      static_assert(!E && ESP && ShortCoulomb && LJS);
      const bool hasLJ=__any_sync(0xffffffffu,ii<towerSize && lj_active(build.ljRows,typeI));
      if (!hasLJ) processRow(std::true_type{});
      else processRow(std::false_type{});
    } else processRow(std::false_type{});
#pragma unroll
    for (int o = kW; o < 32; o <<= 1) {  // sum the i forces of the kSub copies
      fI.x += __shfl_xor_sync(0xffffffffu, fI.x, o);
      fI.y += __shfl_xor_sync(0xffffffffu, fI.y, o);
      fI.z += __shfl_xor_sync(0xffffffffu, fI.z, o);
    }
    if (lane < kW && ii < towerSize) addForce(ci, tidI, fI);
    int next = lane == 0 ? atomicAdd(&setCursor, 1) : 0;
    s = __shfl_sync(0xffffffffu,next,0);
  }
  if (E) {
    warp_add_energy(energy + kEVdw, eVdw);
    warp_add_energy(energy + kEElec, eElec);
  }
  __syncthreads();
  // add the staged forces of the occupied slots to the atoms
  // Physical atom slots are contiguous within a cell; no flat-index search is needed.
  constexpr bool tuned = !E && ESP && SWITCH && LJS && Fused && Tensor && ShortCoulomb && SharedRamp != 1 && !Ext;
  constexpr int group = tuned ? 8 : 32;
  constexpr int groups = (32*kPairWarps)/group;
  // Subwarp cell segments keep more lanes busy when cells are sparsely populated.
  // The strided loops cover dense cells too.
  for (int slot = tid/group; slot < kStencil; slot += groups) {
    const int begin = sh.cum[slot], end = min(sh.cum[slot+1], kStageEnd);
    for (int k = begin + (lane & (group-1)); k < end; k += group) {
      const float x = fx[k] * kInvFix, y = fy[k] * kInvFix, z = fz[k] * kInvFix;
      if (x == 0.0f && y == 0.0f && z == 0.0f) continue;
      const int g = sh.cell(slot) * kCap + k - begin;
      atomicAdd(dst+g, x); atomicAdd(dst+forceN+g, y); atomicAdd(dst+2*forceN+g, z);
    }
  }
}

// Force-only kernels on the shared LJ table with switched LJ: role-aware lists, Coulomb-only rows, the triangular
// table and the composed near split. The same dispatch serves occupancy queries and launches (the role-three builder
// and Coulomb-only rows have their own resource needs). X = Ext (see interact). The shared ramp replaces the OpenMM
// switch (np.openmmSwitch = false), so ramp kernels are never needed with X; square requires the role-three qRows plan.
template<bool Triangle, bool X, bool SkipInlineCorr = false>
auto shared_force_kernel(bool fused, bool tensor, bool shortQ, int ramp, bool role3, bool qRows, bool square=false, bool cacheJAnchors=false, bool c2V=false) {
#define PKF(Fused,ShortQ,Tensor,Ramp,Role3,QRows,Square) \
  pair_kernel<false,true,true,true,Fused,ShortQ,Tensor,Ramp,X,Role3,QRows,Triangle,Square,SkipInlineCorr>
  if constexpr (!X) {
    auto rampKernel = [&](auto tag) {
      constexpr int rampKind = decltype(tag)::value;
      if (fused && role3) {
        if (tensor && qRows) {
          if constexpr (rampKind==2 && SkipInlineCorr && !Triangle) {
            if (cacheJAnchors) {
              if (c2V)
                return square ? pair_kernel<false,true,true,true,true,true,true,2,false,true,true,false,true,true,true,true>
                              : pair_kernel<false,true,true,true,true,true,true,2,false,true,true,false,false,true,true,true>;
              return square ? pair_kernel<false,true,true,true,true,true,true,2,false,true,true,false,true,true,true>
                            : pair_kernel<false,true,true,true,true,true,true,2,false,true,true,false,false,true,true>;
            }
          }
          return square ? PKF(true,true,true,rampKind,true,true,true) : PKF(true,true,true,rampKind,true,true,false);
        }
        return tensor ? PKF(true,true,true,rampKind,true,false,false) : PKF(true,true,false,rampKind,true,false,false);
      }
      return !fused ? PKF(false,true,false,rampKind,false,false,false) :
             tensor ? PKF(true,true,true,rampKind,false,false,false) : PKF(true,true,false,rampKind,false,false,false);
    };
    if (ramp == 2) return rampKernel(std::integral_constant<int,2>{});
    if (ramp == 1) return rampKernel(std::integral_constant<int,1>{});
  }
  if (fused && role3) {
    if (tensor && qRows) return square ? PKF(true,true,true,false,true,true,true) : PKF(true,true,true,false,true,true,false);
    return tensor ? PKF(true,true,true,false,true,false,false) : PKF(true,true,false,false,true,false,false);
  }
  if (shortQ)
    return !fused ? PKF(false,true,false,false,false,false,false) :
           tensor ? PKF(true,true,true,false,false,false,false) : PKF(true,true,false,false,false,false,false);
  return !fused ? PKF(false,false,false,false,false,false,false) :
         tensor ? PKF(true,false,true,false,false,false,false) : PKF(true,false,false,false,false,false,false);
#undef PKF
}

}  // namespace

void Nonbonded::set_kernel_params(cudaStream_t stream) {
  const double rc2 = (double)p_.cutoff * p_.cutoff, sw2 = (double)p_.switchdist * p_.switchdist;
  const bool explicitCorr = p_.corrCutoff > 0.f;
  const double corrRc2 = explicitCorr ? double(p_.corrCutoff) * p_.corrCutoff : rc2;
  const double corrSw2 = explicitCorr ? double(p_.corrSwitchdist) * p_.corrSwitchdist : sw2;
  const double corrD = corrRc2 - corrSw2;
  KernelParams k{};
  k.alpha = p_.alpha;
  if (p_.rfDielectric > 0.f && p_.alpha == 0.f && !p_.esp) {  // OpenMM CutoffPeriodic / CutoffNonPeriodic
    const double eps = p_.rfDielectric, rc = p_.cutoff;
    k.krf = (float)((eps - 1.0) / ((2.0 * eps + 1.0) * rc * rc * rc));
    k.crf = (float)(1.0 / rc + k.krf * rc * rc);
  }
  k.sw2 = (float)sw2;
  k.corrRc2 = (float)corrRc2;
  k.corrSw2 = (float)corrSw2;
  k.corrIds = p_.switching ? (float)(1.0 / (corrD * corrD * corrD)) : 0.f;
  k.invd = p_.switching ? (float)(1.0/(rc2-sw2)) : 0.f;
  k.ljSwA = p_.switching ? (float)(rc2/(rc2-sw2)) : 0.f;
  k.ljSwB = p_.switching ? (float)((rc2+sw2)/(rc2-sw2)) : 0.f;
  k.sharedRamp = p_.sharedRamp;
  c2VEval_ = false;
  if (p_.sharedRamp == 2) {
    const double a=1/sw2,b=1/rc2,d=a-b,c=p_.c2RampC0,e=p_.c2RampC1;
    k.c2A=float(a/d); k.c2InvWidth=float(1/d); k.c2C0=float(c); k.c2C1=float(e);
    k.c2B=float(b); k.c2Id=float(1/d);
    c2_eval::Params v{};
    if (has_split_corrections() && !std::getenv("ACEMD_NO_C2_V_EVAL") && c2_eval::make_params(a,b,c,e,v)) {
      c2VEval_ = true;
      k.c2VOrigin=v.origin;
      std::copy(v.poly.begin(),v.poly.end(),k.c2VPoly);
    }
    // With v=(r^-2-b)/d, phi=v^2*[3-2v+(1-v)^2(c+e-e*v)].
    const double z[]={3+c+e,-2-2*c-3*e,c+3*e,-e};
    for(int i=0;i<2;++i) {  // in double, then rounded to the kernels' float
      const int m=i==0?6:3;
      double binom=1, poly[9]={}, shift=0;
      for(int j=0;j<m;++j) {
        const double t=m*binom*std::pow(b,m-1-j)*std::pow(d,j+1);
        for(int l=0;l<4;++l) poly[j+l]+=t*z[l]/(j+l+3);
        binom*=double(m-1-j)/(j+1);
      }
      for(int l=0;l<9;++l) shift+=poly[l], k.c2Poly[i][l]=float(poly[l]);
      k.c2Shift[i]=float(shift-std::pow(a,m));
    }
  } else if (p_.sharedRamp == 1) {
    k.ljSwA = p_.sharedAlpha;
    const double alpha=k.ljSwA, d=k.invd, q=-sw2*d, c1=alpha-1., c2=-alpha;
    // phi=t[0]+t[1]*r^2+t[2]*r^4. If the force basis is
    // -n*r^(-n-1)*phi, the primitive is sum(t[j]*n/(n-2*j)*r^(-n+2*j)).
    const double t[]={1+q*(c1+q*c2), d*(c1+2*q*c2), d*d*c2};
    for(int z=0;z<2;++z) {  // in double, then rounded to the kernels' float
      const int n=z==0 ? 12 : 6;
      double cut=0, shift=0;
      for(int j=0;j<3;++j) {
        const double r=t[j]*n/(n-2*j);
        k.ljRamp[z][j]=float(r);
        cut-=r*std::pow(1/rc2,n/2-j);
        shift+=r*std::pow(1/sw2,n/2-j);
      }
      k.ljRampCut[z]=float(cut);
      k.ljRampShift[z]=float(shift+cut-std::pow(1/sw2,n/2));
    }
  }
  k.switching = p_.switching ? 1 : 0;
  k.swPoly = p_.switching && p_.openmmSwitch ? 1 : 0;
  k.swR = p_.switchdist;
  k.swInvW = p_.switching ? (float)(1.0 / (p_.cutoff - p_.switchdist)) : 0.f;
  if (k.swPoly && p_.sharedRamp) fail("internal: the shared LJ ramp is not available with the OpenMM switch");
  if (p_.ljpmeBeta > 0.f) {
    if (nTypes_ > 32) fail("LJ-PME supports at most 32 LJ types");
    if (p_.switching) fail("LJ-PME uses an unswitched LJ cutoff");
    k.ljpme = 1;
    k.ljpmeBeta2 = p_.ljpmeBeta * p_.ljpmeBeta;
    const double rc = p_.cutoff, ic6 = 1.0 / std::pow(rc, 6), xc = rc * rc * k.ljpmeBeta2;
    k.ljpmeIc6 = (float)ic6;
    k.ljpmeIc12 = (float)(ic6 * ic6);
    k.ljpmeCut = (float)(ic6 * (1.0 - std::exp(-xc) * (1.0 + xc + 0.5 * xc * xc)));
    for (int t = 0; t < nTypes_; ++t) k.c6type[t] = c6type_[t];
    k.c6atom = c6atom_.data();
  }
  if (p_.esp) {
    const EspSplit& e = *p_.esp;
    if ((int)e.A.size() != kEspA || (int)e.dA.size() != kEspDA) fail("internal: ESP fit size");
    k.esp = 1;
    k.irc = (float)(1.0 / e.rc);
    k.ec2 = (float)(e.rc * e.rc);
    k.irc2 = k.irc * k.irc;
    k.irc3 = k.irc2 * k.irc;
    // power series in u = 2 r^2/rc^2 - 1, re-expanded in r^2 (binomial), times the constant factor
    auto in_r2 = [&](const std::vector<double>& pu, double scale) {
      const double a = 2.0 / (e.rc * e.rc), b = -1.0;
      const int n = (int)pu.size();
      std::vector<double> q(n, 0.0);
      for (int k = 0; k < n; ++k) {  // pu_k (a r2 + b)^k
        double binom = 1.0;
        for (int m = 0; m <= k; ++m) {  // C(k,m) a^m b^(k-m) r2^m
          q[m] += pu[k] * binom * std::pow(a, m) * std::pow(b, k - m);
          binom = binom * (k - m) / (m + 1);
        }
      }
      for (double& v : q) v *= scale;
      return q;
    };
    if(e.bccNearSquare.size()==4) {
      // Convert P3(1-r2/R2) to ordinary powers of r2 and scale each by R^-3/2.
      const auto& b=e.bccNearSquare;
      const double x=1./(e.rc*e.rc), inv3=x/e.rc, f=std::sqrt(inv3);
      k.nearSquare[0]=float((b[0]+b[1]+b[2]+b[3])*f);
      k.nearSquare[1]=float(-(b[1]+2*b[2]+3*b[3])*x*f);
      k.nearSquare[2]=float((b[2]+3*b[3])*x*x*f);
      k.nearSquare[3]=float(-b[3]*x*x*x*f);
      k.nearSquareConst=float((b[0]*b[0]-1.)*inv3);
    }
    const double rc = e.rc;
    const std::vector<double> pa = in_r2(cheb_to_power(e.A), 2.0 / rc), pd = in_r2(cheb_to_power(e.dA), 4.0 / (rc * rc * rc));
    for (int i = 0; i < kEspA; ++i) k.espA[i] = (float)pa[i];
    for (int i = 0; i < kEspDA; ++i) k.espDA[i] = (float)pd[i];
  }
  if (has_split_corrections()) {
    corrCoeff_.ec2 = shortCoulomb_ ? k.ec2 : std::numeric_limits<float>::infinity();
    corrCoeff_.corrRc2 = k.corrRc2;
    corrCoeff_.corrSw2 = k.corrSw2;
    corrCoeff_.corrIds = k.corrIds;
    corrCoeff_.switching = k.switching;
    corrCoeff_.swPoly = k.swPoly;
    std::copy_n(k.espA, kEspA, corrCoeff_.espA);
    std::copy_n(k.espDA, kEspDA, corrCoeff_.espDA);
  }
  if (stream) CUDA_CHECK(cudaMemcpyToSymbolAsync(cK, &k, sizeof(k), 0, cudaMemcpyHostToDevice, stream));
  else CUDA_CHECK(cudaMemcpyToSymbol(cK, &k, sizeof(k)));
}

// Cell stencils with their periodic shifts and (tensor build) cell centres, for the current box_ and ncell_.
void Nonbonded::setup_geometry(bool useTensor) {
  // Neutral-territory stencils (ntnbr_setup_direct_nbrlists_nt) and their reverse lists
  std::vector<int> sCell(nCells_ * kStencil);
  std::vector<float4> sShift(nCells_ * kStencil);
  auto wrap = [](int i, int n, int& off) { off = 0; if (i >= n) { i -= n; off = 1; } if (i < 0) { i += n; off = -1; } return i; };
  for (int k = 0; k < ncell_.z; ++k)
    for (int j = 0; j < ncell_.y; ++j)
      for (int i = 0; i < ncell_.x; ++i) {
        int home = i + ncell_.x * (j + ncell_.y * k);
        auto put = [&](int s, int ii, int jj, int kk, int ox, int oy, int oz) {
          sCell[home * kStencil + s] = ii + ncell_.x * (jj + ncell_.y * kk);
          sShift[home * kStencil + s] = make_float4(ox * box_.L.x, oy * box_.L.y, oz * box_.L.z, 0.0f);
        };
        // Continuous tower traversal: +2,+1,home,-1,-2.
        // This brings the boundaries between adjacent i-sets spatially closer.
        for (int kn = -2; kn <= 2; ++kn) {
          int oz;
          int kk = wrap(k + kn, ncell_.z, oz);
          put(kHome - kn, i, j, kk, 0, 0, oz);
        }
        // plate: inner (|dx|,|dy| <= 1) then outer; dx in 0..2, dy in -2..2, half plane
        int slot = kTower;
        for (int outer = 0; outer < 2; ++outer)
          for (int in = 0; in <= 2; ++in)
            for (int jn = -2; jn <= 2; ++jn) {
              bool inner = std::abs(jn) <= 1 && std::abs(in) <= 1;
              if (inner != (outer == 0)) continue;
              if (!(in > 0 || (in == 0 && jn > 0))) continue;
              int ox, oy;
              int ii = wrap(i + in, ncell_.x, ox), jj = wrap(j + jn, ncell_.y, oy);
              put(slot++, ii, jj, k, ox, oy, 0);
            }
        if (slot != kStencil) fail("internal: NT stencil has %d cells", slot);
      }
  if (useTensor) {
    std::vector<float4> centers(nCells_);
    for (int k=0;k<ncell_.z;++k) for(int j=0;j<ncell_.y;++j) for(int i=0;i<ncell_.x;++i) {
      const int home=i+ncell_.x*(j+ncell_.y*k);
      centers[home]=make_float4((i+.5f)*box_.L.x/ncell_.x,(j+.5f)*box_.L.y/ncell_.y,(k+.5f)*box_.L.z/ncell_.z,0.f);
    }
    if (!homeCenter_.size()) log_printf("# Tensorized conservative NT build, per-warp bilinear cutoff\n");
    homeCenter_.upload(centers);
  }
  stencilCell_.upload(sCell);
  stencilShift_.upload(sShift);
}

// Box change: stencil shifts are whole box lengths (re-derived exactly), cell centres follow the box
__global__ void rescale_geometry_kernel(int nShift, float4* shift, int nCells, float4* centers, int3 nc, float3 oldL,
                                        float3 newL) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nShift) {
    const float4 v = shift[i];
    shift[i] = make_float4(rintf(v.x / oldL.x) * newL.x, rintf(v.y / oldL.y) * newL.y, rintf(v.z / oldL.z) * newL.z, 0.f);
  }
  if (centers && i < nCells) {
    const int x = i % nc.x, y = i / nc.x % nc.y, z = i / (nc.x * nc.y);
    centers[i] = make_float4((x + .5f) * newL.x / nc.x, (y + .5f) * newL.y / nc.y, (z + .5f) * newL.z / nc.z, 0.f);
  }
}

// Box change (barostat): keep the cell grid while its cells stay at least the minimum edge; the pair list is
// rebuilt by the next update(force = true). esp: the (rescaled) Coulomb split, or null to keep the current one.
bool Nonbonded::set_box(const Box& box, const EspSplit* esp, cudaStream_t s) {
  if (small_) {
    if (2 * p_.cutoff > std::min({box.L.x, box.L.y, box.L.z})) fail("the box has shrunk below twice the cutoff");
    box_ = box;
    return true;
  }
  const double minEdge = std::max(p_.pairlist / 2.0, (double)p_.minCellEdge);
  static const bool forceRebuild = std::getenv("ACEMD_DEBUG_FORCE_REBUILD") != nullptr;  // stress test of rebuilds
  if (forceRebuild) return false;
  if (box.L.x / ncell_.x < minEdge || box.L.y / ncell_.y < minEdge || box.L.z / ncell_.z < minEdge) return false;
  if (esp && esp->rc > p_.cutoff) return false;
  const int nShift = nCells_ * kStencil;
  rescale_geometry_kernel<<<blocks_for(nShift, 256), 256, 0, s>>>(nShift, stencilShift_.data(), nCells_,
      homeCenter_.size() ? homeCenter_.data() : nullptr, ncell_, box_.L, box.L);
  CUDA_CHECK_LAUNCH();
  box_ = box;
  if (esp) {
    p_.esp = esp;
    electroCut_ = (float)esp->rc;
    set_kernel_params(s);
  }
  return true;
}

Nonbonded::Nonbonded(const Topology& top, const NonbondedParams& p, const Box& box, const std::vector<int>& rigidBody)
    : n_(top.natoms), p_(p), box_(box), nTypes_(top.nLjTypes) {
  const double sqrtC = std::sqrt(kCoulomb);
  std::vector<float> q(n_);
  for (int a = 0; a < n_; ++a) q[a] = (float)(top.charge[a] * sqrtC);
  charge_.upload(q);
  type_.upload(top.ljType);
  // LJ-PME geometric coefficients: c_t = sqrt(B_tt) (B = 4 eps sigma^6), so c_i c_j = 4 sqrt(eps_i eps_j) (sigma_i sigma_j)^3
  c6type_.assign(nTypes_, 0.f);
  for (int t = 0; t < nTypes_; ++t) c6type_[t] = (float)std::sqrt(std::max(0.0, top.ljB[(size_t)t * nTypes_ + t]));
  {
    std::vector<float> ca(n_);
    for (int a = 0; a < n_; ++a) ca[a] = c6type_[top.ljType[a]];
    c6atom_.upload(ca);
  }
  std::vector<float2> lj(nTypes_ * nTypes_);
  // pre-scaled for the pair kernel: (12 A, 6 B)
  for (int k = 0; k < nTypes_ * nTypes_; ++k) lj[k] = {(float)(12.0 * top.ljA[k]), (float)(6.0 * top.ljB[k])};
  lj_.upload(lj);
  electroCut_ = p.esp ? (float)p.esp->rc : p.cutoff;
  shortCoulomb_ = electroCut_ < p.cutoff;
  if (p_.sharedRamp && !(p_.esp && p_.switching && shortCoulomb_ && nTypes_<=kMaxSharedTypes))
    fail("internal: shared LJ ramp needs the short-Coulomb shared-LJ path");
  if (shortCoulomb_ && nTypes_ <= kMaxSharedTypes) {
    ljRows_ = 0u;
    for (int i = 0; i < nTypes_; ++i)
      for (int j = 0; j < nTypes_; ++j)
        if (lj[i*nTypes_+j].x != 0.f || lj[i*nTypes_+j].y != 0.f ||
            lj[j*nTypes_+i].x != 0.f || lj[j*nTypes_+i].y != 0.f) ljRows_ |= 1u << i;
  }
  if (shortCoulomb_) log_printf("# Separate electrostatics %.4f A and LJ %.4f A cutoffs; active LJ rows %08x\n",
                                electroCut_, p.cutoff, ljRows_);

  // Exclusions (CSR, sorted) for bpairs
  std::vector<int> start(n_ + 1, 0), list;
  for (int a = 0; a < n_; ++a) {
    start[a] = (int)list.size();
    list.insert(list.end(), top.exclusions[a].begin(), top.exclusions[a].end());
  }
  start[n_] = (int)list.size();
  exclStart_.upload(start);
  excl_.upload(list.empty() ? std::vector<int>{-1} : list);

  // Correction list, both directions: excluded pairs (s = 0) and 1-4 pairs (s = 1/scee, LJ A14, B14)
  std::map<std::pair<int, int>, const Pair14*> p14;
  for (auto& pr : top.pairs14) p14[{pr.i, pr.j}] = &pr;
  // Per atom: ordinary entries first, then those inside one rigid body (a central force between
  // two atoms of a rigid body has no effect on the constrained motion, so those are skipped on
  // force-only evaluations and kept for energies).
  std::vector<int> cStart(n_ + 1, 0), cRigid(n_, 0), cAtom;
  std::vector<float4> cParam;
  auto sameBody = [&](int a, int b) { return !rigidBody.empty() && rigidBody[a] >= 0 && rigidBody[a] == rigidBody[b]; };
  for (int a = 0; a < n_; ++a) {
    cStart[a] = (int)cAtom.size();
    for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) cRigid[a] = (int)cAtom.size();
    for (int b : top.exclusions[a]) {
      if (sameBody(a, b) != (pass == 1)) continue;
      auto it = p14.find(std::minmax(a, b));
      float c = (float)(top.charge[a] * top.charge[b] * kCoulomb), s = 0.0f, A = 0.0f, B = 0.0f;
      if (it != p14.end()) {
        s = (float)(1.0 / it->second->scee);
        A = (float)it->second->A14;
        B = (float)it->second->B14;
      } else if ((p_.alpha == 0.0f && !p_.esp) || c == 0.0f) {
        continue;  // plain exclusion without Ewald: nothing to correct
      }
      cAtom.push_back(b);
      cParam.push_back({c, s, A, B});
    }
    }
  }
  cStart[n_] = (int)cAtom.size();
  corrStart_.upload(cStart);
  corrRigid_.upload(cRigid);
  if (p_.splitCorrections && fits_cell_grid(box, p_.pairlist, p_.minCellEdge) &&
      p_.esp && p_.esp->bcc && p_.switching && !p_.openmmSwitch && p_.sharedRamp != 1 &&
      p_.ljpmeBeta == 0.f && nTypes_ <= kMaxSharedTypes) {
    std::vector<int> active;
    for (int i = 0; i < n_; ++i) if (cStart[i] != cRigid[i]) active.push_back(i);
    // Favor a separate launch only for a dilute correction workload: at most one thread
    // for every two atoms scanned by the inline loop. No cutoff or force is changed.
    if (!active.empty() && active.size() <= (size_t)n_ / 2) {
      corrActive_.upload(active);
      log_printf("# Sparse force-only corrections: %zu of %d atoms\n", active.size(), n_);
    }
  }
  corrAtom_.upload(cAtom.empty() ? std::vector<int>{0} : cAtom);
  corrParam_.upload(cParam.empty() ? std::vector<float4>{{0, 0, 0, 0}} : cParam);

  set_kernel_params();

  // Cell grid: cells of edge >= pairlist / 2 (shell width 2). Larger cells, z-ordered cells and
  // a variant without skin (cells of cutoff/2 rebuilt every step, no bpairs) were measured slower.
  const double minEdge = std::max(p_.pairlist / 2.0, (double)p_.minCellEdge);
  { const char* e = std::getenv("ACEMD_CELL_ORDER"); cellMorton_ = !(e && std::strcmp(e, "index") == 0); }
  ncell_ = make_int3((int)std::floor(box.L.x / minEdge), (int)std::floor(box.L.y / minEdge),
                     (int)std::floor(box.L.z / minEdge));
  if (const char* fr = std::getenv("ACEMD_DEBUG_FORCE_REBUILD"); fr && std::string(fr) == "2") {
    static int flip = 0;  // stress test: alternate the cell counts between rebuilds
    const int k = flip++ % 4;
    if (k == 1) ncell_.z -= 1; else if (k == 2) ncell_.x -= 1; else if (k == 3) { ncell_.y -= 1; ncell_.z -= 1; }
  }
  if (p_.allPairs || box.tri || ncell_.x < 5 || ncell_.y < 5 || ncell_.z < 5) {
    // Small box: all-pairs kernel (Gaussian Ewald split only)
    if (p_.esp) fail("internal: small boxes use the Gaussian Ewald split");
    if (2 * p_.cutoff > std::min({box.L.x, box.L.y, box.L.z})) fail("the cutoff must be at most half the box edge");
    small_ = true;
    nCells_ = 0;
    std::vector<int> id(n_);
    for (int a = 0; a < n_; ++a) id[a] = a;
    cellSlot_.upload(id);
    status_.resize(kNumStatus);
    status_.zero();
    log_printf("# Nonbonded: small box, all-pairs kernel (%d atoms)\n", n_);
    return;
  }
  nCells_ = ncell_.x * ncell_.y * ncell_.z;

  atomColumn_.resize(n_);
  columnFilter_.resize((size_t)nCells_*kCap);
  std::vector<unsigned int> colBits(nCells_);
  for (int c = 0; c < nCells_; ++c) colBits[c] = column_bit(c % (ncell_.x * ncell_.y));
  homeColumn_.upload(colBits);

  // A fixed startup schedule is only a load-balancing heuristic; all cells and
  // all neighbor lists continue to be updated normally throughout the simulation.
  // Keep an identity schedule for the first build, before its costs are known.
  const char* schedule = std::getenv("ACEMD_BLOCK_ORDER");
  if (!schedule || std::atoi(schedule) != 0) {
    std::vector<int> identity(nCells_);
    for (int c = 0; c < nCells_; ++c) identity[c] = c;
    cellOrder_.upload(identity);
  }

  cellCount_.resize(nCells_);
  cellAtom_.resize((size_t)nCells_ * kCap);
  cellType_.resize((size_t)nCells_ * kCap);
  cellPos_.resize((size_t)nCells_ * kCap);
  if (const char* env = std::getenv("ACEMD_NB_AHEAD")) {
    const float x=std::strtof(env,nullptr);
    if (std::isfinite(x)) ahead_=std::clamp(x,0.f,32.f);
  }
  const float skin=p_.pairlist-p_.cutoff, eList=electroCut_+skin;
  maxDisplacement_=.5f*skin;
  listR2_=make_float3(eList*eList,eList*eList,p_.pairlist*p_.pairlist);
  const char* roleOpt=std::getenv("ACEMD_NB_ROLE_GUARD");
  const char* role3Opt=std::getenv("ACEMD_NB_ROLE3");
  const bool explicitRole3=role3Opt && std::strcmp(role3Opt,"0")!=0;
  const bool explicitRole=roleOpt && std::strcmp(roleOpt,"0")!=0;
  int device, ccMajor, ccMinor;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&ccMajor, cudaDevAttrComputeCapabilityMajor, device));
  CUDA_CHECK(cudaDeviceGetAttribute(&ccMinor, cudaDevAttrComputeCapabilityMinor, device));
  const char* tensorOption = std::getenv("ACEMD_NB_TENSOR");
  const bool tensor = ccMajor >= 8 && (tensorOption ? std::atoi(tensorOption) > 0 : ccMajor == 8 && ccMinor == 9);
  const char* roleSortOption = std::getenv("ACEMD_NB_ROLE_SORT");
  // On SM 12.0, use tensor lists only with the automatic three-role plan. Its
  // Coulomb-only rows and shorter LJ lists save work in the force kernel.
  const bool tensorForWaterRoles = !tensorOption && ccMajor == 12 && ccMinor == 0 && p_.allowBlackwellTensor &&
                                   cellMorton_ && !roleOpt && !role3Opt && !roleSortOption &&
                                   !std::getenv("ACEMD_NO_FUSE_REBUILD");
  // Enable the measured policy only for rigid solvent with LJ-inactive H and
  // the tensorized short-Coulomb/BCC path. Nothing here is used to justify
  // coverage: the geometry and displacement certificates below do that.
  const bool roleSupported=shortCoulomb_ && nTypes_<=kMaxSharedTypes;
  bool autoRole=false, considerModel=false;
  int nInactive=0,nWaterH=0;
  if (!roleOpt && !explicitRole3 && !std::getenv("ACEMD_NB_AHEAD") && roleSupported && p_.switching &&
      (tensor || tensorForWaterRoles) &&
      p_.esp && p_.esp->bcc && p_.esp->P==4 && !p_.esp->bccSI.empty() && rigidBody.size()==(size_t)n_) {
    for (int k=0;k<n_;++k) if (!(ljRows_ & (1u<<top.ljType[k]))) {
      ++nInactive;
      nWaterH += rigidBody[k]>=0 && top.mass[k]<5.0;  // rigid water H (water H is never repartitioned)
    }
    autoRole=nWaterH>=n_/2 && nWaterH>=.9*nInactive;
    // The modelled plan was validated with tensor lists only (setup_geometry(true) below)
    considerModel=tensor && !autoRole && !role3Opt && p_.modelRole3 && cellMorton_ &&
                  !std::getenv("ACEMD_NO_FUSE_REBUILD") && nWaterH>=.9*nInactive;
  }
  // Same reciprocal brick bound for both automatic admission policies.
  auto meshTile=[&](float d) {
    const int K=p_.esp->bccN;
    const float eps=8.f*1.192092896e-7f*K;
    auto axis=[&](int n,float L){return std::ceil(2.0*K/n+2.0*(d*(K/L)+eps));};
    return std::max({axis(ncell_.x,box.L.x),axis(ncell_.y,box.L.y),axis(ncell_.z,box.L.z)});
  };
  bool tryAuto3 = false;
  if (explicitRole || autoRole) {
    float dq=(.85f/1.5f)*skin, dl=(.5f/1.5f)*skin, aq=2.25f, al=2.25f, clip=.8f;
    char extra;
    if (explicitRole && (std::sscanf(roleOpt,"%f,%f,%f,%f,%f%c",&dq,&dl,&aq,&al,&clip,&extra)!=5 ||
        !(std::isfinite(dq) && std::isfinite(dl) && aq>=0.f && aq<=32.f && al>=0.f && al<=32.f && clip>=0.f && clip<=.95f)))
      fail("ACEMD_NB_ROLE_GUARD expects dQ,dL,aQ,aL,clip (A, A, steps, steps, fraction)");
    const float margin=1e-5f*std::max({box.L.x,box.L.y,box.L.z});
    const double edge=std::min({(double)box.L.x/ncell_.x,(double)box.L.y/ncell_.y,(double)box.L.z/ncell_.z});
    const double rq=electroCut_+2.0*dq+2.0*margin, rm=electroCut_+(double)dq+dl+2.0*margin,
                 rl=p_.cutoff+2.0*dl+2.0*margin;
    const float maxD=std::max(dq,dl);
    const bool fits=roleSupported && dq>2.f*margin && dl>2.f*margin && std::max({rq,rm,rl})<2.0*edge;
    // Do not automatically enlarge the discrete P4 brick. Explicit settings
    // may use the inherited dynamically-sized scatter and uncached gather.
    if (explicitRole && !fits)
      fail("role travel requires separate cutoffs, packable LJ types and all 3 guarded radii inside the NT stencil");
    const bool fitsMesh = fits && (explicitRole || meshTile(maxD) <= meshTile(maxDisplacement_));
    tryAuto3 = fitsMesh && autoRole && !role3Opt;
    if (fitsMesh && !tensorForWaterRoles) {
      auto sq=[](float r){return r*r;};
      roleTravel_=true;
      maxDisplacement_=maxD;
      roleSafe2_=make_float3(sq(dq-margin),sq(dl-margin),0.f);
      roleClip_=make_float3(clip*(dq-margin),clip*(dl-margin),0.f);
      roleAhead_=make_float3(aq,al,0.f);
      listR2_=make_float3(float(rq*rq),float(rm*rm),float(rl*rl));
      log_printf("# LJ-role travel (%s): Q-only %.3f A/%.2f steps, LJ-active %.3f A/%.2f steps, clip %.2f\n",
                  explicitRole?"explicit":"auto",dq,aq,dl,al,clip);
      log_printf("# List radii QQ/QL/LL %.4f / %.4f / %.4f A\n",rq,rm,rl);
    }
  }
  if (explicitRole3 || tryAuto3 || considerModel) {
    // A type may have the O budget only if all of
    // its atoms are rigid O sites. This avoids any per-atom role storage.
    if (!roleSupported || rigidBody.size()!=(size_t)n_ || explicitRole)
      fail("ACEMD_NB_ROLE3 requires a packable separate LJ cutoff, rigid bodies and no explicit two-role guard");
    unsigned rigidO=0u, other=0u;
    for (int a=0;a<n_;++a) {
      const unsigned m=1u<<top.ljType[a];
      if (rigidBody[a]>=0 && top.mass[a]>8.0) rigidO|=m;  // the O of a rigid water
      else other|=m;
    }
    const unsigned oRows=rigidO & ~other & ljRows_;
    if (explicitRole3 && !oRows) fail("ACEMD_NB_ROLE3 found no exclusively rigid-water oxygen type");
    int nLowO=0;
    for (int a=0;a<n_;++a) nLowO+=(oRows>>top.ljType[a]) & 1u;
    float dq=(.85f/1.5f)*skin,doo=(.22f/1.5f)*skin,da=(.50f/1.5f)*skin;
    float aq=1.75f,ao=1.75f,aa=1.75f,clip=.8f;
    char extra;
    if (explicitRole3 && (std::sscanf(role3Opt,"%f,%f,%f,%f,%f,%f,%f%c",&dq,&doo,&da,&aq,&ao,&aa,&clip,&extra)!=7 ||
        !(aq>=0.f && aq<=32.f && ao>=0.f && ao<=32.f && aa>=0.f && aa<=32.f && clip>=0.f && clip<=.95f)))
      fail("ACEMD_NB_ROLE3 expects dQ,dO,dA,aQ,aO,aA,clip (A, A, A, steps, steps, steps, fraction)");
    const float margin=1e-5f*std::max({box.L.x,box.L.y,box.L.z});
    const double edge=std::min({(double)box.L.x/ncell_.x,(double)box.L.y/ncell_.y,(double)box.L.z/ncell_.z});
    const double Q=electroCut_+2.0*margin, L=p_.cutoff+2.0*margin;
    const double largestActive=std::max(doo,da), mx=std::max({Q+2*dq,Q+dq+largestActive,L+2*largestActive});
    const double H=L-Q,V=L+Q+4*dq;
    const bool fits3=dq>2*margin && doo>2*margin && da>2*margin && mx<2*edge && V>=2*H && mx<55.;
    if (explicitRole3 && !fits3)
      fail("ACEMD_NB_ROLE3 travel must fit the NT stencil and the half-domain bound");
    // Estimate list work from the expected number of candidates in the
    // guarded spheres for a uniform mixture of the system's site types.
    // This is a cost heuristic only; coverage relies on the same stencil,
    // numeric-domain and checked displacement bounds as the existing guard.
    const float maxD=std::max({dq,doo,da});
    if (considerModel && fits3 && oRows && nLowO>=n_/6 && meshTile(maxD)<=meshTile(maxDisplacement_)) {
      const int sites[]{nInactive,nLowO,n_-nInactive-nLowO};
      const double travel[]{dq,doo,da};
      const double oldD=.5*skin;
      const auto cube=[](double r){return r*r*r;};
      double work=0,uniform=0;
      for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
        const double support=(i && j) ? p_.cutoff : electroCut_;
        const double pairs=double(sites[i])*sites[j];
        work+=pairs*cube(support+travel[i]+travel[j]+2*margin);
        uniform+=pairs*cube(support+2*oldD);
      }
      modelRole3_=work<uniform;
      if (modelRole3_) log_printf("# NT role-list predicted candidate volume %.3f of uniform guard\n",work/uniform);
    }
    // Legacy auto uses the same maximum travel as the admitted two-role
    // plan, so the reciprocal brick and NT stencil are not enlarged.
    if (fits3 && (explicitRole3 || (tryAuto3 && nLowO>=n_/6) || modelRole3_)) {
      const auto sq=[](double x){return x*x;};
      const double pad=(.0272*mx+.04)*.5;
      const double B=.5*sq(Q+2*dq);
      auto split=[&](double d){return float(sq(Q+d+dq)-B+pad);};
      auto product=[&](double d){
        const double n=std::sqrt(2.*sq(d-dq+H)+H*(V-2*H));
        return unsigned(__half_as_ushort(__float2half_ru(std::nextafter(float(n),INFINITY))));
      };
      role3_ = {oRows,make_float3(split(dq),split(doo),split(da)),product(doo)|(product(da)<<16),
                make_float3(dq,doo,da),make_float2(float(Q),float(L))};
      roleTravel_=true;
      maxDisplacement_=std::max({dq,doo,da});
      roleSafe2_=make_float3(float(sq(dq-margin)),float(sq(da-margin)),float(sq(doo-margin)));
      roleClip_=make_float3(clip*(dq-margin),clip*(da-margin),clip*(doo-margin));
      roleAhead_=make_float3(aq,aa,ao);
      // The max guarded radius bounds the numeric domain even if Q/Q is
      // wider than the LJ-active/active radius. The scalar path uses role3_.
      listR2_=make_float3(float(mx*mx),float(mx*mx),float(mx*mx));
      log_printf("# Final travel plan (%s): Q %.3f A/%.2f steps, rigid O %.3f A/%.2f, other LJ %.3f A/%.2f; clip %.2f; O rows %08x\n",
                  explicitRole3?"explicit":modelRole3_?"model":"auto",dq,aq,doo,ao,da,aa,clip,oRows);
    }
  }
  setup_geometry(tensor || (tensorForWaterRoles && tryAuto3 && role3_.oxygenRows));
  if (shortCoulomb_ && nTypes_<=kMaxSharedTypes && cellMorton_) {
    if (roleSortOption) roleSort_=std::clamp(std::atoi(roleSortOption),0,3);
    else if ((tryAuto3 || modelRole3_) && role3_.oxygenRows && homeCenter_.size() && !std::getenv("ACEMD_NO_FUSE_REBUILD")) roleSort_=2;
    if (roleSort_) log_printf("# Alternating LJ-role cell ordering and direct evaluation mode %d\n",roleSort_);
  }
  const char* triangleMode=std::getenv("ACEMD_TRIANGLE_LJ");
  if ((!triangleMode || std::strcmp(triangleMode,"0")!=0) &&
      nTypes_<=kMaxSharedTypes && p_.esp && p_.switching) {
    // Preserve ordered lookup if the actual device coefficients are asymmetric.
    std::vector<float2> triangle;
    triangle.reserve(nTypes_*(nTypes_+1)/2);
    bool symmetric=true;
    for (int i=0;i<nTypes_;++i) for (int j=0;j<=i;++j) {
      const float2 a=lj[i*nTypes_+j], b=lj[j*nTypes_+i];
      symmetric &= a.x==b.x && a.y==b.y;
      triangle.push_back(a);
    }
    if (symmetric) {
      for (int fused=0;fused<=1;++fused) {
        if (fused && std::getenv("ACEMD_NO_FUSE_REBUILD")) continue;
        if (triangleMode && std::strcmp(triangleMode,"1")==0) {
          useTriangle_[fused]=true;
          continue;
        }
        const bool tensor=fused && homeCenter_.size();
        const bool role3=fused && role3_.oxygenRows;
        const bool qRows=role3 && tensor && roleSort_>=2;
        const auto square=p_.openmmSwitch ? shared_force_kernel<false,true>(fused,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows)
                                          : shared_force_kernel<false,false>(fused,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows);
        const auto packed=p_.openmmSwitch ? shared_force_kernel<true,true>(fused,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows)
                                          : shared_force_kernel<true,false>(fused,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows);
        int squareBlocks=0,packedBlocks=0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&squareBlocks,square,32*kPairWarps,
                                                                  sizeof(float2)*lj.size()));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&packedBlocks,packed,32*kPairWarps,
                                                                  sizeof(float2)*triangle.size()));
        useTriangle_[fused]=packedBlocks>squareBlocks;
      }
      if (useTriangle_[0] || useTriangle_[1]) {
        ljTriangle_.upload(triangle);
        log_printf("# Triangular LJ lookup (separate lists: %s; fused lists: %s)\n",
                    useTriangle_[0]?"on":"off",useTriangle_[1]?"on":"off");
      }
    }
  }
  if (ahead_>0.f || roleTravel_) {
    cellAnchor_.resize(cellPos_.size());
    if (!roleTravel_) log_printf("# Predictive list anchors: %.2f steps, clipping to %.2f of half-skin\n",ahead_,anchorFrac_);
  }
  atomShift_.resize(n_);
  posRef_.resize(n_);
  cellSlot_.resize(n_);
  { std::vector<int> none(n_, -1); cellSlot_.upload(none); }
  bpairs_.resize((size_t)nCells_ * kLists * kPairs);
  pairsSize_.resize((size_t)nCells_ * kLists);
  if (std::getenv("ACEMD_NB_CHECK_COVER")) {
    coverPairs_.resize(bpairs_.size());
    coverSize_.resize(pairsSize_.size());
  }
  hashCount_.resize(nCells_);
  hashCount_.zero();
  if ((unsigned)n_ <= kSortAtomMask) {
    refillMode_ = 1;
    if (const char* mode = std::getenv("ACEMD_REFILL_MODE")) {
      if (std::strcmp(mode,"0")==0 || std::strcmp(mode,"2")==0)
        refillMode_ = mode[0]-'0';
    }
  }
  refillAudit_ = std::getenv("ACEMD_AUDIT_REFILL") != nullptr;
  if (refillMode_ == 1) arrivalKeys_.resize((size_t)nCells_ * kCap);
  status_.resize(kNumStatus);
  status_.zero();

  log_printf("# Nonbonded (NT cells): %d x %d x %d cells of %.2f A, %zu exclusion/1-4 corrections\n", ncell_.x,
              ncell_.y, ncell_.z, box.L.x / ncell_.x, cAtom.size());
}

Nonbonded::~Nonbonded() = default;

void Nonbonded::check_status(cudaStream_t s) {
  int st[kNumStatus];
  CUDA_CHECK(cudaMemcpyAsync(st, status_.data(), sizeof(st), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (st[kCellOverflow]) fail("NT cell overflow: more than %d atoms in a cell", kCap);
  if (st[kIsetOverflow]) fail("NT pair list overflow: more than %d i-sets in a tower", kIsets);
  if (st[kPairOverflow]) fail("NT pair list overflow: more than %d j entries in an i-set", kPairs);
  if (st[kNonFinite]) fail("non-finite atom positions (the simulation has become unstable)");
  if (st[kRefillMismatch]) fail("NB check: inconsistent rebuilt cell state");
  if (st[kCoverMismatch]) fail("NB check: current cutoff pair missing from anchored list");
  builds_ = st[kBuilds];
}

void Nonbonded::check(cudaStream_t s) { if (!small_) check_status(s); }

// Diagnostics (ACEMD_NB_STATS=1): pair-list occupancy, i.e. how full the 8-bit i masks are.
void Nonbonded::print_stats(cudaStream_t s) {
  std::vector<unsigned int> bp;
  std::vector<int> ps, cnt;
  bpairs_.download(bp, s);
  pairsSize_.download(ps, s);
  cellCount_.download(cnt, s);
  long entries = 0, bits = 0, lists = 0;
  for (int c = 0; c < nCells_; ++c)
    for (int i = 0; i < kLists; ++i) {
      int n = ps[c * kLists + i];
      if (!n) continue;
      ++lists;
      entries += n;
      for (int k = 0; k < n; ++k) bits += __builtin_popcount(bp[((size_t)c * kLists + i) * kPairs + k] >> 24);
    }
  long atoms = 0, maxc = 0;
  for (int c : cnt) { atoms += c; maxc = std::max<long>(maxc, c); }
  log_printf("# NB stats: %d cells, %.1f atoms/cell (max %ld), %dx%d tiles: %ld i-sets, %.1f j entries per i-set\n",
              nCells_, (double)atoms / nCells_, maxc, kW, kW, lists, (double)entries / lists);
  log_printf("# NB stats: %ld pairs in list, mask occupancy %.1f%%, %.1f entries and %.0f slots per atom\n", bits,
              100.0 * bits / ((double)kW * entries), (double)entries / atoms, (double)kW * entries / atoms);
}

void Nonbonded::build_pairs(cudaStream_t s) {
  if (small_) return;
  const float4* anchor = cellAnchor_.size() ? cellAnchor_.data() : cellPos_.data();
  auto bp = shortCoulomb_ ? bpairs_kernel<false,true> : bpairs_kernel<false,false>;
  if (homeCenter_.size()) bp=shortCoulomb_ ? bpairs_kernel<false,true,true> : bpairs_kernel<false,false,true>;
  if (role3_.oxygenRows) bp=homeCenter_.size()?bpairs_kernel<false,true,true,true>:bpairs_kernel<false,true,false,true>;
  bp<<<nCells_, dim3(32, kBpairsWarps), 0, s>>>(
      nCells_, cellOrder_.data(), cellCount_.data(), cellAtom_.data(), cellSlot_.data(), cellType_.data(), nTypes_<=kMaxSharedTypes, anchor, stencilCell_.data(), stencilShift_.data(),
      exclStart_.data(), excl_.data(), listR2_, bpairs_.data(),
      pairsSize_.data(), status_.data(), columnFilter_.data(), homeColumn_.data(),ljRows_,homeCenter_.data(),role3_);
  CUDA_CHECK_LAUNCH();
  if (cellOrder_.size() && !initialWorkOrderReady_) {
    // Run exactly once, before graph capture.  Estimate a cell's pair-loop work
    // from its initial lists, aggregate 2^3-cell tiles for spatial locality, then
    // schedule the heavier tiles first to reduce the last-wave execution tail.
    std::vector<int> sizes;
    pairsSize_.download(sizes, s);
    auto tileBase = [&](int c) {
      const int x = c % ncell_.x, y = (c / ncell_.x) % ncell_.y;
      const int z = c / (ncell_.x * ncell_.y);
      return (x / 2 * 2) + ncell_.x * ((y / 2 * 2) + ncell_.y * (z / 2 * 2));
    };
    std::vector<int> tileCost(nCells_, 0);
    for (int c = 0; c < nCells_; ++c)
      for (int q = 0; q < kLists; ++q)
        tileCost[tileBase(c)] += (sizes[c * kLists + q] + 32 * kJ - 1) / (32 * kJ);
    std::vector<std::pair<int, int>> keyed;
    keyed.reserve(nCells_);
    for (int c = 0; c < nCells_; ++c) keyed.emplace_back(-tileCost[tileBase(c)], c);
    std::sort(keyed.begin(), keyed.end());
    std::vector<int> order;
    order.reserve(nCells_);
    for (const auto& kv : keyed) order.push_back(kv.second);
    cellOrder_.upload(order, s);
    CUDA_CHECK(cudaStreamSynchronize(s));  // keep the host vector alive through its upload
    initialWorkOrderReady_ = true;
  }
}

int* Nonbonded::rebuild_flag() { return status_.data()+kRebuild; }

void Nonbonded::update(const float4* pos, bool force, cudaStream_t s, bool withPairs, bool resetFlag, const float4* driftVel, float dt) {
  if (small_) return;
  update_displacement(pos, force, s, resetFlag);
  update_order(pos, force, s, withPairs, driftVel, dt);
}

void Nonbonded::update_displacement(const float4* pos, bool force, cudaStream_t s, bool resetFlag) {
  if (small_) return;
  if (!force && !resetFlag) CUDA_CHECK(cudaMemsetAsync(rebuild_flag(),0,sizeof(int),s));
  const float halfSkin = 0.5f * (p_.pairlist - p_.cutoff);
  const float margin=1e-5f*std::max({box_.L.x,box_.L.y,box_.L.z});
  const float half=cellAnchor_.size() ? std::max(0.f,halfSkin-margin) : halfSkin;
  const auto decide=roleTravel_ ? displacement_decide_kernel<true> : displacement_decide_kernel<false>;
  decide<<<blocks_for(n_, 256), 256, 0, s>>>(
      n_, pos, posRef_.data(), atomShift_.data(), cellSlot_.data(), charge_.data(), cellPos_.data(),
      half * half, force, status_.data());
}

void Nonbonded::update_order(const float4* pos, bool force, cudaStream_t s, bool withPairs, const float4* driftVel, float dt) {
  if (small_) return;
  const float halfSkin = 0.5f * (p_.pairlist - p_.cutoff);
  const float margin=1e-5f*std::max({box_.L.x,box_.L.y,box_.L.z});
  const float half=cellAnchor_.size() ? std::max(0.f,halfSkin-margin) : halfSkin;
  const float4* predictVel=cellAnchor_.size() && (half>0.f || roleTravel_) && !force ? driftVel : nullptr;
  // rehash + bpairs: each kernel returns at once unless the rebuild flag is set (a conditional
  // graph node and grid-stride loops for them were measured slower than these early-exit launches)
  const float3 invEdge = make_float3(ncell_.x / box_.L.x, ncell_.y / box_.L.y, ncell_.z / box_.L.z);
  // Startup, minimization and coordinate wraps always use full stock rehash.
  const int mode = force ? 0 : refillMode_;
  auto hash = roleTravel_ ? (mode == 1 ? hash_kernel<1,true> : mode == 2 ? hash_kernel<2,true> : hash_kernel<0,true>) :
                                  (mode == 1 ? hash_kernel<1> : mode == 2 ? hash_kernel<2> : hash_kernel<0>);
  if (role3_.oxygenRows) hash=mode==1?hash_kernel<1,true,true>:mode==2?hash_kernel<2,true,true>:hash_kernel<0,true,true>;
  hash<<<blocks_for(n_, 256), 256, 0, s>>>(n_, pos, box_, ncell_, hashCount_.data(), cellAtom_.data(),
                                         atomShift_.data(), posRef_.data(), cellSlot_.data(), atomColumn_.data(), status_.data(),
                                         predictVel, dt*ahead_, half*anchorFrac_, arrivalKeys_.data(), invEdge, cellMorton_,
                                         type_.data(),ljRows_,roleSafe2_,roleClip_,make_float3(dt*roleAhead_.x,dt*roleAhead_.y,dt*roleAhead_.z),role3_.oxygenRows,
                                         roleSort_==1 || roleSort_==2);
  if (mode) {
    const auto merge = mode == 1 ? order_merged_cells<true> : order_merged_cells<false>;
    merge<<<blocks_for(nCells_, kCellSortWarps), 32*kCellSortWarps, 0, s>>>(
        nCells_, cellCount_.data(), hashCount_.data(), arrivalKeys_.data(), cellAtom_.data(), cellType_.data(), cellPos_.data(),
        pos, atomShift_.data(), charge_.data(), type_.data(), cellSlot_.data(), status_.data(), atomColumn_.data(),
        exclStart_.data(), excl_.data(), columnFilter_.data(), posRef_.data(), cellAnchor_.data());
  } else {
    order_cells_kernel<<<nCells_, kCap, 0, s>>>(cellCount_.data(), hashCount_.data(), cellAtom_.data(), cellType_.data(),
                                               cellPos_.data(), pos, atomShift_.data(), charge_.data(),
                                               type_.data(), cellSlot_.data(), status_.data(), ncell_, invEdge,
                                               cellMorton_ ? 1 : 0, atomColumn_.data(), exclStart_.data(), excl_.data(), columnFilter_.data(),
                                               posRef_.data(),cellAnchor_.data(),ljRows_,roleSort_==1 || roleSort_==2);
  }
  if (refillAudit_) audit_refill_kernel<<<blocks_for(n_,256),256,0,s>>>(n_,nCells_,ncell_,box_,invEdge,
      cellMorton_,pos,posRef_.data(),atomShift_.data(),cellCount_.data(),cellAtom_.data(),cellSlot_.data(),
      cellPos_.data(),cellAnchor_.data(),charge_.data(),type_.data(),cellType_.data(),atomColumn_.data(),
      exclStart_.data(),excl_.data(),columnFilter_.data(),status_.data(),ljRows_,roleSort_==1 || roleSort_==2);
  if (withPairs) build_pairs(s);
  CUDA_CHECK_LAUNCH();
  if (force && builds_ == 0) {  // first build: check right away
    check_status(s);
    if (std::getenv("ACEMD_NB_STATS")) print_stats(s);
  }
}

// Requires update() to have run since the previous call (cell positions are current).
using PairKernelPtr = decltype(&pair_kernel<false,true,true,true>);
// The pair-kernel instantiation for these settings; X = Ext (see interact).
template <bool X>
static PairKernelPtr choose_pair_kernel(const NonbondedParams& P, int nTypes, bool withEnergy, bool fuse,
                                        bool shortCoulomb, bool homeCenter) {
#define PK(E,ESP,SWITCH) (nTypes <= kMaxSharedTypes ? pair_kernel<E,ESP,SWITCH,true,false,false,false,false,X> : pair_kernel<E,ESP,SWITCH,false,false,false,false,false,X>)
  PairKernelPtr pk = P.esp ? (P.switching ? (withEnergy ? PK(true,true,true) : PK(false,true,true))
                                      : (withEnergy ? PK(true,true,false) : PK(false,true,false)))
                   : (P.switching ? (withEnergy ? PK(true,false,true) : PK(false,false,true))
                                      : (withEnergy ? PK(true,false,false) : PK(false,false,false)));
#undef PK
  if (fuse) pk = P.switching ? pair_kernel<false,true,true,true,true,false,false,false,X> : pair_kernel<false,true,false,true,true,false,false,false,X>;
  if (shortCoulomb) {
#define PKS(E,SWITCH) (nTypes <= kMaxSharedTypes ? pair_kernel<E,true,SWITCH,true,false,true,false,false,X> : pair_kernel<E,true,SWITCH,false,false,true,false,false,X>)
    pk = P.switching ? (withEnergy ? PKS(true,true) : PKS(false,true))
                      : (withEnergy ? PKS(true,false) : PKS(false,false));
#undef PKS
    if (fuse) pk = pair_kernel<false,true,true,true,true,true,false,false,X>;
  }
  if (fuse && homeCenter) pk=shortCoulomb ? pair_kernel<false,true,true,true,true,true,true,false,X> :
                                    P.switching ? pair_kernel<false,true,true,true,true,false,true,false,X> :
                                                   pair_kernel<false,true,false,true,true,false,true,false,X>;
  return pk;
}

void Nonbonded::split_corrections(const float4* pos, float3* force, cudaStream_t s) {
  const int n = (int)corrActive_.size();
  const auto k = shortCoulomb_ ? split_corrections_kernel<true> : split_corrections_kernel<false>;
  k<<<blocks_for(n, 128), 128, 0, s>>>(n, corrActive_.data(), cellSlot_.data(), corrStart_.data(), corrRigid_.data(),
                                      corrAtom_.data(), corrParam_.data(), pos, box_, reinterpret_cast<float*>(force),
                                      force_stride());
  CUDA_CHECK_LAUNCH();
}

void Nonbonded::compute(const float4* pos, float3* force, double* energy, bool withEnergy, cudaStream_t s, bool needsLists,
                        bool bufferCleared, bool splitCorrections) {
  if (small_) {
    auto k = withEnergy ? small_pairs_kernel<true> : small_pairs_kernel<false>;
    k<<<blocks_for(n_, 128), 128, 0, s>>>(n_, pos, charge_.data(), type_.data(), lj_.data(), nTypes_, exclStart_.data(),
                                          excl_.data(), p_.cutoff * p_.cutoff, box_, corrStart_.data(), corrRigid_.data(),
                                          corrAtom_.data(), corrParam_.data(), reinterpret_cast<float*>(force), energy);
    CUDA_CHECK_LAUNCH();
    return;
  }
  const static bool attemptFuse = std::getenv("ACEMD_NO_FUSE_REBUILD") == nullptr;
  // fused list rebuild: switched LJ, or LJ-PME's unswitched single cutoff
  const bool fuse = needsLists && attemptFuse && !withEnergy && p_.esp && (p_.switching || p_.ljpmeBeta > 0.f) &&
                    nTypes_ <= kMaxSharedTypes;
  if (needsLists && !fuse) build_pairs(s);
  float rc2 = p_.cutoff * p_.cutoff;
  const int stride = force_stride();
  if (!bufferCleared) CUDA_CHECK(cudaMemsetAsync(force, 0, sizeof(float3) * stride, s));
  size_t ljBytes = nTypes_ <= kMaxSharedTypes ? sizeof(float2) * nTypes_ * nTypes_ : 0;
  // the kernel's OpenMM-switch (swPoly) / LJ-PME paths, as set_kernel_params sets them
  const bool ext = (p_.switching && p_.openmmSwitch) || p_.ljpmeBeta > 0.f;
  PairKernelPtr pk = ext ? choose_pair_kernel<true>(p_, nTypes_, withEnergy, fuse, shortCoulomb_, homeCenter_.size())
                         : choose_pair_kernel<false>(p_, nTypes_, withEnergy, fuse, shortCoulomb_, homeCenter_.size());
  const bool triangle=!withEnergy && useTriangle_[fuse];
  if (!withEnergy && p_.esp && p_.switching && nTypes_<=kMaxSharedTypes) {
    const bool tensor=fuse && homeCenter_.size();
    const bool role3=fuse && role3_.oxygenRows;
    const bool qRows=role3 && tensor && roleSort_>=2;
    // Composed near split: only on the measured route (fused tensor lists, role-three plan with Coulomb-only rows);
    // energy, minimizer and other routes keep the exact polynomial.
    const static bool squareForce = []{const char* v=std::getenv("ACEMD_NB_COMPOSED_FORCE"); return !v || std::atoi(v)!=0;}();
    const bool square=qRows && shortCoulomb_ && p_.esp->bccNearSquare.size()==4 && squareForce && !modelRole3_;
    if (triangle) ljBytes=sizeof(float2)*ljTriangle_.size();
    // Cache only the tested split-correction C2 force route. The builder
    // checks the actual counts, buffer sizes and numeric domain per block.
    static const bool noJAnchorCache=std::getenv("ACEMD_NO_J_ANCHOR_CACHE") != nullptr;
    const bool cacheJAnchors=!noJAnchorCache && !ext && shortCoulomb_;
    if (splitCorrections)
      pk = triangle ? shared_force_kernel<true,false,true>(fuse,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows,square)
                    : shared_force_kernel<false,false,true>(fuse,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows,square,cacheJAnchors,c2VEval_);
    else pk = triangle ? (ext ? shared_force_kernel<true,true>(fuse,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows,square)
                         : shared_force_kernel<true,false>(fuse,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows,square))
                  : (ext ? shared_force_kernel<false,true>(fuse,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows,square)
                         : shared_force_kernel<false,false>(fuse,tensor,shortCoulomb_,p_.sharedRamp,role3,qRows,square));
  }
  if (!withEnergy && std::getenv("ACEMD_NB_OCC")) {
    static bool reported[2]{};
    if (!reported[fuse]) {
      reported[fuse]=true;
      int active=0; cudaFuncAttributes attrs{};
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,pk,32*kPairWarps,ljBytes));
      CUDA_CHECK(cudaFuncGetAttributes(&attrs,pk));
      log_printf("# NB force occupancy %d CTA, %d regs, %zu static+%zu dynamic shared B (%s)\n",
                  active,attrs.numRegs,attrs.sharedSizeBytes,ljBytes,fuse?"fused lists":"separate lists");
    }
  }
  BuildPairArgs build{cellSlot_.data(), exclStart_.data(), excl_.data(),
                      listR2_, status_.data(), columnFilter_.data(), homeColumn_.data(),
                      cellAnchor_.size() ? cellAnchor_.data() : cellPos_.data(), ljRows_,homeCenter_.data(),role3_};
  pk<<<nCells_, dim3(32, kPairWarps), ljBytes, s>>>(
      nCells_, cellOrder_.data(), cellCount_.data(), cellType_.data(), cellPos_.data(), stencilCell_.data(), stencilShift_.data(),
      bpairs_.data(), pairsSize_.data(), triangle ? ljTriangle_.data() : lj_.data(), nTypes_, rc2, cellAtom_.data(), corrStart_.data(),
      corrRigid_.data(), corrAtom_.data(), corrParam_.data(), pos, box_, force, stride, energy, build);
  if (coverPairs_.size()) {
    auto cp = shortCoulomb_ ? bpairs_kernel<true,true> : bpairs_kernel<true,false>;
    const float e2=electroCut_*electroCut_;
    cp<<<nCells_,dim3(32,kBpairsWarps),0,s>>>(
        nCells_,cellOrder_.data(),cellCount_.data(),cellAtom_.data(),cellSlot_.data(),cellType_.data(),
        nTypes_<=kMaxSharedTypes,cellPos_.data(),stencilCell_.data(),stencilShift_.data(),
        exclStart_.data(),excl_.data(),make_float3(e2,e2,rc2),coverPairs_.data(),coverSize_.data(),status_.data(),
        columnFilter_.data(),homeColumn_.data(),ljRows_,nullptr,{});
    check_cover_kernel<<<pairsSize_.size(),32,0,s>>>(pairsSize_.data(),coverSize_.data(),
        bpairs_.data(),coverPairs_.data(),status_.data());
  }
  CUDA_CHECK_LAUNCH();
}

}  // namespace acemd
