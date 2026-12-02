// Common cell and mesh geometry for the 48- and 64-point BCC kernels.
struct LargeBccBrick {
  int3 cells, extent;
  int count, reciprocalX, reciprocalY, reciprocalZ;

  int volume() const { return extent.x*extent.y*extent.z; }
};

// The rounded-up reciprocal can overshoot by at most one for n < 65536.
__device__ __forceinline__ int bcc_brick_div(int n, int d, int reciprocal) {
  const int q=(n*reciprocal)>>16;
  return q-(q*d>n);
}

template<int N>
__device__ __forceinline__ int3 bcc_large_origin(int3 start, int3 nc, float3 margin, float shift) {
  return make_int3(__float2int_ru(float(start.x)*N/nc.x-2.f-margin.x-shift),
                   __float2int_ru(float(start.y)*N/nc.y-2.f-margin.y-shift),
                   __float2int_ru(float(start.z)*N/nc.z-2.f-margin.z-shift));
}

__device__ __forceinline__ void bcc_large_cell_prefix(const CellView& cv, const LargeBccBrick& brick,
                                                      int3 start, int* prefix, int* slots) {
  const int lane=threadIdx.x;
  if (lane>=32) return;
  const auto size=[&](int i) {
    if (i>=brick.count) return 0;
    const int row=bcc_brick_div(i,brick.cells.x,brick.reciprocalX);
    const int dz=bcc_brick_div(row,brick.cells.y,brick.reciprocalY);
    const int x=start.x+i-row*brick.cells.x, y=start.y+row-dz*brick.cells.y, z=start.z+dz;
    const bool live=x<cv.nc.x && y<cv.nc.y && z<cv.nc.z;
    const int cell=live ? x+cv.nc.x*(y+cv.nc.y*z) : 0;
    slots[i]=cell*cv.cap;
    return live ? min(cv.count[cell],cv.cap) : 0;
  };
  const int first=size(lane), second=size(lane+32);
  int a=first, b=second;
#pragma unroll
  for (int d=1;d<32;d*=2) {
    const int beforeA=__shfl_up_sync(0xffffffffu,a,d), beforeB=__shfl_up_sync(0xffffffffu,b,d);
    if (lane>=d) { a+=beforeA; b+=beforeB; }
  }
  const int mid=__shfl_sync(0xffffffffu,a,31);
  if (lane<brick.count) prefix[lane]=a-first;
  if (lane+32<brick.count) prefix[lane+32]=mid+b-second;
  if (lane==31) prefix[brick.count]=a+b;
}

__device__ __forceinline__ int bcc_large_slot(int rank, int count, const int* prefix, const int* slots) {
  int cell=0;
#pragma unroll
  for (int d=32;d;d/=2) if (cell+d<count && prefix[cell+d]<=rank) cell+=d;
  return slots[cell]+rank-prefix[cell];
}
