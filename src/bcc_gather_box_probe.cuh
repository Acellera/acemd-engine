// Host eligibility and initial-data probe for exact P4 gather shape variants.
// Each extent independently follows P+ceil(B*K/nc+2*d*K/L+roundoff),
// covering all real and shifted-coset stencils up to the retained-cell bound.
static int gather_extent(int cells,int brick,float margin) {
  return 4+(int)std::ceil((double)(32*brick)/cells+2.0*margin);
}

// For dense cached SI4, try extending a brick by one x/y cell while retaining
// its contiguous z-axis tile.  Choose the feasible orientation minimizing
// complete tiles read (including partial boundary bricks).  Do not trade more
// tile traffic or a >256-atom average for fewer blocks.
static int choose_gather_box(const CellView& cv,float3 margin,int n) {
  const auto q=[](int a,int b){return (a+b-1)/b;};
  if (!(cv.maxDisplacement>0.f) ||
      12.*n>256.*cv.nc.x*cv.nc.y*cv.nc.z) return 0;
  const int z=q(cv.nc.z,2);
  int best=0;
  long long work=1000ll*q(cv.nc.x,2)*q(cv.nc.y,2)*z;
  if (gather_extent(cv.nc.z,2,margin.z)>10) return 0;
  if (gather_extent(cv.nc.x,3,margin.x)<=12 && gather_extent(cv.nc.y,2,margin.y)<=9) {
    const long long reads=1080ll*q(cv.nc.x,3)*q(cv.nc.y,2)*z;
    if (reads<work) {best=21;work=reads;}
  }
  if (gather_extent(cv.nc.x,2,margin.x)<=9 && gather_extent(cv.nc.y,3,margin.y)<=12) {
    const long long reads=1080ll*q(cv.nc.x,2)*q(cv.nc.y,3)*z;
    if (reads<work) best=31;
  }
  return best;
}

template<int BX,int BY,int BZ,int TX,int TY,int TZ,int BLOCK,bool PAIRED>
static bool launch_gather_box_fit(CellView cv, float3 gs, float3 margin,
                                  const float* q, float scal, float3* f, int n, cudaStream_t s) {
  if(gather_extent(cv.nc.x,BX,margin.x)>TX || gather_extent(cv.nc.y,BY,margin.y)>TY ||
     gather_extent(cv.nc.z,BZ,margin.z)>TZ) return false;
  const int b=((cv.nc.x+BX-1)/BX)*((cv.nc.y+BY-1)/BY)*((cv.nc.z+BZ-1)/BZ);
  launch_bcc_gather(bcc_gather_box<BLOCK,PAIRED,BX,BY,BZ,TX,TY,TZ>,b,BLOCK,s,cv,gs,q,scal,f,n,margin);
  return true;
}

// 10: (2, 2, 2), cache (9, 9, 10), 256 threads, paired 1
// 20: (3, 2, 2), cache (12, 9, 10), 256 threads, paired 1
// 30: (2, 3, 2), cache (9, 12, 10), 256 threads, paired 1
// 40: (2, 2, 3), cache (9, 9, 12), 256 threads, paired 1
// 50: (4, 2, 2), cache (14, 9, 10), 256 threads, paired 1
// 60: (2, 4, 2), cache (9, 14, 10), 256 threads, paired 1
// 70: (2, 2, 4), cache (9, 9, 14), 256 threads, paired 1
// 80: (1, 2, 4), cache (7, 9, 14), 256 threads, paired 1
// 90: (4, 2, 1), cache (14, 9, 7), 256 threads, paired 1
// 100: (1, 3, 2), cache (7, 12, 10), 256 threads, paired 1
// 110: (3, 1, 2), cache (12, 7, 10), 256 threads, paired 1
// 120: (3, 2, 1), cache (12, 9, 7), 256 threads, paired 1
// 130: (1, 3, 3), cache (7, 12, 12), 256 threads, paired 1
// 140: (3, 1, 3), cache (12, 7, 12), 256 threads, paired 1
// 150: (3, 3, 1), cache (12, 12, 7), 256 threads, paired 1
// 160: (1, 2, 2), cache (7, 9, 10), 256 threads, paired 1
// 170: (2, 1, 2), cache (9, 7, 10), 256 threads, paired 1
// 180: (2, 2, 1), cache (9, 9, 7), 256 threads, paired 1
static bool launch_gather_box(int mode,CellView cv,float3 gs,float3 margin,const float* q,float scal,
                              float3* f,int n,cudaStream_t s) {
  switch(mode) {
    case 10: return launch_gather_box_fit<2,2,2,9,9,10,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 11: return launch_gather_box_fit<2,2,2,9,9,10,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 12: return launch_gather_box_fit<2,2,2,9,9,10,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 13: return launch_gather_box_fit<2,2,2,9,9,10,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 20: return launch_gather_box_fit<3,2,2,12,9,10,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 21: return launch_gather_box_fit<3,2,2,12,9,10,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 22: return launch_gather_box_fit<3,2,2,12,9,10,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 23: return launch_gather_box_fit<3,2,2,12,9,10,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 30: return launch_gather_box_fit<2,3,2,9,12,10,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 31: return launch_gather_box_fit<2,3,2,9,12,10,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 32: return launch_gather_box_fit<2,3,2,9,12,10,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 33: return launch_gather_box_fit<2,3,2,9,12,10,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 40: return launch_gather_box_fit<2,2,3,9,9,12,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 41: return launch_gather_box_fit<2,2,3,9,9,12,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 42: return launch_gather_box_fit<2,2,3,9,9,12,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 43: return launch_gather_box_fit<2,2,3,9,9,12,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 50: return launch_gather_box_fit<4,2,2,14,9,10,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 51: return launch_gather_box_fit<4,2,2,14,9,10,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 52: return launch_gather_box_fit<4,2,2,14,9,10,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 53: return launch_gather_box_fit<4,2,2,14,9,10,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 60: return launch_gather_box_fit<2,4,2,9,14,10,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 61: return launch_gather_box_fit<2,4,2,9,14,10,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 62: return launch_gather_box_fit<2,4,2,9,14,10,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 63: return launch_gather_box_fit<2,4,2,9,14,10,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 70: return launch_gather_box_fit<2,2,4,9,9,14,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 71: return launch_gather_box_fit<2,2,4,9,9,14,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 72: return launch_gather_box_fit<2,2,4,9,9,14,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 73: return launch_gather_box_fit<2,2,4,9,9,14,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 80: return launch_gather_box_fit<1,2,4,7,9,14,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 81: return launch_gather_box_fit<1,2,4,7,9,14,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 82: return launch_gather_box_fit<1,2,4,7,9,14,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 83: return launch_gather_box_fit<1,2,4,7,9,14,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 90: return launch_gather_box_fit<4,2,1,14,9,7,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 91: return launch_gather_box_fit<4,2,1,14,9,7,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 92: return launch_gather_box_fit<4,2,1,14,9,7,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 93: return launch_gather_box_fit<4,2,1,14,9,7,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 100: return launch_gather_box_fit<1,3,2,7,12,10,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 101: return launch_gather_box_fit<1,3,2,7,12,10,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 102: return launch_gather_box_fit<1,3,2,7,12,10,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 103: return launch_gather_box_fit<1,3,2,7,12,10,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 110: return launch_gather_box_fit<3,1,2,12,7,10,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 111: return launch_gather_box_fit<3,1,2,12,7,10,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 112: return launch_gather_box_fit<3,1,2,12,7,10,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 113: return launch_gather_box_fit<3,1,2,12,7,10,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 120: return launch_gather_box_fit<3,2,1,12,9,7,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 121: return launch_gather_box_fit<3,2,1,12,9,7,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 122: return launch_gather_box_fit<3,2,1,12,9,7,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 123: return launch_gather_box_fit<3,2,1,12,9,7,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 130: return launch_gather_box_fit<1,3,3,7,12,12,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 131: return launch_gather_box_fit<1,3,3,7,12,12,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 132: return launch_gather_box_fit<1,3,3,7,12,12,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 133: return launch_gather_box_fit<1,3,3,7,12,12,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 140: return launch_gather_box_fit<3,1,3,12,7,12,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 141: return launch_gather_box_fit<3,1,3,12,7,12,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 142: return launch_gather_box_fit<3,1,3,12,7,12,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 143: return launch_gather_box_fit<3,1,3,12,7,12,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 150: return launch_gather_box_fit<3,3,1,12,12,7,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 151: return launch_gather_box_fit<3,3,1,12,12,7,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 152: return launch_gather_box_fit<3,3,1,12,12,7,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 153: return launch_gather_box_fit<3,3,1,12,12,7,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 160: return launch_gather_box_fit<1,2,2,7,9,10,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 161: return launch_gather_box_fit<1,2,2,7,9,10,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 162: return launch_gather_box_fit<1,2,2,7,9,10,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 163: return launch_gather_box_fit<1,2,2,7,9,10,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 170: return launch_gather_box_fit<2,1,2,9,7,10,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 171: return launch_gather_box_fit<2,1,2,9,7,10,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 172: return launch_gather_box_fit<2,1,2,9,7,10,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 173: return launch_gather_box_fit<2,1,2,9,7,10,128,0>(cv,gs,margin,q,scal,f,n,s);
    case 180: return launch_gather_box_fit<2,2,1,9,9,7,256,1>(cv,gs,margin,q,scal,f,n,s);
    case 181: return launch_gather_box_fit<2,2,1,9,9,7,256,0>(cv,gs,margin,q,scal,f,n,s);
    case 182: return launch_gather_box_fit<2,2,1,9,9,7,128,1>(cv,gs,margin,q,scal,f,n,s);
    case 183: return launch_gather_box_fit<2,2,1,9,9,7,128,0>(cv,gs,margin,q,scal,f,n,s);
    default:return false;
  }
}

static constexpr int gather_box_ids[]={10,11,12,13,20,21,22,23,30,31,32,33,40,41,42,43,50,51,52,53,60,61,62,63,70,71,72,73,80,81,82,83,90,91,92,93,100,101,102,103,110,111,112,113,120,121,122,123,130,131,132,133,140,141,142,143,150,151,152,153,160,161,162,163,170,171,172,173,180,181,182,183};

static void probe_gather_boxes(CellView cv,float3 gs,float3 margin,const float* q,float scal,
                               int n,int oldblocks,cudaStream_t s) {
  DeviceBuffer<float3> tmp(n);
  std::vector<float3> ref, test;
  auto launch=[&](int mode) {
    if(mode>=10) return launch_gather_box(mode,cv,gs,margin,q,scal,tmp.data(),n,s);
    if(mode==5) bcc_gather_kernel<256,false,4,true><<<oldblocks,256,0,s>>>(cv,gs,q,scal,tmp.data(),n,margin);
    else bcc_gather_kernel<256,true,4,true><<<oldblocks,256,0,s>>>(cv,gs,q,scal,tmp.data(),n,margin);
    return true;
  };
  // Synchronous diagnostic only; no allocations in the ordinary-gather path.
  cudaEvent_t a,b;
  CUDA_CHECK(cudaEventCreate(&a));CUDA_CHECK(cudaEventCreate(&b));
  log_printf("# gather boxes geometry %d %d %d gs %.8f %.8f %.8f margin %.8f %.8f %.8f\n",
    cv.nc.x,cv.nc.y,cv.nc.z,gs.x,gs.y,gs.z,margin.x,margin.y,margin.z);
  launch(3);tmp.download(ref,s);
  auto measure=[&](int m) {
    tmp.zero(s);
    if(!launch(m)) return;
    tmp.download(test,s);
    double fn=0.,dn=0.;int different=0;
    for(int i=0;i<n;i++){
      const float d[]={test[i].x-ref[i].x,test[i].y-ref[i].y,test[i].z-ref[i].z};
      const float r[]={ref[i].x,ref[i].y,ref[i].z};
      for(int ax=0;ax<3;ax++) {fn+=(double)r[ax]*r[ax]; dn+=(double)d[ax]*d[ax]; different+=d[ax]!=0.f;}
    }
    if(!std::isfinite(dn) || dn>1e-10*fn) fail("Gather box %d parity failure %.9g",m,std::sqrt(dn/fn));
    CUDA_CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    constexpr int count=96;
    for(int i=0;i<count;i++) launch(m);
    cudaGraph_t g;cudaGraphExec_t e;
    CUDA_CHECK(cudaStreamEndCapture(s,&g));
    CUDA_CHECK(cudaGraphInstantiate(&e,g,0));
    CUDA_CHECK(cudaGraphDestroy(g));
    for(int i=0;i<3;i++) CUDA_CHECK(cudaGraphLaunch(e,s));
    float t[5];
    for(int j=0;j<5;j++) {
      CUDA_CHECK(cudaEventRecord(a,s));
      for(int i=0;i<4;i++) CUDA_CHECK(cudaGraphLaunch(e,s));
      CUDA_CHECK(cudaEventRecord(b,s));
      CUDA_CHECK(cudaEventSynchronize(b));
      CUDA_CHECK(cudaEventElapsedTime(&t[j],a,b));t[j]*=1000.f/(4.f*count);
    }
    std::sort(t,t+5);
    log_printf("# gather boxes mode %d median %.4f us range %.4f %.4f rel %.8g different %d\n",m,t[2],t[0],t[4],std::sqrt(dn/fn),different);
    CUDA_CHECK(cudaGraphExecDestroy(e));
  };
  measure(3);measure(5);
  for(int id:gather_box_ids) measure(id);
  measure(5);measure(3);
  CUDA_CHECK(cudaEventDestroy(a));CUDA_CHECK(cudaEventDestroy(b));
}
