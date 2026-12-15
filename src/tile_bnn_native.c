#define _POSIX_C_SOURCE 200809L
#include "tile_bnn_native.h"
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct geometry { int16_t pixel[9]; uint64_t mask[3]; int valid; };
typedef uint16_t (*conv_fn)(const uint64_t *, const uint64_t *, const uint64_t *,
                            int, int, const int64_t *, uint16_t);
struct tile_bnn_native {
    uint64_t w1[2*16], w2[3*16];
    int64_t t1[16], t2[16];
    uint16_t descending1, descending2;
    float head[33], cdf[1000];
    struct geometry g1[256], g2[64];
    conv_fn conv; int kernel;
};

#ifdef SOFT_POPCOUNT
static inline int soft_popcount(uint64_t x) {
 x=x-((x>>1)&0x5555555555555555ULL);
#if defined(__aarch64__)
 /* GCC 7 loses FP division support with +nosimd. This zero-instruction
  * GPR barrier prevents recognizing SWAR as hardware popcount instead. */
 __asm__("" : "+r"(x));
#endif
 x=(x&0x3333333333333333ULL)+((x>>2)&0x3333333333333333ULL);
 x=(x+(x>>4))&0x0f0f0f0f0f0f0f0fULL;
 return (int)((x*0x0101010101010101ULL)>>56);
}
#define __builtin_popcountll soft_popcount
#endif

static void insert(uint64_t *p, uint64_t v, int bit) {
    p[bit/64] |= v << (bit%64);
    if (bit%64 && bit%64+16>64) p[bit/64+1] |= v >> (64-bit%64);
}
static void geometry(struct geometry *g, int side, int channels, int stride) {
    for (int y=0;y<side;y++) for (int x=0;x<side;x++) {
        struct geometry *q=&g[y*side+x];
        for (int k=0;k<9;k++) {
            int yy=y*stride+k/3-1, xx=x*stride+k%3-1;
            q->pixel[k]=(yy<0 || yy>=16 || xx<0 || xx>=16) ? -1 : yy*16+xx;
            if (q->pixel[k]>=0) { insert(q->mask,(1u<<channels)-1,k*channels); q->valid+=channels; }
        }
    }
}

#if defined(__x86_64__) && !defined(SOFT_POPCOUNT)
__attribute__((target("popcnt"),noinline))
#else
__attribute__((noinline))
#endif
static uint16_t conv_popcnt(const uint64_t *p,const uint64_t *mask,const uint64_t *w,
                           int words,int valid,const int64_t *threshold,uint16_t desc) {
    uint16_t result=0;
    for (int c=0;c<16;c++) {
        int mismatches=0;
        for (int j=0;j<words;j++) mismatches+=__builtin_popcountll((p[j]^w[j*16+c])&mask[j]);
        int dot=valid-2*mismatches;
        int positive=(desc>>c)&1 ? dot<=threshold[c] : dot>=threshold[c];
        result|=(uint16_t)positive<<c;
    }
    return result;
}

#if defined(__x86_64__) && !defined(SOFT_POPCOUNT)
__attribute__((target("avx512f,avx512vpopcntdq"),noinline))
static uint16_t conv_avx512(const uint64_t *p,const uint64_t *mask,const uint64_t *w,
                           int words,int valid,const int64_t *threshold,uint16_t desc) {
    uint16_t result=0;
    for (int c=0;c<16;c+=8) {
        __m512i count=_mm512_setzero_si512();
        for (int j=0;j<words;j++) {
            __m512i diff=_mm512_xor_si512(_mm512_set1_epi64(p[j]),_mm512_loadu_si512(w+j*16+c));
            diff=_mm512_and_si512(diff,_mm512_set1_epi64(mask[j]));
            count=_mm512_add_epi64(count,_mm512_popcnt_epi64(diff));
        }
        __m512i dot=_mm512_sub_epi64(_mm512_set1_epi64(valid),_mm512_slli_epi64(count,1));
        __m512i t=_mm512_loadu_si512(threshold+c);
        unsigned ge=_mm512_cmp_epi64_mask(dot,t,_MM_CMPINT_GE);
        unsigned le=_mm512_cmp_epi64_mask(dot,t,_MM_CMPINT_LE);
        unsigned d=(desc>>c)&255;
        result|=(uint16_t)((ge&~d)|(le&d))<<c;
    }
    return result;
}

#endif

struct tile_bnn_native *tile_bnn_load(const char *path,int kernel) {
    if (kernel<0 || kernel>2 || !path) return NULL;
#if defined(__x86_64__) && !defined(SOFT_POPCOUNT)
    __builtin_cpu_init();
    int vector=__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vpopcntdq");
    if (!__builtin_cpu_supports("popcnt") || (kernel==2 && !vector)) return NULL;
    if (!kernel) kernel=vector?2:1;
#else
    if(kernel==2) return NULL;
    kernel=1;
#endif
    FILE *f=fopen(path,"rb"); if (!f) return NULL;
    struct tile_bnn_native *m=calloc(1,sizeof(*m));
    unsigned char header[64];
    if (!m) { fclose(f); return NULL; }
    /* Fixed little-endian x86 format, version 1, payload length 5032. */
    const unsigned char prefix[16]={'T','B','N','N','1','6',0,0,1,0,0,0,0xa8,0x13,0,0};
    if (fread(header,1,64,f)!=64 || memcmp(header,prefix,16)) goto bad;
#define READ(field) if (fread(m->field,1,sizeof(m->field),f)!=sizeof(m->field)) goto bad
    READ(w1);READ(w2);READ(t1);READ(t2);
    if (fread(&m->descending1,2,1,f)!=1 || fread(&m->descending2,2,1,f)!=1) goto bad;
    READ(head);READ(cdf);
#undef READ
    if (fgetc(f)!=EOF) goto bad;
    for (int c=0;c<16;c++) if (m->t1[c]<-82 || m->t1[c]>82 || m->t2[c]<-145 || m->t2[c]>145) goto bad;
    for (int c=0;c<33;c++) if (!isfinite(m->head[c])) goto bad;
    for (int c=0;c<1000;c++) if (!isfinite(m->cdf[c]) || (c && m->cdf[c]<m->cdf[c-1])) goto bad;
    geometry(m->g1,16,9,1);geometry(m->g2,8,16,2);
    m->kernel=kernel;
#if defined(__x86_64__) && !defined(SOFT_POPCOUNT)
    m->conv=kernel==2?conv_avx512:conv_popcnt;
#else
    m->conv=conv_popcnt;
#endif
    fclose(f);return m;
bad: fclose(f);free(m);return NULL;
}
void tile_bnn_free(struct tile_bnn_native *m) { free(m); }
int tile_bnn_kernel(const struct tile_bnn_native *m) { return m?m->kernel:0; }

int tile_bnn_infer(const struct tile_bnn_native *m,const uint8_t *rgb,size_t len,
                   float *raw,uint16_t *score,uint16_t *hidden1,uint16_t *hidden2) {
    if (!m || !rgb || len!=768 || !raw || !score) return -1;
    uint16_t input[256],h1[256],h2[64];
    for (int n=0;n<256;n++) {
        unsigned bits=0;
        for (int t=0;t<3;t++) for (int c=0;c<3;c++) bits|=(rgb[n*3+c]>=64*(t+1))<<(t*3+c);
        input[n]=bits;
    }
    for (int layer=0;layer<2;layer++) {
        int channels=layer?16:9, words=layer?3:2, count=layer?64:256;
        const uint16_t *src=layer?h1:input;uint16_t *dst=layer?h2:h1;
        const struct geometry *geometry=layer?m->g2:m->g1;
        for (int n=0;n<count;n++) {
            const struct geometry *g=geometry+n;uint64_t patch[3]={0,0,0};
            for (int k=0;k<9;k++) if (g->pixel[k]>=0) insert(patch,src[g->pixel[k]],k*channels);
            dst[n]=m->conv(patch,g->mask,layer?m->w2:m->w1,words,g->valid,
                           layer?m->t2:m->t1,layer?m->descending2:m->descending1);
        }
    }
    float features[32];
    for (int c=0;c<16;c++) {
        int n=0;for (int j=0;j<64;j++) n+=(h2[j]>>c)&1;
        features[c]=(2*n-64)*(1.0f/64);features[c+16]=n?1.0f:-1.0f;
    }
    /* FP32 weights and dyadic pooled features are accumulated in FP64 and
     * rounded once. This makes the task CDF independent of BLAS reduction order. */
    double sum=m->head[32];for (int c=0;c<32;c++) sum+=(double)features[c]*m->head[c];
    float value=(float)sum;
    int lo=0,hi=1000;while(lo<hi) { int mid=(lo+hi)/2;if(m->cdf[mid]<=value)lo=mid+1;else hi=mid; }
    *raw=value;*score=lo;
    if(hidden1)memcpy(hidden1,h1,sizeof(h1));
    if(hidden2)memcpy(hidden2,h2,sizeof(h2));
    return 0;
}

double tile_bnn_bench(const struct tile_bnn_native *m,const uint8_t *tiles,
                      size_t count,size_t repetitions,double *checksum) {
    if(!m || !tiles || !count || !repetitions || !checksum) return -1;
    struct timespec a,b;double sum=0;float raw;uint16_t score;
    clock_gettime(CLOCK_MONOTONIC,&a);
    for(size_t n=0;n<repetitions;n++) {tile_bnn_infer(m,tiles+(n%count)*768,768,&raw,&score,NULL,NULL);sum+=raw+score;}
    clock_gettime(CLOCK_MONOTONIC,&b);*checksum=sum;
    return ((b.tv_sec-a.tv_sec)*1e9+b.tv_nsec-a.tv_nsec)/repetitions;
}
