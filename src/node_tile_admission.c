#include "node_tile_admission.h"
#include "node_tile_queue.h"
#include <stdlib.h>
#include <string.h>
#define NT_SCORE_BINS 1001U
#define NT_TIME_BUCKETS 20U
#define NT_PPM 1000000ULL
struct nt_hist_bucket { uint64_t score[NT_SCORE_BINS], unknown; };
struct nt_admission {
    struct nt_hist_bucket buckets[NT_TIME_BUCKETS], current;
    uint64_t score[NT_SCORE_BINS], scored_bytes, unknown_bytes;
    uint64_t tick, update_tick, first_scored_ns, revision, credit;
    uint64_t budget, sample_scored, sample_unknown, sample_queue, sample_ns;
    uint32_t tie_ppm;
    uint16_t threshold;
    uint16_t controlled_threshold;
    uint32_t controlled_tie_ppm;
    int controlled;
    int initialized, updated, has_scored, cold;
};
uint64_t nt_admission_limit(uint64_t physical_limit,uint64_t rate_bps)
{
    if (!rate_bps) return physical_limit; /* Existing fabric convention. */
    uint64_t limit=rate_bps/8; /* D=1 second, bytes not bits. */
    if (limit<2*NT_FRAME_SIZE) limit=2*NT_FRAME_SIZE;
    return limit<physical_limit ? limit : physical_limit;
}
static void advance(struct nt_admission *a,uint64_t now)
{
    uint64_t tick=now/NT_ADMISSION_TICK_NS;
    if (!a->initialized) { a->tick=tick; a->initialized=1; return; }
    if (tick<=a->tick) return;
    /* Twenty CLOSED buckets form one complete second. Keep the still-open
     * bucket separate: expiring an old full bucket before its replacement has
     * arrived biases the high-score tail for periodic, score-ordered bursts. */
    if (tick-a->tick>NT_TIME_BUCKETS) {
        memset(a->buckets,0,sizeof(a->buckets)); memset(&a->current,0,sizeof(a->current));
        memset(a->score,0,sizeof(a->score)); a->scored_bytes=a->unknown_bytes=0;
        a->tick=tick; return;
    }
    while (a->tick<tick) {
        struct nt_hist_bucket *b=&a->buckets[a->tick%NT_TIME_BUCKETS];
        for (unsigned s=0;s<NT_SCORE_BINS;s++) {
            a->score[s]-=b->score[s]; a->scored_bytes-=b->score[s];
            a->score[s]+=a->current.score[s]; a->scored_bytes+=a->current.score[s];
        }
        a->unknown_bytes-=b->unknown; a->unknown_bytes+=a->current.unknown;
        *b=a->current; memset(&a->current,0,sizeof(a->current)); a->tick++;
    }
}
static int is_cold(const struct nt_admission *a,uint64_t now)
{
    return !a->has_scored || now-a->first_scored_ns<NT_ADMISSION_TICK_NS;
}
static void update(struct nt_queue *q,uint64_t now,int force)
{
    struct nt_admission *a=q->admission; if (!a) return;
    advance(a,now);
    int cold=is_cold(a,now);
    if (!force && a->updated && a->update_tick==a->tick && a->cold==cold) return;
    a->update_tick=a->tick; a->updated=1; a->cold=cold; a->revision++;
    a->sample_scored=a->scored_bytes; a->sample_unknown=a->unknown_bytes;
    a->sample_queue=q->bytes; a->sample_ns=now;
    long double capacity=(long double)q->rate_bps/8.0L;
    long double excess=(long double)q->bytes-0.75L*capacity;
    if (excess<0) excess=0;
    /* W=D=Tdrain=1s. Histograms include rejected packets, avoiding selection bias. */
    long double budget=0.9L*capacity-(long double)a->unknown_bytes-excess;
    if (budget<0) budget=0;
    a->budget=(uint64_t)budget;
    budget=(long double)a->budget; /* Admission uses the same integer byte/s budget as evidence. */
    if (!q->rate_bps || cold) {
        a->threshold=0; a->tie_ppm=NT_PPM; return;
    }
    if (budget<=0) { a->threshold=1001; a->tie_ppm=0; return; }
    if (budget>=(long double)a->scored_bytes) {
        a->threshold=0; a->tie_ppm=NT_PPM; return;
    }
    uint64_t higher=0;
    for (int s=1000;s>=0;s--) {
        uint64_t bytes=a->score[s];
        if (!bytes) continue;
        if ((long double)higher+bytes>budget) {
            a->threshold=(uint16_t)s;
            a->tie_ppm=(uint32_t)((budget-higher)*NT_PPM/(long double)bytes);
            return;
        }
        higher+=bytes;
    }
    a->threshold=0; a->tie_ppm=NT_PPM;
}
void nt_admission_reconfigure(struct nt_queue *q,uint64_t now)
{
    if (!q->admission) return;
    /* Other threshold/p changes preserve credit to avoid small-p starvation. */
    if (!q->limit) q->admission->credit=0;
    update(q,now,1);
}
int nt_admission_control(struct nt_queue *q,uint64_t now,int enabled,
                         uint16_t threshold,uint32_t tie_ppm)
{
    if (!q || threshold>1001 || tie_ppm>NT_PPM) return -1;
    if (!q->admission) q->admission=calloc(1,sizeof(*q->admission));
    if (!q->admission) return -1;
    q->admission->controlled=!!enabled;
    q->admission->controlled_threshold=threshold;
    q->admission->controlled_tie_ppm=tie_ppm;
    update(q,now,1); return 0;
}
int nt_admission_observe(struct nt_queue *q,uint64_t now,
                         struct nt_admission_decision *d,uint64_t histogram[1001])
{
    if (!q || !d || !histogram) return -1;
    if (!q->admission) q->admission=calloc(1,sizeof(*q->admission));
    if (!q->admission) return -1;
    update(q,now,0);
    struct nt_admission *a=q->admission;
    memcpy(histogram,a->score,sizeof(a->score));
    *d=(struct nt_admission_decision){.queue_bytes_before=q->bytes,.effective_limit=q->limit,
        .rate_bps=q->rate_bps,.revision=a->revision,.offered_scored_bytes=a->scored_bytes,
        .offered_unknown_bytes=a->unknown_bytes,.budget_bytes_per_second=a->budget,
        .threshold=a->threshold,.tie_ppm=a->tie_ppm,.cold=(uint8_t)a->cold};
    return 0;
}
int nt_admission_decide(struct nt_queue *q,const struct nt_packet *p,uint64_t now,
                        struct nt_admission_decision *d)
{
    if (!q || !p || !d || (p->scored && p->score>1000)) return NT_ADMISSION_ERROR;
    if (!q->admission) {
        q->admission=calloc(1,sizeof(*q->admission));
        if (!q->admission) return NT_ADMISSION_ERROR;
    }
    struct nt_admission *a=q->admission; advance(a,now);
    struct nt_hist_bucket *b=&a->current;
    if (p->scored) {
        if (!a->has_scored) { a->first_scored_ns=now; a->has_scored=1; }
        b->score[p->score]+=p->length;
    } else { b->unknown+=p->length; }
    update(q,now,0);
    uint16_t threshold=a->controlled ? a->controlled_threshold : a->threshold;
    uint32_t tie_ppm=a->controlled ? a->controlled_tie_ppm : a->tie_ppm;
    *d=(struct nt_admission_decision){.queue_bytes_before=q->bytes,.effective_limit=q->limit,
        .rate_bps=q->rate_bps,.revision=a->revision,.offered_scored_bytes=a->sample_scored,
        .offered_unknown_bytes=a->sample_unknown,.controller_queue_bytes=a->sample_queue,
        .controller_sample_ns=a->sample_ns,.budget_bytes_per_second=a->budget,
        .credit_before=a->credit,.threshold=threshold,.tie_ppm=tie_ppm,.cold=(uint8_t)a->cold};
    int result=NT_ADMISSION_ALLOW;
    if (p->scored && q->rate_bps && !a->cold) {
        if (p->score<threshold) result=NT_ADMISSION_THRESHOLD;
        else if (p->score==threshold && tie_ppm<NT_PPM) {
            if (!tie_ppm) result=NT_ADMISSION_TIE; /* Never spend credit at p=0. */
            else {
                a->credit+=(uint64_t)tie_ppm*p->length;
                if (a->credit>=(uint64_t)p->length*NT_PPM) a->credit-=(uint64_t)p->length*NT_PPM;
                else result=NT_ADMISSION_TIE;
            }
        }
    }
    d->credit_after=a->credit;
    return result;
}
void nt_admission_destroy(struct nt_queue *q)
{ free(q->admission); q->admission=NULL; }
