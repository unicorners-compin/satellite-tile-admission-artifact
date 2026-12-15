/* Causal single-egress component. Uses production cached gate and FIFO code.
 * Inputs are released by independent physical/control/source clocks. No NIC. */
#include "node_tile_queue.h"
#include "node_period_replay.h"
#include "node_cached_gate.h"
#include "node_aifo_reference.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
static struct nt_queue q;
static struct nt_cached_gate gate;
static uint64_t now,delay,deadline,offered,filtered,tx,nonfull;
static uint64_t *starts,*rx,*waits;
static uint8_t *masks,*reasons;
static unsigned objects;
static int mode; /* ABI: 0 curve, 1 fixed, 2 ordinary, 3 pushout, 4 AIFO,
                  * 5 PACKS approximation, 6 smooth gate, 7 smooth + pushout. */
static int drop_expired;
static uint64_t deadline_drops, control_time;
static double capacity_estimate;
static uint16_t rank_window[16];
static unsigned rank_used, rank_next, priority_queues=4;
void pr_deadline_drop(int enabled){drop_expired=!!enabled;}
void pr_packs_queues(unsigned n){assert(n==4 || n==8);priority_queues=n;}
void pr_extra(uint64_t *values){values[0]=deadline_drops;}
/* PACKS Algorithm 1: current rank enters the window, then select the
 * highest-priority queue whose cumulative free space covers its quantile.
 * Separate byte partitions; linked list implements K stable FIFO subqueues.
 * No rank sorting within a subqueue and no overflow pushout. */
static int packs_queue(uint16_t score, uint64_t length)
{
    rank_window[rank_next]=score;rank_next=(rank_next+1)%16;
    if(rank_used<16)rank_used++;
    unsigned better=0;
    for(unsigned i=0;i<rank_used;i++)better+=rank_window[i]>score;
    uint64_t used[8]={0};
    for(struct nt_packet *v=q.head;v;v=v->next)used[v->trace.direction]+=v->length;
    double free_sum=0;
    for(unsigned i=0;i<priority_queues;i++) {
        uint64_t cap=q.limit/priority_queues+(i<q.limit%priority_queues);
        uint64_t avail=used[i]<cap ? cap-used[i] : 0;
        free_sum+=avail;
        if(length<=avail && (double)better/rank_used<=free_sum/(0.9*fmax(1,(double)q.limit)))return (int)i;
    }
    return -1;
}
static void packs_reorder(struct nt_packet *p)
{
    /* nt_offer appended p; detach it and insert after the last packet in
     * its priority class. Stable FIFO order within every class. */
    struct nt_packet *prev=NULL,*v=q.head;
    while(v && v!=p){prev=v;v=v->next;}
    assert(v==p);
    if(prev)prev->next=NULL;else q.head=NULL;
    q.tail=prev;
    prev=NULL;v=q.head;
    while(v && v->trace.direction<=p->trace.direction){prev=v;v=v->next;}
    p->next=v;
    if(prev)prev->next=p;else q.head=p;
    if(!v)q.tail=p;
}
/* Label-free rate budget: offered stream = 256 * 974 bytes per second.
 * Downward observations take effect immediately; upward recovery is EWMA
 * with a one-second time constant. Backlog above min(C*.25/8, B/2)
 * is drained over H=.75 seconds before allocating new traffic budget.
 * Training-CDF calibration gives the nominal survival law 1-tau/1000. */
static void smooth_control(uint64_t time,uint64_t observation)
{
    double c=(double)observation;
    double alpha=exp(-(double)(time-control_time)/1e9);
    capacity_estimate=fmin(c,c+(capacity_estimate-c)*alpha);
    control_time=time;
    double target=fmin(capacity_estimate*.25/8,q.limit*.5);
    double budget=fmax(0,capacity_estimate-8*fmax(0,q.bytes-target)/.75);
    double keep=fmin(1,budget/(256.*974*8));
    gate.threshold=(uint16_t)ceil(1000*(1-keep));
    gate.revision++;gate.published_ns=time;
}
static struct na_window aifo;
static unsigned aifo_stride=15;
void pr_aifo_stride(unsigned stride){assert(stride>0);aifo_stride=stride;}
static long double pressure_area;
/* Control-plane capacity history; no image/tile context and no future inputs. */
static double history_mean;
static uint64_t history_time, history_rate;
static uint64_t fixed_queue_bytes;
void pr_queue_override(uint64_t bytes){fixed_queue_bytes=bytes;}
static void history_advance(uint64_t time)
{
    assert(time>=history_time);
    history_mean=(double)history_rate+(history_mean-(double)history_rate)*
        exp(-(double)(time-history_time)/1000000000.0);
    history_time=time;
}
static void integral(uint64_t until)
{
    assert(until>=now);
    if(q.rate_bps) {
        long double excess=(long double)q.bytes*8/q.rate_bps-.75L;
        if(excess>0)pressure_area+=excess*(until-now)/1000000000.L;
    }
    now=until;
}
static void record(void *unused,struct nt_queue *queue,struct nt_packet *p,enum nt_reason why)
{(void)unused;(void)queue;unsigned k=p->trace.object_id*256+p->trace.tile_y*16+p->trace.tile_x;assert(k<objects*256);reasons[k]=why;}
static void advance(uint64_t until)
{
    assert(until>=now);
    while(q.head && now<=until) {
        if(drop_expired && now+delay>starts[q.head->trace.object_id]+deadline) {
            struct nt_packet *p=nt_pop(&q);
            unsigned k=p->trace.object_id*256+p->trace.tile_y*16+p->trace.tile_x;
            reasons[k]=15;deadline_drops++;free(p);continue;
        }
        if(nt_can_send(&q,now)) {
            struct nt_packet *p=nt_pop(&q);nt_sent(&q,p->length);
            unsigned k=p->trace.object_id*256+p->trace.tile_y*16+p->trace.tile_x;
            waits[k]=now-p->trace.enqueued_ns;rx[k]=now+delay;
            masks[k]=rx[k]<=starts[k/256]+deadline;reasons[k]=NT_TX_SUBMIT;tx++;free(p);continue;
        }
        if(now==until || !q.limit)break;
        uint64_t dt=(uint64_t)ceill((q.head->length-q.tokens)*8000000000.L/q.rate_bps);
        if(!dt)dt=1;
        if(dt>until-now)break;
        integral(now+dt);
    }
    integral(until);
    (void)nt_can_send(&q,now);
}
void pr_reset(unsigned n,const uint64_t *source,uint64_t rate,uint64_t seed,int method,
              uint16_t fixed,const double *logs,const uint16_t *thresholds)
{
    nt_clear(&q);nt_admission_destroy(&q);memset(&q,0,sizeof(q));
    free(starts);free(rx);free(waits);free(masks);free(reasons);
    objects=n;mode=method;now=offered=filtered=tx=nonfull=0;pressure_area=0;
    na_reset(&aifo,aifo_stride);
    deadline_drops=control_time=0;rank_used=rank_next=0;
    capacity_estimate=fmin((double)rate,256.*974*8/2);
    history_mean=(double)rate;history_rate=rate;history_time=0;
    starts=malloc(n*sizeof(uint64_t));rx=calloc(n*256,sizeof(uint64_t));waits=calloc(n*256,sizeof(uint64_t));
    masks=calloc(n*256,1);reasons=calloc(n*256,1);assert(starts&&rx&&waits&&masks&&reasons);
    memcpy(starts,source,n*sizeof(uint64_t));delay=20000000;deadline=1000000000;
    q.random_capacity=method!=3 && method!=7;q.rng_state=seed;q.victim_rng_state=seed^0x9e3779b97f4a7c15ULL;q.observe=record;
    nt_configure(&q,(struct node_link_fact){.connected=1,.rate_bps=rate,
        .queue_bytes=fixed_queue_bytes ? fixed_queue_bytes : nt_admission_limit(4*1024*1024,rate),.burst_bytes=2048},0);
    memset(&gate,0,sizeof(gate));gate.period_ns=1;
    memcpy(gate.log_rates,logs,4*sizeof(double));memcpy(gate.thresholds,thresholds,4*sizeof(uint16_t));
    if(method==0)nt_gate_start(&gate,0,rate);else {gate.threshold=method==1 ? fixed : 0;gate.revision=1;}
    if(mode==6 || mode==7)smooth_control(0,(uint64_t)capacity_estimate);
}
void pr_physical(uint64_t time,uint64_t rate)
{
    history_advance(time);history_rate=rate;
    advance(time);if(rate==q.rate_bps)return;
    nt_configure(&q,(struct node_link_fact){.connected=1,.rate_bps=rate,
        .queue_bytes=fixed_queue_bytes ? fixed_queue_bytes : nt_admission_limit(4*1024*1024,rate),.burst_bytes=2048},time);
}
void pr_control_observation(uint64_t time,uint64_t observation)
{
    advance(time);
    if(mode==0){gate.next_ns=time;(void)nt_gate_tick(&gate,time,observation);}
    if(mode==6 || mode==7)smooth_control(time,observation);
}
void pr_control(uint64_t time){pr_control_observation(time,q.rate_bps);}
void pr_control_mix(uint64_t time,double weight)
{
    assert(weight>=0 && weight<=1);
    advance(time);history_advance(time);
    uint64_t budget=(uint64_t)llround((1-weight)*(double)q.rate_bps+weight*history_mean);
    if(mode==0){gate.next_ns=time;(void)nt_gate_tick(&gate,time,budget);}
}
void pr_control_state(double *values)
{
    values[0]=(double)q.rate_bps;values[1]=history_mean;values[2]=gate.threshold;
}
void pr_offer(unsigned object,unsigned tile,uint16_t score,uint64_t ready)
{
    assert(object<objects&&tile<256&&score<=1000);advance(ready);offered++;
    struct nt_packet *p=calloc(1,sizeof(*p));assert(p);
    p->length=974;p->scored=mode!=2;p->score=score;
    p->trace.object_id=object;p->trace.tile_y=tile/16;p->trace.tile_x=tile%16;
    p->trace.enqueued_ns=ready;
    if(q.random_capacity)p->capacity_key=nt_capacity_draw(&q);
    int priority=mode==5 ? packs_queue(score,p->length) : 0;
    if(((mode==0||mode==1||mode==6||mode==7)&&!nt_gate_allows(&gate,p->scored,p->score)) ||
       (mode==4&&!na_admit(&aifo,score,q.bytes,q.limit,p->length)) || priority<0) {
        filtered++;if(q.bytes+p->length<=q.limit)nonfull++;
        reasons[object*256+tile]=NT_THRESHOLD_DROP;free(p);return;
    }
    p->trace.direction=(uint8_t)priority;
    int accepted=nt_offer(&q,p,mode==3 || mode==7);
    if(mode==5 && accepted)packs_reorder(p);
}
void pr_observe(uint64_t time,uint64_t *values)
{
    advance(time);uint64_t v[]={q.rate_bps,q.bytes,q.limit,gate.threshold,gate.revision,filtered,tx};
    memcpy(values,v,sizeof(v));
}
void pr_finish(uint64_t time,uint8_t *mask,uint64_t *arrival,uint64_t *waiting,uint8_t *why,uint64_t *stats,double *pressure)
{
    advance(time);
    memcpy(mask,masks,objects*256);memcpy(arrival,rx,objects*256*sizeof(uint64_t));
    memcpy(waiting,waits,objects*256*sizeof(uint64_t));memcpy(why,reasons,objects*256);
    uint64_t s[]={offered,filtered,tx,q.count,q.incoming_drops,q.random_evictions,q.evictions,q.resize_drops,nonfull};
    memcpy(stats,s,sizeof(s));*pressure=(double)(pressure_area/(time/1000000000.L));
    assert(offered==filtered+tx+q.count+q.incoming_drops+q.random_evictions+q.evictions+q.resize_drops+deadline_drops);
}

/* Batch merge avoids Python calls per packet; ties: physical, control, offer.
 * Input timestamps and observations are precomputed without receiver labels. */
void pr_run(unsigned count,const uint64_t *ready,const uint16_t *scores,
            unsigned np,const uint64_t *physical_time,const uint64_t *rates,
            unsigned nc,const uint64_t *control_times,const uint64_t *observations)
{
    unsigned a=0,b=0,c=0;
    while(a<count || b<np || c<nc) {
        uint64_t t=a<count ? ready[a] : UINT64_MAX;
        if(c<nc && control_times[c]<=t)t=control_times[c];
        if(b<np && physical_time[b]<=t){pr_physical(physical_time[b],rates[b]);b++;}
        else if(c<nc && control_times[c]<=t){pr_control_observation(control_times[c],observations[c]);c++;}
        else {pr_offer(a/256,a%256,scores[a],ready[a]);a++;}
    }
}
