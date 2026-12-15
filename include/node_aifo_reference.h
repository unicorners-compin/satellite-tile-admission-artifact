/* Algorithm adaptation of netx-repo/AIFO, commit ccd5d0a3.
 * Larger application scores correspond to smaller AIFO ranks.
 * Match the authors' Java implementation: compare before sampling, strict
 * quantile comparison, sample every stride arrivals (including rejected ones).
 * This is an evaluation component, not a Tofino implementation. */
#ifndef NODE_AIFO_REFERENCE_H
#define NODE_AIFO_REFERENCE_H
#include <stdint.h>
#include <string.h>
struct na_window { uint16_t scores[20]; unsigned used, next, count, stride; };
static inline void na_reset(struct na_window *w, unsigned stride)
{ memset(w,0,sizeof(*w));w->stride=stride?stride:15; }
static inline int na_admit(struct na_window *w,uint16_t score,uint64_t bytes,
                          uint64_t limit,uint64_t length)
{
    unsigned better=0;
    for(unsigned i=0;i<w->used;i++)better+=w->scores[i]>score;
    double target=limit ? (1.0-(double)bytes/limit)/0.9 : 0;
    int admit=(bytes<=0.1*limit || !w->used || better<target*w->used);
    if(w->count==0){w->scores[w->next]=score;w->next=(w->next+1)%20;if(w->used<20)w->used++;}
    w->count=(w->count+1)%w->stride;
    return admit && length<=limit && bytes<=limit-length;
}
#endif
