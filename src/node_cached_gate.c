#include "node_cached_gate.h"
#include "node_threshold_curve.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <inttypes.h>

static const uint16_t arms[8]={0,500,750,850,900,950,980,1001};
int nt_gate_load(struct nt_cached_gate *g,const char *path,uint64_t period)
{
    if(!g || !path || !period)return -1;
    FILE *f=fopen(path,"r");if(!f)return -1;
    struct nt_cached_gate tmp={.period_ns=period};uint64_t last=0,rate;unsigned threshold;
    int rc=-1;
    for(unsigned i=0;i<4;i++) {
        if(fscanf(f,"%"SCNu64" %u",&rate,&threshold)!=2 || rate<=last || threshold>1001)goto out;
        int valid=0;for(unsigned j=0;j<8;j++)if(threshold==arms[j])valid=1;
        if(!valid || (i && threshold>tmp.thresholds[i-1]))goto out;
        tmp.log_rates[i]=log2((double)rate);tmp.thresholds[i]=(uint16_t)threshold;last=rate;
    }
    char extra;if(fscanf(f," %c",&extra)==1)goto out;
    *g=tmp;rc=0;
out:
    fclose(f);return rc;
}
static void publish(struct nt_cached_gate *g,uint64_t now,uint64_t rate)
{
    int action=ntc_action(g->log_rates,g->thresholds,rate);
    /* Physical rate=0 follows the existing unlimited-rate convention. */
    g->threshold=action<0 ? 0 : arms[action];
    g->published_ns=now;g->revision++;g->updates++;
}
void nt_gate_start(struct nt_cached_gate *g,uint64_t now,uint64_t rate)
{publish(g,now,rate);g->next_ns=now+g->period_ns;}
int nt_gate_tick(struct nt_cached_gate *g,uint64_t now,uint64_t rate)
{
    if(!g->period_ns || now<g->next_ns)return 0;
    uint64_t ticks=(now-g->next_ns)/g->period_ns+1;
    g->skipped_ticks+=ticks-1;g->next_ns+=ticks*g->period_ns;
    publish(g,now,rate);return 1;
}
int nt_gate_allows(const struct nt_cached_gate *g,int scored,uint16_t score)
{return !scored || score>=g->threshold;}
