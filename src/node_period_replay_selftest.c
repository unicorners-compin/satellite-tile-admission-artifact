/* Native assertions for the public component ABI; no external data required. */
#include "node_period_replay.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
int main(void)
{
    uint64_t start=0,rx[256],wait[256],stats[9],extra[1];
    uint8_t mask[256],reason[256];double pressure;
    double logs[4]={log2(200000),log2(500000),log2(1000000),log2(2500000)};
    uint16_t thresholds[4]={850,750,500,0};
    for(int mode=0;mode<8;mode++)for(int drop=0;drop<2;drop++) {
        pr_queue_override(8192);pr_deadline_drop(drop);
        pr_reset(1,&start,8000,10001,mode,750,logs,thresholds);
        for(unsigned i=0;i<256;i++)pr_offer(0,i,(uint16_t)((i*193)%1001),i*1000000ULL);
        pr_finish(3000000000ULL,mask,rx,wait,reason,stats,&pressure);pr_extra(extra);
        uint64_t terminal=extra[0];
        for(unsigned i=1;i<8;i++)terminal+=stats[i];
        assert(stats[0]==256 && terminal==stats[0]);
        uint64_t expired=0;
        for(unsigned i=0;i<256;i++) {
            assert(mask[i]==(rx[i]>0 && rx[i]<=1000000000));
            expired+=reason[i]==15;
        }
        assert(expired==extra[0]);
        if(!drop)assert(!extra[0]);
    }
    pr_deadline_drop(0);pr_queue_override(0);
    puts("native replay assertions passed: 8 modes x 2 deadline settings");
    return 0;
}
