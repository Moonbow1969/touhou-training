/* Engineering only. Included after the existing Packet declaration in the native TH07 observer. */
#ifndef TH07_GUEST_FIXED_TAPE
#define TH07_GUEST_FIXED_TAPE
#include <stdint.h>
#include <time.h>
#include "tape_words.h"
#define GT_LOCAL 0x10010000u
#define GT_REMOTE 0x10020000u
#define GT_PHASE_NS 12000000LL
#define GT_N 30u
#define GT_BYTES 13824u
#ifndef GT_CAPTURE_DIR
#define GT_CAPTURE_DIR "/capture"
#endif
static struct {
    unsigned mode, tick, seq, applied, frames;
    Packet packets[GT_N+1];
    unsigned char pixels[GT_N+1][GT_BYTES];
    struct {long long ready,deadline,returned; unsigned tick,mask;} timing[GT_N];
} gt;

static int gt_begin(unsigned mode,unsigned tick,unsigned seq,unsigned first_tick,int *cap){
    if(gt.mode||(mode!=GT_REMOTE&&mode!=GT_LOCAL)||tick!=128||seq!=31||tick<first_tick||(tick-first_tick)%4)return 0;
    gt.mode=mode;gt.tick=tick;gt.seq=seq;
    *cap=(int)((tick-first_tick)/4+GT_N);
    return 1;
}
static int gt_camera(const Packet *p,const unsigned char *gray,const unsigned char *hud){
    const unsigned n=gt.frames;
    if(!gt.mode||n>GT_N||p->seq!=gt.seq+n)return 0;
    if(p->kind==2){ /* Preserve early genuine Retry and score only the observed extent. */
        if(!n||p->tick<=gt.tick+4*(n-1)||p->tick>gt.tick+4*n)return 0;
    }else if(p->tick!=gt.tick+n*4||p->kind!=(n==GT_N?4u:1u))return 0;
    gt.packets[n]=*p;
    if(p->kind!=2){
        memcpy(gt.pixels[n],gray,10752);memcpy(gt.pixels[n]+10752,hud,3072);
    }
    gt.frames++;
    return 1;
}
static int gt_choose(unsigned seq,unsigned tick,unsigned candidate,int external,unsigned *mask){
    unsigned n=gt.applied;
    if(n>=GT_N||seq!=gt.seq+n||tick!=gt.tick+n*4||gt.frames!=n+1)return 0;
    if(external&&candidate!=gt_words[n])return 0;
    *mask=gt_words[n];return 1;
}
static int gt_schedule(unsigned tick,unsigned mask,long long frozen){
    unsigned n=gt.applied;
    if(n>=GT_N||mask!=gt_words[n]||tick!=gt.tick+n*4)return 0;
    long long ready=mono_ns();
    /* The cached anchor has been stopped across a QMP save/load and one release.
       Its duration is reported, never treated as a fresh matched timing window. */
    long long deadline=n?frozen+GT_PHASE_NS:ready;
    if(ready<deadline){
        struct timespec to={.tv_sec=deadline/1000000000,.tv_nsec=deadline%1000000000};
        int rc; do{rc=clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&to,NULL);}while(rc==EINTR);
        if(rc)return 0;
    }
    gt.timing[n].ready=ready;gt.timing[n].deadline=deadline;gt.timing[n].returned=mono_ns();
    gt.timing[n].tick=tick;gt.timing[n].mask=mask;gt.applied++;
    return 1;
}
static int gt_seal(void){
    if(!gt.mode)return 1;
    if(!gt.frames||gt.frames!=gt.applied+1)return 0;
    unsigned kind=gt.packets[gt.frames-1].kind;
    if(kind!=4&&kind!=2)return 0;
    FILE *f=fopen(GT_CAPTURE_DIR "/guest-fixed-packets.bin","wbx");
    if(!f)return 0;
    for(unsigned i=0;i<gt.frames;i++){
        if(fwrite(&gt.packets[i],32,1,f)!=1)return 0;
        if(gt.packets[i].kind!=2&&fwrite(gt.pixels[i],GT_BYTES,1,f)!=1)return 0;
    }
    if(fclose(f))return 0;
    f=fopen(GT_CAPTURE_DIR "/guest-fixed-timing.csv","wx");
    if(!f)return 0;
    fprintf(f,"native_tick,mask,ready_ns,deadline_ns,before_input_ns\n");
    for(unsigned i=0;i<gt.applied;i++)
        fprintf(f,"%u,%u,%lld,%lld,%lld\n",gt.timing[i].tick,gt.timing[i].mask,
                gt.timing[i].ready,gt.timing[i].deadline,gt.timing[i].returned);
    if(fclose(f))return 0;
    f=fopen(GT_CAPTURE_DIR "/guest-fixed.sealed","wx");if(!f)return 0;
    fprintf(f,"%s,%u,%u,%u\n",gt.mode==GT_LOCAL?"guest":"relay",gt.applied,gt.frames,kind);
    return fclose(f)==0;
}
#endif
