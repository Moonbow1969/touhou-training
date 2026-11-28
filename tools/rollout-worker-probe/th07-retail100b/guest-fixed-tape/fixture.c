/* Run against saved cameras only. No X server, game, guest, or VM connection. */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct {uint32_t kind,seq,tick,word,spares,bombs;uint64_t ns;} Packet;
_Static_assert(sizeof(Packet)==32,"packet");
static long long mono_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (long long)t.tv_sec*1000000000+t.tv_nsec;}
#define GT_CAPTURE_DIR "."
#include "guest_tape.h"
int main(int argc,char **argv){
    if(argc!=3)return 1;
    FILE *tape=fopen(argv[2],"rb");if(!tape)return 2;
    int cap=0;unsigned mode=!strcmp(argv[1],"local")?GT_LOCAL:GT_REMOTE;
    if(gt_begin(mode,132,32,4,&cap)||!gt_begin(mode,128,31,4,&cap)||cap!=61)return 3;
    for(unsigned i=0;i<=30;i++){
        unsigned char pixels[GT_BYTES];if(fread(pixels,1,sizeof(pixels),tape)!=sizeof(pixels))return 4;
        Packet p={.kind=(i==30?4:1),.seq=31+i,.tick=128+4*i,.word=i?gt_words[i-1]:0,.ns=128000+i};
        Packet wrong=p;wrong.tick+=1;
        if(gt_camera(&wrong,pixels,pixels+10752)||!gt_camera(&p,pixels,pixels+10752))return 5;
        if(i==30)break;
        unsigned mask=0;
        if(gt_choose(p.seq,p.tick,gt_words[i]^16,1,&mask))return 6;
        if(!gt_choose(p.seq,p.tick,gt_words[i],mode==GT_REMOTE,&mask)||mask!=gt_words[i])return 7;
        if(!gt_schedule(p.tick,mask,mono_ns()-GT_PHASE_NS-20000))return 8;
    }
    if(fgetc(tape)!=EOF||!gt_seal())return 9;
    fclose(tape);return 0;
}
