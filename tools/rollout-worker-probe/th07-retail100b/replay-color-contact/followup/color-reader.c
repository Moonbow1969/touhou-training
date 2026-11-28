#include "passive_onset.c"
#include "targets.h"
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

typedef unsigned long zlength;
extern int compress2(unsigned char *,zlength *,const unsigned char *,unsigned long,int);
enum {WIDTH=384,HEIGHT=448,BYTES=WIDTH*HEIGHT*3,CAPACITY=320};
static unsigned char frame[CAPACITY][BYTES];
static uint64_t mono(void){struct timespec v;clock_gettime(CLOCK_MONOTONIC,&v);return (uint64_t)v.tv_sec*1000000000+v.tv_nsec;}
static int target(unsigned t){for(unsigned i=0;i<sizeof centers/sizeof *centers;i++)if(abs((int)t-centers[i])<=26)return 1;return 0;}
static void record(FILE *f,const HitWitness *s,uint64_t begin,uint64_t end){
    const PlayerEvidence *p=&s->player;
    fprintf(f,"%llu,%llu,%u,%u,%u,%u,%u,%u,%u,%.9g,%.9g,%.9g,%u,%d,%u,%u,%.9g,%.9g\n",
      (unsigned long long)begin,(unsigned long long)end,s->tick,s->stageclock,s->manager,s->cursor,s->current,s->previous,p->slot_flags,s->lives,s->bombs,s->misses,p->state,p->respawn_countdown,p->border,p->bomb_active,p->x,p->y);}
int main(int ac,char **av){
    if(ac!=3)return 2;
    int pid=atoi(av[1]);Window window=strtoul(av[2],NULL,0);if(pid<=1||!window)return 2;
    char path[80],name[48]={0};snprintf(path,sizeof path,"/proc/%d/comm",pid);
    FILE *comm=fopen(path,"r");if(!comm||!fgets(name,sizeof name,comm)||strcmp(name,"th07.exe\n"))return 3;fclose(comm);
    snprintf(path,sizeof path,"/proc/%d/mem",pid);int fd=open(path,O_RDONLY|O_CLOEXEC);Display *d=XOpenDisplay(NULL);XWindowAttributes wa;
    if(fd<0||!d||!XGetWindowAttributes(d,window,&wa)||wa.width!=640||wa.height!=480||wa.map_state!=IsViewable)return 4;
    FILE *states=fopen("native-state.csv","wx"),*gates=fopen("camera-gates.csv","wx"),*index=fopen("camera-index.csv","wx"),*pixels=fopen("rgb.z","wx"),*ready=fopen("reader.ready","wx");
    if(!states||!gates||!index||!pixels||!ready)return 4;fclose(ready);
    fprintf(states,"start_ns,end_ns,tick,stageclock,manager,slotptr,word,previous,slot_event,lives,bombs,misses,state,respawn_countdown,border,bomb_active,x,y\n");
    fprintf(gates,"index,tick,word,previous,state,lives,bombs,x,y,pre_start,pre_end,camera_start,camera_end,post_end,post_same\n");
    fprintf(index,"index,offset,bytes\n");
    HitWitness previous={0};int n=0;unsigned stored_tick=0;uint64_t deadline=mono()+235000000000ULL;
    while(mono()<deadline){
        HitWitness a={0},b={0};uint64_t begin=mono();int ok=passive_hit_sample(fd,&a);uint64_t end=mono();
        if(ok){
            if(memcmp(&previous,&a,sizeof a)){record(states,&a,begin,end);previous=a;}
            if(a.tick>LAST_TICK)break;
            if(target(a.tick)&&a.tick!=stored_tick&&n<CAPACITY){
                uint64_t lo=mono();XImage *im=XGetImage(d,window,32,16,WIDTH,HEIGHT,AllPlanes,ZPixmap);uint64_t hi=mono();
                int matching=passive_hit_sample(fd,&b)&&!memcmp(&a,&b,sizeof a);uint64_t after=mono();
                if(!im||im->bits_per_pixel!=32||im->red_mask!=0xff0000||im->green_mask!=0xff00||im->blue_mask!=255)return 6;
                fprintf(gates,"%d,%u,%u,%u,%u,%.9g,%.9g,%.9g,%.9g,%llu,%llu,%llu,%llu,%llu,%d\n",matching?n:-1,a.tick,a.current,a.previous,a.player.state,a.lives,a.bombs,a.player.x,a.player.y,(unsigned long long)begin,(unsigned long long)end,(unsigned long long)lo,(unsigned long long)hi,(unsigned long long)after,matching);
                if(matching){
                    for(int y=0;y<HEIGHT;y++){const unsigned char *s=(void*)(im->data+y*im->bytes_per_line);unsigned char *o=frame[n]+y*WIDTH*3;
                         for(int x=0;x<WIDTH;x++,s+=4,o+=3){o[0]=s[2];o[1]=s[1];o[2]=s[0];}}
                    stored_tick=a.tick;n++;
                }
                XDestroyImage(im);
            }
        }
        struct timespec interval={0,360000};nanosleep(&interval,NULL);
    }
    fclose(states);fclose(gates);
    static unsigned char tmp[BYTES+2048];size_t bytes=0;
    for(int i=0;i<n;i++){zlength len=sizeof tmp;if(compress2(tmp,&len,frame[i],BYTES,2)!=0)return 7;
        if(bytes+len>128ULL*1024*1024)return 8;if(fwrite(tmp,1,len,pixels)!=len)return 8;
        fprintf(index,"%d,%zu,%lu\n",i,bytes,len);bytes+=len;}
    fclose(pixels);fclose(index);XCloseDisplay(d);close(fd);
    printf("{\"last_replay_tick\":%u,\"frames\":%d,\"compressed_bytes\":%zu}\n",previous.tick,n,bytes);
    return previous.tick>LAST_TICK?0:9;
}
