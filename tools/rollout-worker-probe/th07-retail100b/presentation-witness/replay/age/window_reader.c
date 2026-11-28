#define _GNU_SOURCE
#define main legacy_main
#include "native_input.c"
#undef main
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <stdlib.h>
#include <errno.h>

typedef struct {uint32_t t,stage,flags,mgr,data,base,cursor,now,old;} Clock;
typedef struct {uint64_t first,last;Clock clock;unsigned count;} Observed;
static Observed observed[4096];
static int get(int fd,uint32_t addr,void *dst,size_t n){return pread(fd,dst,n,addr)==(ssize_t)n;}
static unsigned u32(const unsigned char *p){unsigned v;memcpy(&v,p,4);return v;}
static unsigned u16(const unsigned char *p){unsigned short v;memcpy(&v,p,2);return v;}
static int clock_row(int fd,Clock *c){
    unsigned char a[20],m[136],st[544],slots[6],b[20],last[4];
    if(!get(fd,0x4b9e48,a,sizeof a)||!(c->mgr=u32(a))||!get(fd,c->mgr,m,sizeof m)||
       !get(fd,0x62f640,st,sizeof st))return 0;
    c->t=u32(m);c->stage=u32(st+0x21c);c->flags=u32(st+8);c->data=u32(m+4);
    if(c->t<2||c->t>65535||c->stage!=1||c->flags!=12||c->t!=u32(st+0x218)||
       u32(m+0x44)!=1||!c->data||!get(fd,c->data+28,&c->base,4)||!c->base)return 0;
    c->cursor=u32(m+0x84);c->now=u16(a+8);c->old=u16(a+16);
    if(c->cursor!=c->base+44+4*c->t||!get(fd,c->cursor-8,slots,sizeof slots)||
       c->now!=u16(slots+4)||c->old!=u16(slots))return 0;
    return get(fd,0x4b9e48,b,20)&&u32(b)==c->mgr&&u16(b+8)==c->now&&u16(b+16)==c->old&&
           get(fd,c->mgr,last,4)&&u32(last)==c->t;
}
static int convert(const XImage *im,unsigned char *gray){
    if(!im||im->bits_per_pixel!=32||im->red_mask!=0xff0000||im->blue_mask!=255||im->bytes_per_line!=2560)return 0;
    for(int y=0;y<112;y++)for(int x=0;x<96;x++){
        int sum=0;for(int v=0;v<4;v++){int row=0;
            const unsigned char *s=(unsigned char*)im->data+(16+y*4+v)*im->bytes_per_line+(32+x*4)*4;
            for(int u=0;u<4;u++,s+=4)row+=(19595*s[2]+38470*s[1]+7471*s[0]+32768)>>16;
            sum+=(row+2)/4;
        }gray[96*y+x]=(sum+2)/4;
    }return 1;
}
int main(int argc,char **argv){
    if(argc!=2)return 30;
    const unsigned first=strcmp(argv[1],"132")==0?132u:(strcmp(argv[1],"2196")==0?2196u:0u),last=first+116,arm=first-12;
    if((first!=132&&first!=2196)||first%4||last+8>=4096)return 30;
    int observer_start=0;
    int fd=open_game();Display *d=XOpenDisplay(0);
    FILE *cam=fopen("legacy-gray.bin","wx"),*csv=fopen("legacy.csv","wx"),*tape=fopen("native-ticks.csv","wx");
    if(fd<0||!d||!cam||!csv||!tape)return 1;
    unsigned char gray[10752]; unsigned seen=0; int rc=0,finished=0;
    long long end=mono_ns()+93000000000LL;
    fprintf(csv,"tick,stage,flags,manager,base,cursor,now,previous,begin_ns,end_ns,after_ns\n");
    fprintf(tape,"tick,stage,flags,manager,base,cursor,word,previous,first_sample_begin_ns,last_sample_begin_ns,samples\n");
    while(mono_ns()<end){
        Clock a={0},b={0};uint64_t pre=mono_ns();if(!clock_row(fd,&a)){usleep(250);continue;}
        if(a.t>last+6){finished=1;break;}
        if(!observer_start&&a.t>=first-84){FILE *ready=fopen("display-start.native","wx");if(!ready){rc=9;break;}fprintf(ready,"%u\n",a.t);fclose(ready);observer_start=1;}
        if(a.t<first-16){usleep(1800);continue;}
        Observed *o=&observed[a.t];
        if(!o->count){o->clock=a;o->first=pre;}else if(memcmp(&a,&o->clock,sizeof a)){rc=8;break;}
        o->last=pre;o->count++;
        if(a.t%4||a.t==seen||a.t>last){usleep(250);continue;}
        if(a.t==arm&&access("arm.native",F_OK)!=0){
            unsigned char hdr[32]={0};uint32_t fields[]={1,arm/4-1,arm,a.now,0,0};memcpy(hdr,fields,24);
            memcpy(hdr+24,&pre,8);FILE *f=fopen("arm.pending","wx");if(!f||fwrite(hdr,32,1,f)!=1||fclose(f)||rename("arm.pending","arm.native")){rc=9;break;}
        }
        uint64_t start=mono_ns();
        XImage *im=XGetImage(d,DefaultRootWindow(d),0,0,640,480,AllPlanes,ZPixmap);
        uint64_t snap_end=mono_ns();int equal=clock_row(fd,&b)&&!memcmp(&a,&b,sizeof a);
        uint64_t after=mono_ns();
        if(!im){rc=2;break;}
        if(equal){
            if(!convert(im,gray)||fwrite(gray,sizeof gray,1,cam)!=1){XDestroyImage(im);rc=3;break;}
            fprintf(csv,"%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu\n",a.t,a.stage,a.flags,a.mgr,a.base,a.cursor,a.now,a.old,
                    (unsigned long long)start,(unsigned long long)snap_end,(unsigned long long)after);
            seen=a.t;
        }
        XDestroyImage(im);
    }
    for(unsigned t=0;t<4096;t++)if(observed[t].count){
        Observed *p=&observed[t]; Clock *a=&p->clock;
        fprintf(tape,"%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%u\n",a->t,a->stage,a->flags,a->mgr,a->base,a->cursor,a->now,a->old,
            (unsigned long long)p->first,(unsigned long long)p->last,p->count);
    }
    fclose(csv);fclose(tape);fclose(cam);XCloseDisplay(d);return rc?rc:finished?0:14;
}
