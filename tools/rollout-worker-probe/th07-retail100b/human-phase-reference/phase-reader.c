#include "passive_onset.c"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>

typedef struct {
    uint32_t boss, supervisor;
    int32_t spell[10],hp[2],threshold,timer,callback;
    int16_t sub;
} Phase;
static uint64_t now(void) {
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static int phase(int fd,Phase *p) {
    memset(p,0,sizeof(*p));
    if(!read_bytes(fd,&p->boss,4,0x12fe098)|| !read_bytes(fd,&p->supervisor,4,0x575aa8) ||
       !read_bytes(fd,p->spell,sizeof(p->spell),0x12fe0c4))return 0;
    if(!p->boss)return 1;
    return read_bytes(fd,&p->sub,2,p->boss+0x8f8) && read_bytes(fd,p->hp,8,p->boss+0x2bb8) &&
           read_bytes(fd,&p->threshold,4,p->boss+0x2ebc) && read_bytes(fd,&p->timer,4,p->boss+0x2edc) &&
           read_bytes(fd,&p->callback,4,p->boss+0x2ee0);
}
static void grey(const XImage *im,unsigned char *out) {
    for(int y=0;y<112;y++)for(int x=0;x<96;x++){
        unsigned sum=0;
        for(int v=0;v<4;v++){
            const unsigned char *p=(void*)(im->data+(y*4+v)*im->bytes_per_line+x*16);
            unsigned row=0;
            for(int u=0;u<4;u++,p+=4)row+=(19595*p[2]+38470*p[1]+7471*p[0]+32768)>>16;
            sum+=(row+2)/4;
        }
        out[y*96+x]=(sum+2)/4;
    }
}
int main(int ac,char **av) {
    if(ac!=4)return 2;
    int pid=atoi(av[1]),terminal=atoi(av[3]);Window window=strtoul(av[2],NULL,0);
    if(pid<=1||terminal<4000||terminal>16000)return 2;
    char path[128],comm[64]={0};snprintf(path,sizeof path,"/proc/%d/comm",pid);
    FILE *process=fopen(path,"r");if(!process||!fgets(comm,sizeof comm,process)||strcmp(comm,"th07.exe\n"))return 3;fclose(process);
    snprintf(path,sizeof path,"/proc/%d/mem",pid);int fd=open(path,O_RDONLY|O_CLOEXEC);Display *d=XOpenDisplay(NULL);XWindowAttributes w;
    if(fd<0||!d||!XGetWindowAttributes(d,window,&w)||w.width!=640||w.height!=480||w.map_state!=IsViewable)return 4;
    FILE *out=fopen("phase.csv","wx"),*frames=fopen("gray.bin","wx"),*gate=fopen("gray.csv","wx"),*ready=fopen("reader.ready","wx");
    if(!out||!frames||!gate||!ready)return 5;fclose(ready);
    fputs("pre_ns,post_ns,tick,word,previous,slot_event,score,lives,bombs,misses,spent,state,player_x,player_y,countdown,supervisor,active,spell_index,capture_eligible,spell_timer,boss_present,boss_sub,lifetime_callback,timer_callback_tick,timer_callback_sub,hp,max_hp\n",out);
    fputs("tick,seq,x_read_start,x_read_end\n",gate);
    FILE *next=fopen("stage2.csv","wx");
    if(!next)return 5;
    fputs("ns,stage,tick,stageclock,flags,rank,shot,continues,score,lives,bombs,misses,spent,word,previous,record,previous_record,cursor_minus_block\n",next);
    unsigned last=0, pictures=0,last_stage_two=0,stage_two_count=0;uint64_t began=now(),advanced=began;
    while(now()-began<280000000000ULL) {
        uint64_t start=now();HitWitness a={0},b={0};Native n={0};Phase one={0},two={0};
        if(passive_hit_sample(fd,&a) && a.tick>last && phase(fd,&one)&&phase(fd,&two)&&!memcmp(&one,&two,sizeof one) &&
           snapshot(fd,&n)&&n.tick==a.tick&&passive_hit_sample(fd,&b)&&!memcmp(&a,&b,sizeof a)){
            uint64_t end=now();last=a.tick;advanced=end;
            fprintf(out,"%llu,%llu,%u,%u,%u,%u,%u,%.9g,%.9g,%.9g,%.9g,%u,%.9g,%.9g,%d,%u,%d,%d,%d,%d,%u,%d,%d,%d,%d,%d,%d\n",
               (unsigned long long)start,(unsigned long long)end,a.tick,a.current,a.previous,a.player.slot_flags,n.score,a.lives,a.bombs,a.misses,n.spent,a.player.state,a.player.x,a.player.y,a.player.respawn_countdown,
               one.supervisor,one.spell[1],one.spell[5],one.spell[0],one.spell[9],one.boss!=0,one.sub,one.threshold,one.timer,one.callback,one.hp[0],one.hp[1]);
            if(a.tick%128==0 || (a.tick+128>=(unsigned)terminal && a.tick%4==0)) {
                uint64_t lo=now();XImage *im=XGetImage(d,window,32,16,384,448,AllPlanes,ZPixmap);uint64_t hi=now();
                if(!im||im->bits_per_pixel!=32||im->red_mask!=0xff0000||im->green_mask!=0xff00||im->blue_mask!=255)return 7;
                if(passive_hit_sample(fd,&b)&&!memcmp(&a,&b,sizeof a)){
                    unsigned char gray[112*96];grey(im,gray);
                    if(fwrite(gray,1,sizeof gray,frames)!=sizeof gray)return 8;
                    fprintf(gate,"%u,%u,%llu,%llu\n",a.tick,pictures++,(unsigned long long)lo,(unsigned long long)hi);
                }
                XDestroyImage(im);
            }
            if(last%60==0)fflush(out);

        }
        if(last>=(unsigned)terminal-700) {
            Native left={0},right={0};
            if(snapshot(fd,&left) && left.stage==2 && left.rank==1 && left.shot==0 && !left.continues && left.tick>last_stage_two &&
               snapshot(fd,&right)&&!memcmp(&left,&right,sizeof left)){
                fprintf(next,"%llu,%u,%u,%u,%u,%u,%u,%u,%u,%.9g,%.9g,%.9g,%.9g,%u,%u,%u,%u,%u\n",
                    (unsigned long long)now(), left.stage,left.tick,left.stageclock,left.flags,left.rank,left.shot,left.continues,left.score,left.lives,left.bombs,left.misses,left.spent,left.word,left.previous,left.record,left.previous_record,left.pointer-left.block);
                last_stage_two=left.tick;stage_two_count++;
                if(stage_two_count>=128)break;
            }
        }
        struct timespec interval={0,500000};nanosleep(&interval,NULL);
    }
    fclose(next);fclose(out);fclose(gate);fclose(frames);close(fd);XCloseDisplay(d);
    printf("{\"last_native_tick\":%u,\"registered_original_terminal\":%d,\"gray_samples\":%u}\n",last,terminal,pictures);
    return stage_two_count>=128?0:9;
}
