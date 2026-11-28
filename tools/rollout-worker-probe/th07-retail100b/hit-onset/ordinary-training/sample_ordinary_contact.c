/* Passive Stage 1 normal-credit telemetry, bound to one private original PID. */
#include "passive_onset.c"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { int64_t begin_ns, end_ns; HitWitness state; } Timed;
static Timed rows[40000];

static int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc!=4) return 2;
    char *tail=NULL, path[80], name[32]={0};
    long pid=strtol(argv[1],&tail,10);
    if (*tail || pid<=1) return 2;
    snprintf(path,sizeof(path),"/proc/%ld/comm",pid);
    FILE *comm=fopen(path,"r");
    if (!comm) return 3;
    int match=fgets(name,sizeof(name),comm) && !strcmp(name,"th07.exe\n");
    fclose(comm);
    if (!match) return 3;
    snprintf(path,sizeof(path),"/proc/%ld/mem",pid);
    int fd=open(path,O_RDONLY|O_CLOEXEC);
    if (fd<0) return 4;
    FILE *table=fopen(argv[2],"wx");
    if (!table) { close(fd); return 5; }
    FILE *ready=fopen("contact-ready","wx");
    if (!ready) { fclose(table); close(fd); return 5; }
    fclose(ready);
    size_t count=0,rejected=0;
    int64_t until=now_ns()+300000000000LL;
    while (now_ns()<until && access(argv[3],F_OK)!=0) {
        HitWitness s={0};
        int64_t lo=now_ns();
        int ok=passive_hit_sample(fd,&s);
        int64_t hi=now_ns();
        if (ok) {
            if (!count || memcmp(&s,&rows[count-1].state,sizeof s)) {
                if (count==sizeof(rows)/sizeof(rows[0])) break;
                rows[count++]=(Timed){lo,hi,s};
            }
        } else {
            rejected++;
        }
        const struct timespec interval={0,500000};
        nanosleep(&interval,NULL);
    }
    close(fd);
    fprintf(table,"start_ns,end_ns,tick,stageclock,manager,slotptr,word,previous,slot_event,lives,bombs,misses,state,respawn_countdown,border,bomb_active,x,y\n");
    for (size_t i=0;i<count;i++) {
        Timed *r=rows+i;
        HitWitness *s=&r->state;
        PlayerEvidence *p=&s->player;
        if (fprintf(table,"%lld,%lld,%u,%u,%u,%u,%u,%u,%u,%.9g,%.9g,%.9g,%u,%d,%u,%u,%.9g,%.9g\n",
                    (long long)r->begin_ns,(long long)r->end_ns,s->tick,s->stageclock,s->manager,s->cursor,
                    s->current,s->previous,p->slot_flags,s->lives,s->bombs,s->misses,p->state,p->respawn_countdown,
                    p->border,p->bomb_active,p->x,p->y)<0) { fclose(table); return 6; }
    }
    int stop_exists=access(argv[3],F_OK)==0;
    int failed=fflush(table)||fsync(fileno(table));
    failed|=fclose(table)!=0;
    printf("{\"original_witness_rows\":%zu,\"rejected_polls\":%zu,\"stop_acknowledged\":%d}\n",
           count,rejected,stop_exists);
    return failed||!count||!stop_exists?7:0;
}
