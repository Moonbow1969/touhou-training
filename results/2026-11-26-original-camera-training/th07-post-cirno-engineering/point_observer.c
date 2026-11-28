/* Offline candidate only. Use after a separately verified original retail TH07 1.00b
 * build/section/stock enrollment. This process only reads the named game's memory.
 * It has no policy IPC or input device. Open a fresh private CSV for each enrollment. */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint32_t tick, globals, stage, supervisor, rank;
    uint32_t timeline0, timeline1;
    int32_t stage_points, total_points, extends, next_extend;
    float spares, bombs;
    uint8_t continues;
} Sample;

static int read_at(int fd, uint32_t at, void *buf, size_t size) {
    return pread(fd, buf, size, (off_t)at) == (ssize_t)size;
}

static int capture(int fd, Sample *s) {
    uint8_t block[0x70];
    uint32_t end_tick, end_globals;
    memset(s, 0, sizeof(*s));
    if (!read_at(fd, 0x62f858, &s->tick, 4) ||
        !read_at(fd, 0x575aa8, &s->supervisor, 4) || s->supervisor != 2 ||
        !read_at(fd, 0x626278, &s->globals, 4) || s->globals < 0x10000 ||
        !read_at(fd, s->globals, block, sizeof(block)) ||
        !read_at(fd, 0x62f85c, &s->stage, 4) || s->stage != 1 ||
        !read_at(fd, 0x626280, &s->rank, 4) || s->rank != 1 ||
        !read_at(fd, 0x12fe0fc, &s->timeline0, 4) ||
        !read_at(fd, 0x12fe10c, &s->timeline1, 4) ||
        !read_at(fd, 0x626278, &end_globals, 4) || end_globals != s->globals ||
        !read_at(fd, 0x62f858, &end_tick, 4) || end_tick != s->tick) return 0;
    s->continues = block[0x20];
    memcpy(&s->stage_points, block + 0x24, 4);
    memcpy(&s->total_points, block + 0x28, 4);
    memcpy(&s->extends, block + 0x2c, 4);
    memcpy(&s->next_extend, block + 0x30, 4);
    memcpy(&s->spares, block + 0x5c, 4);
    memcpy(&s->bombs, block + 0x68, 4);
    return s->stage_points >= 0 && s->total_points >= s->stage_points &&
           isfinite(s->spares) && isfinite(s->bombs) &&
           s->spares >= -1 && s->spares <= 8 && s->bombs >= 0 && s->bombs <= 8;
}

/* Publish counters, never manufacture pickups from stock or disappearance. A native
 * pickup may yield multiple points in one tick. Gaps/stock resets remain explicit. */
static const char *interval(const Sample *a, const Sample *b) {
    if (!a || a->globals != b->globals || a->stage != b->stage ||
        a->continues != b->continues || a->tick >= b->tick ||
        a->stage_points > b->stage_points || a->total_points > b->total_points)
        return "new_segment";
    if (b->tick != a->tick + 1) return "unsampled_interval";
    int64_t delta = (int64_t)b->total_points - a->total_points;
    if (delta != (int64_t)b->stage_points - a->stage_points) return "counter_disagreement";
    if (a->extends >= 0 && a->extends < INT32_MAX && b->extends == a->extends + 1 &&
        delta > 0 && a->total_points < a->next_extend && b->total_points >= a->next_extend)
        return "point_threshold_crossed";
    if (a->extends != b->extends) return "extend_counter_change_unresolved";
    return delta > 0 ? "point_items_collected" : "stable_point_counters";
}

#ifdef POINT_OBSERVER_TEST
int main(void) {
    Sample p = {.tick=4,.globals=0x10000,.stage=1,.stage_points=48,.total_points=48,.next_extend=50,.spares=2,.bombs=3};
    Sample q=p;
    q.tick++; q.total_points+=2; q.stage_points+=2; q.extends++; q.next_extend=125; q.spares++;
    if (strcmp(interval(&p,&q),"point_threshold_crossed")) return 1;
    q.tick++; if (strcmp(interval(&p,&q),"unsampled_interval")) return 2;
    q.tick=p.tick+1; q.continues=1; if (strcmp(interval(&p,&q),"new_segment")) return 3;
    q=p; q.tick++; q.spares++; if (strcmp(interval(&p,&q),"stable_point_counters")) return 4;
    q.total_points++; if (strcmp(interval(&p,&q),"counter_disagreement")) return 5;
    q.stage_points++; if (strcmp(interval(&p,&q),"point_items_collected")) return 6;
    if (capture(-1,&q)) return 7;
    FILE *fixture=tmpfile();
    if (!fixture) return 8;
    int fd=fileno(fixture);
    uint32_t addresses[]={0x62f858,0x575aa8,0x626278,0x62f85c,0x626280,0x12fe0fc,0x12fe10c};
    uint32_t values[]={217,2,0x80000,1,1,3108,3109};
    for (size_t i=0;i<sizeof(values)/sizeof(values[0]);i++)
        if (pwrite(fd,&values[i],4,addresses[i])!=4) return 9;
    uint8_t block[0x70]={0};
    int32_t counters[]={27,49,0,50};
    float spares=2, bombs=3;
    memcpy(block+0x24,counters,sizeof(counters));
    memcpy(block+0x5c,&spares,4); memcpy(block+0x68,&bombs,4);
    if (pwrite(fd,block,sizeof(block),0x80000)!=(ssize_t)sizeof(block)) return 10;
    if (!capture(fd,&q) || q.tick!=217 || q.timeline0!=3108 || q.timeline1!=3109 ||
        q.stage_points!=27 || q.total_points!=49 || q.next_extend!=50 || q.spares!=2 || q.bombs!=3) return 11;
    uint32_t wrong_rank=2;
    if (pwrite(fd,&wrong_rank,4,0x626280)!=4 || capture(fd,&q)) return 12;
    fclose(fixture);
    puts("passed interval classification, sparse memory field layout, short read and wrong-rank checks"); return 0;
}
#else
static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}

int main(int argc,char **argv) {
    if (argc!=5 || strcmp(argv[1],"--observe-verified-100b")) {
        fputs("Usage: point-observer --observe-verified-100b PID NEW_OUTPUT.csv WORKER_FINISHED_MARKER\n",stderr);return 2;
    }
    char *end=NULL;
    long pid=strtol(argv[2],&end,10);
    if (pid<=0 || *end || access(argv[4],F_OK)==0) return 2;
    char path[96],name[48]={0};
    snprintf(path,sizeof(path),"/proc/%ld/comm",pid);
    FILE *comm=fopen(path,"r");
    if (!comm) return 3;
    int identified=fgets(name,sizeof(name),comm)!=NULL && strcmp(name,"th07.exe\n")==0;
    fclose(comm);
    if (!identified) return 3;
    snprintf(path,sizeof(path),"/proc/%ld/mem",pid);
    int mem=open(path,O_RDONLY|O_CLOEXEC);
    if (mem<0) return 4;
    FILE *out=fopen(argv[3],"wx");
    if (!out) {close(mem);return 5;}
    fprintf(out,"read_lo_ns,read_hi_ns,replay_tick,stage,rank,continues,globals,timeline0,timeline1,point_stage,point_total,point_extends,next_extend,spares,bombs,interval\n");
    Sample last={0}; int have_last=0;
    uint64_t start=now_ns(), stable=0, rejected=0;
    struct timespec delay={0,4000000};
    int owner_finished=0;
    while (now_ns()-start<UINT64_C(900000000000)) {
        if (access(argv[4],F_OK)==0) {owner_finished=1; break;}
        Sample a,b;
        uint64_t lo=now_ns();
        if (capture(mem,&a) && capture(mem,&b) && memcmp(&a,&b,sizeof(a))==0) {
            uint64_t hi=now_ns();
            if (!have_last || memcmp(&a,&last,sizeof(a))!=0) {
                int ok=fprintf(out,"%" PRIu64 ",%" PRIu64 ",%u,%u,%u,%u,%u,%u,%u,%d,%d,%d,%d,%.0f,%.0f,%s\n",
                    lo,hi,a.tick,a.stage,a.rank,a.continues,a.globals,a.timeline0,a.timeline1,a.stage_points,a.total_points,
                    a.extends,a.next_extend,a.spares,a.bombs,interval(have_last?&last:NULL,&a));
                if (ok<0) {close(mem);fclose(out);return 6;}
                last=a; have_last=1; stable++;
            }
        } else {rejected++;}
        nanosleep(&delay,NULL);
    }
    close(mem);
    fprintf(stderr,"close=%s emitted=%" PRIu64 " rejected=%" PRIu64 "\n",owner_finished?"owner_finished":"wall_safety_limit",stable,rejected);
    if (fclose(out)!=0) return 6;
    return owner_finished && stable ? 0 : 7;
}
#endif
