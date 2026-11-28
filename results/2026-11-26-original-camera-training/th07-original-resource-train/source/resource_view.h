/* TH07 retail Japanese 1.00b. Frozen pre-action counters, offline analysis only.
 * All failures are retained. No file writes in the original camera/action loop. */
#define RLIMIT_ROWS 40002u
typedef struct {
    uint32_t gp, manager, tick, stage, stageclock, rank, continues, stage_points,
             total_points, extends, next_extend;
    float power, lives, bombs, misses, used;
} ResourceState;
typedef struct {
    uint32_t sequence, tick, kind, valid;
    uint64_t camera_ns, begin_ns, end_ns;
    ResourceState state;
} ResourceRow;
static ResourceRow resource_rows[RLIMIT_ROWS];
static size_t resource_count;
static int resource_snapshot(int fd, ResourceState *s, const Native *current) {
    unsigned char ref[12], counters[128], time_stage[8];
    if(!read_bytes(fd, ref, sizeof(ref), 0x626278) ||
       (s->gp=u32(ref)) < 65536 ||
       !read_bytes(fd, counters, sizeof(counters), s->gp) ||
       !read_bytes(fd, time_stage, sizeof(time_stage), 0x62f858) ||
       !read_bytes(fd, &s->manager,4,0x4b9e48) || s->manager!=current->manager ||
       !read_bytes(fd,&s->tick,4,s->manager))return 0;
    s->stageclock=u32(time_stage);s->stage=u32(time_stage+4);s->rank=u32(ref+8);
    s->continues=counters[0x20];s->stage_points=u32(counters+0x24);s->total_points=u32(counters+0x28);
    s->extends=u32(counters+0x2c);s->next_extend=u32(counters+0x30);s->misses=number(counters+0x50);
    s->lives=number(counters+0x5c);s->bombs=number(counters+0x68);s->used=number(counters+0x6c);s->power=number(counters+0x7c);
    return s->tick==current->tick && s->stageclock==current->stageclock && s->stage==current->stage &&
           s->rank==1 && !s->continues && s->stage_points<=s->total_points &&
           s->power>=0 && s->power<=128 && s->lives==current->lives && s->bombs==current->bombs &&
           s->misses==current->misses && s->used==current->spent;
}
static void resource_observe(int fd, const Native *state, uint32_t seq, uint32_t kind, uint64_t ns) {
    if(resource_count==RLIMIT_ROWS)return;
    ResourceRow *row=&resource_rows[resource_count++];ResourceState a={0}, b={0};
    row->sequence=seq;row->tick=state->tick;row->kind=kind;row->camera_ns=ns;row->begin_ns=mono_ns();
    row->valid=resource_snapshot(fd,&a,state) && resource_snapshot(fd,&b,state) && !memcmp(&a,&b,sizeof(a));
    if(row->valid)row->state=b;
    row->end_ns=mono_ns();
}
static int resource_flush(void) {
    FILE *fp=fopen("/capture/resource-decisions.csv","wx");if(!fp)return 0;
    fputs("sequence,tick,kind,valid,camera_ns,begin_ns,end_ns,stage,rank,continues,stage_points,total_points,extends,next_extend,power,spares,bombs,misses,spent\n",fp);
    for(size_t i=0;i<resource_count;i++){
        const ResourceRow *r=&resource_rows[i];const ResourceState *s=&r->state;
        if(fprintf(fp,"%u,%u,%u,%u,%llu,%llu,%llu,%u,%u,%u,%u,%u,%u,%u,%.0f,%.0f,%.0f,%.0f,%.0f\n",r->sequence,r->tick,r->kind,r->valid,(unsigned long long)r->camera_ns,(unsigned long long)r->begin_ns,(unsigned long long)r->end_ns,s->stage,s->rank,s->continues,s->stage_points,s->total_points,s->extends,s->next_extend,s->power,s->lives,s->bombs,s->misses,s->used)<0){fclose(fp);return 0;}
    }
    return fclose(fp)==0;
}

