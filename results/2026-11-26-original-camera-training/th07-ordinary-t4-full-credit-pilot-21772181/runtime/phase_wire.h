/* Workload-specific extension for an already authenticated TH07 retail 1.00b
   observer. See build.py for the exact original doubled reader. Nothing in this
   record is passed to the learned policy. Fixed little-endian x86 guest ABI. */
enum { PHASE_LIMIT = 60001, PHASE_FIELDS = 23 };
typedef struct { int32_t v[PHASE_FIELDS]; } PhaseFrame;
typedef struct { PhaseFrame frame; uint32_t present, disagrees; } PhaseCell;
_Static_assert(sizeof(PhaseFrame) == 92, "native witness layout");
static PhaseCell phase_log[PHASE_LIMIT];
static int32_t float_bits(float x) { int32_t bits; memcpy(&bits,&x,sizeof(bits)); return bits; }
static PhaseFrame phase_frame(const HitWitness *w) {
    const PlayerEvidence *p = &w->player;
    PhaseFrame f = {{(int32_t)w->tick, (int32_t)w->stageclock, w->current, w->previous,
        p->slot_flags, (int32_t)w->lives, (int32_t)w->bombs, (int32_t)w->misses,
        (int32_t)p->power, p->state, p->respawn_countdown, p->border, (int32_t)p->bomb_active,
        p->super, p->boss != 0, p->active, p->card, p->sub, p->life, p->timer, p->next,
        float_bits(p->x),float_bits(p->y)}};
    return f;
}
static int capture_phase(int fd, uint32_t tick, PhaseFrame *out) {
    HitWitness w={0};
    if (!tick || tick>=PHASE_LIMIT || !passive_hit_sample(fd,&w) || w.tick!=tick) return 0;
    *out=phase_frame(&w);
    PhaseCell *cell=&phase_log[tick];
    if(cell->present && memcmp(&cell->frame,out,sizeof(*out)))cell->disagrees=1;
    if(!cell->present){ cell->frame=*out;cell->present=1; }
    return !cell->disagrees;
}
static int phase_trailer(int fd,uint32_t tick){
    PhaseFrame pair[2]={0},fresh={0};
    if(tick>1 && tick<PHASE_LIMIT){
        PhaseCell *prior=&phase_log[tick-1];
        if(prior->present && !prior->disagrees)pair[0]=prior->frame;
        if(capture_phase(fd,tick,&fresh))pair[1]=fresh;
    }
    return fwrite(pair,sizeof(pair),1,stdout)==1;
}
static int seal_phase_log(void){
    FILE *f=fopen("/capture/phase-native.bin","wbx");
    if(!f)return 0;
    int ok=fwrite(phase_log,sizeof(phase_log),1,f)==1;
    if(fflush(f) || fsync(fileno(f)))ok=0;
    if(fclose(f))ok=0;
    return ok;
}
