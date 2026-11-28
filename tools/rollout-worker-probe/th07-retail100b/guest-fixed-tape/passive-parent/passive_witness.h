/* Exact-build retail 1.00b, little-endian Linux x86-64 observer.
 * Native fields and the extra X read never enter Packet, gray, hud or policy.
 * A full diagnostic buffer fails closed. Disk writes happen only at closure. */
#include <inttypes.h>
#include <stddef.h>

enum { PW_NATIVE=1, PW_POWER=2, PW_XY=4, PW_SECOND_IMAGE=1, PW_LIMIT=2048 };
#define PW_REJECT 0x10000000u
typedef struct {
    uint32_t valid,tick,stage,stageclock,rank,continues,word,previous,record,previous_record;
    uint32_t manager,pointer,block,flags,retry;
    float lives,bombs,misses,spent,power,points[5][2];
} PassiveState;
typedef struct {
    uint32_t seq,kind,tick,image_flags;
    uint64_t enter_ns,first_ns,second_begin_ns,second_end_ns,end_ns;
    PassiveState before,after;
    unsigned char first_raw[32],second_raw[32],first_policy[32],second_policy[32];
} PassiveRow;
_Static_assert(sizeof(PassiveState)==120 && sizeof(PassiveRow)==424,"unexpected witness ABI");
static PassiveRow pw_rows[PW_LIMIT];
static unsigned pw_count;
static unsigned char *(*pw_hash)(const unsigned char *,size_t,unsigned char *);

static int pw_setup(void) {
    void *lib=dlopen("libcrypto.so.3",RTLD_NOW|RTLD_LOCAL);
    if(!lib)return 0;
    pw_hash=dlsym(lib,"SHA256");return pw_hash!=NULL;
}
static int pw_valid_xy(const float pt[5][2]) {
    for(unsigned axis=0;axis<2;axis++) {
        float center=pt[0][axis];
        if(!isfinite(center)||center<0||center>(axis?448.f:384.f))return 0;
        for(unsigned i=1;i<5;i+=2){
            float mid=(pt[i][axis]+pt[i+1][axis])*.5f;
            if(!isfinite(mid)||fabsf(mid-center)>=.02f)return 0;
        }
    }
    return 1;
}
static void pw_state(int fd,uint32_t expected_tick,PassiveState *s) {
    Native n={0};ResourceState res={0};
    static const uint32_t xy_addr[5]={0x4be408,0x4be420,0x4be42c,0x4be438,0x4be444};
    if(!snapshot(fd,&n)||n.tick!=expected_tick)return;
    s->valid=PW_NATIVE;s->tick=n.tick;s->stage=n.stage;s->stageclock=n.stageclock;
    s->rank=n.rank;s->continues=n.continues;s->word=n.word;s->previous=n.previous;
    s->record=n.record;s->previous_record=n.previous_record;s->manager=n.manager;
    s->pointer=n.pointer;s->block=n.block;s->flags=n.flags;s->retry=n.retry;
    s->lives=n.lives;s->bombs=n.bombs;s->misses=n.misses;s->spent=n.spent;
    if(resource_snapshot(fd,&res,&n)){s->power=res.power;s->valid|=PW_POWER;}
    for(unsigned i=0;i<5;i++)if(!read_bytes(fd,s->points[i],8,xy_addr[i]))return;
    if(pw_valid_xy(s->points))s->valid|=PW_XY;
}
static int pw_layout(const XI *im) {
    return im && im->w==640 && im->h==480 && im->stride==2560 && im->bpp==32
           && im->rm==0xff0000 && im->gm==0xff00 && im->bm==255;
}
static int pw_policy_hash(unsigned char *digest){
    unsigned char both[sizeof(gray)+sizeof(hud)];
    memcpy(both,gray,sizeof(gray));memcpy(both+sizeof(gray),hud,sizeof(hud));
    return pw_hash(both,sizeof(both),digest)!=NULL;
}
static int pw_capture(int fd,unsigned seq,unsigned kind,unsigned tick,uint64_t enter,
                      uint64_t first_ns,const PassiveState *before,const XI *first){
    if(pw_count>=PW_LIMIT||!pw_layout(first))return 0;
    PassiveRow *w=&pw_rows[pw_count];w->seq=seq;w->kind=kind;w->tick=tick;w->enter_ns=enter;
    w->first_ns=first_ns;w->before=*before;
    unsigned char original_gray[sizeof(gray)],original_hud[sizeof(hud)];
    memcpy(original_gray,gray,sizeof(gray));memcpy(original_hud,hud,sizeof(hud));
    if(!pw_hash((unsigned char*)first->data,640u*480u*4u,w->first_raw)||!pw_policy_hash(w->first_policy))return 0;
    w->second_begin_ns=mono_ns();sync_(display,0);
    XI *second=snap(display,window,0,0,640,480,~0UL,2);w->second_end_ns=mono_ns();
    if(pw_layout(second)) {
        reduce(second);reduce_hud(second);
        if(pw_hash((unsigned char*)second->data,640u*480u*4u,w->second_raw)&&pw_policy_hash(w->second_policy))w->image_flags=PW_SECOND_IMAGE;
    }
    if(second)destroy_image(second);
    memcpy(gray,original_gray,sizeof(gray));memcpy(hud,original_hud,sizeof(hud));
    pw_state(fd,tick,&w->after);w->end_ns=mono_ns();pw_count++;return 1;
}
static int pw_seal(int rejected){
    FILE *out=fopen("/capture/passive-witness.pending","wbx");if(!out)return 0;
    uint32_t header[4]={0x31575054u,sizeof(PassiveRow),pw_count,(uint32_t)rejected};
    int ok=fwrite(header,sizeof(header),1,out)==1 && fwrite(pw_rows,sizeof(PassiveRow),pw_count,out)==pw_count;
    if(fflush(out)||fsync(fileno(out)))ok=0;
    if(fclose(out))ok=0;
    return ok && rename("/capture/passive-witness.pending","/capture/passive-witness.bin")==0;
}
