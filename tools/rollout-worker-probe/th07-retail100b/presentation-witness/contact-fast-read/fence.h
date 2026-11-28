/* Fixed prospective display ordinal, camera handoff inside the private guest. No game writes. */
#include <fcntl.h>
#include <errno.h>
/* zlib stable C ABI, supplied by target runtime libz.so.1. */
typedef unsigned long uLongf;
extern int compress2(unsigned char *,uLongf *,const unsigned char *,unsigned long,int);
#define Z_OK 0
static int memfd=-1;
static unsigned marker_sequence,armed,arm_word;
static unsigned seen_blits,latest_write,bad_origin,ready_count;
typedef struct {unsigned tick,stage,word,previous,verified;} Clock;
typedef struct {unsigned index,tick,render_seq,read_seq;Clock before,after;unsigned reserved[2];uint64_t start,end,ready;} Meta;
_Static_assert(sizeof(Meta)==88,"handoff ABI");
typedef struct { Meta m;unsigned char payload[13824];int has_read,confirmed,failed,retry,same,keep;} Handoff;
/* Synchronous XGetImage followed by its XRecord receipt. Only recent pending requests can be certified. */
#define MAX_SLOTS 22000U
static Handoff hand[16];
static unsigned last_read_plus_one,stage_ended;
static FILE *pixels,*receipts;
static unsigned long long written;
static FILE *native_evidence;
static unsigned watch_index=999,watch_phase,watch_try;
static int rd(void *out,size_t size,unsigned addr){return pread(memfd,out,size,addr)==(ssize_t)size;}
static Clock stamp(void){
    Clock c={0};unsigned char a[20]={0},mgr[136]={0},state[544]={0},slot[6]={0},again[8]={0};unsigned block=0,reads=0;
    uint64_t start=ns();
    if(!native_evidence){native_evidence=fopen("native-brackets.csv","wx");if(!native_evidence)return c;
        fprintf(native_evidence,"ordinal,phase,try,begin_ns,end_ns,read_mask,manager,tick,stage,stageclock,flags,word,previous,cursor,block,record,previous_record,reread_tick,verified\n");}
    if(!rd(a,sizeof a,0x4b9e48)||!rd(mgr,sizeof mgr,u32(a))||!rd(state,sizeof state,0x62f640))goto record;
    reads|=1;
    c.tick=u32(mgr);c.stage=u32(state+0x21c);c.word=u16(a+8);c.previous=u16(a+16);
    unsigned cursor=u32(mgr+0x84);
    if(rd(&block,sizeof block,u32(mgr+4)+28))reads|=2;
    if(cursor>=4&&rd(slot,sizeof slot,cursor-4))reads|=4;
    if(rd(again,sizeof again,u32(a)))reads|=8;
    if(reads==15&&c.stage==1&&c.tick==u32(state+0x218)&&(u32(state+8)&11)==ordinary_flag && u32(mgr+0x44)==0 && block&&cursor==block+44+4*c.tick&&
       u16(slot+4)==c.word&&u16(slot)==c.previous&&u32(again)==c.tick)c.verified=1;
record:
    fprintf(native_evidence,"%u,%u,%u,%llu,%llu,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u\n",
            watch_index,watch_phase,watch_try,(unsigned long long)start,(unsigned long long)ns(),reads,u32(a),c.tick,c.stage,
            u32(state+0x218),u32(state+8),c.word,c.previous,u32(mgr+0x84),block,u16(slot+4),u16(slot),u32(again),c.verified);
    return c;
}
/* Publish one complete immutable packet on a private bounded filesystem ring.
   Atomic rename means an open reader retains its exact inode during an overwrite. */
static int publish_for_actor(const Meta *meta,const uint32_t extra[4],const uint64_t extent[2],const unsigned char *pixels){
    const Clock *a=&meta->before,*b=&meta->after;
    if(extra[2]||!extra[1]||!extra[3]||!a->verified||!b->verified||a->stage!=1||b->stage!=1||
       a->tick%4!=3||a->tick!=b->tick||a->word!=b->word||a->previous!=b->previous)return 1;
    char path[64],tmp[64];
    unsigned cell=(a->tick/4)%4;
    snprintf(path,sizeof path,"causal-slot-%u.bin",cell);
    snprintf(tmp,sizeof tmp,"causal-slot-%u.pending",cell);
    FILE *fp=fopen(tmp,"wb");if(!fp)return 0;
    int ok=fwrite(meta,sizeof *meta,1,fp)==1 && fwrite(extra,4,4,fp)==4 &&
           fwrite(extent,8,2,fp)==2 && fwrite(pixels,13824,1,fp)==1;
    if(fclose(fp))ok=0;
    if(!ok||rename(tmp,path))return 0;
    return 1;
}

static void seal_slot(Handoff *h){
    if(!pixels){
        pixels=fopen("frames.z","wx"); receipts=fopen("display-receipts.bin","wx");
        if(!pixels||!receipts){bad_origin=1;return;}
    }
    unsigned char compressed[14000];uLongf size=sizeof compressed;
    if(h->keep && written<48ULL*1024*1024 && !h->failed){
        if(compress2(compressed,&size,h->payload,sizeof h->payload,1)!=Z_OK || fwrite(compressed,1,size,pixels)!=size || fflush(pixels)){bad_origin=1;return;}
    } else size=0;
    h->m.ready=ns();
    uint32_t extra[4]={(uint32_t)h->retry,(uint32_t)h->same,(uint32_t)h->failed,(uint32_t)size};
    uint64_t extent[2]={written,ns()};
    if(fwrite(&h->m,sizeof h->m,1,receipts)!=1||fwrite(extra,sizeof extra,1,receipts)!=1||
       fwrite(extent,sizeof extent,1,receipts)!=1||fflush(receipts)){bad_origin=1;return;}
    if(!publish_for_actor(&h->m,extra,extent,h->payload)){bad_origin=1;return;}
    written+=size;
    h->confirmed=1;ready_count++;
}
static void on_wire(Row v){
    if(!armed&&marker_sequence&&v.kind==GET&&v.window==target_window&&v.client==reader_client&&v.width==2&&v.height==1&&v.seq==marker_sequence){
        Clock c=stamp();if(!c.verified||c.tick!=arm_tick||c.word!=arm_word){bad_origin=1;return;}
        FILE *f=fopen("armed.pending","wx");if(!f){bad_origin=1;return;}
        fprintf(f,"%u,%u,%u,%u,%llu\n",c.tick,c.word,c.previous,marker_sequence,(unsigned long long)ns());
        if(fclose(f)||rename("armed.pending","armed.ack")){bad_origin=1;return;}
        armed=1;return;
    }
    if(!armed)return;
    if(v.kind==SHM && v.width==640 && v.height>=480){
        if(!full_shm || (v.height!=480 && v.height!=512) || v.window==target_window || !v.aux){bad_origin=1;return;}
        if(!render_window){
            FILE *f=fopen("drawable-binding.csv","wx");
            if(!f){bad_origin=1;return;}
            render_window=v.window;render_client=(unsigned)v.client;render_segment=v.aux;
            fprintf(f,"target,child,client,segment,reader_client,first_request,first_recv_ns,source_width,source_height,arm_tick\n%lu,%u,%u,%u,%lu,%llu,%llu,%u,%u,%u\n",
                    target_window,render_window,render_client,render_segment,reader_client,
                    (unsigned long long)v.seq,(unsigned long long)v.recv_ns,v.width,v.height,arm_tick);
            if(fclose(f)){bad_origin=1;return;}
        }
        if(v.window!=render_window||v.client!=render_client||v.aux!=render_segment){bad_origin=1;return;}
        latest_write=(unsigned)v.seq;seen_blits++;
    }
    if(v.kind==GET && v.client==reader_client && v.window==target_window && v.width==640 && v.height==464){
        for(unsigned i=0;i<16;i++){
            Handoff *h=&hand[i];
            if(!h->has_read||h->confirmed||h->failed||h->m.read_seq!=v.seq)continue;
            if(bad_origin||seen_blits!=h->m.index+1||latest_write!=h->m.render_seq){h->failed=1;seal_slot(h);continue;}
            if(h->retry && (!hand[i-1].confirmed || hand[i-1].failed))h->failed=1;
            seal_slot(h);
        }
    }
}
static XImage *capture_window(Display *d,Window target,Handoff *h,unsigned j){
    h->m.index=j;h->m.tick=arm_tick+2+j;h->m.render_seq=latest_write;h->m.read_seq=NextRequest(d);
    watch_index=j;watch_phase=h->retry?3:1;watch_try=0;h->m.before=stamp();h->m.start=ns();
    XImage *im=XGetImage(d,target,0,0,640,464,AllPlanes,ZPixmap);
    h->m.end=ns();watch_phase=h->retry?4:2;h->m.after=stamp();
    /* Reobserve only the native commit while retaining this in-memory XImage.
       Future rendered pictures never enter this slot. The original server-order
       acknowledgement still has to identify the same registered framebuffer write. */
    const uint64_t limit=h->m.end+1500000;
    while(h->m.before.verified&&!h->m.after.verified&&ns()<limit&&watch_try<12){
        struct timespec interval={0,40000};nanosleep(&interval,NULL);watch_try++;
        if(ns()>=limit)break;
        h->m.after=stamp();
    }
    if(watch_try && h->m.after.verified && !(h->m.after.tick==h->m.before.tick ||
           (h->m.after.tick==h->m.before.tick+1 && h->m.after.previous==h->m.before.word)))h->m.after.verified=0;
    if(!im||im->bits_per_pixel!=32||im->red_mask!=0xff0000||im->blue_mask!=255)return 0;
    return im;
}
static void reduce_window(XImage *im,Handoff *h){
    for(int y=0;y<112;y++)for(int x=0;x<96;x++){
        int sum=0;for(int dy=0;dy<4;dy++){int row=0;
            const unsigned char *s=(unsigned char*)im->data+(16+4*y+dy)*im->bytes_per_line+(32+4*x)*4;
            for(int dx=0;dx<4;dx++,s+=4)row+=(19595*s[2]+38470*s[1]+7471*s[0]+32768)>>16;
            sum+=(row+2)/4;
        }
        h->payload[y*96+x]=(sum+2)/4;
    }
    for(int y=0;y<16;y++)for(int x=0;x<64;x++){
        const unsigned char *a=(unsigned char*)im->data+(96+2*y)*im->bytes_per_line+(496+2*x)*4;
        const unsigned char *b=a+im->bytes_per_line;
        for(int c=0;c<3;c++){int z=2-c;
            h->payload[10752+c*1024+y*64+x]=(a[z]+a[4+z]+b[z]+b[4+z]+2)/4;
        }
    }
    XDestroyImage(im);h->has_read=1;
}
static int take_target(Display *d,Window target){
    if(!marker_sequence&&access("arm.native",F_OK)==0){
        FILE *f=fopen("arm.native","rb");unsigned char hdr[32];
        if(!f||fread(hdr,32,1,f)!=1||fclose(f)||u32(hdr)!=1||u32(hdr+8)!=arm_tick)return 0;
        arm_word=u32(hdr+12);Clock c=stamp();
        if(!c.verified||c.tick!=arm_tick||c.word!=arm_word)return 0;
        marker_sequence=NextRequest(d);XImage *mark=XGetImage(d,target,0,0,2,1,AllPlanes,ZPixmap);
        if(!mark)return 0;XDestroyImage(mark);
    }
    if(!armed)return 1;
    if(!seen_blits||bad_origin)return 1;
    const unsigned j=seen_blits-1;
    if(j>=MAX_SLOTS||j+1==last_read_plus_one)return 1;
    last_read_plus_one=j+1;
    Handoff *h=&hand[2*(j%8)];
    memset(h,0,sizeof(*h));
    h->same=1;
    XImage *original=capture_window(d,target,h,j);
    if(!original)return 0;
    Clock first=h->m.before,last=h->m.after;
    if(first.stage>=2&&first.stage<=6&&last.stage==first.stage){stage_ended=1;reduce_window(original,h);return 1;}
    unsigned wanted=0;
    if(last.verified && last.tick%4==3 && (!first.verified || first.tick!=last.tick))wanted=last.tick;
    else if((j%4)==2 && last.verified && last.tick+1==arm_tick+1+j)wanted=last.tick+1;
    h->keep=(j%4==2 || first.tick%4==3 || last.tick%4==3 || wanted);
    if(!wanted){reduce_window(original,h);return 1;}
    /* One additional physical read of the same registered write only; membership
       is independently certified for both requests before any secondary use. */
    Clock committed=last;
    const uint64_t limit=h->m.end+2000000ULL;
    while((!committed.verified || committed.tick<wanted) && ns()<limit){
        struct timespec interval={0,60000}; nanosleep(&interval,NULL);
        watch_phase=5;watch_try++;committed=stamp();
    }
    if(!committed.verified || committed.tick!=wanted || ns()>limit){reduce_window(original,h);return 1;}
    Handoff *other=h+1;
    memset(other,0,sizeof(*other));other->retry=1;other->keep=1;
    /* Keep both actual XImages immutable. Pay for gray/HUD conversion only after
       the time-critical second X read, before either payload can be published. */
    XImage *second=capture_window(d,target,other,j);
    reduce_window(original,h);
    if(!second)return 0;
    reduce_window(second,other);
    other->same=!memcmp(other->payload,h->payload,sizeof h->payload);
    return 1;
}
