/* Fixed prospective display ordinal, camera handoff inside the private guest. No game writes. */
#include <fcntl.h>
#include <errno.h>
static int memfd=-1;
static unsigned marker_sequence,armed,arm_word;
static unsigned seen_blits,latest_write,bad_origin,ready_count;
typedef struct {unsigned tick,stage,word,previous,verified;} Clock;
typedef struct {unsigned index,tick,render_seq,read_seq;Clock before,after;unsigned reserved[2];uint64_t start,end,ready;} Meta;
_Static_assert(sizeof(Meta)==88,"handoff ABI");
typedef struct { Meta m;unsigned char payload[13824];int has_read,confirmed,failed;} Handoff;
static Handoff hand[30];
static int rd(void *out,size_t size,unsigned addr){return pread(memfd,out,size,addr)==(ssize_t)size;}
static Clock stamp(void){
    Clock c={0};unsigned char a[20],mgr[136],state[544],slot[6],again[8];unsigned block;
    if(!rd(a,sizeof a,0x4b9e48)||!rd(mgr,sizeof mgr,u32(a))||!rd(state,sizeof state,0x62f640))return c;
    c.tick=u32(mgr);c.stage=u32(state+0x21c);c.word=u16(a+8);c.previous=u16(a+16);
    unsigned cursor=u32(mgr+0x84);
    if(c.stage==1&&c.tick==u32(state+0x218)&&(u32(state+8)&11)==1&&
       rd(&block,sizeof block,u32(mgr+4)+28)&&cursor==block+44+4*c.tick&&
       rd(slot,sizeof slot,cursor-4)&&u16(slot+4)==c.word&&u16(slot)==c.previous&&
       rd(again,sizeof again,u32(a))&&u32(again)==c.tick)c.verified=1;
    return c;
}
static void seal_slot(Handoff *h){
    char path[80],pending[80];snprintf(path,sizeof path,"slot-%03u.bin",h->m.index);
    snprintf(pending,sizeof pending,"slot-%03u.tmp",h->m.index);
    h->m.ready=ns();FILE *f=fopen(pending,"wx");
    if(!f||fwrite(&h->m,sizeof h->m,1,f)!=1||fwrite(h->payload,sizeof h->payload,1,f)!=1||fclose(f)||rename(pending,path)){h->failed=1;return;}
    h->confirmed=1;ready_count++;
}
static void on_wire(Row v){
    if(!armed&&marker_sequence&&v.kind==GET&&v.window==0xe00003&&v.width==2&&v.height==1&&v.seq==marker_sequence){
        Clock c=stamp();if(!c.verified||c.tick!=128||c.word!=arm_word){bad_origin=1;return;}
        FILE *f=fopen("armed.pending","wx");if(!f){bad_origin=1;return;}
        fprintf(f,"%u,%u,%u,%u,%llu\n",c.tick,c.word,c.previous,marker_sequence,(unsigned long long)ns());
        if(fclose(f)||rename("armed.pending","armed.ack")){bad_origin=1;return;}
        armed=1;return;
    }
    if(!armed)return;
    if(v.kind==SHM&&v.width==640&&v.height==512){
        if(v.window!=0xc00053||v.client!=0xc00000||v.aux!=12582998)bad_origin=1;
        latest_write=(unsigned)v.seq;seen_blits++;
    }
    if(v.kind==GET&&v.width==640&&v.height==464){
        for(unsigned i=0;i<30;i++){
            Handoff *h=&hand[i];
            if(!h->has_read||h->confirmed||h->failed||h->m.read_seq!=v.seq)continue;
            if(bad_origin||seen_blits!=h->m.index+1||latest_write!=h->m.render_seq){h->failed=1;continue;}
            seal_slot(h);
        }
    }
}
static int take_target(Display *d,Window target){
    if(!marker_sequence&&access("arm.native",F_OK)==0){
        FILE *f=fopen("arm.native","rb");unsigned char hdr[32];
        if(!f||fread(hdr,32,1,f)!=1||fclose(f)||u32(hdr)!=1||u32(hdr+4)!=31||u32(hdr+8)!=128)return 0;
        arm_word=u32(hdr+12);Clock c=stamp();
        if(!c.verified||c.tick!=128||c.word!=arm_word)return 0;
        marker_sequence=NextRequest(d);XImage *mark=XGetImage(d,target,0,0,2,1,AllPlanes,ZPixmap);
        if(!mark)return 0;XDestroyImage(mark);
    }
    if(!armed)return 1;
    if(!seen_blits||bad_origin)return 1;
    const unsigned j=seen_blits-1;
    if(j<2||j>118||(j-2)%4)return 1;
    Handoff *h=&hand[(j-2)/4];
    if(h->has_read||h->failed)return 1;
    h->m.index=j;h->m.tick=130+j;h->m.render_seq=latest_write;h->m.read_seq=NextRequest(d);
    h->m.before=stamp();h->m.start=ns();
    XImage *im=XGetImage(d,target,0,0,640,464,AllPlanes,ZPixmap);
    h->m.end=ns();h->m.after=stamp();
    if(!im||im->bits_per_pixel!=32||im->red_mask!=0xff0000||im->blue_mask!=255)return 0;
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
    XDestroyImage(im);h->has_read=1;return 1;
}
