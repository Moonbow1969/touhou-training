/* Passive, bounded Xvfb request/Present recorder for the dedicated TH07 display. */
#define _POSIX_C_SOURCE 200809L
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <X11/Xutil.h>
#include <X11/extensions/record.h>
#include <xcb/xcb.h>
#include <xcb/present.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <poll.h>
#include <unistd.h>
#include <dlfcn.h>

typedef struct {uint64_t recv_ns,ms,client,seq,ust,msc;unsigned kind,window,aux,width,height;} Row;
enum { GET=1,SHM,COPY,GLX,PRESENT,COMPLETE };
static Row rows[160000];
static unsigned n,nw,truncated,ws[64],op_shm,op_glx,op_pres;
static unsigned blits,last_probe,shots;
static Window target_window;
static XID reader_client;
static unsigned render_window,render_client,render_segment;
static unsigned ordinary_flag,arm_tick;
static uint64_t started;
static int full_shm;
typedef struct {unsigned long seq;uint64_t begin,end;unsigned char digest[32];} Probe;
static Probe probes[600];
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static int known(unsigned w){for(unsigned j=0;j<nw;j++)if(ws[j]==w)return 1;return 0;}
static void add(Row r){if(n==160000){truncated=1;return;}rows[n++]=r;}
static uint32_t u32(const unsigned char *d){uint32_t v;memcpy(&v,d,4);return v;}
static uint16_t u16(const unsigned char *d){uint16_t v;memcpy(&v,d,2);return v;}
static void windows(Display *d,Window parent){
    if(nw>=64||known(parent))return;
    ws[nw++]=(unsigned)parent;
    Window root,p,*children=NULL;unsigned count=0;
    if(XQueryTree(d,parent,&root,&p,&children,&count)){
        for(unsigned i=0;i<count;i++)windows(d,children[i]);
        if(children)XFree(children);
    }
}
#include "fence.h"
static void callback(XPointer context,XRecordInterceptData *r){
    (void)context;
    if(r->category==XRecordFromClient&&!r->client_swapped){
        const unsigned char *d=r->data;size_t bytes=r->data_len*4;
        Row v={.recv_ns=ns(),.ms=r->server_time,.client=r->id_base,.seq=r->client_seq};
        if(bytes>=20&&d[0]==73){v.kind=GET;v.window=u32(d+4);v.width=u16(d+12);v.height=u16(d+14);}
        if(bytes==40&&d[0]==op_shm&&d[1]==3){v.kind=SHM;v.window=u32(d+4);v.aux=u32(d+32);v.width=u16(d+20);v.height=u16(d+22);}
        if(bytes==28&&d[0]==62){v.kind=COPY;v.aux=u32(d+4);v.window=u32(d+8);v.width=u16(d+24);v.height=u16(d+26);}
        if(bytes==12&&d[0]==op_glx&&d[1]==11){v.kind=GLX;v.window=u32(d+8);}
        if(bytes>=72&&d[0]==op_pres&&d[1]==1){v.kind=PRESENT;v.window=u32(d+4);v.aux=u32(d+12);}
        full_shm=(v.kind==SHM && u16(d+16)==0 && u16(d+18)==0 && u16(d+24)==0 && u16(d+26)==0);
        if(v.kind&&known(v.window)){on_wire(v);add(v);if(v.kind==SHM&&v.width==640&&v.height>=480)blits++;}
    }
    XRecordFreeData(r);
}
int main(int argc,char **argv){
    if(argc!=7)return 1;
    if(strcmp(argv[5],"ordinary")!=0 && strcmp(argv[5],"practice")!=0)return 1;
    ordinary_flag=(strcmp(argv[5],"ordinary")==0)?0:1;
    arm_tick=(unsigned)strtoul(argv[6],NULL,10);if(arm_tick<4 || arm_tick>60000)return 1;
    char proc[80];int pid=atoi(argv[4]);if(pid<=1)return 1;snprintf(proc,sizeof proc,"/proc/%d/comm",pid);FILE *name=fopen(proc,"r");char nm[30];if(!name||!fgets(nm,sizeof nm,name)||strcmp(nm,"th07.exe\n"))return 1;fclose(name);snprintf(proc,sizeof proc,"/proc/%d/mem",pid);memfd=open(proc,O_RDONLY);if(memfd<0)return 1;
    unsigned target=(unsigned)strtoul(argv[1],NULL,0),ms=(unsigned)strtoul(argv[2],NULL,10);
    if(!ms||ms>600000||!target||!getenv("DISPLAY")||getenv("DISPLAY")[0]!=':')return 2;
    Display *ctl=XOpenDisplay(NULL),*dx=XOpenDisplay(NULL),*probe=XOpenDisplay(NULL);if(!ctl||!dx||!probe)return 3;
    void *crypto=dlopen("libcrypto.so.3",RTLD_NOW|RTLD_LOCAL);
    unsigned char *(*hash)(const unsigned char *,size_t,unsigned char *)=crypto?dlsym(crypto,"SHA256"):NULL;
    if(!hash)return 3;
    XClassHint cl={0};
    if(!XGetClassHint(ctl,target,&cl)||strcmp(cl.res_class,"th07.exe"))return 4;
    XFree(cl.res_name);XFree(cl.res_class);
    target_window=target;
    Window child=0; int x=0,y=0; XWindowAttributes wa;
    if(!XGetWindowAttributes(ctl,target,&wa)||wa.map_state!=IsViewable||wa.width!=640||wa.height!=480||
       !XTranslateCoordinates(ctl,target,DefaultRootWindow(ctl),0,0,&x,&y,&child)||x||y)return 4;
    /* This resource belongs to the observer connection used for both marker and camera. */
    Pixmap owner=XCreatePixmap(probe,target,1,1,1);
    reader_client=owner&XRecordIdBaseMask(probe);
    if(!reader_client)return 4;
    windows(ctl,target);
    int opcode,ev,er;
    if(!XQueryExtension(ctl,"MIT-SHM",&opcode,&ev,&er))return 5;op_shm=(unsigned)opcode;
    if(!XQueryExtension(ctl,"GLX",&opcode,&ev,&er))return 5;op_glx=(unsigned)opcode;
    if(!XQueryExtension(ctl,"Present",&opcode,&ev,&er))return 5;op_pres=(unsigned)opcode;
    int major=0,minor=0;
    if(!XRecordQueryVersion(ctl,&major,&minor))return 5;
    xcb_connection_t *pc=xcb_connect(NULL,NULL);
    if(!pc||xcb_connection_has_error(pc))return 6;
    for(unsigned j=0;j<nw;j++){
        xcb_void_cookie_t ck=xcb_present_select_input_checked(pc,xcb_generate_id(pc),ws[j],XCB_PRESENT_EVENT_MASK_COMPLETE_NOTIFY);
        xcb_generic_error_t *e=xcb_request_check(pc,ck);if(e){free(e);return 7;}
    }
    XRecordRange *ranges[5];unsigned ext[3]={op_shm,op_glx,op_pres},minorop[3]={3,11,1};
    for(unsigned j=0;j<5;j++){
        ranges[j]=XRecordAllocRange();if(!ranges[j])return 8;
        if(j<2){ranges[j]->core_requests.first=ranges[j]->core_requests.last=(j?62:73);}
        else{ranges[j]->ext_requests.ext_major.first=ranges[j]->ext_requests.ext_major.last=ext[j-2];
             ranges[j]->ext_requests.ext_minor.first=ranges[j]->ext_requests.ext_minor.last=minorop[j-2];}
    }
    XRecordClientSpec clients=XRecordAllClients;
    XRecordContext rc=XRecordCreateContext(ctl,XRecordFromClientTime|XRecordFromClientSequence,&clients,1,ranges,5);
    XSync(ctl,False);
    if(!rc||!XRecordEnableContextAsync(dx,rc,callback,NULL))return 9;
    FILE *ready=fopen("render-witness.ready","wx");if(!ready)return 10;
    fprintf(ready,"%u %u %d.%d\n",target,nw,major,minor);fclose(ready);
    uint64_t end=ns()+1000000ULL*ms;
    struct pollfd fd[2]={{ConnectionNumber(dx),POLLIN,0},{xcb_get_file_descriptor(pc),POLLIN,0}};
    while(ns()<end&&!truncated&&!stage_ended&&access("capture.stop",F_OK)!=0){
        poll(fd,2,15);
        if(fd[0].revents&POLLIN)XRecordProcessReplies(dx);
        if(!take_target(probe,target))return 13;
        xcb_generic_event_t *e;
        while((e=xcb_poll_for_event(pc))!=NULL){
            xcb_present_complete_notify_event_t *p=(void*)e;
            if((e->response_type&127)==XCB_GE_GENERIC&&p->extension==op_pres&&p->event_type==XCB_PRESENT_COMPLETE_NOTIFY&&p->kind==0&&known(p->window))
                add((Row){.recv_ns=ns(),.kind=COMPLETE,.window=p->window,.aux=p->serial,.ust=p->ust,.msc=p->msc});
            free(e);
        }
    }
    XRecordDisableContext(ctl,rc);XSync(ctl,False);XRecordProcessReplies(dx);
    FILE *f=fopen(argv[3],"wx");if(!f)return 11;
    fprintf(f,"recv_ns,server_ms,client,client_seq,kind,window,source_segment_or_serial,width,height,ust,msc\n");
    for(unsigned j=0;j<n;j++){Row *v=rows+j;
        fprintf(f,"%llu,%llu,%llu,%llu,%u,%u,%u,%u,%u,%llu,%llu\n",(unsigned long long)v->recv_ns,(unsigned long long)v->ms,
            (unsigned long long)v->client,(unsigned long long)v->seq,v->kind,v->window,v->aux,v->width,v->height,(unsigned long long)v->ust,(unsigned long long)v->msc);}
    fclose(f);f=fopen("display-probes.csv","wx");if(!f)return 11;
    fprintf(f,"client_seq,begin_ns,end_ns,playfield_sha256\n");
    for(unsigned i=0;i<shots;i++){
        fprintf(f,"%lu,%llu,%llu,",probes[i].seq,(unsigned long long)probes[i].begin,(unsigned long long)probes[i].end);
        for(unsigned j=0;j<32;j++)fprintf(f,"%02x",probes[i].digest[j]);fputc('\n',f);
    }
    fclose(f);XRecordFreeContext(ctl,rc);XCloseDisplay(probe);XCloseDisplay(dx);XCloseDisplay(ctl);xcb_disconnect(pc);
    return truncated?12:0;
}
