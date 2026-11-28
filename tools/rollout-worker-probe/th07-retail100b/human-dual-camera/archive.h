#ifndef DUAL_REPLAY_ARCHIVE_H
#define DUAL_REPLAY_ARCHIVE_H
#include <pthread.h>
#include <sys/stat.h>
#define QUEUE_DEPTH 12
#define PREFIX_CAP 140000000
struct Frame {
    uint32_t tick;
    unsigned char low[112*96], high[224*192];
    unsigned char *crop;
    int stop;
};
static struct Frame queue[QUEUE_DEPTH];
static unsigned head_idx, tail_idx, queued, max_queued;
static int archive_failed;
static pthread_mutex_t mx=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t filled=PTHREAD_COND_INITIALIZER, empty=PTHREAD_COND_INITIALIZER;
static pthread_t writer_thread;
static void *lofile, *hifile, *cropfile;
static int (*savegz)(void *,const void *,unsigned);
static int (*finishgz)(void *);
static FILE *costfile;

static int budget_ok(void) {
    struct stat info;
    const char *files[]={"/capture/gray.raw.gz","/capture/gray-192.raw.gz","/capture/crop-witness.bgra.gz"};
    long long total=0;
    for(int i=0;i<3;i++){
        if(stat(files[i],&info)!=0)return 0;
        total+=info.st_size;
    }
    return total < PREFIX_CAP;
}
static void *archive_main(void *unused) {
    (void)unused;
    for(;;){
        pthread_mutex_lock(&mx);
        while(!queued)pthread_cond_wait(&filled,&mx);
        struct Frame *f=&queue[tail_idx];pthread_mutex_unlock(&mx);
        if(f->stop)break;
        long long first=mono_ns();
        int ok=savegz(lofile,f->low,sizeof(f->low))==(int)sizeof(f->low)
            &&savegz(hifile,f->high,sizeof(f->high))==(int)sizeof(f->high);
        if(ok&&f->crop){
            ok=savegz(cropfile,&f->tick,4)==4 && savegz(cropfile,f->crop,384*448*4)==384*448*4;
        }
        free(f->crop);f->crop=NULL;
        ok=ok&&budget_ok();
        fprintf(costfile,"%u,%lld,%lld\n",f->tick,first,mono_ns());
        pthread_mutex_lock(&mx);
        if(!ok)archive_failed=1;
        tail_idx=(tail_idx+1)%QUEUE_DEPTH;queued--;
        pthread_cond_signal(&empty);pthread_mutex_unlock(&mx);
        if(!ok)break;
    }
    int e1=finishgz(lofile),e2=finishgz(hifile),e3=finishgz(cropfile);
    if(e1||e2||e3)archive_failed=1;
    fclose(costfile);
    return NULL;
}
static int start_archive(void* lo,void*hi,void*crop,int(*writefn)(void*,const void*,unsigned),int(*closefn)(void*)) {
    lofile=lo;hifile=hi;cropfile=crop;savegz=writefn;finishgz=closefn;
    costfile=fopen("/capture/writer-cost.csv","w");
    return costfile&&pthread_create(&writer_thread,NULL,archive_main,NULL)==0;
}
static int queue_frame(uint32_t tick,const unsigned char *lo,const unsigned char *hi,XI *im,int reference,int stop) {
    pthread_mutex_lock(&mx);
    while(queued==QUEUE_DEPTH&&!archive_failed)pthread_cond_wait(&empty,&mx);
    if(archive_failed){pthread_mutex_unlock(&mx);return 0;}
    struct Frame *f=&queue[head_idx];f->tick=tick;f->crop=NULL;f->stop=stop;
    if(!stop){
        memcpy(f->low,lo,sizeof(f->low));memcpy(f->high,hi,sizeof(f->high));
        if(reference){
            f->crop=malloc(384*448*4);
            if(!f->crop){pthread_mutex_unlock(&mx);return 0;}
            for(int y=0;y<448;y++)memcpy(f->crop+384*4*y,(unsigned char*)im->data+(16+y)*im->stride+32*4,384*4);
        }
    }
    head_idx=(head_idx+1)%QUEUE_DEPTH;queued++;if(queued>max_queued)max_queued=queued;
    pthread_cond_signal(&filled);pthread_mutex_unlock(&mx);
    return 1;
}
#endif
