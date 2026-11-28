#define main legacy_main
#include "native_input.c"
#undef main
#include <dlfcn.h>
#include <math.h>
#include <stdlib.h>
#include <sys/time.h>
typedef struct {int w,h,xoffset,format;char*data;int order,unit,bit_order,pad,depth,stride,bpp;unsigned long rm,gm,bm;} XI;
#include "archive.h"
#include "snapshot_exact.h"
#define LIMIT 4096
struct Candidate { unsigned addr; float scale; } candidates[LIMIT];
static uint32_t values[LIMIT][2];
static unsigned char gray[112*96];
int main(int argc,char **argv){
  if(argc!=2)return 2;
  int end_tick=0;
  for(const char *digit=argv[1];*digit;digit++){
    if(*digit<'0'||*digit>'9'||end_tick>20000)return 2;
    end_tick=end_tick*10+(*digit-'0');
  }
  if(end_tick<2000||end_tick>20000)return 2;
  int fd=open_game();if(fd<0)return 1;
  void *lib=dlopen("libX11.so.6",RTLD_NOW),*z=dlopen("libz.so.1",RTLD_NOW);
  if(!lib||!z)return 2;
  void*(*op)(const char*)=dlsym(lib,"XOpenDisplay");unsigned long(*root)(void*)=dlsym(lib,"XDefaultRootWindow");
  XI*(*snap)(void*,unsigned long,int,int,unsigned,unsigned,unsigned long,int)=dlsym(lib,"XGetImage");
  int(*freei)(XI*)=dlsym(lib,"XDestroyImage");void*(*gzopen_)(const char*,const char*)=dlsym(z,"gzopen");
  int(*gzwrite_)(void*,const void*,unsigned)=dlsym(z,"gzwrite");int(*gzclose_)(void*)=dlsym(z,"gzclose");
  void*d=op(0);if(!d||!snap||!freei||!gzopen_||!gzwrite_||!gzclose_)return 3;
  unsigned long w=root(d);FILE*f=fopen("/capture/native.bin","wb"),*csv=fopen("/capture/clock.csv","w"),*cand=fopen("/capture/candidates.tsv","w");
  void* video=gzopen_("/capture/gray.raw.gz","wb1");void* fine_video=NULL; void* witness=gzopen_("/capture/crop-witness.bgra.gz","wb1"); FILE* timing=fopen("/capture/timing.csv","w");
  if(!f||!csv||!cand||!video||!witness||!timing)return 4;
  if(!start_archive(video,fine_video,witness,gzwrite_,gzclose_))return 4;
  int expected=(getenv("TH07_STAGE") ? *getenv("TH07_STAGE") - 48 : 0);
  if(expected!=1&&expected!=2)return 21;
  FILE *stock=fopen("/capture/stock.csv","wx");
  FILE *ready=fopen("/capture/replay/reader.ready","wx");
  if(!stock||!ready)return 28;
  fclose(ready); fputs("tick,stable,rank,shot,continues,score,lives,bombs,misses,spent,record,previous_record\n",stock);
  time_t end=time(NULL)+285;unsigned seen=0,rows=0,high=0;int departed=0;
  #define R(addr,dst) (pread(fd,&(dst),sizeof(dst),(addr))==(int)sizeof(dst))
  const unsigned position[]={0x4be408,0x4be420,0x4be42c,0x4be438,0x4be444};
  for(unsigned j=0;j<5;j++)fprintf(cand,"%x\t1\n",position[j]);
  fclose(cand);
  while(time(NULL)<end){
    uint32_t manager=0,stage=0,t=0,t1=0,stage1=0,mgr1=0,data=0,stageblk=0,cursor=0,cursor1=0;
    uint32_t stage_timer=0,flags=0;uint16_t now=0,old=0,now1=0,old1=0;
    if(!R(0x4b9e48,manager)||!R(0x62f85c,stage))return 22;
    if(seen>1000 && (stage!=(unsigned)expected||!manager)){departed=1;break;}
    if(stage!=(unsigned)expected||!manager||!R(manager,t)||!t||t%4||t==seen||t>38000){usleep(500);continue;}
    if(seen>1000 && t+400<seen){departed=1;break;}
    if(!R(manager+4,data)||!data||!R(data+28+4*(expected-1),stageblk)||!stageblk||!R(manager+0x84,cursor)||!cursor){usleep(500);continue;}
    if(!R(0x4b9e50,now)||!R(0x4b9e58,old)||!R(0x62f858,stage_timer)||!R(0x62f648,flags))return 23;
    for(unsigned j=0;j<5;j++)if(pread(fd,values[j],8,position[j])!=8)return 24;
    Native before={0},after={0}; int state_ok=snapshot(fd,&before) && before.tick==t;
    long long a=mono_ns(); XI*i=snap(d,w,0,0,640,480,~0UL,2); long long b=mono_ns();
    if(!i||i->bpp!=32||i->rm!=0xff0000||i->bm!=255||i->stride!=2560)return 25;
    if(!R(0x4b9e48,mgr1)||mgr1!=manager||!R(manager,t1)||!R(manager+0x84,cursor1)||!R(0x62f85c,stage1)||!R(0x4b9e50,now1)||!R(0x4b9e58,old1)){freei(i);continue;}
    if(t!=t1||now!=now1||old!=old1||cursor!=cursor1||stage!=stage1){freei(i);continue;}
    long long c=mono_ns();
    state_ok=state_ok && snapshot(fd,&after) && !memcmp(&before,&after,sizeof(before));
    for(int y=0;y<112;y++)for(int x=0;x<96;x++){
      int coarse_total=0;
      for(int v=0;v<4;v++){
        int row_group[2]={0};
        unsigned char* src=(unsigned char*)i->data+(16+y*4+v)*i->stride+(32+x*4)*4;
        for(int u=0;u<4;u++,src+=4){
          const int luma=(19595*src[2]+38470*src[1]+7471*src[0]+32768)>>16;
          row_group[u/2]+=luma;
        }
        coarse_total+=(row_group[0]+row_group[1]+2)/4;
      }
      gray[y*96+x]=(coarse_total+2)/4;
    }
    long long converted=mono_ns();
    int full=(rows==0||rows==64||rows==256||rows%512==511);
    long long snap_saved=mono_ns();
    if(!queue_frame(t,gray,NULL,i,full,0)||fwrite(values,8,5,f)!=5)return 14;
    high+=full;
    fprintf(stock,"%u,%d,%u,%u,%u,%u,%.9g,%.9g,%.9g,%.9g,%u,%u\n",t,state_ok,before.rank,before.shot,before.continues,before.score,before.lives,before.bombs,before.misses,before.spent,before.record,before.previous_record);
    fprintf(timing,"%u,%lld,%lld,%lld,%lld,%lld,%lld\n",t,a,b,c,converted,snap_saved,mono_ns());
    fprintf(csv,"%u,%u,%u,%d,%u,%u,%u,%u,%u,%u\n",t,now,old,full,stage,stage_timer,flags,cursor,stageblk,manager);
    if(++rows%64==0){fflush(csv);fflush(f);}
    seen=t;freei(i);
    if(seen>=(unsigned)(end_tick-3)){departed=2;break;}
  }
  fclose(stock);fclose(f);fclose(csv);fclose(timing);if(!queue_frame(0,NULL,NULL,NULL,0,1))return 15; pthread_join(writer_thread,NULL);if(archive_failed)return 15;fprintf(stderr,"queue_high_water=%u\n",max_queued);
  fprintf(stderr,"last=%u rows=%u color=%u\n",seen,rows,high);return departed?0:16;
}



