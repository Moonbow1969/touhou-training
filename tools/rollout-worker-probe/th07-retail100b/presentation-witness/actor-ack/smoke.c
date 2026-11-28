#define main native_display_main
#include "ordinary_shadow.c"
#undef main
int main(int argc,char **argv){
    if(argc!=2)return 2;
    FILE *in=fopen(argv[1],"rb");
    Meta m; uint32_t extra[4];uint64_t extent[2];unsigned char frame[13824];
    if(!in||fread(&m,sizeof m,1,in)!=1||fread(extra,sizeof extra,1,in)!=1||
       fread(extent,sizeof extent,1,in)!=1||fread(frame,sizeof frame,1,in)!=1||fgetc(in)!=EOF)return 3;
    fclose(in);
    return publish_for_actor(&m,extra,extent,frame)?0:4;
}
