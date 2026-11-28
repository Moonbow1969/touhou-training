#include <stdio.h>
#include <string.h>
typedef struct{unsigned char *data; int bytes_per_line;} Image;
typedef struct{unsigned char payload[13824];} Handoff;
static void previous(Image *im,Handoff *h){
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
}
static void current(Image *im,Handoff *h){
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
}
int main(void){static unsigned char pixels[640*480*4];if(fread(pixels,1,sizeof pixels,stdin)!=sizeof pixels)return 2;Image im={pixels,640*4};Handoff a,b;previous(&im,&a);current(&im,&b);if(memcmp(a.payload,b.payload,sizeof a.payload))return 3;return fwrite(b.payload,1,sizeof b.payload,stdout)==sizeof b.payload?0:4;}
