typedef struct {uint32_t manager,tick,stage,stageclock,flags,pointer,block,rank,score; uint16_t word,previous,record,previous_record; uint8_t retry,continues,shot; float lives,bombs,misses,spent;} Native;
static uint32_t u32(const unsigned char *p){uint32_t v;memcpy(&v,p,4);return v;}
static uint16_t u16(const unsigned char *p){uint16_t v;memcpy(&v,p,2);return v;}
static float number(const unsigned char *p){float v;memcpy(&v,p,4);return v;}
static int read_bytes(int fd,void *dst,unsigned n,uint32_t addr){return pread(fd,dst,n,addr)==n;}
static int snapshot(int fd,Native *out){
    unsigned char keys[20], keys2[20], manager[0x88], manager2[0x88], state[0x220], state2[0x220];
    unsigned char rank[12], inventory[0x70], slots[6], slots2[6];
    Native s={0};
    if(!read_bytes(fd,keys,sizeof(keys),0x4b9e48)||!(s.manager=u32(keys)))return 0;
    if(!read_bytes(fd,manager,sizeof(manager),s.manager)||u32(manager+0x44)!=1)return 0;
    if(!read_bytes(fd,state,sizeof(state),0x62f640)||!read_bytes(fd,rank,sizeof(rank),0x626278))return 0;
    s.stage=u32(state+0x21c);s.stageclock=u32(state+0x218);s.flags=u32(state+8);
    if((s.stage!=1&&s.stage!=2)||s.flags!=12)return 0;
    s.tick=u32(manager);s.pointer=u32(manager+0x84);uint32_t data=u32(manager+4);
    if(!data||!u32(rank)||!read_bytes(fd,&s.block,4,data+28+4*(s.stage-1)))return 0;
    if(s.tick<2||!s.block||s.tick>100000||s.pointer!=s.block+44+4*s.tick||s.stageclock!=s.tick)return 0;
    if(!read_bytes(fd,slots,6,s.pointer-8)||!read_bytes(fd,inventory,sizeof(inventory),u32(rank)))return 0;
    s.word=u16(keys+8);s.previous=u16(keys+16);s.record=u16(slots+4);s.previous_record=u16(slots);
    if(s.word!=s.record||(s.tick>0&&s.previous!=s.previous_record))return 0;
    s.retry=state[13];s.shot=state[7];s.rank=u32(rank+8);s.continues=inventory[0x20];
    s.misses=number(inventory+0x50);s.lives=number(inventory+0x5c);s.bombs=number(inventory+0x68);
    s.spent=number(inventory+0x6c);s.score=u32(inventory+4);
    if(!read_bytes(fd,slots2,6,s.pointer-8)||!read_bytes(fd,state2,sizeof(state2),0x62f640)||
       !read_bytes(fd,manager2,sizeof(manager2),s.manager)||!read_bytes(fd,keys2,sizeof(keys2),0x4b9e48))return 0;
    if(s.manager!=u32(keys2)||s.word!=u16(keys2+8)||s.previous!=u16(keys2+16)||
       u32(manager2)!=s.tick||u32(manager2+4)!=data||u32(manager2+0x84)!=s.pointer||
       u32(state2+0x21c)!=s.stage||u32(state2+0x218)!=s.stageclock||u32(state2+8)!=s.flags||
       state2[13]!=s.retry||u16(slots2)!=s.previous_record||u16(slots2+4)!=s.record)return 0;
    *out=s;return 1;
}
