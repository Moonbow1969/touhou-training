typedef struct {
    int32_t respawn_countdown;
    uint8_t state, border;
    uint16_t slot_flags;
    uint32_t bomb_active;
    float x,y,power; uint32_t boss; int32_t active,card,life,timer,next,super; int16_t sub;
} PlayerEvidence;

typedef struct {
    uint32_t tick,stageclock,manager,cursor;
    uint16_t current,previous;
    float misses,lives,bombs;
    PlayerEvidence player;
} HitWitness;

static int player_evidence(int fd,const Native *native,PlayerEvidence *p) {
    memset(p,0,sizeof(*p));
    unsigned char player[22],slot[4];
    float xy[2];uint32_t gp=0;
    if (!read_bytes(fd,&gp,4,0x626278) || gp<65536 || !read_bytes(fd,&p->power,4,gp+0x7c) || !isfinite(p->power) || !read_bytes(fd,player,sizeof(player),0x004bfed0) ||
        !read_bytes(fd,xy,sizeof(xy),0x004be408) ||
        !read_bytes(fd,&p->bomb_active,4,0x004d44f8) ||
        !read_bytes(fd,slot,sizeof(slot),native->pointer)) return 0;
    memcpy(&p->respawn_countdown,player,4);
    p->state=player[16];p->border=player[21];p->slot_flags=u16(slot+2);
    p->x=xy[0];p->y=xy[1];
    p->sub=-1; p->life=p->timer=p->next=-1;
    if (!read_bytes(fd,&p->super,4,0x575aa8) || !read_bytes(fd,&p->boss,4,0x12fe098) ||
        !read_bytes(fd,&p->active,4,0x12fe0c8) || !read_bytes(fd,&p->card,4,0x12fe0d8)) return 0;
    if (p->boss && (p->boss<65536 || !read_bytes(fd,&p->sub,2,p->boss+0x8f8) ||
        !read_bytes(fd,&p->life,4,p->boss+0x2ebc) || !read_bytes(fd,&p->timer,4,p->boss+0x2edc) ||
        !read_bytes(fd,&p->next,4,p->boss+0x2ee0))) return 0;
    return u16(slot)==native->word && p->state<=4 &&
           p->border<=2 && p->bomb_active<=1 && p->respawn_countdown>=0 &&
           isfinite(p->x) && isfinite(p->y);
}

int passive_hit_sample(int fd,HitWitness *out) {
    Native a={0},b={0};PlayerEvidence left={0},right={0};
    if (fcntl(fd,F_GETFL)<0 || (fcntl(fd,F_GETFL)&O_ACCMODE)!=O_RDONLY) return 0;
    if (!snapshot(fd,&a) || !a.tick || !(a.flags&4) || a.rank!=1 ||
        (a.stage<1 || a.stage>6) || a.shot!=0 || a.continues || !player_evidence(fd,&a,&left) ||
        !player_evidence(fd,&a,&right) || memcmp(&left,&right,sizeof(left)) ||
        !snapshot(fd,&b) || a.tick!=b.tick || a.stageclock!=b.stageclock ||
        a.stage!=b.stage || a.manager!=b.manager || a.block!=b.block || a.pointer!=b.pointer ||
        a.word!=b.word || a.previous!=b.previous || a.flags!=b.flags ||
        a.retry!=b.retry || a.lives!=b.lives || a.bombs!=b.bombs ||
        a.misses!=b.misses || a.spent!=b.spent ||
        b.rank!=a.rank || b.shot!=a.shot || b.continues!=a.continues) return 0;
    *out=(HitWitness){a.tick,a.stageclock,a.manager,a.pointer,
                     a.word,a.previous,a.misses,a.lives,a.bombs,left};
    return 1;
}
