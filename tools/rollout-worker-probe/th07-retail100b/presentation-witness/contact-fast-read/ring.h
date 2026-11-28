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
