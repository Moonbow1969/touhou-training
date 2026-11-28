/* Read an explicitly identified, locally owned retail TH07 1.00b game's
   projectile state alongside its existing frozen camera. Training data only.
   Layout provenance: N0zoM1z0/th07 at 2694946d17ea0fd1c219ffc255292ef9b79c4ade. */

enum {
    TH07_BULLET_MANAGER = 0x62f958,
    TH07_BULLET_BASE_OFFSET = 0xb8c0,
    TH07_BULLET_STRIDE = 0xd68,
    TH07_N_BULLETS = 1024,
    TH07_DRAW_COUNT_OFFSET = 0x37a128,
    TH07_DRAW_HEADS_OFFSET = 0x37a144,
    TH07_BULLET_POSITION_OFFSET = 0xb8c,
    TH07_BULLET_VELOCITY_OFFSET = 0xb98,
    TH07_BULLET_STATE_OFFSET = 0xbfc,
    TH07_BULLET_NEXT_OFFSET = 0xc04
};

typedef struct {
    uint32_t slot, state, in_draw_chain, collision_type, sprite_offset;
    float x, y, vx, vy;
} ProjectileRow;

typedef struct {
    uint32_t stage, tick, rows, manager_count, draw_count, ending_sentinel;
    uint32_t image_bytes, reserved;
    uint64_t camera_ns, native_read_begin_ns, native_read_end_ns;
} ProjectilePacket;

_Static_assert(sizeof(ProjectileRow) == 36, "projectile row layout");
_Static_assert(sizeof(ProjectilePacket) == 56, "projectile packet layout");

static unsigned char projectile_memory[(TH07_N_BULLETS + 1) * TH07_BULLET_STRIDE];
static ProjectileRow projectile_rows[TH07_N_BULLETS];
static ProjectilePacket projectile_packet;

static uint32_t projectile_u32(const unsigned char *p) {
    uint32_t out;
    memcpy(&out, p, sizeof(out));
    return out;
}

static uint16_t projectile_u16(const unsigned char *p) {
    uint16_t out;
    memcpy(&out, p, sizeof(out));
    return out;
}

static float projectile_float(const unsigned char *p) {
    float out;
    memcpy(&out, p, sizeof(out));
    return out;
}

static int read_projectile_calibration(int fd, uint32_t stage, uint32_t tick, uint64_t camera_ns) {
    const uint32_t base = TH07_BULLET_MANAGER + TH07_BULLET_BASE_OFFSET;
    const uint64_t start = mono_ns();
    unsigned char tail[TH07_DRAW_HEADS_OFFSET - TH07_DRAW_COUNT_OFFSET + 24];
    unsigned char in_draw_chain[TH07_N_BULLETS] = {0};
    if (pread(fd, projectile_memory, sizeof(projectile_memory), base) != sizeof(projectile_memory) ||
        pread(fd, tail, sizeof(tail), TH07_BULLET_MANAGER + TH07_DRAW_COUNT_OFFSET) != sizeof(tail))
        return 0;

    projectile_packet = (ProjectilePacket) {
        .stage = stage, .tick = tick, .manager_count = projectile_u32(tail),
        .image_bytes = 384 * 448 * 4, .camera_ns = camera_ns, .native_read_begin_ns = start
    };
    projectile_packet.ending_sentinel = projectile_u16(
        projectile_memory + TH07_N_BULLETS * TH07_BULLET_STRIDE + TH07_BULLET_STATE_OFFSET);
    if (projectile_packet.ending_sentinel != 6 || projectile_packet.manager_count > TH07_N_BULLETS)
        return 0;

    for (unsigned group = 0; group < 6; group++) {
        uint32_t ptr = projectile_u32(tail + (TH07_DRAW_HEADS_OFFSET - TH07_DRAW_COUNT_OFFSET) + 4 * group);
        while (ptr) {
            if (ptr < base || (ptr - base) % TH07_BULLET_STRIDE)
                return 0;
            unsigned slot = (ptr - base) / TH07_BULLET_STRIDE;
            if (slot >= TH07_N_BULLETS || in_draw_chain[slot])
                return 0;
            in_draw_chain[slot] = 1;
            projectile_packet.draw_count++;
            ptr = projectile_u32(projectile_memory + slot * TH07_BULLET_STRIDE + TH07_BULLET_NEXT_OFFSET);
        }
    }

    for (unsigned slot = 0; slot < TH07_N_BULLETS; slot++) {
        const unsigned char *p = projectile_memory + slot * TH07_BULLET_STRIDE;
        unsigned state = projectile_u16(p + TH07_BULLET_STATE_OFFSET);
        if (!state && !in_draw_chain[slot])
            continue;
        if (state > 5)
            return 0;
        ProjectileRow row = {
            .slot = slot, .state = state, .in_draw_chain = in_draw_chain[slot],
            .collision_type = p[0xb8a], .sprite_offset = projectile_u16(p + 0xbf8),
            .x = projectile_float(p + TH07_BULLET_POSITION_OFFSET),
            .y = projectile_float(p + TH07_BULLET_POSITION_OFFSET + 4),
            .vx = projectile_float(p + TH07_BULLET_VELOCITY_OFFSET),
            .vy = projectile_float(p + TH07_BULLET_VELOCITY_OFFSET + 4)
        };
        if (!isfinite(row.x) || !isfinite(row.y) || !isfinite(row.vx) || !isfinite(row.vy))
            return 0;
        projectile_rows[projectile_packet.rows++] = row;
    }
    projectile_packet.native_read_end_ns = mono_ns();
    return 1;
}

static int write_projectile_calibration(FILE *stream, const XI *image) {
    if (fwrite(&projectile_packet, sizeof(projectile_packet), 1, stream) != 1 ||
        fwrite(projectile_rows, sizeof(*projectile_rows), projectile_packet.rows, stream) != projectile_packet.rows)
        return 0;
    for (int y = 0; y < 448; y++) {
        const char *row = image->data + (y + 16) * image->stride + 32 * 4;
        if (fwrite(row, 384 * 4, 1, stream) != 1)
            return 0;
    }
    return 1;
}
