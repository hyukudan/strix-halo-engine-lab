/* SPDX-License-Identifier: GPL-2.0-only */
/*
 * Additive single-ioctl batched step extension (SGU_IOC_STEP / 0x52) for the
 * USB4 GPU-direct stream driver. Kept outside include/uapi/linux/strix_gpu_stream.h
 * so the pinned UAPI header stays byte-for-byte unchanged until upstreamed.
 *
 * Wire contract matches include/strix/linux_gpu_queue.hpp:
 *   - SGU_CAP_BATCH_STEP = 512U (advertised by SGU_IOC_QUEUE)
 *   - SGU_STEP_MAX_OPS   = 8U
 *   - struct sgu_step_op = 72 bytes, 8-byte aligned
 *   - struct sgu_step    = 696 bytes, 8-byte aligned
 *   - SGU_IOC_STEP       = _IOWR(0xb7, 0x52, struct sgu_step)
 */
#ifndef STRIX_SGU_STEP_H
#define STRIX_SGU_STEP_H

#ifndef SGU_CAP_BATCH_STEP
#define SGU_CAP_BATCH_STEP 512U
#define SGU_STEP_MAX_OPS 8U
#define SGU_STEP_OP_RETIRE 1U
#define SGU_STEP_OP_PREPARE_SLOT 2U
#define SGU_STEP_OP_SUBMIT 3U

struct sgu_step_op {
    __u32 op;
    __u32 direction;
    __u32 slot;
    __u32 terminal_bytes;
    __aligned_u64 handle;
    __aligned_u64 sequence;
    __aligned_u64 pool_offset;
    __aligned_u64 payload_bytes;
    __aligned_u64 flags;
    __u32 result;
    __u32 queued_frames;
    __aligned_u64 reserved;
};

struct sgu_step {
    struct sgu_fence fence;
    __u32 count;
    __u32 completed;
    __u32 flags;
    __u32 reserved;
    struct sgu_step_op ops[SGU_STEP_MAX_OPS];
};
#define SGU_IOC_STEP _IOWR(0xb7, 0x52, struct sgu_step)
#endif

_Static_assert(SGU_CAP_BATCH_STEP == 512U, "SGU_CAP_BATCH_STEP must be 512U");
_Static_assert(SGU_STEP_MAX_OPS == 8U, "SGU_STEP_MAX_OPS must be 8U");
_Static_assert(sizeof(struct sgu_step_op) == 72, "sgu_step_op size must be 72 B");
_Static_assert(_Alignof(struct sgu_step_op) == 8, "sgu_step_op alignment must be 8 B");
_Static_assert(offsetof(struct sgu_step_op, handle) == 16, "sgu_step_op.handle offset");
_Static_assert(offsetof(struct sgu_step_op, payload_bytes) == 40, "sgu_step_op.payload_bytes offset");
_Static_assert(offsetof(struct sgu_step_op, result) == 56, "sgu_step_op.result offset");
_Static_assert(offsetof(struct sgu_step_op, reserved) == 64, "sgu_step_op.reserved offset");
_Static_assert(sizeof(struct sgu_step) == 696, "sgu_step size must be 696 B");
_Static_assert(_Alignof(struct sgu_step) == 8, "sgu_step alignment must be 8 B");
_Static_assert(offsetof(struct sgu_step, count) == 104, "sgu_step.count offset");
_Static_assert(offsetof(struct sgu_step, ops) == 120, "sgu_step.ops offset");
_Static_assert(_IOC_TYPE(SGU_IOC_STEP) == 0xb7, "SGU_IOC_STEP type");
_Static_assert(_IOC_NR(SGU_IOC_STEP) == 0x52, "SGU_IOC_STEP nr");
_Static_assert(_IOC_SIZE(SGU_IOC_STEP) == 696, "SGU_IOC_STEP size");
_Static_assert(_IOC_DIR(SGU_IOC_STEP) == (_IOC_READ | _IOC_WRITE), "SGU_IOC_STEP dir");

#ifndef SGU_STEP_ABI_ONLY

/* Strict upfront header and unused-tail check (no side effects). */
static int sgu_step_header_valid(const struct sgu_step *step)
{
    if (!step->count || step->count > SGU_STEP_MAX_OPS ||
        step->completed || step->flags || step->reserved)
        return -EINVAL;
    if (step->count < SGU_STEP_MAX_OPS &&
        memchr_inv(&step->ops[step->count], 0,
                   (SGU_STEP_MAX_OPS - step->count) * sizeof(step->ops[0])))
        return -EINVAL;
    return 0;
}

/* Strict upfront per-entry ABI check before any state mutation. */
static int sgu_step_validate_ops(const struct sgu_step *step,
                                 u32 ring_frames, u32 queue_depth)
{
    u32 k;

    for (k = 0; k < step->count; ++k) {
        const struct sgu_step_op *entry = &step->ops[k];

        if (entry->direction > SGU_DIRECTION_RX ||
            entry->slot >= queue_depth ||
            !entry->handle || !entry->sequence ||
            entry->result || entry->queued_frames || entry->reserved)
            return -EINVAL;

        switch (entry->op) {
        case SGU_STEP_OP_RETIRE:
        case SGU_STEP_OP_SUBMIT:
            if (entry->terminal_bytes || entry->pool_offset ||
                entry->payload_bytes || entry->flags)
                return -EINVAL;
            break;
        case SGU_STEP_OP_PREPARE_SLOT: {
            struct sgu_prepare prep;
            u32 payload_frames = 0;

            memset(&prep, 0, sizeof(prep));
            prep.fence = step->fence;
            prep.handle = entry->handle;
            prep.sequence = entry->sequence;
            prep.pool_offset = entry->pool_offset;
            prep.payload_bytes = entry->payload_bytes;
            prep.terminal_bytes = entry->terminal_bytes;
            prep.direction = entry->direction;
            prep.flags = entry->flags;
            if (!sgu_prepare_queue_valid(&prep, ring_frames, queue_depth,
                                         &payload_frames))
                return -EINVAL;
            break;
        }
        default:
            return -EINVAL;
        }
    }
    return 0;
}

static bool sgu_step_first_is_valid_submit(const struct sgu_step *step)
{
    const struct sgu_step_op *entry = &step->ops[0];

    return entry->op == SGU_STEP_OP_SUBMIT &&
           entry->direction <= SGU_DIRECTION_RX &&
           entry->handle && entry->sequence &&
           !entry->terminal_bytes && !entry->pool_offset &&
           !entry->payload_bytes && !entry->flags &&
           !entry->result && !entry->queued_frames && !entry->reserved;
}

/*
 * Single-ioctl batched slot transition (RETIRE / PREPARE_SLOT / SUBMIT).
 *
 * Non-blocking semantics: only a SGU_STEP_OP_SUBMIT entry may return -EAGAIN.
 * When -EAGAIN occurs on entry k, any earlier prefix [0, k) stays committed,
 * unused tail [count, SGU_STEP_MAX_OPS) is zeroed, and the updated struct
 * sgu_step (with completed == k and queued_frames populated for completed
 * SUBMIT entries) is copied back to userspace before returning -EAGAIN.
 */
static long sgu_step_ioctl(struct file *file, struct tbstream_dev *sdev,
                           void __user *user)
{
    struct tbstream_gpu_context *ctx;
    struct sgu_step *step;
    u32 k;
    int ret = 0;

    step = kzalloc(sizeof(*step), GFP_KERNEL);
    if (!step)
        return -ENOMEM;
    if (copy_from_user(step, user, sizeof(*step))) {
        ret = -EFAULT;
        goto free;
    }
    ret = sgu_step_header_valid(step);
    if (ret)
        goto free;

    /* Preserve SGU_CAP_NONBLOCK_SUBMIT lock trylock only when entry 0 is a
     * syntactically valid SUBMIT; never return -EAGAIN on RETIRE/PREPARE_SLOT. */
    if ((file->f_flags & O_NONBLOCK) && sgu_step_first_is_valid_submit(step)) {
        if (!mutex_trylock(&sdev->lock)) {
            ret = -EAGAIN;
            goto free;
        }
    } else if (mutex_lock_interruptible(&sdev->lock)) {
        ret = -ERESTARTSYS;
        goto free;
    }

    ctx = sdev->gpu_context;
    if (!ctx) {
        ret = -ENXIO;
        goto unlock;
    }
    if (ctx->abandoned) {
        ret = -ENODEV;
        goto unlock;
    }
    ret = sgu_live(ctx, &step->fence, false);
    if (ret)
        goto unlock;
    ret = sgu_step_validate_ops(step, sdev->ring_size, ctx->queue_depth);
    if (ret)
        goto unlock;

    for (k = 0; k < step->count; ++k) {
        struct sgu_step_op *entry = &step->ops[k];
        struct sgu_hw_operation *op;

        ctx = sdev->gpu_context;
        if (!ctx) {
            ret = -ENXIO;
            break;
        }
        if (ctx->abandoned) {
            ret = -ENODEV;
            break;
        }
        switch (entry->op) {
        case SGU_STEP_OP_RETIRE: {
            struct sgu_action action;

            ret = sgu_live(ctx, &step->fence, false);
            if (ret)
                break;
            op = sgu_find_operation(ctx, entry->direction,
                                    entry->handle, entry->sequence);
            if (!op || sgu_operation_slot(ctx, op) != entry->slot) {
                ret = -ESTALE;
                break;
            }
            memset(&action, 0, sizeof(action));
            action.fence = step->fence;
            action.handle = entry->handle;
            action.sequence = entry->sequence;
            action.direction = entry->direction;
            ret = sgu_action_execute(ctx, SGU_IOC_RETIRE, &action, NULL, false);
            if (ret)
                break;
            entry->result = action.result;
            entry->queued_frames = action.queued_frames;
            ++step->completed;
            break;
        }
        case SGU_STEP_OP_PREPARE_SLOT: {
            struct sgu_prepare prep;

            memset(&prep, 0, sizeof(prep));
            prep.fence = step->fence;
            prep.handle = entry->handle;
            prep.sequence = entry->sequence;
            prep.pool_offset = entry->pool_offset;
            prep.payload_bytes = entry->payload_bytes;
            prep.terminal_bytes = entry->terminal_bytes;
            prep.direction = entry->direction;
            prep.flags = entry->flags;
            ret = sgu_prepare_operation(ctx, &prep, entry->slot);
            if (ret)
                break;
            ++step->completed;
            break;
        }
        case SGU_STEP_OP_SUBMIT: {
            struct sgu_action action;

            ret = sgu_live(ctx, &step->fence, false);
            if (ret)
                break;
            op = sgu_find_operation(ctx, entry->direction,
                                    entry->handle, entry->sequence);
            if (!op || sgu_operation_slot(ctx, op) != entry->slot) {
                ret = -ESTALE;
                break;
            }
            memset(&action, 0, sizeof(action));
            action.fence = step->fence;
            action.handle = entry->handle;
            action.sequence = entry->sequence;
            action.direction = entry->direction;
            ret = sgu_action_wait(file, sdev, SGU_IOC_SUBMIT, &action);
            ctx = sdev->gpu_context; /* blocking wait may have dropped sdev->lock */
            if (ret)
                break;
            entry->result = action.result;
            entry->queued_frames = action.queued_frames;
            ++step->completed;
            break;
        }
        default:
            ret = -EINVAL;
            break;
        }
        if (ret)
            break;
    }

    /* Guarantee zero tail leak into unused ops[count..SGU_STEP_MAX_OPS-1]. */
    if (step->count < SGU_STEP_MAX_OPS)
        memset(&step->ops[step->count], 0,
               (SGU_STEP_MAX_OPS - step->count) * sizeof(step->ops[0]));
    /* Never let syscall restart replay an already-committed prefix. */
    if (ret == -ERESTARTSYS && step->completed)
        ret = -EINTR;
    if (!ret || ret == -EAGAIN || step->completed) {
        if (copy_to_user(user, step, sizeof(*step))) {
            if (ctx && (!ret || step->completed))
                WRITE_ONCE(ctx->failed, true);
            ret = -EFAULT;
        }
    }
unlock:
    mutex_unlock(&sdev->lock);
free:
    kfree(step);
    return ret;
}

#endif /* !SGU_STEP_ABI_ONLY */
#endif /* STRIX_SGU_STEP_H */
